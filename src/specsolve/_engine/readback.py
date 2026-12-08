"""Reading a built model back: one constraint row, a solve as a [`Result`][], a named expression, and a start laid onto it."""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import TYPE_CHECKING, Literal

import numpy as np
import polars as pl
from mathspec import program

from specsolve import _sinks as sinks
from specsolve._answer import WHOLE, Answer, kinds_of
from specsolve._answer.records import Record
from specsolve._answer.result import ConstraintRow, Expressions, InfeasibleSubsystem, Result
from specsolve._collect import collected, collected_all
from specsolve._engine import conditions
from specsolve._engine.assembly import (
    declares_quadratic,
    divisor_parameters,
    refuse_undefined,
    undefined_constant_counts,
)
from specsolve._engine.queries import QueryBuilder, Solution
from specsolve._engine.scope import Scope
from specsolve._engine.terms import presences_of
from specsolve._messages import coordinate_expr, reported_divisor_message, unknown_name_message
from specsolve._names import COEFF, COL, COL_L, COL_R, CONSTANT, ROW, VALUE
from specsolve._sinks.solver import AT_LOWER, BASIC, BASIS_STATUSES, Basis, seated
from specsolve._sinks.tables import SENSE_CODES
from specsolve._sinks.writers import Names
from specsolve.errors import SpecsolveError, SpecsolveWarning

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence

    from specsolve._answer import Output
    from specsolve._attached import AttachedSources
    from specsolve._engine.assembly import BuiltModel
    from specsolve._sinks.solver import SolveAnswer
    from specsolve._sinks.tables import Ints, SinkTables

#: How an expression the caller writes is compiled to a program node.
type ExpressionNode = Callable[[str | Mapping[str, object]], program.Expression]


def row(model: BuiltModel, name: str, coordinate: Mapping[str, object]) -> ConstraintRow:
    """One built constraint row, spelled back out. See [`row`][specsolve._api.Model.row].

    A label is cast to its dimension's type, so a wrong type and an unknown
    ``Enum`` label fail alike.

    Raises:
        KeyError: No constraint of that name.
        SpecsolveError: A coordinate the entry cannot name, or one it built
            no row at.
    """
    if name not in model.constraints:
        raise KeyError(unknown_name_message('constraint', name, sorted(model.constraints)))
    dims = model.constraints[name].dims
    if set(coordinate) != set(dims):
        raise SpecsolveError(
            f"constraint '{name}' is declared over {list(dims)}, and a row is read at all of them "
            f'— got {sorted(coordinate)}. A row is one coordinate: name every dimension once, and '
            'no dimension the constraint does not have.'
        )
    table = model.constraints[name].table
    schema = table.collect_schema()
    ordered = {d: coordinate[d] for d in dims}
    matches = []
    for d, value in ordered.items():
        try:
            matches.append(pl.col(d) == pl.lit(pl.Series([value], dtype=schema[d]).item(0), dtype=schema[d]))
        except (pl.exceptions.PolarsError, TypeError, OverflowError) as refused:
            raise SpecsolveError(
                f"constraint '{name}' is declared over '{d}', which holds {schema[d]}, and {value!r} is "
                f'not one of its labels. Read the row at a label the dimension has.'
            ) from refused
    found = table.filter(matches).pipe(collected) if matches else table.pipe(collected)
    if not found.height:
        raise SpecsolveError(
            f"constraint '{name}' built no row at {ordered}. Either a `where` left the "
            'coordinate out, every term it had was absent, or the labels are not ones the '
            'dimension holds — and which of those it is, is what diagnostics() reports as an '
            'omission.'
        )
    at = int(found.item(0, ROW))
    starts = model.tables.row_starts
    coefficients = model.tables.matrix.slice(int(starts[at]), int(starts[at + 1] - starts[at]))
    stated = model.tables.rows.slice(at, 1)
    return ConstraintRow(
        name=name,
        coordinate=ordered,
        terms=_named_terms(model, coefficients),
        sense=str(stated.item(0, 'sense')),
        constant=float(stated.item(0, 'constant')),
    )


def infeasible_subsystem(model: BuiltModel, found: tuple[Ints, Ints, Ints]) -> InfeasibleSubsystem:
    """*found*'s solver indices as the entries and coordinates that built them, a row with its sense and constant, a bound with its side and value."""
    at_rows, lower, upper = found
    rows = pl.DataFrame({ROW: at_rows}).join(
        model.tables.rows.select(pl.col(ROW).cast(pl.Int64), pl.col('sense').cast(pl.String), 'constant'), on=ROW
    )
    columns = model.tables.cols
    bounds = pl.concat(
        [
            pl.DataFrame({COL: at, VALUE: columns[column].gather(at)}).select(COL, pl.lit(side).alias('bound'), VALUE)
            for side, column, at in (('lower', 'lb', lower), ('upper', 'ub', upper))
        ]
    )
    return InfeasibleSubsystem(
        constraints=_members(model.attached, model.constraints, rows, ROW, ('sense', 'constant')),
        bounds=_members(model.attached, model.variables, bounds, COL, ('bound', VALUE)),
    )


def _members(
    attached: AttachedSources,
    placements: Mapping[str, conditions.Placement],
    found: pl.DataFrame,
    index: str,
    carried: Sequence[str],
) -> dict[str, pl.DataFrame]:
    """``(dims…, *carried)`` per entry of *placements* owning a solver index in *found*, in entry and index order."""
    found = found.with_columns(pl.col(index).cast(pl.Int64))
    out = {}
    for name, placement in placements.items():
        mine = found.filter((pl.col(index) >= placement.start) & (pl.col(index) < placement.start + placement.height))
        if not mine.height:
            continue
        table = (
            placement.table.with_columns(pl.col(index).cast(pl.Int64))
            .join(mine.lazy(), on=index)
            .sort(index, *carried)
            .select(*placement.dims, *carried)
        )
        out[name] = _as_strings(table, attached, placement.dims).pipe(collected)
    return out


def _named_terms(model: BuiltModel, coefficients: pl.DataFrame) -> pl.DataFrame:
    """``(variable, coordinate, coefficient)`` for one row's coefficients, in the matrix's order.

    ``coordinate`` is one string, as a row's variables may have different dimensions.
    """
    wanted = coefficients[COL].to_numpy()
    named = []
    for variable, placement in model.variables.items():
        inside = wanted[(wanted >= placement.start) & (wanted < placement.start + placement.height)]
        if not inside.size:
            continue
        at = pl.Series('#position', inside - placement.start, dtype=pl.UInt32)
        picked = placement.table.select(pl.col(COL), *(pl.col(d) for d in placement.dims)).select(pl.all().gather(at))
        schema = placement.table.collect_schema()
        rendered = coordinate_expr({d: schema[d] for d in placement.dims})
        named.append(
            picked.select(
                pl.col(COL).alias(COL),
                pl.lit(variable).alias('variable'),
                rendered.alias('coordinate'),
            ).pipe(collected)
        )
    owners = (
        pl.concat(named)
        if named
        else pl.DataFrame(schema={COL: pl.Int64, 'variable': pl.String, 'coordinate': pl.String})
    )
    return (
        coefficients.with_columns(pl.col(COL).cast(pl.Int64))
        .join(owners.with_columns(pl.col(COL).cast(pl.Int64)), on=COL, how='left', maintain_order='left')
        .select('variable', 'coordinate', pl.col(COEFF).alias('coefficient'))
    )


def file_names(model: BuiltModel) -> Names:
    """Every column and row named by its entry at its coordinate, ``p(2030,wind)``.

    A label keeps the characters both LP and MPS readers take back and writes
    each other one as ``_``, so ``2030-01-01`` becomes ``2030_01_01``. An
    entry with no dimensions is ``p()``: a bare name can be a keyword, and
    ``end`` or ``st`` ends a section.

    Raises:
        SpecsolveError: Two coordinates of one entry write as one name,
            which a reader would take for one column or refuse as a duplicate row.
    """
    return Names(
        columns=_entry_names(model.variables, 'variable'),
        rows=_entry_names(model.constraints, 'constraint'),
    )


def _entry_names(placements: Mapping[str, conditions.Placement], kind: str) -> pl.Series:
    """One kind's names in solver order: the entries are in build order, each index table in index order.

    A label keeps only what LP reads back; ``(``, ``)`` and ``,`` are the name's own.
    """
    names = []
    for name, placement in placements.items():
        dims = placement.dims
        cleaned = [pl.col(d).cast(pl.String).str.replace_all(r"""[^\w!"#$%&'.;?@`{|}~]""", '_') for d in dims]
        if cleaned:
            spelled = pl.concat_str(pl.lit(f'{name}('), pl.concat_str(cleaned, separator=','), pl.lit(')'))
            frame = placement.table.select(*dims, spelled.alias('#name')).pipe(collected)
        else:
            frame = pl.DataFrame({'#name': [f'{name}()'] * placement.height}, schema={'#name': pl.String})
        shared = frame.filter(pl.col('#name').is_duplicated())
        if shared.height:
            first = shared.filter(pl.col('#name') == shared.item(0, '#name')).head(2)
            a, b = (tuple(first.row(i, named=True)[d] for d in dims) for i in range(2))
            raise SpecsolveError(
                f"{kind} '{name}' writes the coordinates {a} and {b} as one name, {shared.item(0, '#name')!r}. "
                'A name keeps letters, digits and !"#$%&\'.;?@`{|}~ from a label and writes any other character '
                'as _. Relabel one of the two, or write the file without names.'
            )
        names.append(frame.get_column('#name'))
    return pl.concat(names) if names else pl.Series('#name', [], dtype=pl.String)


def by_coordinate(attached: AttachedSources, placement: conditions.Placement, values: pl.Series) -> pl.LazyFrame:
    """*values* [by coordinate][specsolve._engine.conditions.Placement.by_coordinate] of *placement*, its dimension columns as ``String`` ([`_as_strings`][])."""
    return _as_strings(placement.by_coordinate(values), attached, placement.dims)


def reduced_costs(tables: SinkTables, primal: pl.Series, dual: pl.Series) -> pl.Series:
    """Each column's reduced cost: the objective's gradient at *primal* less the rows' weighted by *dual*.

    Computed here, so it carries [`dual`][specsolve._answer.result.Result.dual]'s
    one sign convention on every sink.
    """
    x = primal.to_numpy()
    y = dual.to_numpy()

    def summed(cols: pl.Series, weights: np.ndarray) -> np.ndarray:
        return np.bincount(cols.to_numpy(), weights=weights, minlength=tables.column_count)

    def index(column: pl.Series) -> np.ndarray:
        return column.to_numpy().astype(np.int64)

    obj, quad, matrix, qmatrix = tables.obj, tables.quad, tables.matrix, tables.qmatrix
    coefficient_rows = np.repeat(np.arange(tables.row_count), np.diff(tables.row_starts))
    reduced = np.zeros(tables.column_count, dtype=np.float64)
    reduced += summed(obj[COL], obj[COEFF].to_numpy())
    reduced -= summed(matrix[COL], matrix[COEFF].to_numpy() * y[coefficient_rows])
    for table, weights in (
        (quad, quad[COEFF].to_numpy()),
        (qmatrix, -qmatrix[COEFF].to_numpy() * y[index(qmatrix[ROW])]),
    ):
        reduced += summed(table[COL_L], weights * x[index(table[COL_R])])
        reduced += summed(table[COL_R], weights * x[index(table[COL_L])])
    return pl.Series(VALUE, reduced, dtype=pl.Float64)


def slacks(tables: SinkTables, activity: pl.Series) -> pl.Series:
    """Each row's distance to binding at *activity*, non-negative wherever it holds and ``-|gap|`` for ``==``."""
    sense, constant = tables.dense_rows(np.inf)
    gap = constant - activity.to_numpy()
    slack = np.where(sense == SENSE_CODES['<='], gap, np.where(sense == SENSE_CODES['>='], -gap, -np.abs(gap)))
    return pl.Series(VALUE, slack, dtype=pl.Float64)


def _as_strings[F: (pl.DataFrame, pl.LazyFrame)](table: F, attached: AttachedSources, dims: Sequence[str]) -> F:
    """*table* with its ``Enum`` dimensions cast back to ``String``, which a caller's own data joins against."""
    return table.with_columns(pl.col(d).cast(pl.String) for d in dims if attached.dimensions[d].dtype == pl.Enum)


def reordered(
    attached: AttachedSources, placements: Mapping[str, conditions.Placement], tables: Mapping[str, pl.DataFrame]
) -> pl.Series:
    """A saved solution's value tables back as the positional vector — the inverse of [`by_coordinate`][].

    A rebuild over the same spec and sources numbers the solver indices
    identically (docs/development/architecture.md, "The relational lane").

    Raises:
        SpecsolveError: An entry whose saved table misses a coordinate the
            rebuilt model holds — the table is not this model's answer.
    """
    aligned = []
    for name, placement in sorted(placements.items(), key=lambda item: item[1].start):
        stored = tables.get(name)
        if placement.height == 0:
            continue
        if stored is None:
            raise SpecsolveError(
                f"the saved answer holds no '{name}' table, but this model builds it, so it is not this model's "
                f'answer. Re-solve rather than read.'
            )
        dims = placement.dims
        if not dims:
            aligned.append(stored[VALUE])
            continue
        order = _as_strings(placement.table.select(*dims).pipe(collected), attached, dims).with_row_index('#order')
        joined = order.join(stored, on=list(dims), how='left').sort('#order')
        if joined[VALUE].null_count():
            raise SpecsolveError(
                f"the saved answer's '{name}' table does not cover every coordinate this model builds, so it "
                f'is not an answer to this model. Re-solve rather than read.'
            )
        aligned.append(joined[VALUE])
    return pl.concat(aligned) if aligned else pl.Series(VALUE, [], dtype=pl.Float64)


def expressions_of(
    compiled: program.Program,
    attached: AttachedSources,
    expression_node: ExpressionNode | None,
    variables: Mapping[str, conditions.Placement] | None = None,
    solution: Solution | None = None,
) -> Expressions:
    """The deferred reads [`evaluate`][specsolve._answer.result.Result.evaluate] values an expression through.

    With no *solution* the *compiled* program is a calculation, with no variables.
    Without *expression_node* an undeclared expression has no reader.
    """
    builder = QueryBuilder(Scope(compiled, attached, dict(variables or {})), solution)
    named = compiled.expressions

    def reader(name: str, expression: program.Expression) -> Callable[[], pl.DataFrame]:
        return lambda: expression_table(name, expression, builder)

    declared = {name: reader(name, e.expression) for name, e in named.items()}
    if expression_node is None:
        return Expressions(declared)

    def evaluate(written: str | Mapping[str, object]) -> pl.DataFrame:
        name = written if isinstance(written, str) and written in named else 'the expression'
        return expression_table(name, expression_node(written), builder)

    return Expressions(declared, evaluate)


def expression_table(name: str, expr: program.Expression, builder: QueryBuilder) -> pl.DataFrame:
    """Named expression *expr* evaluated at the solve *builder* holds, as ``(dims…, value)`` in index order.

    It answers as a constraint over it would: a parameter's gap adds zero, an
    absent variable leaves no row, and a quotient has none where its divisor
    is absent or zero. A divisor's gaps are counted once per coordinate, though
    ``v / p - v / p`` holds two at one.

    Raises:
        DataError: A divisor parameter with no row where the expression
            divides.
        SpecsolveError: The expression reads a dual and the solve left none.
    """
    context = f"named expression '{name}'"
    terms = builder.expression(expr, context, reported=True).constant
    dims = builder.scope.spanned(terms)
    carrier = conditions.table(builder.scope, dims, None, '#row', 0, presences_of(terms)).lazy()

    gaps, any_gap = carrier, pl.lit(False)
    for i, p in enumerate(terms):
        column = f'__gap {i}__'
        if p.dims:
            gap = p.table.filter(pl.col(CONSTANT).is_null()).select(*p.dims).unique()
            gaps = gaps.join(gap.with_columns(pl.lit(True).alias(column)), on=list(p.dims), how='left')
        else:
            gaps = gaps.join(p.table.select(pl.col(CONSTANT).is_null().any().alias(column)), how='cross')
        any_gap = any_gap | pl.col(column).fill_null(False)
    divisors = divisor_parameters(expr)
    counted = undefined_constant_counts(
        [
            gaps.select(pl.when(any_gap).then(None).otherwise(0.0).alias(CONSTANT)),
            *(p.table.with_columns(pl.col(CONSTANT).fill_null(0.0)) for p in terms),
        ],
        divisors,
    )
    refuse_undefined(collected_all(counted), divisors, context, reported_divisor_message)

    added = builder.summed_onto(terms, carrier, absent='zero')
    out = added.select('#row', *dims, pl.col(CONSTANT).alias(VALUE)).pipe(collected)
    ordered = conditions.in_position_order(out, '#row').drop('#row')
    return _as_strings(ordered, builder.scope.attached, dims)


def matched_basis(model: BuiltModel, columns: Mapping[str, pl.LazyFrame], rows: Mapping[str, pl.LazyFrame]) -> Basis:
    """Another answer's basis, *columns* and *rows* as its readers return them, laid onto this build by coordinate.

    A column only this build holds starts at a bound, and a row starts basic,
    so a row gained enters without moving the vertex. The result is
    [`_counted`][] and [`seated`][specsolve._sinks.solver.seated].

    Raises:
        SpecsolveError: No status lands at a coordinate this build holds.
    """
    tables = model.tables
    status = pl.col(VALUE).cast(BASIS_STATUSES).to_physical()
    placed_columns = np.full(tables.column_count, AT_LOWER, dtype=np.int8)
    placed = _place(placed_columns, model.attached, model.variables, columns, status)
    placed_rows = np.full(tables.row_count, BASIC, dtype=np.int8)
    placed += _place(placed_rows, model.attached, model.constraints, rows, status)
    _refuse_nothing_placed(placed)
    return seated(tables, *_counted(placed_columns, placed_rows))


def matched_values(model: BuiltModel, values: Mapping[str, pl.LazyFrame]) -> np.ndarray:
    """A value per column from *values*' ``(dims…, value)`` tables, laid onto this build by coordinate; NaN where none lands.

    Raises:
        SpecsolveError: No value lands at a coordinate this build holds.
    """
    out = np.full(model.tables.column_count, np.nan)
    _refuse_nothing_placed(_place(out, model.attached, model.variables, values, pl.col(VALUE).cast(pl.Float64)))
    return out


def _refuse_nothing_placed(placed: int) -> None:
    """Refuse a start that lands nowhere, which would read as a start taken."""
    if not placed:
        raise SpecsolveError(
            'start= gives no value at any coordinate this model holds, so it would start nothing. Name the '
            'entries as the spec declares them, and their coordinates as the readers return them.'
        )


def _place(
    into: np.ndarray,
    attached: AttachedSources,
    placements: Mapping[str, conditions.Placement],
    previous: Mapping[str, pl.LazyFrame],
    value: pl.Expr,
) -> int:
    """*value* off each table of *previous*, written into *into* at the same coordinate's solver index; how many landed.

    Both sides join as strings, so ``3`` and ``'3'`` are one label. A table
    whose columns are not its entry's dimensions and ``value`` is skipped.
    """
    positions = pl.Series(VALUE, np.arange(len(into), dtype=np.int64))
    placed = 0
    for name, placement in placements.items():
        dims = list(placement.dims)
        before = previous.get(name)
        if before is None or set(before.collect_schema().names()) != {*dims, VALUE}:
            continue
        here = by_coordinate(attached, placement, positions).select(
            *(pl.col(dim).cast(pl.String) for dim in dims), pl.col(VALUE).alias('#order')
        )
        given = before.select(*(pl.col(dim).cast(pl.String) for dim in dims), value)
        found = (here.join(given, on=dims, how='inner') if dims else here.join(given, how='cross')).pipe(collected)
        into[found['#order'].to_numpy()] = found[VALUE].to_numpy()
        placed += found.height
    return placed


def _counted(columns: np.ndarray, rows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """*columns* and *rows* with exactly as many basic statuses as rows, the count every solver's simplex needs.

    The surplus leaves from the last basic columns, the shortfall from the
    last nonbasic rows; a basis that makes singular, each solver repairs.
    """
    columns, rows = columns.copy(), rows.copy()
    surplus = int((columns == BASIC).sum() + (rows == BASIC).sum()) - len(rows)
    if surplus > 0:
        leaving = np.flatnonzero(columns == BASIC)[-surplus:]
        columns[leaving] = AT_LOWER
    elif surplus < 0:
        entering = np.flatnonzero(rows != BASIC)[surplus:]
        rows[entering] = BASIC
    return columns, rows


def result(
    model: BuiltModel,
    answer: SolveAnswer,
    solver_name: str,
    expression_node: ExpressionNode | None,
    outputs: frozenset[Output] = frozenset(),
) -> Result:
    """*answer*'s vectors by coordinate of *model*, as a [`Result`][] carrying *outputs*.

    Takes the answer rather than the solver, so a benchmark can time a read
    without a solve, and *solver_name* rather than the sink, whose session
    may be gone, for why it left no ray.
    """
    assert answer.primal is not None or not answer.status.is_readable, (
        'a readable status must come with a primal vector'
    )
    assert (answer.activity is None) == (answer.primal is None), (
        'activity travels with the primal: every sink reads it whenever a solution exists, mixed-integer included'
    )
    primals, duals, rays = (
        dict[str, pl.LazyFrame]() if vector is None else _per_entry(model, entries, vector)
        for vector, entries in (
            (answer.primal, 'variables'),
            (answer.dual, 'constraints'),
            (answer.dual_ray, 'constraints'),
        )
    )
    status = answer.status
    quadratic = sorted(n for n, c in model.program.constraints.items() if declares_quadratic(c))
    no_duals = (
        None
        if answer.dual is not None
        else _no_duals_message(
            discrete_variables(model), sorted(model.program.sos), status.termination_condition, quadratic
        )
    )
    if answer.dual_ray is not None:
        no_dual_ray = None
    elif status.termination_condition != 'infeasible':
        no_dual_ray = (
            f'a dual ray certifies that a model has no solution, and this solve terminated '
            f'{status.termination_condition!r} rather than infeasible. Read dual() for the prices of a '
            f'model that does have one.'
        )
    else:
        ask = sinks.SOLVERS[solver_name].dual_ray_advice
        no_dual_ray = f'the model is infeasible, and the {solver_name} sink returned no dual ray to certify it. ' + (
            f'{ask}.' if ask else 'A ray comes from the simplex, so a run that never reached it has none to give.'
        )
    return Result(
        Answer(
            Record.of(
                status.termination_condition,
                answer.objective,
                has_primal=status.is_readable,
                solved_at=None,
                dual_bound=answer.dual_bound,
            ),
            tables={
                'primal': primals,
                'dual': duals,
                **{kind: _output(model, kind, answer) for kind in kinds_of(outputs)},
            },
            reasons={} if no_duals is None else {'dual': {WHOLE: no_duals}},
            wording=status.solver_wording,
        ),
        _expressions=_expressions(model, answer.primal, answer.dual, no_duals, expression_node),
        _dual_rays=rays,
        _no_dual_ray=no_dual_ray,
    )


def _output(model: BuiltModel, kind: str, answer: SolveAnswer) -> Mapping[str, pl.LazyFrame]:
    """The tables of output *kind*, empty where a vector it needs is absent."""
    activity, basis = answer.activity, answer.basis
    statuses = BASIS_STATUSES.categories.cast(BASIS_STATUSES).alias(VALUE)
    match kind:
        case 'activity':
            vector, entries = activity, 'constraints'
        case 'reduced_cost':
            primal, dual = answer.primal, answer.dual
            vector = None if primal is None or dual is None else reduced_costs(model.tables, primal, dual)
            entries = 'variables'
        case 'slack':
            vector, entries = None if activity is None else slacks(model.tables, activity), 'constraints'
        case 'variable_basis':
            vector, entries = None if basis is None else statuses.gather(basis.columns), 'variables'
        case 'constraint_basis':
            vector, entries = None if basis is None else statuses.gather(basis.rows), 'constraints'
        case _:
            raise AssertionError(f'{kind!r} is none of the OUTPUT_KINDS, which kinds_of draws from')
    return {} if vector is None else _per_entry(model, entries, vector)


def _per_entry(
    model: BuiltModel, entries: Literal['variables', 'constraints'], values: pl.Series
) -> dict[str, pl.LazyFrame]:
    """A vector over the columns or the rows as one table per entry, in file order, over the index tables a rebuild replaces."""
    placements = getattr(model, entries)
    return {name: by_coordinate(model.attached, placements[name], values) for name in getattr(model.program, entries)}


def _expressions(
    model: BuiltModel,
    primal: pl.Series | None,
    dual: pl.Series | None,
    no_duals: str | None,
    expression_node: ExpressionNode | None,
) -> Expressions:
    """[`expressions_of`][] at the solution *primal* and *dual* hold, over a snapshot that outlives an update or ``close()``."""
    if primal is None:
        return Expressions()
    solution = Solution(primal, dual, dict(model.constraints), no_duals)
    return expressions_of(model.program, model.attached, expression_node, model.variables, solution)


def evaluator(
    model: BuiltModel,
    primals: Mapping[str, pl.DataFrame],
    duals: Mapping[str, pl.DataFrame] | None,
    no_duals: str | None,
    expression_node: ExpressionNode,
) -> Callable[[str | Mapping[str, object]], pl.DataFrame]:
    """The reader of an expression the file never named, for saved *primals* and *duals* put back in *model*'s vector order."""
    primal = reordered(model.attached, model.variables, primals)
    dual = reordered(model.attached, model.constraints, duals) if duals is not None else None
    evaluate = _expressions(model, primal, dual, no_duals, expression_node).undeclared
    assert evaluate is not None, 'a reader given a way to compile an expression reads an undeclared one'
    return evaluate


def discrete_variables(model: BuiltModel) -> list[str]:
    """The variables *model* declared as anything but continuous."""
    return sorted(n for n, v in model.program.variables.items() if v.domain != 'continuous')


def _no_duals_message(
    discrete: Sequence[str], sets: Sequence[str], termination_condition: str, quadratic_rows: Sequence[str]
) -> str:
    """Why a solve that left values left no duals; a set prices nothing, even where a solver hands back a vector."""

    def _quoted(names: Sequence[str]) -> str:
        return ', '.join(f"'{n}'" for n in names)

    if quadratic_rows and not (discrete or sets):
        return (
            f"a quadratic constraint prices only under gurobi's QCPDual, which is off by default: "
            f'{_quoted(quadratic_rows)} {"is" if len(quadratic_rows) == 1 else "are"} quadratic. Asking for those '
            f'prices makes the solver take the convex path, so a nonconvex row that solves without '
            f'them fails with them — which is why this is yours to ask for rather than ours to '
            f"assume. Re-solve with solver_options={{'QCPDual': 1}} if the model is convex."
        )
    if discrete or sets:
        reasons = []
        if discrete:
            reasons.append(f'{_quoted(discrete)} {"is" if len(discrete) == 1 else "are"} not continuous')
        if sets:
            reasons.append(
                f'{_quoted(sets)} {"is a special-ordered set" if len(sets) == 1 else "are special-ordered sets"}'
            )
        return (
            f'duals are undefined for a mixed-integer model: {", and ".join(reasons)}. '
            f'Drop the integrality{" and the sets" if sets else ""} to price the LP relaxation instead.'
        )
    return (
        f'the solver returned no dual solution, though the solve terminated '
        f'{termination_condition!r}. Duals come from a simplex basis, which a '
        f'run stopped short of one does not have.'
    )


def matched_start(
    model: BuiltModel, start: Result | Mapping[str, Mapping[str, pl.LazyFrame]], solver_name: str
) -> Basis | np.ndarray:
    """*start* laid onto *model*: a basis for an LP given one, else a value per column, NaN where none is given.

    *start* is an earlier answer, or a [`Start`][specsolve.types.Start]
    already read. A mixed-integer model starts from values alone. A start of
    values for an LP that *solver_name* takes with no known gain is warned of.

    Raises:
        SpecsolveError: A start that gives this model nothing it starts
            from or lands nowhere on this build, or values for an LP that
            *solver_name* cannot take.
    """
    given = start._start() if isinstance(start, Result) else start
    discrete = model.tables.is_discrete
    if not discrete and (given.get('variable_basis') or given.get('constraint_basis')):
        return matched_basis(model, given.get('variable_basis', {}), given.get('constraint_basis', {}))
    if not given.get('primal') and discrete:
        raise SpecsolveError(
            'start= gives this mixed-integer model a basis alone, and a basis starts only an LP. Give values '
            "under 'primal' as well."
        )
    if not given.get('primal'):
        raise SpecsolveError(
            "start= gives nothing to start from. Give a table under 'primal', 'variable_basis' or 'constraint_basis'."
        )
    values = matched_values(model, given['primal'])
    if discrete:
        return values
    partial = bool(np.isnan(values).any())
    match sinks.solver(solver_name).lp_values['partial' if partial else 'complete']:
        case 'refused':
            raise SpecsolveError(
                f'{solver_name} cannot start an LP from values that leave a column out, and this start gives '
                f'no value at {int(np.isnan(values).sum())} of {len(values)}. Give a value at every '
                "coordinate of every variable, or start from an earlier answer solved with outputs={'basis'}."
            )
        case 'no_gain':
            warnings.warn(
                f'{solver_name} takes {"a partial" if partial else "a"} start of values for an LP, and no gain '
                f'from one is known: it measured no fewer iterations than a solve started cold. An earlier '
                f"answer solved with outputs={{'basis'}} starts an LP from its basis. If you see a start of "
                f'values speed up a solve, please report it at https://github.com/fluxopt/specsolve/issues.',
                SpecsolveWarning,
                skip_file_prefixes=(str(Path(__file__).parents[1]),),
            )
    return values
