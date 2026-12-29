"""Reading a built model back: one constraint row, a solve as a [`Result`][], a named expression, and a start laid onto it."""

from __future__ import annotations

import json
import warnings
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Literal

import numpy as np
import polars as pl
from mathspec import program

from specsolve import _parquet as parquet
from specsolve import _sinks as sinks
from specsolve._answer import WHOLE, Answer, SolveStatus, kinds_of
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
from specsolve._names import InternalColumn, PublicColumn
from specsolve._sinks.solver import AT_LOWER, BASIC, BASIS_STATUSES, Basis, SolveAnswer, seated
from specsolve._sinks.tables import SENSE_CODES, rows_of
from specsolve._sinks.writers import Blocks, Names
from specsolve.errors import SpecsolveError, SpecsolveWarning

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence

    from specsolve._answer import Output
    from specsolve._attached import AttachedSources
    from specsolve._engine.assembly import BuiltModel
    from specsolve._sinks.solver import InfeasibleSubsystemIndices
    from specsolve._sinks.tables import Ints, SinkTables

#: PIPS-IPM++ status -> termination condition, of the statuses that leave values to read. ``NUMERICAL``
#: also leaves some and is refused, as Gurobi's own status for it is not read.
_CONDITION_OF_PIPS_STATUS = {0: 'optimal', 2: 'iteration_limit', 3: 'time_limit', 9: 'suboptimal'}

#: How far a PIPS solution may miss a row, a bound or its own objective, relative to the number it misses.
_PIPS_TOLERANCE = 1e-5

#: How an expression the caller writes is compiled to a program node.
type ExpressionNode = Callable[[str | Mapping[str, object]], program.Expression]


def row(model: BuiltModel, name: str, coordinate: Mapping[str, object]) -> ConstraintRow:
    """One built constraint row, spelled back out. See [`row`][specsolve._api.Model.row].

    Its terms are in the matrix's order, each coordinate one string, as a
    row's variables may have different dimensions. A label is cast to its
    dimension's type ([`_label`][]).

    Raises:
        SpecsolveError: No constraint of that name, a coordinate the entry cannot name, or one it built
            no row at.
    """
    if name not in model.constraints:
        raise SpecsolveError(unknown_name_message('constraint', name, sorted(model.constraints)))

    at, ordered = _row_index(model, name, coordinate)
    starts = model.tables.row_starts
    coefficients = model.tables.matrix.slice(int(starts[at]), int(starts[at + 1] - starts[at]))
    stated = model.tables.rows.slice(at, 1)
    named = [
        table.select(
            pl.lit(variable).alias(PublicColumn.VARIABLE),
            coordinate_expr(table.drop(InternalColumn.COEFFICIENT).schema).alias(PublicColumn.COORDINATE),
            pl.col(InternalColumn.COEFFICIENT).alias(PublicColumn.COEFFICIENT),
        )
        for variable, table in _members(
            model.attached, model.variables, coefficients, InternalColumn.COL, (InternalColumn.COEFFICIENT,)
        ).items()
    ]
    empty = pl.DataFrame(
        schema={
            PublicColumn.VARIABLE: pl.String,
            PublicColumn.COORDINATE: pl.String,
            PublicColumn.COEFFICIENT: pl.Float64,
        }
    )
    return ConstraintRow(
        name=name,
        coordinate=ordered,
        terms=pl.concat(named) if named else empty,
        sense=str(stated.item(0, InternalColumn.SENSE)),
        constant=float(stated.item(0, InternalColumn.CONSTANT)),
    )


def _row_index(model: BuiltModel, name: str, coordinate: Mapping[str, object]) -> tuple[int, dict[str, object]]:
    """The solver row constraint *name* built at *coordinate*, and that coordinate in dimension order.

    Raises:
        SpecsolveError: A coordinate the entry cannot name, or one it built
            no row at.
    """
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
    matches = [pl.col(d) == _label(name, d, value, schema[d]) for d, value in ordered.items()]
    found = table.filter(matches).pipe(collected) if matches else table.pipe(collected)
    if not found.height:
        raise SpecsolveError(
            f"constraint '{name}' built no row at {ordered}. Either a `where` left the "
            'coordinate out, every term it had was absent, or the labels are not ones the '
            'dimension holds — and which of those it is, is what diagnostics() reports as an '
            'omission.'
        )
    return int(found.item(0, InternalColumn.ROW)), ordered


def _label(name: str, dim: str, value: object, dtype: pl.DataType) -> pl.Expr:
    """*value* as a literal of *dim*'s own type: the cast is the check, so a wrong type and an unknown ``Enum`` label fail alike.

    Raises:
        SpecsolveError: *value* is not one of *dim*'s labels.
    """
    try:
        return pl.lit(pl.Series([value], dtype=dtype).item(0), dtype=dtype)
    except (pl.exceptions.PolarsError, TypeError, OverflowError) as refused:
        raise SpecsolveError(
            f"constraint '{name}' is declared over '{dim}', which holds {dtype}, and {value!r} is "
            f'not one of its labels. Read the row at a label the dimension has.'
        ) from refused


def infeasible_subsystem(model: BuiltModel, found: InfeasibleSubsystemIndices) -> InfeasibleSubsystem:
    """*found*'s solver indices as the entries and coordinates that built them, a row with its constant and its constraint's sense, a bound with its value."""
    rows = pl.DataFrame({InternalColumn.ROW: found.rows}).join(
        model.tables.rows.select(
            pl.col(InternalColumn.ROW).cast(pl.Int64),
            pl.col(InternalColumn.SENSE).cast(pl.String),
            pl.col(InternalColumn.CONSTANT).alias(PublicColumn.VALUE),
        ),
        on=InternalColumn.ROW,
    )
    stated = _members(
        model.attached, model.constraints, rows, InternalColumn.ROW, (InternalColumn.SENSE, PublicColumn.VALUE)
    )
    senses = {}
    for name, table in stated.items():
        compared = table[InternalColumn.SENSE].unique().to_list()
        assert len(compared) == 1, f"every row of constraint '{name}' compares one way"
        senses[name] = compared[0]
    columns = model.tables.cols

    def bounds(column: str, at: Ints) -> dict[str, pl.DataFrame]:
        found_at = pl.DataFrame({InternalColumn.COL: at, PublicColumn.VALUE: columns[column].gather(at)})
        return _members(model.attached, model.variables, found_at, InternalColumn.COL, (PublicColumn.VALUE,))

    return InfeasibleSubsystem(
        constraints={name: table.drop(InternalColumn.SENSE) for name, table in stated.items()},
        senses=senses,
        lower=bounds(InternalColumn.LB, found.lower),
        upper=bounds(InternalColumn.UB, found.upper),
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
        out[name] = _as_labels(table, attached, placement.dims).pipe(collected)
    return out


def file_names(model: BuiltModel) -> Names:
    """Every column and row named by its entry at its coordinate, ``p(2030,wind)``, in solver order.

    A label keeps the characters both LP and MPS readers take back and writes
    each other one as ``_``, so ``2030-01-01`` becomes ``2030_01_01``. An
    entry with no dimensions is ``p()``: a bare name can be a keyword, and
    ``end`` or ``st`` ends a section.

    Raises:
        SpecsolveError: Two coordinates of one entry write as one name,
            which a reader would take for one column or refuse as a duplicate row.
    """
    names = []
    for kind, placements in (('variable', model.variables), ('constraint', model.constraints)):
        spelled = []
        for name, placement in placements.items():
            dims = placement.dims
            cleaned = [pl.col(d).cast(pl.String).str.replace_all(r"""[^\w!"#$%&'.;?@`{|}~]""", '_') for d in dims]
            if cleaned:
                text = pl.concat_str(pl.lit(f'{name}('), pl.concat_str(cleaned, separator=','), pl.lit(')'))
                frame = placement.table.select(*dims, text.alias(InternalColumn.WRITTEN_NAME)).pipe(collected)
            else:
                frame = pl.DataFrame(
                    {InternalColumn.WRITTEN_NAME: [f'{name}()'] * placement.height},
                    schema={InternalColumn.WRITTEN_NAME: pl.String},
                )
            shared = frame.filter(pl.col(InternalColumn.WRITTEN_NAME).is_duplicated())
            if shared.height:
                first = shared.filter(
                    pl.col(InternalColumn.WRITTEN_NAME) == shared.item(0, InternalColumn.WRITTEN_NAME)
                ).head(2)
                a, b = (tuple(first.row(i, named=True)[d] for d in dims) for i in range(2))
                raise SpecsolveError(
                    f"{kind} '{name}' writes the coordinates {a} and {b} as one name, {shared.item(0, InternalColumn.WRITTEN_NAME)!r}. "
                    'A name keeps letters, digits and !"#$%&\'.;?@`{|}~ from a label and writes any other character '
                    'as _. Relabel one of the two, or write the file without names.'
                )
            spelled.append(frame.get_column(InternalColumn.WRITTEN_NAME))
        names.append(pl.concat(spelled) if spelled else pl.Series(InternalColumn.WRITTEN_NAME, [], dtype=pl.String))
    return Names(columns=names[0], rows=names[1])


def blocks(model: BuiltModel, dimension: str, count: int) -> Blocks:
    """Every row and column cut into *count* blocks of consecutive labels along *dimension*, or the border.

    The spec decides it: ``Program.separability`` names the constraints whose
    rows no block holds whole and the variables no block owns, and those are
    the border; every other row and column is in the block of its label along
    *dimension*. A read across a block's edge, such as a level that reads the
    one before it, is the data's to decide, so a block row that reaches a
    column of another block joins the border too ([`_reach_across`][]). Every
    block row then reads only its own block's columns and the border's.

    Raises:
        SpecsolveError: A name no dimension has; a *count* that is not between
            one and the dimension's label count; or a set that runs along
            *dimension*, which no block file can share between two blocks.
    """
    program = model.attached.program
    if dimension not in program.dimensions:
        raise SpecsolveError(unknown_name_message('dimension', dimension, program.dimensions))
    labels = model.attached.dimensions[dimension].labels
    if not 1 <= count <= labels.len():
        raise SpecsolveError(
            f'blocks=({dimension!r}, {count}) cuts {dimension}, which has {labels.len()} labels, into blocks of '
            f'consecutive labels; ask for between 1 and {labels.len()}.'
        )
    separability = program.separability[dimension]
    if shared := [name for name, entry in program.sos.items() if entry.along == dimension]:
        raise SpecsolveError(
            f"set '{shared[0]}' {separability.coupled[f"set '{shared[0]}'"]}, and a block file has no place for a "
            f'set two blocks share. Cut along another dimension, or write the sets out: '
            'mathspec.to_spec(...).expand() states each as binaries and rows, which a block file places.'
        )
    block_of = labels.to_frame().with_columns(
        (pl.int_range(pl.len(), dtype=pl.Int64) * count // labels.len() + 1).alias(InternalColumn.BLOCK)
    )

    def assigned(placements: Mapping[str, conditions.Placement], border: tuple[str, ...], size: int) -> np.ndarray:
        out = np.zeros(size, dtype=np.int64)
        for name, placement in placements.items():
            if name not in border and placement.height:
                found = placement.table.select(dimension).join(block_of.lazy(), on=dimension, maintain_order='left')
                out[placement.start : placement.start + placement.height] = found.pipe(collected)[InternalColumn.BLOCK]
        return out

    tables = model.tables
    columns = assigned(model.variables, separability.linking_columns, tables.column_count)
    rows = assigned(model.constraints, separability.linking_rows, tables.row_count)
    rows[_reach_across(tables, rows, columns)] = 0
    return Blocks(rows=rows, columns=columns, count=count)


def _reach_across(tables: SinkTables, rows: np.ndarray, columns: np.ndarray) -> np.ndarray:
    """Each block row with a term, linear or quadratic, on a column of another block.

    ``Program.separability`` reports how far a row reads ahead and nothing of
    what it reads behind, so the built rows are the only place that says which
    rows a block's edge cuts, and every such row is in the border or the
    blocks share a row.
    """
    qmatrix = tables.qmatrix
    row = np.concatenate(
        [
            np.repeat(np.arange(tables.row_count), np.diff(tables.row_starts)),
            *(qmatrix[InternalColumn.ROW].to_numpy() for _ in range(2)),
        ]
    )
    col = np.concatenate(
        [
            tables.matrix[InternalColumn.COL].to_numpy(),
            qmatrix[InternalColumn.SMALLER_COL].to_numpy(),
            qmatrix[InternalColumn.LARGER_COL].to_numpy(),
        ]
    ).astype(np.int64)
    across = (rows[row] > 0) & (columns[col] > 0) & (rows[row] != columns[col])
    return np.unique(row[across])


def reduced_costs(tables: SinkTables, primal: pl.Series, dual: pl.Series) -> pl.Series:
    """Each column's reduced cost: the objective's gradient at *primal* less the rows' weighted by *dual*.

    Computed here, so it carries [`dual`][specsolve._answer.result.Result.dual]'s
    one sign convention on every sink.
    """
    x = primal.to_numpy()
    y = dual.to_numpy()

    def summed(cols: pl.Series, weights: np.ndarray) -> np.ndarray:
        return np.bincount(cols.to_numpy(), weights=weights, minlength=tables.column_count)

    obj, quad, matrix, qmatrix = tables.obj, tables.quad, tables.matrix, tables.qmatrix
    coefficient_rows = rows_of(np.diff(tables.row_starts))
    reduced = np.zeros(tables.column_count, dtype=np.float64)
    reduced += summed(obj[InternalColumn.COL], obj[InternalColumn.COEFFICIENT].to_numpy())
    reduced -= summed(matrix[InternalColumn.COL], matrix[InternalColumn.COEFFICIENT].to_numpy() * y[coefficient_rows])
    for table, weights in (
        (quad, quad[InternalColumn.COEFFICIENT].to_numpy()),
        (qmatrix, -qmatrix[InternalColumn.COEFFICIENT].to_numpy() * y[qmatrix[InternalColumn.ROW].to_numpy()]),
    ):
        reduced += summed(table[InternalColumn.SMALLER_COL], weights * x[table[InternalColumn.LARGER_COL].to_numpy()])
        reduced += summed(table[InternalColumn.LARGER_COL], weights * x[table[InternalColumn.SMALLER_COL].to_numpy()])
    return pl.Series(PublicColumn.VALUE, reduced, dtype=pl.Float64)


def slacks(tables: SinkTables, activity: pl.Series) -> pl.Series:
    """Each row's distance to binding at *activity*, non-negative wherever it holds and ``-|gap|`` for ``==``."""
    rows = tables.dense_rows(np.inf)
    gap = rows.constant - activity.to_numpy()
    sense = rows.sense
    slack = np.where(sense == SENSE_CODES['<='], gap, np.where(sense == SENSE_CODES['>='], -gap, -np.abs(gap)))
    return pl.Series(PublicColumn.VALUE, slack, dtype=pl.Float64)


def _as_labels[F: (pl.DataFrame, pl.LazyFrame)](table: F, attached: AttachedSources, dims: Sequence[str]) -> F:
    """*table* with those of *dims* that attaching encoded back in the labels a caller wrote.

    A caller joins a dimension column against its own data: polars refuses
    ``Enum`` against ``String``, and a tuple's position is no label of the
    caller's at all ([`Dimension.decoded`][specsolve._attached.Dimension.decoded]).
    """
    return table.with_columns(decoded for d in dims if (decoded := attached.dimensions[d].decoded(d)) is not None)


def reordered(
    attached: AttachedSources, placements: Mapping[str, conditions.Placement], tables: Mapping[str, pl.DataFrame]
) -> pl.Series:
    """A saved solution's value tables back as the positional vector — the inverse of [`_per_entry`][].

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
            aligned.append(stored[PublicColumn.VALUE])
            continue
        order = _as_labels(placement.table.select(*dims).pipe(collected), attached, dims).with_row_index(
            InternalColumn.INDEX_ORDER
        )
        joined = order.join(stored, on=list(dims), how='left').sort(InternalColumn.INDEX_ORDER)
        if joined[PublicColumn.VALUE].null_count():
            raise SpecsolveError(
                f"the saved answer's '{name}' table does not cover every coordinate this model builds, so it "
                f'is not an answer to this model. Re-solve rather than read.'
            )
        aligned.append(joined[PublicColumn.VALUE])
    return pl.concat(aligned) if aligned else pl.Series(PublicColumn.VALUE, [], dtype=pl.Float64)


def expressions_of(
    attached: AttachedSources,
    expression_node: ExpressionNode | None,
    variables: Mapping[str, conditions.Placement] | None = None,
    solution: Solution | None = None,
) -> Expressions:
    """The deferred reads [`evaluate`][specsolve._answer.result.Result.evaluate] values an expression through.

    With no *solution* the program *attached* holds is a calculation, with no
    variables. The placements are a snapshot, which outlives an update or
    ``close()``. Without *expression_node* an undeclared expression has no reader.
    """
    builder = QueryBuilder(Scope(attached.program, attached, dict(variables or {})), solution)
    named = attached.program.expressions

    declared = {name: partial(expression_table, name, e.expression, builder) for name, e in named.items()}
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
    carrier = conditions.table(builder.scope, dims, None, InternalColumn.EXPRESSION_ROW, 0, presences_of(terms)).lazy()

    gaps, any_gap = carrier, pl.lit(False)
    for i, p in enumerate(terms):
        column = InternalColumn.UNCOVERED.of(i)
        if p.dims:
            gap = p.table.filter(pl.col(InternalColumn.CONSTANT_TERM).is_null()).select(*p.dims).unique()
            gaps = gaps.join(gap.with_columns(pl.lit(True).alias(column)), on=list(p.dims), how='left')
        else:
            gaps = gaps.join(
                p.table.select(pl.col(InternalColumn.CONSTANT_TERM).is_null().any().alias(column)), how='cross'
            )
        any_gap = any_gap | pl.col(column).fill_null(False)
    divisors = divisor_parameters(expr)
    counted = undefined_constant_counts(
        [
            gaps.select(pl.when(any_gap).then(None).otherwise(0.0).alias(InternalColumn.CONSTANT_TERM)),
            *(p.table.with_columns(pl.col(InternalColumn.CONSTANT_TERM).fill_null(0.0)) for p in terms),
        ],
        divisors,
    )
    refuse_undefined(collected_all(counted), divisors, context, reported_divisor_message)

    added = builder.summed_onto(terms, carrier, absent='zero')
    out = added.select(
        InternalColumn.EXPRESSION_ROW, *dims, pl.col(InternalColumn.CONSTANT_TERM).alias(PublicColumn.VALUE)
    ).pipe(collected)
    ordered = conditions.in_position_order(out, InternalColumn.EXPRESSION_ROW).drop(InternalColumn.EXPRESSION_ROW)
    return _as_labels(ordered, builder.scope.attached, dims)


@dataclass(frozen=True)
class _StartTarget:
    """Where a start lands: one solver array, the placements that index it, and the tables given for them."""

    into: np.ndarray
    placements: Mapping[str, conditions.Placement]
    given: Mapping[str, pl.LazyFrame]


def _place(attached: AttachedSources, value: pl.Expr, *targets: _StartTarget) -> None:
    """*value* off each table a target is given, written into its array at the same coordinate's solver index.

    Both sides join as strings, so ``3`` and ``'3'`` are one label. A table
    whose columns are not its entry's dimensions and ``value`` is skipped.

    Raises:
        SpecsolveError: Nothing lands, which would read as a start taken.
    """
    placed = 0
    for target in targets:
        into = target.into
        positions = pl.Series(PublicColumn.VALUE, np.arange(len(into), dtype=np.int64))
        for name, placement in target.placements.items():
            dims = list(placement.dims)
            before = target.given.get(name)
            if before is None or set(before.collect_schema().names()) != {*dims, PublicColumn.VALUE}:
                continue
            here = _as_labels(placement.by_coordinate(positions), attached, dims).select(
                *(pl.col(dim).cast(pl.String) for dim in dims),
                pl.col(PublicColumn.VALUE).alias(InternalColumn.INDEX_ORDER),
            )
            given = before.select(*(pl.col(dim).cast(pl.String) for dim in dims), value)
            found = (here.join(given, on=dims, how='inner') if dims else here.join(given, how='cross')).pipe(collected)
            into[found[InternalColumn.INDEX_ORDER].to_numpy()] = found[PublicColumn.VALUE].to_numpy()
            placed += found.height
    if not placed:
        raise SpecsolveError(
            'start= gives no value at any coordinate this model holds, so it would start nothing. Name the '
            'entries as the spec declares them, and their coordinates as the readers return them.'
        )


def _counted(columns: np.ndarray, rows: np.ndarray) -> Basis:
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
    return Basis(columns, rows)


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
    primals = _per_entry(model, 'variables', answer.primal)
    duals, rays = (_per_entry(model, 'constraints', vector) for vector in (answer.dual, answer.dual_ray))
    status = answer.status
    no_duals = None if answer.dual is not None else _no_duals_message(model, status.termination_condition)
    no_dual_ray = (
        None if answer.dual_ray is not None else _no_dual_ray_message(status.termination_condition, solver_name)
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
            solver_wording=status.solver_wording,
        ),
        _expressions=_expressions(model, answer, no_duals, expression_node),
        _dual_rays=rays,
        _no_dual_ray=no_dual_ray,
    )


def pips_answer(tables: SinkTables, path: Path) -> SolveAnswer:
    """The solution ``pipsipmpp`` wrote for the ``.pips`` files at *path*, as a solver's answer to the model in *tables*.

    PIPS minimizes, so the objective and the duals of a maximized model come
    back negated. A column of its tables has two spellings, one of the package
    and one of PIPS-IPM++'s own tool.

    Raises:
        SpecsolveError: No solution, or one that is not of this model.
    """
    folder = path.parent / 'solution'
    status, stated = _pips_outcome(folder, path)
    columns = parquet.read(folder / 'variables.parquet').sort('index')
    rows = pl.concat(
        parquet.read(folder / f'{kind}.parquet').select('index', pl.col('^dual(_eq|_ineq)?$').alias('dual'))
        for kind in ('equalities', 'inequalities')
    ).sort('index')
    if (columns.height, rows.height) != (tables.column_count, tables.row_count):
        raise SpecsolveError(
            f'{folder} holds {columns.height} columns and {rows.height} rows, and this model has '
            f'{tables.column_count} and {tables.row_count}, so {path.name} was written from another model. '
            f'Write this one and solve it again.'
        )
    minimized = -1.0 if tables.objective_sense == 'maximize' else 1.0
    primal = columns.select(pl.col('^(primal|level)$').cast(pl.Float64).alias(PublicColumn.VALUE)).to_series()
    activity = pl.Series(
        PublicColumn.VALUE,
        np.bincount(
            rows_of(np.diff(tables.row_starts)),
            weights=(tables.matrix[InternalColumn.COEFFICIENT] * primal.gather(tables.matrix[InternalColumn.COL])),
            minlength=tables.row_count,
        ),
        dtype=pl.Float64,
    )
    objective = float(tables.dense_columns(np.inf).cost @ primal.to_numpy()) + tables.objective_constant
    missed = _missed(tables, primal, activity, minimized * stated - objective, objective)
    if not missed <= _PIPS_TOLERANCE:
        raise SpecsolveError(
            f'the solution of {path.name} in {folder} does not solve this model: it misses a row, a bound or the '
            f'objective by a relative {missed:.1g}. PIPS writes no solution for a model it finds infeasible and '
            f'leaves the one before it there, and a limit can stop it before it meets every row. '
            f'{_solve_with_pips(path)}, and read the status it returns.'
        )
    return SolveAnswer(
        status,
        objective,
        primal,
        (rows['dual'] * minimized).alias(PublicColumn.VALUE),
        activity,
    )


def _pips_outcome(folder: Path, path: Path) -> tuple[SolveStatus, float]:
    """How the solve of *path* that wrote *folder* ended, and the minimized objective it states; refused where it left no values.

    Every ``.pips`` model of a folder shares its ``solution/``, so the last
    solve there may have been another model's.
    """
    if not (folder / 'manifest.json').exists():
        raise SpecsolveError(
            f'{folder} holds no solution of {path.name}. {_solve_with_pips(path)}; PIPS writes none for a model it '
            f'finds infeasible or unbounded.'
        )
    stated = json.loads((folder / 'manifest.json').read_text())
    if stated['problem'] != path.name:
        raise SpecsolveError(
            f'{folder} holds the solution of {stated["problem"]}, not of {path.name}: the models of one folder share '
            f'it, and the last solve wrote it. {_solve_with_pips(path)}, or write each model to a folder of its own.'
        )
    wording = stated['status_name']
    if (condition := _CONDITION_OF_PIPS_STATUS.get(stated['status'])) is None:
        raise SpecsolveError(f'PIPS ended {path.name} with {wording}, which leaves no solution to read.')
    return SolveStatus(condition, wording), float(stated['objective'])


def _solve_with_pips(path: Path) -> str:
    """The advice every refusal of a solution ends on."""
    return f"Solve it with pipsipmpp.solve_dataset('{path}', write_solution=True)"


def _missed(tables: SinkTables, primal: pl.Series, activity: pl.Series, short: float, objective: float) -> float:
    """The furthest *primal* is outside a row or a bound, or *short* of *objective*, relative to the number missed where that is above one.

    An infinite bound holds nothing, and left in would make the answer
    ``nan``, which is what a ``nan`` value makes it.
    """
    columns, x = tables.dense_columns(np.inf), primal.to_numpy()
    outside = (
        (-slacks(tables, activity).to_numpy(), tables.dense_rows(np.inf).constant),
        (columns.lb - x, columns.lb),
        (x - columns.ub, columns.ub),
        (np.abs([short]), np.array([objective])),
    )
    by, limit = (np.concatenate(side) for side in zip(*outside, strict=True))
    bounding = ~np.isinf(limit)
    return float((by[bounding] / np.maximum(1.0, np.abs(limit[bounding]))).max(initial=0.0))


def _output(model: BuiltModel, kind: str, answer: SolveAnswer) -> Mapping[str, pl.LazyFrame]:
    """The tables of output *kind*, empty where a vector it needs is absent."""
    activity, basis = answer.activity, answer.basis
    statuses = BASIS_STATUSES.categories.cast(BASIS_STATUSES).alias(PublicColumn.VALUE)
    match kind:
        case 'activity':
            return _per_entry(model, 'constraints', activity)
        case 'reduced_cost':
            primal, dual = answer.primal, answer.dual
            vector = None if primal is None or dual is None else reduced_costs(model.tables, primal, dual)
            return _per_entry(model, 'variables', vector)
        case 'slack':
            return _per_entry(model, 'constraints', None if activity is None else slacks(model.tables, activity))
        case 'variable_basis':
            return _per_entry(model, 'variables', None if basis is None else statuses.gather(basis.columns))
        case 'constraint_basis':
            return _per_entry(model, 'constraints', None if basis is None else statuses.gather(basis.rows))
        case _:
            raise AssertionError(f'{kind!r} is none of the OUTPUT_KINDS, which kinds_of draws from')


def _per_entry(
    model: BuiltModel, entries: Literal['variables', 'constraints'], values: pl.Series | None
) -> dict[str, pl.LazyFrame]:
    """A vector over the columns or the rows as one table per entry, in file order, over the index tables a rebuild replaces; none without a vector."""
    if values is None:
        return {}
    placements = getattr(model, entries)
    return {
        name: _by_coordinate(model.attached, placements[name], values)
        for name in getattr(model.attached.program, entries)
    }


def _by_coordinate(attached: AttachedSources, placement: conditions.Placement, values: pl.Series) -> pl.LazyFrame:
    """*values* [by coordinate][specsolve._engine.conditions.Placement.by_coordinate] of *placement*, its dimension columns as the caller wrote them ([`_as_labels`][]).

    An entry built at every tuple of one dimension with members holds them in
    position order, so its labels are that dimension's own tuples, read without a gather.
    """
    dims = placement.dims
    if placement.dense and len(dims) == 1 and (tuples := attached.dimensions[dims[0]].tuples) is not None:
        return pl.LazyFrame([tuples, values.slice(placement.start, placement.height)])
    return _as_labels(placement.by_coordinate(values), attached, dims)


def _expressions(
    model: BuiltModel, answer: SolveAnswer, no_duals: str | None, expression_node: ExpressionNode | None
) -> Expressions:
    """What a result reads an expression through: at the solve's values, and none where the solve left no primal."""
    if answer.primal is None:
        return Expressions()
    solution = Solution(answer.primal, answer.dual, dict(model.constraints), no_duals)
    return expressions_of(model.attached, expression_node, model.variables, solution)


def _no_dual_ray_message(termination_condition: str, solver_name: str) -> str:
    """Why a solve that ended in *termination_condition* carries no certificate of infeasibility.

    It takes the sink's name rather than the sink, whose session may be gone.
    """
    if termination_condition != 'infeasible':
        return (
            f'a dual ray certifies that a model has no solution, and this solve terminated '
            f'{termination_condition!r} rather than infeasible. Read dual() for the prices of a '
            f'model that does have one.'
        )
    ask = sinks.SOLVERS[solver_name].dual_ray_advice
    return f'the model is infeasible, and the {solver_name} sink returned no dual ray to certify it. ' + (
        f'{ask}.' if ask else 'A ray comes from the simplex, so a run that never reached it has none to give.'
    )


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
    solution = Solution(primal, dual, dict(model.constraints), no_duals)
    evaluate = expressions_of(model.attached, expression_node, model.variables, solution).undeclared
    assert evaluate is not None, 'a reader given a way to compile an expression reads an undeclared one'
    return evaluate


def discrete_variables(model: BuiltModel) -> list[str]:
    """The variables *model* declared as anything but continuous."""
    return sorted(n for n, v in model.attached.program.variables.items() if v.domain != 'continuous')


def _no_duals_message(model: BuiltModel, termination_condition: str) -> str:
    """Why a solve that left values left no duals; a set prices nothing, even where a solver hands back a vector."""

    def listed(names: Sequence[str], one: str, many: str) -> str:
        return f'{", ".join(map(repr, names))} {one if len(names) == 1 else many}'

    discrete, sets = discrete_variables(model), sorted(model.attached.program.sos)
    if discrete or sets:
        reasons = [listed(discrete, 'is not continuous', 'are not continuous')] if discrete else []
        reasons += [listed(sets, 'is a special-ordered set', 'are special-ordered sets')] if sets else []
        return (
            f'duals are undefined for a mixed-integer model: {", and ".join(reasons)}. '
            f'Drop the integrality{" and the sets" if sets else ""} to price the LP relaxation instead.'
        )
    quadratic_rows = sorted(n for n, c in model.attached.program.constraints.items() if declares_quadratic(c))
    if quadratic_rows:
        return (
            f"a quadratic constraint prices only under gurobi's QCPDual, which is off by default: "
            f'{listed(quadratic_rows, "is", "are")} quadratic. Asking for those '
            f'prices makes the solver take the convex path, so a nonconvex row that solves without '
            f'them fails with them — which is why this is yours to ask for rather than ours to '
            f"assume. Re-solve with solver_options={{'QCPDual': 1}} if the model is convex."
        )
    return (
        f'the solver returned no dual solution, though the solve terminated '
        f'{termination_condition!r}. Duals come from a simplex basis, which a '
        f'run stopped short of one does not have.'
    )


def matched_start(
    model: BuiltModel, start: Result | Mapping[str, Mapping[str, pl.LazyFrame]], solver_name: str
) -> Basis | np.ndarray:
    """*start* laid onto *model* by coordinate: a basis for an LP given one, else a value per column, NaN where none is given.

    *start* is an earlier answer, or a [`Start`][specsolve.types.Start]
    already read. A basis is laid on by [`_matched_basis`][]. A mixed-integer
    model starts from values alone. A start of values for an LP that
    *solver_name* takes with no known gain is warned of.

    Raises:
        SpecsolveError: A start that gives this model nothing it starts
            from or lands nowhere on this build, or values for an LP that
            *solver_name* cannot take.
    """
    given = start._start() if isinstance(start, Result) else start
    discrete = model.tables.is_discrete
    if not discrete and (given.get('variable_basis') or given.get('constraint_basis')):
        return _matched_basis(model, given.get('variable_basis', {}), given.get('constraint_basis', {}))
    if not given.get('primal'):
        raise SpecsolveError(_nothing_to_start_message(discrete))
    values = np.full(model.tables.column_count, np.nan)
    _place(
        model.attached,
        pl.col(PublicColumn.VALUE).cast(pl.Float64),
        _StartTarget(values, model.variables, given['primal']),
    )
    if not discrete:
        _refuse_an_lp_start_the_solver_cannot_take(solver_name, values)
    return values


def _matched_basis(model: BuiltModel, columns: Mapping[str, pl.LazyFrame], rows: Mapping[str, pl.LazyFrame]) -> Basis:
    """A basis given by coordinate laid onto *model*: a column only this build holds starts at a bound, a row basic.

    A row gained enters without moving the vertex; the basis is [`_counted`][]
    and [`seated`][specsolve._sinks.solver.seated].
    """
    tables = model.tables
    column_statuses = np.full(tables.column_count, AT_LOWER, dtype=np.int8)
    row_statuses = np.full(tables.row_count, BASIC, dtype=np.int8)
    _place(
        model.attached,
        pl.col(PublicColumn.VALUE).cast(BASIS_STATUSES).to_physical(),
        _StartTarget(column_statuses, model.variables, columns),
        _StartTarget(row_statuses, model.constraints, rows),
    )
    counted = _counted(column_statuses, row_statuses)
    return seated(tables, counted.columns, counted.rows)


def _nothing_to_start_message(discrete: bool) -> str:
    """Why a start gives a model nothing it starts from: a basis alone for a mixed-integer model, or no table at all."""
    if discrete:
        return (
            'start= gives this mixed-integer model a basis alone, and a basis starts only an LP. Give values '
            "under 'primal' as well."
        )
    return "start= gives nothing to start from. Give a table under 'primal', 'variable_basis' or 'constraint_basis'."


def _refuse_an_lp_start_the_solver_cannot_take(solver_name: str, values: np.ndarray) -> None:
    """Refuse a start of *values* for an LP that *solver_name* cannot take, and warn of one it takes with no known gain.

    Raises:
        SpecsolveError: *solver_name* cannot take values that leave a column out.
    """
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
