"""One build: every entry into rows of the model tables a sink drains.

[`build`][] is the whole of it. The variable and constraint index tables fill
during a build, because an entry built later reads what earlier ones produced.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, ParamSpec, TypeVar, get_args

import numpy as np
import polars as pl
from mathspec import program

from specsolve import _sinks as sinks
from specsolve._answer.result import Diagnostics
from specsolve._collect import collected, in_memory
from specsolve._engine import coverage, indices, positional
from specsolve._engine.positional import PositionalTerm, PositionMap
from specsolve._engine.queries import QueryBuilder
from specsolve._engine.scope import Scope, join_on
from specsolve._engine.specialize import is_empty, specialized_on
from specsolve._engine.terms import Term, presences_of
from specsolve._names import COEFF, COL, COL_2, COL_L, COL_R, CONSTANT, POSITION, ROW
from specsolve._sinks.tables import SENSE

if TYPE_CHECKING:
    from collections.abc import Callable, Collection, Mapping

    from mathspec.program import Mask, ObjectiveSense
    from polars._typing import PolarsDataType

    from specsolve._attached import AttachedSources
    from specsolve._clock import Lap, Step


#: The most columns or rows a model may reach for its build to collect in memory.
IN_MEMORY_REACH = 250_000

#: The most coordinates the dimensions of a constraint narrowed by its ``where:`` may span per row it has, for a term to find its row by position: an integer per coordinate.

_Built = TypeVar('_Built')
_Args = ParamSpec('_Args')

#: One constraint's ``rows``, its share of the matrix, and its quadratic share.
_ConstraintShare = tuple[pl.DataFrame, pl.DataFrame | None, pl.DataFrame | None]

#: The tables a sink reads, as schemas.
_COLS = ('lb', 'ub', 'vtype')
_OBJ = (COL, COEFF)
_QUAD = (COL_L, COL_R, COEFF)
_ROWS = (ROW, 'sense', 'rhs')
_MATRIX = (ROW, COL, COEFF)
_QMATRIX = (ROW, COL_L, COL_R, COEFF)
_SOS = ('set', 'type', COL, 'weight')

#: The dtype of each of those columns. ``COL``, ``set`` and ``weight`` are the
#: solver's ``Int32``; a row index stays ``Int64``, a position in the full
#: coordinate product, which can pass 2^31.
_DTYPES = {
    COL: pl.Int32, ROW: pl.Int64,
    'lb': pl.Float64, 'ub': pl.Float64, 'rhs': pl.Float64, COEFF: pl.Float64,
    'sense': SENSE, 'vtype': pl.Enum(get_args(program.VariableDomain)),
    'set': pl.Int32, 'type': pl.UInt8, 'weight': pl.Int32,
    COL_L: pl.Int32, COL_R: pl.Int32,
}  # fmt: skip


@dataclass
class Measured:
    """What one build measured about itself, and a rebuild replaces wholesale.

    It outlives ``close()``, so it holds counts and small tables, never a read
    of the model. Most of it is written as measured, so a build that raises
    still reports what it got to.
    """

    #: ``name -> (coordinates, rows)`` for each parameter attached short of the
    #: coordinates its dimensions reach.
    sparse: dict[str, tuple[int, int]] = field(default_factory=dict)
    #: ``name -> rows not built``, because every term they had vanished.
    omitted: dict[str, int] = field(default_factory=dict)
    #: ``name -> (smallest, largest)`` coefficient magnitude, per constraint.
    coefficients: dict[str, tuple[float, float]] = field(default_factory=dict)
    #: ``name -> (smallest, largest)`` bound magnitude, per variable.
    bounds: dict[str, tuple[float, float]] = field(default_factory=dict)
    #: ``name -> (smallest, largest)`` right-hand-side magnitude, per
    #: constraint, over the rows that survived.
    rhs: dict[str, tuple[float, float]] = field(default_factory=dict)
    objective_range: tuple[float, float] | None = None
    columns: int = 0
    rows: int = 0
    nonzeros: int = 0

    def diagnostics(self) -> Diagnostics:
        """What the build did that the answer does not show, as the tables a caller reads."""
        return Diagnostics(
            omissions=_per_name('constraint', self.omitted, rows_not_built=pl.UInt32),
            coefficient_range=_per_name('constraint', self.coefficients, smallest=pl.Float64, largest=pl.Float64),
            bound_range=_per_name('variable', self.bounds, smallest=pl.Float64, largest=pl.Float64),
            rhs_range=_per_name('constraint', self.rhs, smallest=pl.Float64, largest=pl.Float64),
            sparse_parameters=_per_name(
                'parameter',
                {name: (reach, rows, reach - rows) for name, (reach, rows) in self.sparse.items()},
                coordinates=pl.UInt64,
                rows=pl.UInt64,
                missing=pl.UInt64,
            ),
            objective_range=self.objective_range,
        )


def _per_name(kind: str, measured: Mapping[str, object], **columns: PolarsDataType) -> pl.DataFrame:
    """One [`Diagnostics`][specsolve._answer.result.Diagnostics] table: a row per name in *measured*, in build order.

    *kind* names the first column, and the remaining *columns* carry each
    value in order — a scalar for one column, a tuple for several.
    """
    names = list(measured)
    values = [v if isinstance(v, tuple) else (v,) for v in measured.values()]
    schema = {kind: pl.String, **columns}
    return pl.DataFrame(
        {kind: names, **{column: [v[i] for v in values] for i, column in enumerate(columns)}}, schema=schema
    )


@dataclass(frozen=True)
class BuiltModel:
    """One build's product: the tables a sink drains, and what reads it back."""

    program: program.Program
    attached: AttachedSources
    #: One [`Indexed`][specsolve._engine.indices.Indexed] per
    #: entry, one map per index space: a variable and a constraint may share a name.
    variables: dict[str, indices.Indexed]
    constraints: dict[str, indices.Indexed]
    tables: sinks.SinkTables


def build(attached: AttachedSources, measured: Measured, lap: Lap) -> BuiltModel:
    """Build every entry of the program *attached* holds into the model tables.

    That program is the one [`attach`][specsolve._engine.attaching.attach]
    specialized to what the data settled, and the model this returns holds it.
    A build that raises returns no model rather than half of one.

    Args:
        attached: The data and its program, as [`attach`][specsolve._engine.attaching.attach] returns them.
        measured: Where the build writes what it measures about itself, as it
            measures it, so a build that raises still reports what it got to.
        lap: Ends a lap of ``build`` at each step, one per entry.
    """
    measured.sparse = short_parameters(attached.program, attached)
    return Assembly(attached.program, attached, measured, lap).run()


class Assembly:
    """One build in progress: the mutable half, discarded once [`run`][] has frozen it."""

    def __init__(
        self,
        program: program.Program,
        attached: AttachedSources,
        measured: Measured,
        lap: Lap,
    ) -> None:
        """Start a build of *program*, the one *attached* holds."""
        self.program = program
        self.lap = lap
        self.attached = attached
        self.measured = measured
        self.variables: dict[str, indices.Indexed] = {}
        self.constraints: dict[str, indices.Indexed] = {}
        self.scope = Scope(program, attached, self.variables)
        self.builder = QueryBuilder(self.scope, builds=True)
        self.n_cols = 0
        self.n_rows = 0
        #: How many special-ordered sets have been numbered, contiguous ``0..n-1`` across the model.
        self.n_sets = 0
        self.quad: pl.DataFrame | None = None
        self.obj_const = 0.0
        self.obj_sense: ObjectiveSense | None = None
        self._empty_tables = {}
        self._where_coordinates: dict[tuple[tuple[str, ...], Mask], pl.DataFrame] = {}

    def run(self) -> BuiltModel:
        """Build every entry, then freeze what they produced.

        A variable builds after the variables its ``where:`` reads, and in the
        program's order otherwise. Quadratic constraints build last, so their
        rows are a contiguous tail a sink takes as a slice; the sort is stable,
        so file order survives in each half. The matrix and ``rows`` leave in
        ``(row, col)`` order, as ``SinkTables`` promises its sinks. A build whose [`_reach`][] is at most
        [`IN_MEMORY_REACH`][] collects [`in_memory`][].
        """
        with in_memory(self._reach() <= IN_MEMORY_REACH):
            cols = [
                self._timed('variable', name, self._build_variable, name, self.program.variables[name])
                for name in _variable_order(self.program.variables)
            ]
            sets = [
                self._timed('sos', name, self._build_sos, s, self.program.variables[s.variable])
                for name, s in self.program.sos.items()
            ]
            ordered = sorted(self.program.constraints.items(), key=lambda item: declares_quadratic(item[1]))
            built = [self._timed('constraint', name, self._build_constraint, name, c) for name, c in ordered]
            o = self.program.objective
            objective = None if o is None else self._timed('objective', None, self._build_objective, o)

        stacked = indices.in_position_order(_stack([m for _, m, _ in built if m is not None], _MATRIX), ROW)
        matrix_starts = _row_starts(stacked, self.n_rows)
        matrix = stacked.select(COL, COEFF).rechunk()
        self.lap('build', 'matrix', None)
        self.measured.columns = self.n_cols
        self.measured.rows = self.n_rows
        self.measured.nonzeros = matrix.height
        tables = sinks.SinkTables(
            cols=_stack(cols, _COLS),
            obj=_stack([objective] if objective is not None else [], _OBJ),
            quad=_stack([] if self.quad is None else [self.quad], _QUAD),
            qmatrix=indices.in_position_order(_stack([q for _, _, q in built if q is not None], _QMATRIX), ROW),
            rows=indices.in_position_order(_stack([r for r, _, _ in built], _ROWS), ROW),
            matrix=matrix,
            sos=_stack(sets, _SOS),
            row_starts=matrix_starts,
            column_count=self.n_cols,
            row_count=self.n_rows,
            objective_sense=self.obj_sense,
            objective_constant=self.obj_const,
        )
        model = BuiltModel(self.program, self.attached, self.variables, self.constraints, tables)
        self.lap('build', 'sink_tables', None)
        return model

    def _timed(
        self, step: Step, entry: str | None, build: Callable[_Args, _Built], *args: _Args.args, **kwargs: _Args.kwargs
    ) -> _Built:
        """*build* on *args*, then a lap of the build as *step* of *entry*, even if it raises.

        Each entry collects its own share before it returns, so the seconds are
        its own and do not move with the order entries build in.
        """
        try:
            return build(*args, **kwargs)
        finally:
            self.lap('build', step, entry)

    def _reach(self) -> int:
        """The columns or the rows the model would have with no ``where``, whichever is more: known before the build.

        A constraint over dimensions no variable spans has more rows than there are
        columns, so the rows count too.
        """
        sizes = {d: held.size for d, held in self.attached.dimensions.items()}
        return max(
            sum(math.prod(sizes[d] for d in declared.dims) for declared in entries.values())
            for entries in (self.program.variables, self.program.constraints)
        )

    def _matrix_share(
        self,
        stacked: pl.DataFrame,
        name: str,
        *expressions: program.Expression,
        in_order: bool = False,
        may_repeat: bool = True,
    ) -> pl.DataFrame:
        """One constraint's share from its terms' coefficients: in ``(row, col)`` order, repeated cells summed.

        *in_order* and *may_repeat* are what the placing guarantees, passed on
        to [`_collapsed`][].
        """
        return _collapsed(
            stacked, (ROW, COL), name, expressions, ordered=True, in_order=in_order, may_repeat=may_repeat
        )

    def _placed_by_join(
        self,
        linear: list[tuple[Term, float]],
        c: program.Constraint,
        indexed: pl.DataFrame,
        start: int,
        *,
        narrowed: bool,
    ) -> pl.DataFrame:
        """Every coefficient of *linear* as ``(ROW, COL, COEFF)``, each term joined onto the rows *indexed* holds.

        A term's zero coefficients leave before the join ([`_without_zeros`][]).

        The stack is sorted in the query that joins its terms, not once it is
        collected, on one integer ordered as ``(row, col)`` is while the row and
        column counts multiply under 2^63; [`_collapsed`][] probes the order
        either way and sorts what arrives out of it.
        """
        if not linear:
            return _stack([], _MATRIX)
        table = indexed.lazy()
        row = self._row_numbers(c.dims, None if c.where is None and not narrowed else indexed, start)
        tables = []
        for p, sign in linear:
            terms = _without_zeros(p.table)
            if row is not None and set(p.dims) == set(c.dims):
                placed = terms.with_columns(row.alias(ROW)).filter(pl.col(ROW) >= 0)
            else:
                placed = join_on(table, terms, p.dims, 'inner')
            tables.append(
                placed.select(
                    ROW,
                    pl.col(COL).cast(_DTYPES[COL]).alias(COL),
                    (sign * pl.col(COEFF)).cast(pl.Float64).alias(COEFF),
                )
            )
        cell = pl.col(ROW) * self.n_cols + pl.col(COL).cast(pl.Int64)
        return pl.concat(tables).sort(cell).pipe(collected)

    def _row_positions(self, dims: tuple[str, ...], indexed: pl.DataFrame | None) -> pl.Series:
        """The position of each coordinate *indexed* holds, in its order; ``None`` stands for every coordinate of *dims*."""
        if indexed is None:
            cells = self.attached.size(dims)
            return pl.int_range(cells, dtype=pl.Int64, eager=True)
        position = self.scope.row_major(dims, self.scope.position_of) if dims else pl.lit(0, dtype=pl.Int64)
        return indexed.select(position.alias(POSITION), ROW).get_column(POSITION)

    def _placed_by_position(
        self,
        linear: list[tuple[PositionalTerm, float]],
        dims: tuple[str, ...],
        indexed: pl.DataFrame | None,
        start: int,
    ) -> tuple[pl.DataFrame, pl.DataFrame, pl.Series]:
        """[`_placed_by_join`][]'s coefficients for terms held by position, the indexed rows they keep, and their positions.

        The terms' own absences are read off their columns here, where the
        join path hands them to [`indices.table`][specsolve._engine.indices.table]
        as presences. *indexed* numbers its rows in position order, so
        the coefficients leave in row order; ``None`` stands for every coordinate
        of *dims*. Where the terms then drop some, the rows are indexed from
        the coordinates kept and the whole product is never a table.
        """
        positions, kept, coefficients = positional.coefficients(
            linear, self._row_positions(dims, indexed), positional.Positions(dims, self.attached.dimensions)
        )
        if indexed is None and kept is None:
            indexed = indices.table(self.scope, dims, None, ROW, start)
        elif indexed is None:
            indexed = indices.from_positions(self.scope, dims, positions, ROW, start)
        elif kept is not None:
            indexed = indices.renumbered(indexed.filter(kept), dims, ROW, start)
        return coefficients.select((pl.col('index') + start).alias(ROW), COL, COEFF), indexed, positions

    def _sides_by_position(
        self,
        constant: list[tuple[PositionalTerm, float]],
        c: program.Constraint,
        indexed: pl.DataFrame,
        positions: pl.Series | None,
    ) -> pl.DataFrame:
        """[`coverage.constant_side`][specsolve._engine.coverage.constant_side]'s rows for constant terms held by position.

        *positions* are those of *indexed*'s rows where its placing read
        them, ``None`` to read them here. A term held by position has a value
        at each, so no row is owed one and there is no coverage to check.
        """
        positions = self._row_positions(c.dims, indexed) if positions is None else positions
        total = positional.constant_sum(constant, positional.Positions(c.dims, self.attached.dimensions))
        sides = {
            ROW: indexed.get_column(ROW),
            'sense': pl.repeat(c.sense, indexed.height, dtype=_DTYPES['sense'], eager=True),
            'rhs': pl.DataFrame({POSITION: positions}).with_columns(total.alias('rhs')).get_column('rhs'),
        }
        return pl.DataFrame(sides, schema={column: _DTYPES[column] for column in _ROWS})

    # ------------------------------------------------------------------
    # entries
    # ------------------------------------------------------------------

    def _build_variable(self, name: str, v: program.Variable) -> pl.DataFrame:
        """One variable's indexed table, and its share of ``cols``.

        The share leaves in index order: ``cols`` carries no ``COL``, so a row's
        position is its solver column index. The bounds are collected in memory:
        they are parameters looked up onto column indices already in memory, and polars
        2.0's streaming engine runs that ordered join 4.6 to 5.5 times slower
        than its in-memory one on the nodal benchmark at sizes m and l (#1857).
        """
        start = self.n_cols
        if is_empty(v, self.attached):
            indexed = self._empty_table(v.dims, COL)
        else:
            indexed = indices.table(self.scope, v.dims, v.where, COL, start)
        self.n_cols = start + indexed.height
        self.variables[name] = indices.Indexed(indexed.lazy(), start, indexed.height)
        if not indexed.height:
            return _stack([], _COLS)
        return self._columns(name, v, indexed.lazy())

    def _columns(self, name: str, v: program.Variable, table: pl.LazyFrame) -> pl.DataFrame:
        """The share of ``cols`` for the variable indexed by *table*, its bounds read off the data attached now."""
        lb, ub = pl.col('lb').cast(pl.Float64), pl.col('ub').cast(pl.Float64)
        if v.domain != 'continuous':
            lb, ub = _whole(lb, lb.ceil()), _whole(ub, ub.floor())
        with in_memory():
            bounds = self.builder.bounds(table, name, v).select(COL, lb.alias('lb'), ub.alias('ub'))
            bounded = indices.in_position_order(bounds.pipe(collected), COL)
        cols = bounded.select('lb', 'ub', pl.lit(v.domain, dtype=_DTYPES['vtype']).alias('vtype'))

        self.measured.bounds.pop(name, None)
        if (spread := _magnitude_range(bounded, 'lb', 'ub')) is not None:
            self.measured.bounds[name] = spread
        return cols

    def _build_sos(self, s: program.Sos, v: program.Variable) -> pl.DataFrame:
        """One entry's sets as ``(set, type, col, weight)``, over *v*.

        A set and a weight are the two halves of a coordinate's row-major
        position, split at the ``along`` dimension; a variable with a condition
        renumbers the sets contiguously. The stream leaves grouped by set and
        ascending in weight, so a sink reads a set's edges off the neighbouring
        row.
        """
        held = self.variables[s.variable]
        sizes = {d: held.size for d, held in self.scope.data.dimensions.items()}
        stride = math.prod(sizes[d] for d in v.dims[v.dims.index(s.along) + 1 :])
        span = sizes[s.along] * stride

        if v.where is None:
            table = pl.select(pl.int_range(held.height, dtype=pl.Int64).alias('#position')).lazy()
            place, col = pl.col('#position'), (pl.col('#position') + held.start)
        else:
            table = held.table
            place, col = self.scope.row_major(v.dims, self.scope.position_of), pl.col(COL)
        placed = table.select(
            ((place // span) * stride + place % stride).alias('#set position'),
            ((place // stride) % sizes[s.along] + 1).cast(_DTYPES['weight']).alias('weight'),
            col.cast(_DTYPES[COL]).alias(COL),
        ).pipe(collected)

        position = pl.col('#set position')
        grouped = placed if placed.get_column('#set position').is_sorted() else placed.sort('#set position', 'weight')
        contiguous = position if v.where is None else (position != position.shift(1)).fill_null(True).cum_sum() - 1
        built = grouped.select(
            (contiguous + self.n_sets).cast(_DTYPES['set']).alias('set'),
            pl.lit(s.sos_type, dtype=_DTYPES['type']).alias('type'),
            COL,
            'weight',
        )
        if built.height:
            self.n_sets = built.item(-1, 'set') + 1
        return built

    def _where_rows(self, dims: tuple[str, ...], where: program.Mask, start: int) -> pl.DataFrame:
        """The coordinates over *dims* that *where* keeps, numbered from *start*, read once per build however many constraints share it."""
        key = (dims, where)
        if key not in self._where_coordinates:
            self._where_coordinates[key] = indices.table(self.scope, dims, where, ROW, 0)
        rows = self._where_coordinates[key]
        return rows.with_columns((pl.col(ROW) + start).set_sorted()) if start else rows

    def _build_constraint(self, name: str, c: program.Constraint) -> _ConstraintShare:
        """One constraint as its ``rows``, its share of the matrix, and its quadratic share.

        The [`coverage`][] checks run in its table's order, before an aggregate
        can hide a hole. Every row absence leaves is built, a row with no
        variable term too: ``0 >= 10`` is infeasible. A constraint whose
        ``where`` admits no row has no query built. One without a ``where`` is
        indexed only once the presences that narrow it are known, so a sparse
        absence never meets the full product of its dimensions. Its rows leave
        in row order, which the joins of the constant side do not keep: sorted
        here, one entry at a time, the stack of every entry's rows needs no sort.
        """
        start = self.n_rows
        if is_empty(c, self.attached):
            return self._without_a_row(name, self._empty_table(c.dims, ROW), start)
        admitted = None if c.where is None else self._where_rows(c.dims, c.where, start)
        if admitted is not None and not admitted.height:
            return self._without_a_row(name, admitted, start)
        linear, quadratic, constant = self._terms(name, c)
        by_position = [
            (p.body, sign) for p, sign in linear if isinstance(p.body, PositionalTerm) and p.body.matches(p.presences)
        ]
        all_positional = bool(linear) and len(by_position) == len(linear)
        presences = presences_of(
            [p for p, _ in ((*quadratic, *constant) if all_positional else (*linear, *quadratic, *constant))]
        )
        indexed: pl.DataFrame | None
        if all_positional and admitted is None and c.dims and not presences:
            indexed = None
        elif admitted is None:
            indexed = indices.table(self.scope, c.dims, None, ROW, start, presences)
        elif presences:
            indexed = indices.narrowed_by(admitted, c.dims, ROW, start, presences)
        else:
            indexed = admitted
        declared = self.attached.size(c.dims) if admitted is None else admitted.height
        stacked, positions = None, None
        if all_positional:
            stacked, indexed, positions = self._placed_by_position(by_position, c.dims, indexed, start)
        assert indexed is not None, 'only a constraint placed by position is left for its placing to index'
        if declared > indexed.height:
            self.measured.omitted[name] = self.measured.omitted.get(name, 0) + declared - indexed.height
        self.n_rows = start + indexed.height
        table = indexed.lazy()
        self.constraints[name] = indices.Indexed(table, start, indexed.height)

        subject = f"constraint '{name}'"
        coverage.refuse_null_constants(
            coverage.narrowed_to_rows(table, [p for p, _ in constant]),
            program.parameters_of(*coverage.divisors_of(c.lhs, c.rhs)),
            subject,
        )
        sides = [(p.body, sign) for p, sign in constant if isinstance(p.body, PositionalTerm)]
        if len(sides) == len(constant):
            rows = self._sides_by_position(sides, c, indexed, positions)
        else:
            rows = indices.in_position_order(coverage.constant_side(self.scope, table, constant, c, subject), ROW)

        if not linear and not quadratic:
            return rows, None, None

        if stacked is None:
            stacked = self._placed_by_join(linear, c, indexed, start, narrowed=bool(presences))
        matrix = self._matrix_share(
            stacked,
            subject,
            c.lhs,
            c.rhs,
            in_order=all_positional,
            may_repeat=not all_positional or len({b.last_column for b, _ in by_position}) < len(by_position),
        )
        qmatrix = self._quadratic_share(table, quadratic, name, c)
        spread = _magnitude_range(matrix, COEFF)
        if spread is not None:
            self.measured.coefficients[name] = spread
        if (sides := _magnitude_range(rows, 'rhs')) is not None:
            self.measured.rhs[name] = sides
        return rows, matrix, qmatrix

    def _empty_table(self, dims: tuple[str, ...], index: str) -> pl.DataFrame:
        """What an empty entry gets in place of its indexed table: its columns, no rows.

        One per dimensions and index column, shared, since building it is most
        of what such an entry costs.
        """
        if (dims, index) not in self._empty_tables:
            self._empty_tables[dims, index] = indices.nothing(self.scope, dims, index)
        return self._empty_tables[dims, index]

    def _without_a_row(
        self, name: str, indexed: pl.DataFrame, start: int
    ) -> tuple[pl.DataFrame, pl.DataFrame | None, pl.DataFrame | None]:
        """A constraint that holds no row, with no query built for its terms.

        Its terms could only narrow its rows further, so querying them would
        change nothing but the cost: each query planned costs a fixed
        time that an entry without a row never earns back.
        """
        self.constraints[name] = indices.Indexed(indexed.lazy(), start, 0)
        return _stack([], _ROWS), None, None

    def _terms(
        self, name: str, c: program.Constraint
    ) -> tuple[list[tuple[Term, float]], list[tuple[Term, float]], list[tuple[Term, float]]]:
        """*c* as its linear, quadratic and constant terms, each signed for ``lhs - rhs``.

        A linear or a quadratic term keeps the side it was written on; a constant term moves to the right.
        """
        admits = declares_quadratic(c)
        lhs = self.builder.expression(c.lhs, f"constraint '{name}' lhs", admits_quadratic=admits)
        rhs = self.builder.expression(c.rhs, f"constraint '{name}' rhs", admits_quadratic=admits)
        linear = [(p, 1.0) for p in lhs.linear] + [(p, -1.0) for p in rhs.linear]
        quadratic = [(p, 1.0) for p in lhs.quadratic] + [(p, -1.0) for p in rhs.quadratic]
        constant = [(p, 1.0) for p in rhs.constant] + [(p, -1.0) for p in lhs.constant]
        return linear, quadratic, constant

    def _linear_share(
        self,
        name: str,
        c: program.Constraint,
        table: pl.LazyFrame,
        start: int,
        linear: list[tuple[Term, float]],
        *,
        dense: bool,
    ) -> pl.DataFrame:
        """*c*'s *linear* terms placed on the rows of *table*, numbered from *start*, as [`_matrix_share`][] returns them.

        *dense* says *table* is the whole product of *c*'s dimensions, so a term
        over all of them computes its row ([`_dense_row`][]) instead of joining.
        """
        if not linear:
            return _stack([], _MATRIX)
        tables = []
        for p, sign in linear:
            terms = _without_zeros(p.table)
            placed = join_on(table, terms, p.dims, 'inner')
            tables.append(
                placed.select(
                    ROW,
                    pl.col(COL).cast(_DTYPES[COL]).alias(COL),
                    (sign * pl.col(COEFF)).cast(pl.Float64).alias(COEFF),
                )
            )
        cell = pl.col(ROW) * self.n_cols + pl.col(COL).cast(pl.Int64)
        stacked = pl.concat(tables).sort(cell).pipe(collected)
        return self._matrix_share(stacked, f"constraint '{name}'", c.lhs, c.rhs)

    def _constant_side(
        self, name: str, c: program.Constraint, table: pl.LazyFrame, constant: list[tuple[Term, float]]
    ) -> pl.DataFrame:
        """The rows of *table* as ``(ROW, sense, rhs)``, every constant term checked where the rows ask for it."""
        subject = f"constraint '{name}'"
        coverage.refuse_null_constants(
            coverage.narrowed_to_rows(table, [p for p, _ in constant]),
            program.parameters_of(*coverage.divisors_of(c.lhs, c.rhs)),
            subject,
        )
        return coverage.constant_side(self.scope, table, constant, c, subject)

    def _row_numbers(self, dims: tuple[str, ...], indexed: pl.DataFrame | None, start: int) -> pl.Expr | None:
        """The row a coordinate of *dims* lands on, read off its own dimension columns; ``-1`` where it has none.

        *indexed* holds the entry's rows, ``None`` where they are the whole
        product of *dims* numbered from *start*, as
        [`indices.table`][specsolve._engine.indices.table] numbers them.
        Otherwise each coordinate's row is held once, which is refused past
        [`POSITIONS_PER_ENTRY`][specsolve._engine.positional.POSITIONS_PER_ENTRY]
        positions per row, and wherever a dimension has no position to read.
        A term placed this way finds the rows the join on *dims* would.
        """
        if indexed is None:
            return PositionMap.numbering(dims, start).at(self.scope.row_major(dims, self.scope.position_of))
        position = self.scope.position(dims)
        if position is None or not dims:
            return None
        size = self.attached.size(dims)
        if size > positional.POSITIONS_PER_ENTRY * indexed.height:
            return None
        rows = PositionMap.scattered(dims, size, self._row_positions(dims, indexed), indexed.get_column(ROW), fill=-1)
        return rows.at(position)

    def _quadratic_share(
        self,
        table: pl.LazyFrame,
        quadratic: list[tuple[Term, float]],
        name: str,
        c: program.Constraint,
    ) -> pl.DataFrame | None:
        """One constraint's quadratic coefficients as ``(row, col_l, col_r, coeff)``, in that order, or ``None`` without a quadratic term.

        Pairs are ordered by column index for [`_objective_quadratic`][]'s
        reason.
        """
        if not quadratic:
            return None
        tables = [
            join_on(table, _without_zeros(p.table), p.dims, 'inner').select(
                ROW,
                *_ordered_pair(),
                (sign * pl.col(COEFF)).cast(pl.Float64).alias(COEFF),
            )
            for p, sign in quadratic
        ]
        stacked = pl.concat(tables).pipe(collected)
        return _collapsed(stacked, (ROW, COL_L, COL_R), f"constraint '{name}'", (c.lhs, c.rhs), ordered=True)

    def _build_objective(self, o: program.Objective | None) -> pl.DataFrame | None:
        """The objective as ``(col, coeff)``, or ``None`` if it has no terms.

        With no objective declared the sense stays ``min`` and the constant
        ``0``. Rows landing on one column are summed here, because the sink tables'
        scatter keeps only the last write.
        """
        if o is None:
            return None
        terms = self.builder.expression(o.expression, 'objective', admits_quadratic=True)
        coverage.refuse_null_constants(
            [p.table for p in terms.constant], program.parameters_of(*coverage.divisors_of(o.expression)), 'objective'
        )
        for p in terms.constant:
            assert not p.dims, (
                f'objective constant term has dimensions {list(p.dims)} — the language refuses a '
                f'variable-free term of an objective that carries any'
            )
            self.obj_const += p.table.select(pl.col(CONSTANT).sum()).pipe(collected).item() or 0.0
        self.obj_sense = o.sense
        self.quad = self._objective_quadratic(terms.quadratic, o.expression)
        if not terms.linear:
            return None
        tables = [
            _without_zeros(p.table).select(pl.col(COL).cast(_DTYPES[COL]).alias(COL), pl.col(COEFF))
            for p in terms.linear
        ]
        stacked = pl.concat(tables).pipe(collected)
        objective = _collapsed(stacked, (COL,), 'objective', (o.expression,), ordered=False, space=self.n_cols)
        self.measured.objective_range = _magnitude_range(objective, COEFF)
        return objective

    def _objective_quadratic(self, quadratic: tuple[Term, ...], expression: program.Expression) -> pl.DataFrame | None:
        """The objective's quadratic part as ``(col_l, col_r, coeff)``, or ``None``.

        One row per unordered pair, at the coefficient the file wrote, not
        halved; each sink converts. It leaves sorted, because
        [`structure`][specsolve._sinks.tables.SinkTables.structure] hashes it.
        """
        if not quadratic:
            return None
        tables = [_without_zeros(p.table).select(*_ordered_pair(), pl.col(COEFF)) for p in quadratic]
        stacked = pl.concat(tables).pipe(collected)
        quad = _collapsed(stacked, (COL_L, COL_R), 'objective', (expression,), ordered=True)
        return quad


def short_parameters(program: program.Program, attached: AttachedSources) -> dict[str, tuple[int, int]]:
    """Which parameters arrived short of their coordinates, and by how much: ``name -> (reach, rows)``."""
    return {
        name: (attached.size(p.dims), attached.parameter_rows[name])
        for name, p in program.parameters.items()
        if p.dims and not attached.covers(name, p.dims)
    }


def numbers_only(
    compiled: program.Program,
    built: BuiltModel,
    measured: Measured,
    attached: AttachedSources,
    changed: Collection[str],
) -> bool:
    """Whether *changed* changes only numbers [`spliced_model`][] can read again, so *built* keeps its indices.

    Every name must be a parameter that no build reads for which columns, rows
    or coefficients exist, nor for a quadratic row
    ([`_structural_parameters`][]), nor one *compiled* is
    [`specialized_on`][], attached now at exactly the coordinates *built*
    attached it at. Both are asked of *compiled*, the program as written:
    *built* keeps the program the data specialized, which no longer names a
    condition the old data settled. A constraint it feeds must have built
    every row it indexed: its checks ran on rows the stored table no longer
    holds once a row is dropped.
    """
    plan = built.program
    structural = _structural_parameters(compiled) | specialized_on(compiled)
    if not set(changed) <= set(plan.parameters) or set(changed) & structural:
        return False
    if any(name in measured.omitted for name in _entries_reading(plan.constraints, changed, _constraint_parameters)):
        return False
    return all(_same_coordinates(built.attached, attached, name, plan.parameters[name].dims) for name in changed)


def spliced_model(
    built: BuiltModel,
    attached: AttachedSources,
    changed: Collection[str],
    measured: Measured,
    lap: Lap,
) -> BuiltModel:
    """*built* with every bound, constant side, linear coefficient and objective that reads *changed* read again.

    The tables a full build of the same data gives, where [`numbers_only`][]
    holds: the indices, the quadratic rows and the sets are *built*'s, and each
    recomputed share is spliced over the run of indices its entry owns. An
    entry that owns no index has no share to read, so it is not queried. A
    constraint's coefficients are read again only where *changed* scales a
    variable in it; it built every row it indexed, so one with no ``where``
    spans the whole product of its dimensions. *measured* is *built*'s,
    updated for what was read. *lap* logs the steps a full build logs, for
    the entries read again: ``setup``, one ``variable`` or ``constraint`` row
    per entry, the ``objective``, then ``sink_tables``. No ``matrix`` row: a
    constraint's coefficients are spliced in within its own row.

    Raises:
        DataError: A bound, constant side, coefficient or objective the new
            data leaves without a value, as a full build would.
    """
    plan, tables = built.program, built.tables
    assembly = Assembly(plan, attached, measured, lap)
    assembly.variables.update(built.variables)
    assembly.constraints.update(built.constraints)
    assembly.n_cols, assembly.n_rows = tables.column_count, tables.row_count
    cols, rows, matrix, starts = tables.cols, tables.rows, tables.matrix, tables.row_starts
    obj, quad, constant = tables.obj, tables.quad, tables.objective_constant

    def variable(name: str) -> None:
        nonlocal cols
        held = built.variables[name]
        share = assembly._columns(name, plan.variables[name], held.table)
        cols = _spliced(cols, held.start, held.start + held.height, share)

    def constraint(name: str) -> None:
        nonlocal rows, matrix, starts
        held, c = built.constraints[name], plan.constraints[name]
        terms, _, consts = assembly._terms(name, c)
        share = indices.in_position_order(assembly._constant_side(name, c, held.table, consts), ROW)
        measured.rhs.pop(name, None)
        if (sides := _magnitude_range(share, 'rhs')) is not None:
            measured.rhs[name] = sides
        at = rows.get_column(ROW)
        lo, hi = at.search_sorted(held.start, 'left'), at.search_sorted(held.start + held.height, 'left')
        rows = _spliced(rows, lo, hi, share)
        if _coefficient_parameters(c) & set(changed):
            linear = assembly._linear_share(name, c, held.table, held.start, terms, dense=c.where is None)
            matrix, starts = _respliced(matrix, starts, held.start, held.start + held.height, linear)
            measured.coefficients.pop(name, None)
            if (spread := _magnitude_range(linear, COEFF)) is not None:
                measured.coefficients[name] = spread

    def objective(o: program.Objective) -> None:
        nonlocal obj, quad, constant
        measured.objective_range = None
        terms = assembly._build_objective(o)
        obj = _stack([terms] if terms is not None else [], _OBJ)
        quad = _stack([] if assembly.quad is None else [assembly.quad], _QUAD)
        constant = assembly.obj_const

    with in_memory(assembly._reach() <= IN_MEMORY_REACH):
        lap('build', 'splice', None)
        for name in _entries_reading(plan.variables, changed, _bound_parameters):
            if built.variables[name].height:
                assembly._timed('variable', name, variable, name)
        for name in _entries_reading(plan.constraints, changed, _constraint_parameters):
            if built.constraints[name].height:
                assembly._timed('constraint', name, constraint, name)
        o = plan.objective
        if o is not None and program.parameters_of(o.expression) & set(changed):
            assembly._timed('objective', None, objective, o)

    measured.nonzeros = matrix.height
    measured.bounds = _in_build_order(measured.bounds, built.variables)
    measured.coefficients = _in_build_order(measured.coefficients, built.constraints)
    measured.rhs = _in_build_order(measured.rhs, built.constraints)
    refreshed = replace(
        tables,
        cols=cols,
        rows=rows,
        matrix=matrix,
        row_starts=starts,
        obj=obj,
        quad=quad,
        objective_constant=constant,
    )
    model = BuiltModel(plan, attached, built.variables, built.constraints, refreshed)
    lap('build', 'sink_tables', None)
    return model


def _structural_parameters(plan: program.Program) -> frozenset[str]:
    """The parameters a build reads for which columns, rows or coefficients exist, or for a quadratic row.

    Those a ``where`` reads, or a ``cases`` region's condition, or a shift or a
    window as its amount, decide which coordinates exist. A coefficient of a
    quadratic constraint is part of a row a sink takes whole. Every other use
    is a bound, a constant side, a linear coefficient or the objective, which
    [`spliced_model`][] reads again.
    """
    names: set[str] = set()
    for entry in (*plan.variables.values(), *plan.constraints.values()):
        if entry.where is not None:
            names |= entry.where.names_read
    for c in plan.constraints.values():
        if declares_quadratic(c):
            names |= _coefficient_parameters(c)
        for node in program.walk(c.lhs, c.rhs):
            if isinstance(node, program.Cases):
                names.update(*(region.when.names_read for region in node.regions))
            elif isinstance(node, (program.Translate, program.WindowSum)):
                amount = node.offset if isinstance(node, program.Translate) else node.width
                if isinstance(amount, str):
                    names.add(amount)
    return frozenset(names)


def _coefficient_parameters(c: program.Constraint) -> frozenset[str]:
    """The parameters that scale a variable in *c*: a factor of a product that carries one, or a divisor of one."""
    names: set[str] = set()
    for node in program.walk(c.lhs, c.rhs):
        if isinstance(node, program.Multiply):
            for side, other in ((node.left, node.right), (node.right, node.left)):
                if program.carries_variable(other):
                    names |= program.parameters_of(side)
        elif isinstance(node, program.Divide) and program.carries_variable(node.numerator):
            names |= program.parameters_of(node.divisor)
    return frozenset(names)


def _bound_parameters(v: program.Variable) -> frozenset[str]:
    """The parameters *v*'s bounds read."""
    return program.parameters_of(*(side for side in (v.lower, v.upper) if side is not None))


def _constraint_parameters(c: program.Constraint) -> frozenset[str]:
    """The parameters either side of *c* reads."""
    return program.parameters_of(c.lhs, c.rhs)


def _entries_reading[D](
    entries: Mapping[str, D], changed: Collection[str], reads: Callable[[D], frozenset[str]]
) -> list[str]:
    """The names of *entries* that *reads* says read a name in *changed*, in the order they are written."""
    return [name for name, d in entries.items() if reads(d) & set(changed)]


def _same_coordinates(before: AttachedSources, now: AttachedSources, name: str, dims: tuple[str, ...]) -> bool:
    """Whether parameter *name* is attached at the coordinates it was, a filled one at the coordinates it was filled to.

    [`tidy_sources`][specsolve._sources.tidy_sources] refuses a repeated
    coordinate, so equal heights and nothing new is the same set.
    """
    if before.parameter_rows[name] != now.parameter_rows[name]:
        return False
    if not dims:
        return True
    new = now.parameters[name].select(*dims).join(before.parameters[name].select(*dims), on=list(dims), how='anti')
    return new.select(pl.len()).pipe(collected).item() == 0


def _in_build_order(
    ranges: dict[str, tuple[float, float]], built: Mapping[str, object]
) -> dict[str, tuple[float, float]]:
    """*ranges* keyed as *built* is ordered: a range read again goes back to its entry's place in the diagnostics."""
    return {name: ranges[name] for name in built if name in ranges}


def _spliced(table: pl.DataFrame, lo: int, hi: int, share: pl.DataFrame) -> pl.DataFrame:
    """*table* with its rows ``[lo, hi)`` replaced by *share*."""
    return pl.concat([table.slice(0, lo), share, table.slice(hi)])


def _respliced(
    matrix: pl.DataFrame, starts: np.ndarray[tuple[int, ...], np.dtype[np.int64]], lo: int, hi: int, share: pl.DataFrame
) -> tuple[pl.DataFrame, np.ndarray[tuple[int, ...], np.dtype[np.int64]]]:
    """The CSR *matrix* and its *starts* with rows ``[lo, hi)`` owning *share* instead.

    *share* is ``(ROW, COL, COEFF)`` in ``(ROW, COL)`` order, every row in
    ``[lo, hi)``: a coefficient that falls to zero leaves the matrix, so the
    rows after *hi* move by the difference.
    """
    first, last = int(starts[lo]), int(starts[hi])
    spliced = pl.concat([matrix.slice(0, first), share.select(COL, COEFF), matrix.slice(last)]).rechunk()
    owned = _row_starts(share.with_columns(pl.col(ROW) - lo), hi - lo) + first
    return spliced, np.concatenate([starts[:lo], owned, starts[hi + 1 :] + (int(owned[-1]) - last)])


def _variable_order(variables: Mapping[str, program.Variable]) -> list[str]:
    """The names of *variables*, each after those its ``where:`` reads and in *variables*' order otherwise.

    A ``where:`` that names a variable reads the coordinates that variable was
    built at, so it cannot build first. A name is placed once, so a cycle of
    ``where:`` ends the walk, and the variable it reaches first builds before
    the one it reads.
    """
    seen: set[str] = set()
    order: list[str] = []

    def place(name: str) -> None:
        if name in seen:
            return
        seen.add(name)
        where = variables[name].where
        for read in [n for n in variables if where is not None and n in where.names_read]:
            place(read)
        order.append(name)

    for name in variables:
        place(name)
    return order


def declares_quadratic(c: program.Constraint) -> bool:
    """Whether constraint *c* multiplies two variable-carrying operands, either side."""
    return program.is_quadratic(c.lhs) or program.is_quadratic(c.rhs)


def _ordered_pair() -> tuple[pl.Expr, pl.Expr]:
    """A quadratic pair canonicalised by column index, so ``x·y`` and ``y·x`` land in one row."""
    return (
        pl.min_horizontal(COL, COL_2).cast(_DTYPES[COL_L]).alias(COL_L),
        pl.max_horizontal(COL, COL_2).cast(_DTYPES[COL_R]).alias(COL_R),
    )


def _whole(bound: pl.Expr, inward: pl.Expr) -> pl.Expr:
    """An integer column's *bound* as a whole number: the nearest one within 1e-6, else *inward*, its rounding into the range.

    HiGHS answers a fractional bound on an integer column as optimal with no
    feasible values, so every sink is handed whole bounds. The 1e-6 is HiGHS's
    default ``mip_feasibility_tolerance``: a bound that noise put just past a
    whole number keeps that number rather than moving a whole step.
    """
    nearest = bound.round()
    return pl.when((bound - nearest).abs() <= 1e-6).then(nearest).otherwise(inward)


def _without_zeros(terms: pl.LazyFrame) -> pl.LazyFrame:
    """*terms* without the rows whose coefficient is exactly zero, before they are placed on their rows.

    Those are the coefficients [`_pruned`][] drops after the collect. A null and
    a NaN are not zero, so the refusals that read them still see them, and an
    infinite coefficient times a zero is a NaN already. A constraint's rows come
    from its index, not its terms, so a row whose every term is zero is still built.
    """
    return terms.filter(pl.col(COEFF).ne_missing(0.0))


def _magnitude_range(table: pl.DataFrame, *columns: str) -> tuple[float, float] | None:
    """The smallest and largest magnitude across *columns*, or ``None`` where none has one.

    Zero and infinity are dropped, as in the ``Bound`` and ``RHS`` lines a solver prints.
    """
    sides: list[pl.Expr] = []
    for i, column in enumerate(columns):
        value = pl.col(column)
        finite, up, down = value.is_finite(), value > 0, value < 0
        sides += [
            value.filter(finite & up).min().alias(f'#low+{i}'),
            value.filter(finite & up).max().alias(f'#high+{i}'),
            value.filter(finite & down).max().alias(f'#low-{i}'),
            value.filter(finite & down).min().alias(f'#high-{i}'),
        ]
    answered = table.select(sides).row(0, named=True)
    lows = [abs(bound) for name, bound in answered.items() if name.startswith('#low') and bound is not None]
    highs = [abs(bound) for name, bound in answered.items() if name.startswith('#high') and bound is not None]
    return (min(lows), max(highs)) if lows else None


def _collapsed(
    stacked: pl.DataFrame,
    keys: tuple[str, ...],
    subject: str,
    expressions: tuple[program.Expression, ...],
    *,
    ordered: bool,
    space: int | None = None,
    in_order: bool = False,
    may_repeat: bool = True,
) -> pl.DataFrame:
    """*stacked* with repeated *keys* summed and zeros dropped, in key order where *ordered*.

    One rechunked probe — ``shift(1)`` crosses chunk boundaries that
    ``is_sorted`` does not — reads the undefined coefficients refused for
    *subject* before ``sum`` could read a null as zero, a zero to prune, and,
    ordered, the key order and a repeat; the sort and the aggregate run only
    where it says they change something. Ordered, the aggregate is
    [`_summed_in_order`][], so the share is sorted once. A cancelling pair
    becomes a zero only at the aggregate, so the prune runs again there.
    Unordered, a repeat is probed over *space*, the contiguous index count.
    A caller that placed the stack in key order says so with *in_order*, and
    one whose keys cannot repeat with *may_repeat*, and the probe that would
    find it is not run.
    """
    stacked = stacked.rechunk()
    coeff = pl.col(COEFF)
    probes = [
        coeff.null_count().alias('#nulls'),
        coeff.is_finite().not_().sum().alias('#inf'),
        coeff.eq(0).any().alias('#0'),
    ]
    if ordered and not in_order:
        probes.append(_in_key_order(keys).all().alias('#ordered'))
    if ordered and (may_repeat or not in_order):
        probes.append(_tied(keys).any().alias('#repeated'))
    found = stacked.select(probes).row(0, named=True)
    coverage.refuse_undefined_coefficients(found['#nulls'], found['#inf'], subject, *expressions)
    if found['#0']:
        stacked = stacked.filter(coeff != 0).rechunk()
    if ordered:
        repeated = bool(found.get('#repeated'))
        if not (in_order or found['#ordered']):
            stacked = _sorted(stacked, keys)
            repeated = stacked.select(_tied(keys).any()).item()
        if not repeated:
            return stacked
        summed = _summed_in_order(stacked, keys)
    else:
        assert space is not None and len(keys) == 1, 'an unordered probe counts one contiguous integer key'
        if not _repeats_an_index(stacked.get_column(keys[0]), space):
            return stacked
        summed = stacked.lazy().group_by(*keys).agg(pl.col(COEFF).sum()).pipe(collected)
    return _pruned(summed)


def _summed_in_order(ordered: pl.DataFrame, keys: tuple[str, ...]) -> pl.DataFrame:
    """*ordered*, already in key order, with each run of tied *keys* summed into one row, still in key order.

    The order already holds every repeat beside its first, so the run starts
    are read off neighbouring rows: a group-by would hash them apart again and
    hand them back in no order, for a second sort to undo.
    """
    starts = ordered.select(_tied(keys).not_().fill_null(value=True)).to_series()
    sums = np.add.reduceat(ordered.get_column(COEFF).to_numpy(), starts.arg_true().to_numpy())
    return ordered.select(*keys).filter(starts).with_columns(pl.Series(COEFF, sums, dtype=pl.Float64))


def _tied(keys: tuple[str, ...]) -> pl.Expr:
    """Whether each row carries the same *keys* as the one before it; null on the first row."""
    return pl.all_horizontal([pl.col(k) == pl.col(k).shift(1) for k in keys])


def _sorted(stacked: pl.DataFrame, keys: tuple[str, ...]) -> pl.DataFrame:
    """*stacked* sorted by *keys*, on one integer that orders as they do where one can hold them all.

    The keys are solver indices, never negative, so each is a digit in a base one past
    its largest value.
    """
    largest = stacked.select(pl.col(k).max() for k in keys).row(0)
    if math.prod(value + 1 for value in largest) >= 2**63:
        return stacked.sort(*keys)
    position: pl.Expr = pl.lit(0, dtype=pl.Int64)
    for key, value in zip(keys, largest, strict=True):
        position = position * (value + 1) + pl.col(key).cast(pl.Int64)
    return stacked.sort(position)


def _in_key_order(keys: tuple[str, ...]) -> pl.Expr:
    """Whether each row is at or after the one before it, lexicographically over *keys*."""
    head, *rest = keys
    now, before = pl.col(head), pl.col(head).shift(1)
    if not rest:
        return now >= before
    return (now > before) | ((now == before) & _in_key_order(tuple(rest)))


def _repeats_an_index(keys: pl.Series, count: int) -> bool:
    """Whether any of *keys* occurs twice, over a contiguous ``0..count-1`` space.

    *count* must exceed every index; a stale one raises out of bounds rather
    than answering wrong.
    """
    seen = np.zeros(count, dtype=bool)
    seen[keys.to_numpy()] = True
    return int(np.count_nonzero(seen)) != keys.len()


def _pruned(matrix: pl.DataFrame) -> pl.DataFrame:
    """*matrix* without its exactly-zero coefficients — unchanged, and not rechunked, when it has none."""
    if not matrix.select(pl.col(COEFF).eq(0).any()).item():
        return matrix
    return matrix.filter(pl.col(COEFF) != 0).rechunk()


def _row_starts(ordered: pl.DataFrame, row_count: int) -> np.ndarray[tuple[int, ...], np.dtype[np.int64]]:
    """Each row's first coefficient in the row-ordered *ordered* — CSR's own index.

    *ordered* must ascend in ``ROW``: a row in two runs silently gets wrong
    spans. The search runs on one chunk, since polars searches a column of
    several chunks one chunk at a time.
    """
    rows = ordered.get_column(ROW).cast(pl.Int64).rechunk()
    wanted = pl.int_range(0, row_count + 1, dtype=pl.Int64, eager=True)
    return rows.search_sorted(wanted, side='left').to_numpy().astype(np.int64)


def _stack(tables: list[pl.DataFrame], columns: tuple[str, ...]) -> pl.DataFrame:
    """Concatenate *tables*, or an empty table of *columns* when there are none."""
    if tables:
        return pl.concat(tables)
    return pl.DataFrame(schema={name: _DTYPES[name] for name in columns})
