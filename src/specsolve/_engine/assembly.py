"""One build: every entry into its share of the sink tables.

[`build`][] is the whole of it, and [`spliced_model`][] is an update that
keeps a build's indices. The variable and constraint index tables fill during
a build, because an entry built later reads what earlier ones produced.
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
from specsolve._engine.queries import QueryBuilder, shared_expressions
from specsolve._engine.scope import Scope, join_on
from specsolve._engine.specialize import is_empty, specialized_on
from specsolve._engine.terms import Term, presences_of
from specsolve._names import COEFF, COL, COL_2, COL_L, COL_R, CONSTANT, POSITION, ROW
from specsolve._sinks.tables import SENSE

if TYPE_CHECKING:
    from collections.abc import Callable, Collection, Mapping

    from mathspec.program import Program
    from polars._typing import PolarsDataType

    from specsolve._attached import AttachedSources
    from specsolve._clock import Lap, Step
    from specsolve._sinks.tables import Ints


#: The most columns or rows a model may reach for its build to collect in memory.
IN_MEMORY_REACH = 250_000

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
    """One build's product: the sink tables, and what reads a solve of them back."""

    attached: AttachedSources
    #: One index table per entry ([`Indexed`][specsolve._engine.indices.Indexed]),
    #: in build order, one map per index space: a variable and a constraint may share a name.
    variables: dict[str, indices.Indexed]
    constraints: dict[str, indices.Indexed]
    tables: sinks.SinkTables

    @property
    def program(self) -> Program:
        """The program this build read: the one [`attached`][] holds, specialized to its data."""
        return self.attached.program


def build(attached: AttachedSources, measured: Measured, lap: Lap) -> BuiltModel:
    """Build every entry of the program *attached* holds into the sink tables.

    That program is the one [`attach`][specsolve._engine.attaching.attach]
    specialized to what the data settled, and the model this returns holds it.
    A build that raises returns no model rather than half of one.

    Args:
        attached: The data and its program, as [`attach`][specsolve._engine.attaching.attach] returns them.
        measured: Where the build writes what it measures about itself, as it
            measures it, so a build that raises still reports what it got to.
        lap: Ends a lap of ``build`` at each step, one per entry.
    """
    measured.sparse = sparse_parameters(attached)
    return Assembly(attached, measured, lap).run()


class Assembly:
    """One build in progress: the mutable half, discarded once [`run`][] or [`splice`][] has frozen it."""

    def __init__(self, attached: AttachedSources, measured: Measured, lap: Lap) -> None:
        """Start a build of the program *attached* holds."""
        self.program = attached.program
        self.lap = lap
        self.attached = attached
        self.measured = measured
        self.variables: dict[str, indices.Indexed] = {}
        self.constraints: dict[str, indices.Indexed] = {}
        self.scope = Scope(self.program, attached, self.variables)
        self.builder = QueryBuilder(self.scope, builds=True, shared=shared_expressions(self.program))
        self.n_cols = 0
        self.n_rows = 0
        #: How many special-ordered sets have been numbered, contiguous ``0..n-1`` across the model.
        self.n_sets = 0
        self._empty_tables = {}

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
            obj, quad, constant = (
                (_stack([], _OBJ), _stack([], _QUAD), 0.0)
                if o is None
                else self._timed('objective', None, self._build_objective, o)
            )

        stacked = indices.in_position_order(_stack([m for _, m, _ in built if m is not None], _MATRIX), ROW)
        matrix_starts = _row_starts(stacked, self.n_rows)
        matrix = stacked.select(COL, COEFF).rechunk()
        self.lap('build', 'matrix', None)
        self.measured.columns = self.n_cols
        self.measured.rows = self.n_rows
        self.measured.nonzeros = matrix.height
        tables = sinks.SinkTables(
            cols=_stack(cols, _COLS),
            obj=obj,
            quad=quad,
            qmatrix=indices.in_position_order(_stack([q for _, _, q in built if q is not None], _QMATRIX), ROW),
            rows=indices.in_position_order(_stack([r for r, _, _ in built], _ROWS), ROW),
            matrix=matrix,
            sos=_stack(sets, _SOS),
            row_starts=matrix_starts,
            column_count=self.n_cols,
            row_count=self.n_rows,
            objective_sense=None if o is None else o.sense,
            objective_constant=constant,
        )
        model = BuiltModel(self.attached, self.variables, self.constraints, tables)
        self.lap('build', 'sink_tables', None)
        return model

    def splice(self, standing: BuiltModel, changed: Collection[str]) -> BuiltModel:
        """*standing* with every bound, constant side, linear coefficient and objective that reads *changed* read again.

        The build takes up *standing*'s index tables and counts, and each
        share read again is spliced over the run of indices its entry owns;
        [`spliced_model`][] says what that guarantees.
        """
        self.variables.update(standing.variables)
        self.constraints.update(standing.constraints)
        tables = standing.tables
        self.n_cols, self.n_rows = tables.column_count, tables.row_count
        cols, rows, matrix, starts = tables.cols, tables.rows, tables.matrix, tables.row_starts
        obj, quad, constant = tables.obj, tables.quad, tables.objective_constant
        with in_memory(self._reach() <= IN_MEMORY_REACH):
            self.lap('build', 'splice', None)
            for name in _entries_reading(self.program.variables, changed, _bound_parameters):
                if self.variables[name].height:
                    cols = self._timed('variable', name, self._spliced_bounds, cols, name)
            for name in _entries_reading(self.program.constraints, changed, _constraint_parameters):
                if self.constraints[name].height:
                    rows, matrix, starts = self._timed(
                        'constraint', name, self._spliced_constraint, rows, matrix, starts, name, changed
                    )
            o = self.program.objective
            if o is not None and program.parameters_of(o.expression) & set(changed):
                obj, quad, constant = self._timed('objective', None, self._build_objective, o)

        measured = self.measured
        measured.nonzeros = matrix.height
        measured.bounds = _in_build_order(measured.bounds, self.variables)
        measured.coefficients = _in_build_order(measured.coefficients, self.constraints)
        measured.rhs = _in_build_order(measured.rhs, self.constraints)
        spliced = replace(
            tables,
            cols=cols,
            rows=rows,
            matrix=matrix,
            row_starts=starts,
            obj=obj,
            quad=quad,
            objective_constant=constant,
        )
        model = BuiltModel(self.attached, self.variables, self.constraints, spliced)
        self.lap('build', 'sink_tables', None)
        return model

    def _spliced_bounds(self, cols: pl.DataFrame, name: str) -> pl.DataFrame:
        """*cols* with the share of variable *name* read again off the data attached now."""
        held = self.variables[name]
        share = self._columns(name, self.program.variables[name], held.table)
        return _spliced(cols, held.start, held.start + held.height, share)

    def _spliced_constraint(
        self, rows: pl.DataFrame, matrix: pl.DataFrame, starts: Ints, name: str, changed: Collection[str]
    ) -> tuple[pl.DataFrame, pl.DataFrame, Ints]:
        """*rows*, *matrix* and its row *starts* with the share of constraint *name* read again.

        Its coefficients are read again only where *changed* scales a variable
        in it.
        """
        held, c = self.constraints[name], self.program.constraints[name]
        linear, _, constant = self._terms(name, c)
        share = self._constant_side(name, c, held.table, constant)
        _record(self.measured.rhs, name, share, 'rhs')
        at = rows.get_column(ROW)
        lo, hi = at.search_sorted(held.start, 'left'), at.search_sorted(held.start + held.height, 'left')
        rows = _spliced(rows, lo, hi, share)
        if _coefficient_parameters(c) & set(changed):
            coefficients = self._linear_share(name, c, held, linear)
            matrix, starts = _respliced(matrix, starts, held.start, held.start + held.height, coefficients)
            _record(self.measured.coefficients, name, coefficients, COEFF)
        return rows, matrix, starts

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
        return max(
            sum(self.attached.product_size(entry.dims) for entry in entries.values())
            for entries in (self.program.variables, self.program.constraints)
        )

    def _matrix_share(self, tables: list[pl.LazyFrame], name: str, *expressions: program.Expression) -> pl.DataFrame:
        """One constraint's share of the matrix: in ``(row, col)`` order, the coefficients of one row and column summed.

        The stack is sorted in the query that joins its terms, not once it is
        collected, on one integer ordered as ``(row, col)`` is while the row and
        column counts multiply under 2^63; [`_collapsed`][] probes the order
        either way and sorts what arrives out of it.
        """
        position = pl.col(ROW) * self.n_cols + pl.col(COL).cast(pl.Int64)
        stacked = pl.concat(tables).sort(position).pipe(collected)
        return _collapsed(stacked, (ROW, COL), name, expressions, ordered=True)

    def _row_positions(self, dims: tuple[str, ...], indexed: pl.DataFrame) -> pl.Series:
        """The position of each coordinate *indexed* holds in the product of *dims*, in its order."""
        if indexed.height == self.attached.product_size(dims):
            return pl.int_range(indexed.height, dtype=pl.Int64, eager=True)
        position = self.scope.row_major(dims, self.scope.position_of)
        return indexed.select(position.alias(POSITION), ROW).get_column(POSITION)

    def _placed_by_position(
        self,
        linear: list[tuple[PositionalTerm, float]],
        held: indices.Indexed,
        indexed: pl.DataFrame,
        subject: str,
        c: program.Constraint,
    ) -> pl.DataFrame:
        """[`_matrix_share`][]'s answer for terms all held by position, read at the positions of the rows *indexed* holds.

        *indexed* numbers its rows in position order and each row lists its
        terms in column order, so the coefficients leave in ``(row, col)``
        order with no sort; two land on one row and column only where two
        terms end on one variable.
        """
        at = positional.Positions(held.dims, self.attached.dimensions)
        coefficients = positional.coefficients(linear, self._row_positions(held.dims, indexed), at)
        placed = coefficients.select((pl.col('index') + held.start).alias(ROW), COL, COEFF)
        distinct = len({body.last_column for body, _ in linear}) == len(linear)
        return _collapsed(
            placed, (ROW, COL), subject, (c.lhs, c.rhs), ordered=True, in_order=True, may_repeat=not distinct
        )

    def _sides_by_position(
        self, constant: list[tuple[PositionalTerm, float]], c: program.Constraint, indexed: pl.DataFrame
    ) -> pl.DataFrame:
        """[`coverage.constant_side`][specsolve._engine.coverage.constant_side]'s rows for constant terms held by position.

        A term held by position has a value at each row of *indexed*, so no
        row is owed one and there is no coverage to check.
        """
        total = positional.constant_sum(constant, positional.Positions(c.dims, self.attached.dimensions))
        sides = {
            ROW: indexed.get_column(ROW),
            'sense': pl.repeat(c.sense, indexed.height, dtype=_DTYPES['sense'], eager=True),
            'rhs': pl.DataFrame({POSITION: self._row_positions(c.dims, indexed)})
            .with_columns(total.alias('rhs'))
            .get_column('rhs'),
        }
        return pl.DataFrame(sides, schema={column: _DTYPES[column] for column in _ROWS})

    # ------------------------------------------------------------------
    # entries
    # ------------------------------------------------------------------

    def _build_variable(self, name: str, v: program.Variable) -> pl.DataFrame:
        """One variable's index table, and its share of ``cols``.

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
        self.variables[name] = indices.indexed(self.scope, ('variable', name), v.dims, v.where, indexed, start)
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
        _record(self.measured.bounds, name, bounded, 'lb', 'ub')
        return bounded.select('lb', 'ub', pl.lit(v.domain, dtype=_DTYPES['vtype']).alias('vtype'))

    def _build_sos(self, s: program.Sos, v: program.Variable) -> pl.DataFrame:
        """One entry's sets as ``(set, type, col, weight)``, over *v*.

        A set and a weight are the two halves of a coordinate's row-major
        position, split at the ``along`` dimension; a variable with a condition
        renumbers the sets contiguously. The table leaves grouped by set and
        ascending in weight, so a sink reads a set's edges off the neighbouring
        row.
        """
        held = self.variables[s.variable]
        along = self.attached.dimensions[s.along].size
        stride = self.attached.product_size(v.dims[v.dims.index(s.along) + 1 :])
        span = along * stride

        if held.dense:
            table = pl.select(pl.int_range(held.height, dtype=pl.Int64).alias('#position')).lazy()
            place, col = pl.col('#position'), (pl.col('#position') + held.start)
        else:
            table = held.table
            place, col = self.scope.row_major(v.dims, self.scope.position_of), pl.col(COL)
        placed = table.select(
            ((place // span) * stride + place % stride).alias('#set position'),
            ((place // stride) % along + 1).cast(_DTYPES['weight']).alias('weight'),
            col.cast(_DTYPES[COL]).alias(COL),
        ).pipe(collected)

        position = pl.col('#set position')
        grouped = placed if placed.get_column('#set position').is_sorted() else placed.sort('#set position', 'weight')
        contiguous = position if held.dense else (position != position.shift(1)).fill_null(True).cum_sum() - 1
        built = grouped.select(
            (contiguous + self.n_sets).cast(_DTYPES['set']).alias('set'),
            pl.lit(s.sos_type, dtype=_DTYPES['type']).alias('type'),
            COL,
            'weight',
        )
        if built.height:
            self.n_sets = built.item(-1, 'set') + 1
        return built

    def _build_constraint(self, name: str, c: program.Constraint) -> _ConstraintShare:
        """One constraint as its ``rows``, its share of the matrix, and its quadratic share.

        The [`coverage`][] checks run in its table's order, before an aggregate
        can hide a gap. Every row absence leaves is built, a row with no
        variable term too: ``0 >= 10`` is infeasible. A constraint whose
        ``where`` admits no row has no query built. One without a ``where`` is
        indexed only once the presences that narrow it are known, so a sparse
        absence never meets the full product of its dimensions.

        Its coefficients are found one of three ways ([`_linear_share`][]),
        and a constant side whose terms are all held by position is read
        there ([`_sides_by_position`][]).
        """
        start = self.n_rows
        if is_empty(c, self.attached) or not self._admitted_rows(c):
            return self._without_a_row(name, c, start)
        linear, quadratic, constant = self._terms(name, c)
        presences = presences_of([p for p, _ in (*linear, *quadratic, *constant)])
        indexed = indices.table(self.scope, c.dims, c.where, ROW, start, presences)
        if presences and (omitted := self._admitted_rows(c) - indexed.height):
            self.measured.omitted[name] = self.measured.omitted.get(name, 0) + omitted
        self.n_rows = start + indexed.height
        held = self.constraints[name] = indices.indexed(
            self.scope, ('constraint', name), c.dims, c.where, indexed, start
        )

        rows = self._constant_side(name, c, held.table, constant, indexed)
        _record(self.measured.rhs, name, rows, 'rhs')

        if not linear and not quadratic:
            return rows, None, None

        matrix = self._linear_share(name, c, held, linear, indexed)
        qmatrix = self._quadratic_share(held, quadratic, name, c)
        _record(self.measured.coefficients, name, matrix, COEFF)
        return rows, matrix, qmatrix

    def _empty_table(self, dims: tuple[str, ...], index: str) -> pl.DataFrame:
        """What an empty entry gets in place of its index table: its columns, no rows.

        One per dimensions and index column, shared, since building it is most
        of what such an entry costs.
        """
        if (dims, index) not in self._empty_tables:
            self._empty_tables[dims, index] = indices.nothing(self.scope, dims, index)
        return self._empty_tables[dims, index]

    def _admitted_rows(self, c: program.Constraint) -> int:
        """How many coordinates *c* admits: the rows it builds before an absent term takes any."""
        if c.where is None:
            return self.attached.product_size(c.dims)
        return indices.admitted(self.scope, c.dims, c.where).height

    def _without_a_row(self, name: str, c: program.Constraint, start: int) -> _ConstraintShare:
        """A constraint that holds no row, with no query built for its terms.

        Its terms could only narrow its rows further, so querying them would
        change nothing but the cost: each query planned costs a fixed
        time that an entry without a row never earns back.
        """
        self.constraints[name] = indices.indexed(
            self.scope, ('constraint', name), c.dims, c.where, self._empty_table(c.dims, ROW), start
        )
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
        held: indices.Indexed,
        linear: list[tuple[Term, float]],
        indexed: pl.DataFrame | None = None,
    ) -> pl.DataFrame:
        """*c*'s *linear* terms placed on the rows *held* indexes, as [`_matrix_share`][] returns them.

        A constraint built at every coordinate whose one term is a variable
        or a sum of one computes its coefficients ([`_computed_coefficients`][]).
        *indexed* is the table *held* reads, where the build has it in hand:
        terms all held by position are then read at its rows' positions
        ([`_placed_by_position`][]), and any other term over the dimensions
        of a constraint not built at every coordinate looks its row up there
        ([`_row_lookup`][]). Without it every term is placed by [`_placed`][]
        alone.
        """
        if not linear:
            return _stack([], _MATRIX)
        if held.dense and len(linear) == 1:
            share = self._computed_coefficients(c, held.start, *linear[0])
            if share is not None:
                return share
        subject = f"constraint '{name}'"
        by_position = [(p.body, sign) for p, sign in linear if isinstance(p.body, PositionalTerm)]
        if indexed is not None and len(by_position) == len(linear):
            return self._placed_by_position(by_position, held, indexed, subject, c)
        lookup = None if held.dense or indexed is None else self._row_lookup(held.dims, indexed)
        tables = []
        for p, sign in linear:
            tables.append(
                self._placed(held, p, lookup).select(
                    ROW,
                    pl.col(COL).cast(_DTYPES[COL]).alias(COL),
                    (sign * pl.col(COEFF)).cast(pl.Float64).alias(COEFF),
                )
            )
        return self._matrix_share(tables, subject, c.lhs, c.rhs)

    def _computed_coefficients(self, c: program.Constraint, start: int, p: Term, sign: float) -> pl.DataFrame | None:
        """The coefficients of *c*, whose one term *p* is a variable or a sum of one, computed in row order.

        ``None`` unless *p* is a bare variable or a sum of one
        ([`QueryBuilder.bare_variable`][specsolve._engine.queries.QueryBuilder.bare_variable])
        that has *c*'s dimensions, the variable has a column, and it is built at every
        coordinate or its presence is keyed only by dimensions the sum removes,
        next to each other. Then a coefficient's row and
        column are both row-major positions, so they are listed in *c*'s row
        order ([`_row_major_grid`][]): no join finds them, no sort orders
        them, and no two land on one row and column. The coordinates a
        condition keeps are one digit of a column's position: they are counted
        on the first dimension the condition reads, and its others count as one.
        """
        name = self.builder.bare_variable(p)
        if name is None or set(p.dims) != set(c.dims):
            return None
        held = self.variables[name]
        read = () if held.present is None else held.present.keys
        over = tuple(d for d in held.dims if d not in c.dims)
        first = held.dims.index(read[0]) if read else 0
        if not held.height or not set(read) <= set(over) or held.dims[first : first + len(read)] != read:
            return None
        sizes = {d: self.attached.dimensions[d].size for d in held.dims}
        kept = held.height // math.prod(sizes[d] for d in held.dims if d not in read)
        sizes |= dict.fromkeys(read[1:], 1) | dict.fromkeys(read[:1], kept)
        return pl.DataFrame(
            {
                ROW: np.repeat(
                    np.arange(start, start + math.prod(sizes[d] for d in c.dims)), math.prod(sizes[d] for d in over)
                ),
                COL: held.start + _row_major_grid((*c.dims, *over), held.dims, sizes),
                COEFF: np.full(held.height, sign),
            }
        )

    def _constant_side(
        self,
        name: str,
        c: program.Constraint,
        table: pl.LazyFrame,
        constant: list[tuple[Term, float]],
        indexed: pl.DataFrame | None = None,
    ) -> pl.DataFrame:
        """The rows of *table* as ``(ROW, sense, rhs)``, every constant term checked where the rows ask for it.

        They leave in row order, which the joins of the constant side do not
        keep: sorted here, one entry at a time, the stack of every entry's
        rows needs no sort. *indexed* is *table* where the build has it in
        hand: constant terms all held by position are then read at its rows'
        positions ([`_sides_by_position`][]), with no join.
        """
        subject = f"constraint '{name}'"
        coverage.refuse_null_constants(
            coverage.narrowed_to_rows(table, [p for p, _ in constant]),
            program.parameters_of(*coverage.divisors_of(c.lhs, c.rhs)),
            subject,
        )
        sides = [(p.body, sign) for p, sign in constant if isinstance(p.body, PositionalTerm)]
        if indexed is not None and len(sides) == len(constant):
            return self._sides_by_position(sides, c, indexed)
        return indices.in_position_order(coverage.constant_side(self.scope, table, constant, c, subject), ROW)

    def _row_lookup(self, dims: tuple[str, ...], indexed: pl.DataFrame) -> pl.Expr | None:
        """The row of *indexed* a coordinate of *dims* lands on, read off its own dimension columns; ``-1`` where it has none.

        Each coordinate's row is held once, which is refused past
        [`POSITIONS_PER_ENTRY`][specsolve._engine.positional.POSITIONS_PER_ENTRY]
        positions per row, and wherever a dimension has no position to read.
        A term placed this way finds the rows the join on *dims* would.
        """
        position = self.scope.position(dims)
        if position is None:
            return None
        size = self.attached.product_size(dims)
        if size > positional.POSITIONS_PER_ENTRY * indexed.height:
            return None
        rows = PositionMap.scattered(dims, size, self._row_positions(dims, indexed), indexed.get_column(ROW), fill=-1)
        return rows.at(position)

    def _placed(self, held: indices.Indexed, p: Term, lookup: pl.Expr | None = None) -> pl.LazyFrame:
        """*p*'s nonzero coefficients beside the row of *held* each lands on.

        A term over every dimension of a dense constraint computes its row
        from its own coordinate: the row-major position, which is how
        [`indices.table`][specsolve._engine.indices.table] numbers a product.
        [`tidy_sources`][specsolve._sources.tidy_sources] admits no label
        outside its dimension, so every coordinate the term carries is a row
        of the constraint, as a join would find. One over every dimension of
        any other constraint reads its row off *lookup*
        ([`_row_lookup`][]), where there is one. Any other term joins the
        index table: one over fewer dimensions is on every row that shares
        its coordinate.
        """
        terms = _without_zeros(p.table)
        if set(p.dims) == set(held.dims):
            if held.dense:
                row = pl.lit(held.start, dtype=pl.Int64) + self.scope.row_major(held.dims, self.scope.position_of)
                return terms.with_columns(row.alias(ROW))
            if lookup is not None:
                return terms.with_columns(lookup.alias(ROW)).filter(pl.col(ROW) >= 0)
        return join_on(held.table, terms, p.dims, 'inner')

    def _quadratic_share(
        self,
        held: indices.Indexed,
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
            self._placed(held, p).select(
                ROW,
                *_ordered_pair(),
                (sign * pl.col(COEFF)).cast(pl.Float64).alias(COEFF),
            )
            for p, sign in quadratic
        ]
        stacked = pl.concat(tables).pipe(collected)
        return _collapsed(stacked, (ROW, COL_L, COL_R), f"constraint '{name}'", (c.lhs, c.rhs), ordered=True)

    def _build_objective(self, o: program.Objective) -> tuple[pl.DataFrame, pl.DataFrame, float]:
        """The objective's linear part as ``(col, coeff)``, its quadratic part ([`_objective_quadratic`][]) and its constant.

        Rows landing on one column are summed here, because the sink tables'
        scatter keeps only the last write.
        """
        terms = self.builder.expression(o.expression, 'objective', admits_quadratic=True)
        coverage.refuse_null_constants(
            [p.table for p in terms.constant], program.parameters_of(*coverage.divisors_of(o.expression)), 'objective'
        )
        constant = 0.0
        for p in terms.constant:
            assert not p.dims, (
                f'objective constant term has dimensions {list(p.dims)} — the language refuses a '
                f'variable-free term of an objective that carries any'
            )
            constant += p.table.select(pl.col(CONSTANT).sum()).pipe(collected).item() or 0.0
        quad = self._objective_quadratic(terms.quadratic, o.expression)
        linear = _stack([], _OBJ)
        if terms.linear:
            tables = [
                _without_zeros(p.table).select(pl.col(COL).cast(_DTYPES[COL]).alias(COL), pl.col(COEFF))
                for p in terms.linear
            ]
            stacked = pl.concat(tables).pipe(collected)
            linear = _collapsed(stacked, (COL,), 'objective', (o.expression,), ordered=False, space=self.n_cols)
        self.measured.objective_range = _magnitude_range(linear, COEFF)
        return linear, quad, constant

    def _objective_quadratic(self, quadratic: tuple[Term, ...], expression: program.Expression) -> pl.DataFrame:
        """The objective's quadratic part as ``(col_l, col_r, coeff)``, empty for an objective without one.

        One row per unordered pair, at the coefficient the file wrote, not
        halved; each sink converts. It leaves sorted, because
        [`structure`][specsolve._sinks.tables.SinkTables.structure] hashes it.
        """
        if not quadratic:
            return _stack([], _QUAD)
        tables = [_without_zeros(p.table).select(*_ordered_pair(), pl.col(COEFF)) for p in quadratic]
        stacked = pl.concat(tables).pipe(collected)
        return _collapsed(stacked, (COL_L, COL_R), 'objective', (expression,), ordered=True)


def sparse_parameters(attached: AttachedSources) -> dict[str, tuple[int, int]]:
    """Which parameters are attached sparse, and by how much: ``name -> (coordinates, rows)``.

    [`tidy_sources`][specsolve._sources.tidy_sources] refuses duplicates and strangers, so a parameter's height is the
    number of coordinates it covers.
    """
    sparse: dict[str, tuple[int, int]] = {}
    for name, p in attached.program.parameters.items():
        if not p.dims:
            continue
        coordinates = attached.product_size(p.dims)
        rows = attached.parameter_rows[name]
        if rows < coordinates:
            sparse[name] = (coordinates, rows)
    return sparse


def numbers_only(
    compiled: Program,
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
    specialized = built.program
    structural = _structural_parameters(compiled) | specialized_on(compiled)
    if not set(changed) <= set(specialized.parameters) or set(changed) & structural:
        return False
    reading = _entries_reading(specialized.constraints, changed, _constraint_parameters)
    if any(name in measured.omitted for name in reading):
        return False
    return all(_same_coordinates(built.attached, attached, name, specialized.parameters[name].dims) for name in changed)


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
    share read again is spliced over the run of indices its entry owns. An
    entry that owns no index has no share to read, so it is not queried. A
    constraint's coefficients are read again only where *changed* scales a
    variable in it. *measured* is *built*'s, updated for what was read. *lap*
    logs the steps a full build logs, for the entries read again: ``splice``,
    one ``variable`` or ``constraint`` row per entry, the ``objective``, then
    ``sink_tables``. No ``matrix`` row: a constraint's coefficients are
    spliced in within its own row.

    Raises:
        DataError: A bound, constant side, coefficient or objective the new
            data leaves without a value, as a full build would.
    """
    return Assembly(attached, measured, lap).splice(built, changed)


def _structural_parameters(compiled: Program) -> frozenset[str]:
    """The parameters a build reads for which columns, rows or coefficients exist, or for a quadratic row.

    Those a ``where`` reads, or a ``cases`` region's condition, or a shift or a
    window as its amount, decide which coordinates exist. A coefficient of a
    quadratic constraint is part of a row a sink takes whole. Every other use
    is a bound, a constant side, a linear coefficient or the objective, which
    [`spliced_model`][] reads again.
    """
    names: set[str] = set()
    for entry in (*compiled.variables.values(), *compiled.constraints.values()):
        if entry.where is not None:
            names |= entry.where.names_read
    for c in compiled.constraints.values():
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


def _record(ranges: dict[str, tuple[float, float]], name: str, table: pl.DataFrame, *columns: str) -> None:
    """Keep under *name* the magnitude range *columns* of *table* hold, and no range where they hold none."""
    ranges.pop(name, None)
    if (found := _magnitude_range(table, *columns)) is not None:
        ranges[name] = found


def _spliced(table: pl.DataFrame, lo: int, hi: int, share: pl.DataFrame) -> pl.DataFrame:
    """*table* with its rows ``[lo, hi)`` replaced by *share*."""
    return pl.concat([table.slice(0, lo), share, table.slice(hi)])


def _respliced(matrix: pl.DataFrame, starts: Ints, lo: int, hi: int, share: pl.DataFrame) -> tuple[pl.DataFrame, Ints]:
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


def _row_major_grid(order: tuple[str, ...], dims: tuple[str, ...], sizes: dict[str, int]) -> np.ndarray:
    """Each coordinate's row-major position over *dims*, the coordinates listed row-major over *order*, the same dimensions.

    An outer sum of one range per dimension, in 32-bit integers as a column
    index is: a position computed from a coordinate's number divides once per
    dimension, which costs several times the sum.
    """
    stride: dict[str, int] = {}
    product = 1
    for d in reversed(dims):
        stride[d], product = product, product * sizes[d]
    grid = np.zeros((), dtype=np.int32)
    for d in order:
        grid = grid[..., None] + np.arange(sizes[d], dtype=np.int32) * stride[d]
    return grid.ravel()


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

    One linear probe counts the undefined coefficients refused for *subject*,
    before ``sum`` could read a null as zero, and finds a zero to prune and,
    ordered, the key order and a repeat. The sort and the aggregate run only
    where it says they change something. The stack is rechunked first, because
    ``shift(1)`` crosses chunk boundaries that ``is_sorted`` does not. Ordered,
    the aggregate is [`_summed_in_order`][], so the share is sorted once. A
    cancelling pair becomes a zero only at the aggregate, so the prune runs
    again there. Unordered, a repeat is probed over *space*, the contiguous
    index count. A caller that placed the stack in key order says so with
    *in_order*, and one whose keys cannot repeat with *may_repeat*, and the
    probe that would find it is not run.
    """
    stacked = stacked.rechunk()
    coeff = pl.col(COEFF)
    probes = [
        coeff.null_count().alias('#nulls'),
        coeff.is_finite().not_().sum().alias('#inf'),
        coeff.eq(0).any().alias('#0'),
    ]
    if ordered:
        if not in_order:
            probes.append(_in_key_order(keys).all().alias('#ordered'))
        if may_repeat:
            probes.append(_tied(keys).any().alias('#repeated'))
    found = stacked.select(probes).row(0, named=True)
    coverage.refuse_undefined_coefficients(found['#nulls'], found['#inf'], subject, *expressions)
    if found['#0']:
        stacked = stacked.filter(coeff != 0).rechunk()
    if ordered:
        repeated = found.get('#repeated', False)
        if not found.get('#ordered', True):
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


def _row_starts(ordered: pl.DataFrame, row_count: int) -> Ints:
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
