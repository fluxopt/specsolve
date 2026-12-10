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
from specsolve._attached import Positions
from specsolve._collect import collected, collected_all, collected_groups, in_memory
from specsolve._engine import coverage, indices
from specsolve._engine.queries import QueryBuilder, shared_expressions
from specsolve._engine.scope import Scope, join_on
from specsolve._engine.specialize import is_empty, specialized_on
from specsolve._engine.terms import ExpressionTerms, Term, presences_of
from specsolve._names import InternalColumn
from specsolve._sinks.tables import SENSE

if TYPE_CHECKING:
    from collections.abc import Callable, Collection, Mapping, Sequence

    from mathspec.program import Program
    from polars._typing import PolarsDataType

    from specsolve._attached import AttachedSources
    from specsolve._clock import Lap, Step
    from specsolve._engine.terms import Presence
    from specsolve._sinks.tables import Ints


#: The most columns or rows a model may reach for its build to collect in memory.
IN_MEMORY_REACH = 250_000

_Built = TypeVar('_Built')
_Args = ParamSpec('_Args')

#: One constraint's ``rows``, its share of the matrix, and its quadratic share.
_ConstraintShare = tuple[pl.DataFrame, pl.DataFrame | None, pl.DataFrame | None]


#: The tables a sink reads, as schemas.
_COLS = (InternalColumn.LB, InternalColumn.UB, InternalColumn.DOMAIN)
_OBJ = (InternalColumn.COL, InternalColumn.COEFFICIENT)
_QUAD = (InternalColumn.SMALLER_COL, InternalColumn.LARGER_COL, InternalColumn.COEFFICIENT)
_ROWS = (InternalColumn.ROW, InternalColumn.SENSE, InternalColumn.CONSTANT)
_MATRIX = (InternalColumn.ROW, InternalColumn.COL, InternalColumn.COEFFICIENT)
_QMATRIX = (InternalColumn.ROW, InternalColumn.SMALLER_COL, InternalColumn.LARGER_COL, InternalColumn.COEFFICIENT)
_SOS = (InternalColumn.SOS_SET, InternalColumn.SOS_TYPE, InternalColumn.COL, InternalColumn.SOS_WEIGHT)

#: The dtype of each of those columns. ``InternalColumn.COL``, ``set`` and ``weight`` are the
#: solver's ``Int32``; a row index stays ``Int64``, a position in the full
#: coordinate product, which can pass 2^31.
_DTYPES = {
    InternalColumn.COL: pl.Int32, InternalColumn.ROW: pl.Int64,
    InternalColumn.LB: pl.Float64, InternalColumn.UB: pl.Float64, InternalColumn.CONSTANT: pl.Float64, InternalColumn.COEFFICIENT: pl.Float64,
    InternalColumn.SENSE: SENSE, InternalColumn.DOMAIN: pl.Enum(get_args(program.VariableDomain)),
    InternalColumn.SOS_SET: pl.Int32, InternalColumn.SOS_TYPE: pl.UInt8, InternalColumn.SOS_WEIGHT: pl.Int32,
    InternalColumn.SMALLER_COL: pl.Int32, InternalColumn.LARGER_COL: pl.Int32,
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
    #: ``name -> (smallest, largest)`` constant magnitude, per
    #: constraint, over the rows that survived.
    constant: dict[str, tuple[float, float]] = field(default_factory=dict)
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
            constant_range=_per_name('constraint', self.constant, smallest=pl.Float64, largest=pl.Float64),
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
    #: One placement per entry ([`Placement`][specsolve._engine.indices.Placement]),
    #: in build order, one map per index space: a variable and a constraint may share a name.
    variables: dict[str, indices.Placement]
    constraints: dict[str, indices.Placement]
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
        self.variables: dict[str, indices.Placement] = {}
        self.constraints: dict[str, indices.Placement] = {}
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
                self._timed('variables', name, self._build_variable, name, self.program.variables[name])
                for name in _variable_order(self.program.variables)
            ]
            sets = [
                self._timed('sos', name, self._build_sos, s, self.program.variables[s.variable])
                for name, s in self.program.sos.items()
            ]
            ordered = sorted(self.program.constraints.items(), key=lambda item: declares_quadratic(item[1]))
            built = [self._timed('constraints', name, self._build_constraint, name, c) for name, c in ordered]
            o = self.program.objective
            obj, quad, constant = (
                (_stack([], _OBJ), _stack([], _QUAD), 0.0)
                if o is None
                else self._timed('objective', None, self._build_objective, o)
            )

        stacked = indices.in_position_order(
            _stack([m for _, m, _ in built if m is not None], _MATRIX), InternalColumn.ROW
        )
        matrix_starts = _row_starts(stacked, self.n_rows)
        matrix = stacked.select(InternalColumn.COL, InternalColumn.COEFFICIENT).rechunk()
        self.lap('build', 'matrix', None)
        self.measured.columns = self.n_cols
        self.measured.rows = self.n_rows
        self.measured.nonzeros = matrix.height
        tables = sinks.SinkTables(
            cols=_stack(cols, _COLS),
            obj=obj,
            quad=quad,
            qmatrix=indices.in_position_order(
                _stack([q for _, _, q in built if q is not None], _QMATRIX), InternalColumn.ROW
            ),
            rows=indices.in_position_order(_stack([r for r, _, _ in built], _ROWS), InternalColumn.ROW),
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
        """*standing* with every bound, constant, linear coefficient and objective that reads *changed* read again.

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
                    cols = self._timed('variables', name, self._spliced_bounds, cols, name)
            for name in _entries_reading(self.program.constraints, changed, _constraint_parameters):
                if self.constraints[name].height:
                    rows, matrix, starts = self._timed(
                        'constraints', name, self._spliced_constraint, rows, matrix, starts, name, changed
                    )
            o = self.program.objective
            if o is not None and program.parameters_of(o.expression) & set(changed):
                obj, quad, constant = self._timed('objective', None, self._build_objective, o)

        measured = self.measured
        measured.nonzeros = matrix.height
        measured.bounds = _in_build_order(measured.bounds, self.variables)
        measured.coefficients = _in_build_order(measured.coefficients, self.constraints)
        measured.constant = _in_build_order(measured.constant, self.constraints)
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
        placement = self.variables[name]
        share = self._bounds(name, self.program.variables[name], placement)
        return _spliced(cols, placement.start, placement.start + placement.height, share)

    def _spliced_constraint(
        self, rows: pl.DataFrame, matrix: pl.DataFrame, starts: Ints, name: str, changed: Collection[str]
    ) -> tuple[pl.DataFrame, pl.DataFrame, Ints]:
        """*rows*, *matrix* and its row *starts* with the share of constraint *name* read again.

        Its coefficients are read again only where *changed* scales a variable
        in it.
        """
        placement, c = self.constraints[name], self.program.constraints[name]
        terms = self._lhs_minus_rhs(name, c)
        scaled = _coefficient_parameters(c) & set(changed)
        affected = ExpressionTerms((terms.linear if scaled else ()) + terms.constant)
        share, coefficients, _ = self._constant_and_coefficients(name, c, placement, affected)
        at = rows.get_column(InternalColumn.ROW)
        lo, hi = at.search_sorted(placement.start, 'left'), at.search_sorted(placement.start + placement.height, 'left')
        rows = _spliced(rows, lo, hi, share)
        if coefficients is not None:
            matrix, starts = _respliced(
                matrix, starts, placement.start, placement.start + placement.height, coefficients
            )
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

    # ------------------------------------------------------------------
    # entries
    # ------------------------------------------------------------------

    def _build_variable(self, name: str, v: program.Variable) -> pl.DataFrame:
        """One variable's share of ``cols``: its columns found and assigned, then their bounds read off the data.

        The share leaves in index order: ``cols`` carries no ``InternalColumn.COL``, so a row's
        position is its solver column index.
        """
        index = self._column_index(v)
        placement = self._column_placement(name, v, index)
        return self._bounds(name, v, placement)

    def _column_index(self, v: program.Variable) -> pl.DataFrame:
        """The coordinates *v* is built at, each with its column, counted from the next free one."""
        if is_empty(v, self.attached):
            return self._empty_table(v.dims, InternalColumn.COL)
        return indices.table(self.scope, v.dims, v.where, InternalColumn.COL, self.n_cols)

    def _column_placement(self, name: str, v: program.Variable, index: pl.DataFrame) -> indices.Placement:
        """The columns *index* lists, assigned to variable *name*: an entry built later finds it there, and the next free column moves past them."""
        placement = self.variables[name] = indices.placement(
            self.scope, ('variable', name), v.dims, v.where, index, self.n_cols
        )
        self.n_cols += placement.height
        return placement

    def _bounds(self, name: str, v: program.Variable, placement: indices.Placement) -> pl.DataFrame:
        """Variable *name*'s share of ``cols``, one row per column of *placement*: its bounds read off the data attached now, and its domain.

        The bounds are collected in memory: they are parameters looked up onto
        column indices already in memory, and polars 2.0's streaming engine
        runs that ordered join 4.6 to 5.5 times slower than its in-memory one
        on the nodal benchmark at sizes m and l (#1857).
        """
        if not placement.height:
            return _stack([], _COLS)
        lb, ub = pl.col(InternalColumn.LB).cast(pl.Float64), pl.col(InternalColumn.UB).cast(pl.Float64)
        if v.domain != 'continuous':
            lb, ub = _whole(lb, lb.ceil()), _whole(ub, ub.floor())
        with in_memory():
            bounds = self.builder.bounds(placement.table, name, v).select(
                InternalColumn.COL, lb.alias(InternalColumn.LB), ub.alias(InternalColumn.UB)
            )
            bounded = indices.in_position_order(bounds.pipe(collected), InternalColumn.COL)
        facts = bounded.select(_magnitude_facts((InternalColumn.LB, InternalColumn.UB))).row(0, named=True)
        _record(self.measured.bounds, name, _magnitudes(facts))
        return bounded.select(
            InternalColumn.LB,
            InternalColumn.UB,
            pl.lit(v.domain, dtype=_DTYPES[InternalColumn.DOMAIN]).alias(InternalColumn.DOMAIN),
        )

    def _build_sos(self, s: program.Sos, v: program.Variable) -> pl.DataFrame:
        """One entry's sets as ``(set, type, col, weight)``, over *v*.

        A set and a weight are the two halves of a coordinate's row-major
        position, split at the ``along`` dimension; a variable with a condition
        renumbers the sets contiguously. The table leaves grouped by set and
        ascending in weight, so a sink reads a set's edges off the neighbouring
        row.
        """
        placement = self.variables[s.variable]
        along = self.attached.dimensions[s.along].size
        stride = self.attached.product_size(v.dims[v.dims.index(s.along) + 1 :])
        span = along * stride

        if placement.dense:
            table = pl.select(
                pl.int_range(placement.height, dtype=pl.Int64).alias(InternalColumn.ENTRY_POSITION)
            ).lazy()
            place, col = (
                pl.col(InternalColumn.ENTRY_POSITION),
                (pl.col(InternalColumn.ENTRY_POSITION) + placement.start),
            )
        else:
            table = placement.table
            place, col = self.attached.positions(v.dims).of(self.scope.position_of), pl.col(InternalColumn.COL)
        placed = table.select(
            ((place // span) * stride + place % stride).alias(InternalColumn.SOS_KEY),
            ((place // stride) % along + 1).cast(_DTYPES[InternalColumn.SOS_WEIGHT]).alias(InternalColumn.SOS_WEIGHT),
            col.cast(_DTYPES[InternalColumn.COL]).alias(InternalColumn.COL),
        ).pipe(collected)

        position = pl.col(InternalColumn.SOS_KEY)
        grouped = (
            placed
            if placed.get_column(InternalColumn.SOS_KEY).is_sorted()
            else placed.sort(InternalColumn.SOS_KEY, InternalColumn.SOS_WEIGHT)
        )
        contiguous = position if placement.dense else (position != position.shift(1)).fill_null(True).cum_sum() - 1
        built = grouped.select(
            (contiguous + self.n_sets).cast(_DTYPES[InternalColumn.SOS_SET]).alias(InternalColumn.SOS_SET),
            pl.lit(s.sos_type, dtype=_DTYPES[InternalColumn.SOS_TYPE]).alias(InternalColumn.SOS_TYPE),
            InternalColumn.COL,
            InternalColumn.SOS_WEIGHT,
        )
        if built.height:
            self.n_sets = built.item(-1, InternalColumn.SOS_SET) + 1
        return built

    def _build_constraint(self, name: str, c: program.Constraint) -> _ConstraintShare:
        """One constraint's ``rows``, its share of the matrix and its quadratic share: its rows found and placed, then their constants and coefficients read off the data.

        Every row absence leaves is built, a row with no variable term too:
        ``0 >= 10`` is infeasible. A constraint whose ``where`` admits no row
        has no query built.
        """
        if is_empty(c, self.attached) or not self._admitted_rows(c):
            return self._without_a_row(name, c)
        terms = self._lhs_minus_rhs(name, c)
        index = self._row_index(name, c, presences_of(terms.every))
        placement = self._row_placement(name, c, index)
        return self._constant_and_coefficients(name, c, placement, terms)

    def _row_index(self, name: str, c: program.Constraint, presences: Sequence[Presence]) -> pl.DataFrame:
        """The coordinates *c* is built at, each with its row, counted from the next free one.

        A constraint without a ``where`` is indexed only once *presences*, the
        ones that narrow it, are known, so a sparse absence never meets the
        full product of its dimensions. The rows they take are counted under
        *name* as omitted.
        """
        index = indices.table(self.scope, c.dims, c.where, InternalColumn.ROW, self.n_rows, presences)
        if presences and (omitted := self._admitted_rows(c) - index.height):
            self.measured.omitted[name] = self.measured.omitted.get(name, 0) + omitted
        return index

    def _row_placement(self, name: str, c: program.Constraint, index: pl.DataFrame) -> indices.Placement:
        """The rows *index* lists, assigned to constraint *name*: a read of the solution finds it there, and the next free row moves past them."""
        placement = self.constraints[name] = indices.placement(
            self.scope, ('constraint', name), c.dims, c.where, index, self.n_rows
        )
        self.n_rows += placement.height
        return placement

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

    def _without_a_row(self, name: str, c: program.Constraint) -> _ConstraintShare:
        """A constraint that holds no row, with no query built for its terms.

        Its terms could only narrow its rows further, so querying them would
        change nothing but the cost: each query planned costs a fixed
        time that an entry without a row never earns back.
        """
        self._row_placement(name, c, self._empty_table(c.dims, InternalColumn.ROW))
        return _stack([], _ROWS), None, None

    def _lhs_minus_rhs(self, name: str, c: program.Constraint) -> ExpressionTerms:
        """*c* as the terms of ``lhs - rhs``, which its sense compares with zero."""
        admits = declares_quadratic(c)
        lhs = self.builder.expression(c.lhs, f"constraint '{name}' lhs", admits_quadratic=admits)
        rhs = self.builder.expression(c.rhs, f"constraint '{name}' rhs", admits_quadratic=admits)
        return lhs - rhs

    def _constant_and_coefficients(
        self, name: str, c: program.Constraint, placement: indices.Placement, terms: ExpressionTerms
    ) -> _ConstraintShare:
        """Constraint *name*'s ``rows``, its share of the matrix and its quadratic share, read off the data attached now.

        *terms* are those of ``lhs - rhs`` ([`_lhs_minus_rhs`][]), and a share is read
        only for the kinds handed over: an update that leaves the coefficients
        alone hands over no linear term. The queries are planned, gathered into one collect, then checked: the
        [`coverage`][] checks run in the index table's order, before an
        aggregate can hide a gap. The rows leave in row order, which the joins
        of the constant do not keep: sorted here, one entry at a time,
        the stack of every entry's rows needs no sort. A constraint built at
        every coordinate whose one linear term is a variable or a sum of one
        computes its coefficients ([`_computed_coefficients`][]) and asks for
        none. Both shares are ``None`` for a constraint handed neither a
        linear nor a quadratic term.
        """
        linear = terms.linear
        subject = f"constraint '{name}'"
        divisors = program.parameters_of(*coverage.divisors_of(c.lhs, c.rhs))
        counted = coverage.undefined_constant_counts(
            coverage.narrowed_to_rows(placement.table, terms.constant), divisors
        )
        rows_query, gaps = coverage.constant_query(self.scope, placement.table, terms.constant, c)
        computed = (
            self._computed_coefficients(c, placement.start, linear[0]) if placement.dense and len(linear) == 1 else None
        )
        queries = (
            (
                (InternalColumn.ROW, InternalColumn.COL),
                None if computed is not None else self._linear_query(placement, linear),
            ),
            (
                (InternalColumn.ROW, InternalColumn.SMALLER_COL, InternalColumn.LARGER_COL),
                self._quadratic_query(placement, terms.quadratic),
            ),
        )
        asked = {keys: query for keys, query in queries if query is not None}
        constants, (built,), stacked = collected_groups(counted, [rows_query], asked.values())
        coverage.refuse_undefined_constants(constants, divisors, subject)
        rows = indices.in_position_order(coverage.refuse_uncovered(built, gaps, subject), InternalColumn.ROW)
        (constant_facts,), facts_tables = collected_groups(
            [rows.lazy().select(_magnitude_facts((InternalColumn.CONSTANT,)))],
            [_share_facts(share.lazy(), keys) for keys, share in zip(asked, stacked, strict=True)],
        )
        _record(self.measured.constant, name, _magnitudes(constant_facts.row(0, named=True)))
        if not linear and not terms.quadratic:
            return rows, None, None
        collapsed = {}
        for keys, share, facts_table in zip(asked, stacked, facts_tables, strict=True):
            facts = facts_table.row(0, named=True)
            coverage.refuse_undefined_coefficients(
                facts[InternalColumn.NULLS], facts[InternalColumn.NON_FINITE], subject, c.lhs, c.rhs
            )
            collapsed[keys] = _collapsed_share(share, facts, keys)
        matrix, magnitudes = collapsed.get((InternalColumn.ROW, InternalColumn.COL), (_stack([], _MATRIX), None))
        if computed is not None:
            matrix, magnitudes = computed, (1.0, 1.0)
        _record(self.measured.coefficients, name, magnitudes)
        return (
            rows,
            matrix,
            collapsed[InternalColumn.ROW, InternalColumn.SMALLER_COL, InternalColumn.LARGER_COL][0]
            if terms.quadratic
            else None,
        )

    def _linear_query(self, placement: indices.Placement, linear: Sequence[Term]) -> pl.LazyFrame | None:
        """*linear* placed on the rows *placement* indexes as ``(ROW, COL, COEFFICIENT)``, stacked; ``None`` without a term.

        The stack is sorted in its query, on one integer ordered as
        ``(ROW, COL)`` is while the row and column counts multiply under 2^63,
        so its facts find it in order and it is not asked for again.
        """
        if not linear:
            return None
        tables = [
            self._placed(placement, p).select(
                InternalColumn.ROW,
                pl.col(InternalColumn.COL).cast(_DTYPES[InternalColumn.COL]).alias(InternalColumn.COL),
                pl.col(InternalColumn.COEFFICIENT).cast(pl.Float64),
            )
            for p in linear
        ]
        return pl.concat(tables).sort(
            pl.col(InternalColumn.ROW) * self.n_cols + pl.col(InternalColumn.COL).cast(pl.Int64)
        )

    def _computed_coefficients(self, c: program.Constraint, start: int, p: Term) -> pl.DataFrame | None:
        """The coefficients of *c*, whose one term *p* is a variable or a sum of one, computed in row order.

        ``None`` unless *p* is a signed variable or a sum of one
        ([`Term.signed_variable`][specsolve._engine.terms.Term.signed_variable])
        that has *c*'s dimensions, the variable has a column, and it is built at every
        coordinate or its presence is keyed only by dimensions the sum removes,
        next to each other. Then a coefficient's row and
        column are both row-major positions, so they are listed in *c*'s row
        order ([`Positions.grid`][specsolve._attached.Positions.grid]): no join finds them, no sort orders
        them, and no two land on one row and column. The coordinates a
        condition keeps are one digit of a column's position: they are counted
        on the first dimension the condition reads, and its others count as one.
        """
        signed = p.signed_variable
        if signed is None or set(p.dims) != set(c.dims):
            return None
        name, sign = signed
        placement = self.variables[name]
        condition_dims = () if placement.present is None else placement.present.keys
        over = tuple(d for d in placement.dims if d not in c.dims)
        first = placement.dims.index(condition_dims[0]) if condition_dims else 0
        if (
            not placement.height
            or not set(condition_dims) <= set(over)
            or placement.dims[first : first + len(condition_dims)] != condition_dims
        ):
            return None
        sizes = {d: self.attached.dimensions[d].size for d in placement.dims}
        kept = placement.height // math.prod(sizes[d] for d in placement.dims if d not in condition_dims)
        sizes |= dict.fromkeys(condition_dims[1:], 1) | dict.fromkeys(condition_dims[:1], kept)
        return pl.DataFrame(
            {
                InternalColumn.ROW: np.repeat(
                    np.arange(start, start + math.prod(sizes[d] for d in c.dims)), math.prod(sizes[d] for d in over)
                ),
                InternalColumn.COL: placement.start
                + Positions(placement.dims, tuple(sizes[d] for d in placement.dims)).grid((*c.dims, *over)),
                InternalColumn.COEFFICIENT: np.full(placement.height, sign),
            }
        )

    def _placed(self, placement: indices.Placement, p: Term) -> pl.LazyFrame:
        """*p*'s nonzero coefficients beside the row of *placement* each lands on.

        A term over every dimension of a dense constraint computes its row
        from its own coordinate: the row-major position, which is how
        [`indices.table`][specsolve._engine.indices.table] numbers a product.
        [`tidy_sources`][specsolve._sources.tidy_sources] admits no label
        outside its dimension, so every coordinate the term carries is a row
        of the constraint, as a join would find. Any other term joins the
        index table: one over fewer dimensions is on every row that shares
        its coordinate.
        """
        terms = _without_zeros(p.table)
        if placement.dense and set(p.dims) == set(placement.dims):
            row = pl.lit(placement.start, dtype=pl.Int64) + self.attached.positions(placement.dims).of(
                self.scope.position_of
            )
            return terms.with_columns(row.alias(InternalColumn.ROW))
        return join_on(placement.table, terms, p.dims, 'inner')

    def _quadratic_query(self, placement: indices.Placement, quadratic: Sequence[Term]) -> pl.LazyFrame | None:
        """*quadratic* placed on the rows *placement* indexes as ``(ROW, SMALLER_COL, LARGER_COL, COEFFICIENT)``, stacked; ``None`` without a term.

        Pairs are ordered by column index, for [`_build_objective`][]'s
        reason: one row per unordered pair.
        """
        if not quadratic:
            return None
        tables = [
            self._placed(placement, p).select(
                InternalColumn.ROW,
                *_ordered_pair(),
                pl.col(InternalColumn.COEFFICIENT).cast(pl.Float64),
            )
            for p in quadratic
        ]
        return pl.concat(tables)

    def _build_objective(self, o: program.Objective) -> tuple[pl.DataFrame, pl.DataFrame, float]:
        """The objective's linear part as ``(COL, COEFFICIENT)``, its quadratic part as ``(SMALLER_COL, LARGER_COL, COEFFICIENT)`` and its constant.

        Rows landing on one column are summed here, because the sink tables'
        scatter keeps only the last write; the linear part needs no order.
        The quadratic part is one row per unordered pair, at the coefficient
        the file wrote, not halved; each sink converts. It leaves sorted,
        because [`structure`][specsolve._sinks.tables.SinkTables.structure]
        hashes it.
        """
        terms = self.builder.expression(o.expression, 'objective', admits_quadratic=True)
        for p in terms.constant:
            assert not p.dims, (
                f'objective constant term has dimensions {list(p.dims)} — the language refuses a '
                f'variable-free term of an objective that carries any'
            )
        divisors = program.parameters_of(*coverage.divisors_of(o.expression))
        counted = coverage.undefined_constant_counts([p.table for p in terms.constant], divisors)
        sums = [p.table.select(pl.col(InternalColumn.CONSTANT_TERM).sum()) for p in terms.constant]
        parts = (
            (
                (InternalColumn.SMALLER_COL, InternalColumn.LARGER_COL),
                [
                    _without_zeros(p.table).select(*_ordered_pair(), pl.col(InternalColumn.COEFFICIENT))
                    for p in terms.quadratic
                ],
            ),
            (
                (InternalColumn.COL,),
                [
                    _without_zeros(p.table).select(
                        pl.col(InternalColumn.COL).cast(_DTYPES[InternalColumn.COL]).alias(InternalColumn.COL),
                        pl.col(InternalColumn.COEFFICIENT),
                    )
                    for p in terms.linear
                ],
            ),
        )
        asked = {keys: pl.concat(tables) for keys, tables in parts if tables}
        constants, totals, stacked = collected_groups(counted, sums, asked.values())
        coverage.refuse_undefined_constants(constants, divisors, 'objective')
        constant = sum((total.item() or 0.0 for total in totals), 0.0)
        facts_tables = collected_all(
            share.lazy().select(_coefficient_facts())
            if keys == (InternalColumn.COL,)
            else _share_facts(share.lazy(), keys)
            for keys, share in zip(asked, stacked, strict=True)
        )
        collapsed = {}
        for keys, share, facts_table in zip(asked, stacked, facts_tables, strict=True):
            facts = facts_table.row(0, named=True)
            coverage.refuse_undefined_coefficients(
                facts[InternalColumn.NULLS], facts[InternalColumn.NON_FINITE], 'objective', o.expression
            )
            collapsed[keys] = _collapsed_share(
                share, facts, keys, space=self.n_cols if keys == (InternalColumn.COL,) else None
            )
        linear, self.measured.objective_range = collapsed.get((InternalColumn.COL,), (_stack([], _OBJ), None))
        quad, _ = collapsed.get((InternalColumn.SMALLER_COL, InternalColumn.LARGER_COL), (_stack([], _QUAD), None))
        return linear, quad, constant


def sparse_parameters(attached: AttachedSources) -> dict[str, tuple[int, int]]:
    """Which parameters are attached sparse, and by how much: ``name -> (coordinates, rows)``.

    [`tidy_sources`][specsolve._sources.tidy_sources] refuses duplicates and strangers, so a parameter's height is the
    number of coordinates it covers.
    """
    sparse: dict[str, tuple[int, int]] = {}
    for name, p in attached.program.parameters.items():
        if not p.dims:
            continue
        if not attached.is_dense(name):
            sparse[name] = (attached.product_size(p.dims), attached.parameter_rows[name])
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
    """*built* with every bound, constant, linear coefficient and objective that reads *changed* read again.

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
        DataError: A bound, constant, coefficient or objective the new
            data leaves without a value, as a full build would.
    """
    return Assembly(attached, measured, lap).splice(built, changed)


def _structural_parameters(compiled: Program) -> frozenset[str]:
    """The parameters a build reads for which columns, rows or coefficients exist, or for a quadratic row.

    Those a ``where`` reads, or a ``cases`` region's condition, or a shift or a
    window as its amount, decide which coordinates exist. A coefficient of a
    quadratic constraint is part of a row a sink takes whole. Every other use
    is a bound, a constant, a linear coefficient or the objective, which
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


def _record(ranges: dict[str, tuple[float, float]], name: str, magnitudes: tuple[float, float] | None) -> None:
    """Keep *magnitudes* under *name* as its magnitude range, and no range where *magnitudes* is ``None``."""
    ranges.pop(name, None)
    if magnitudes is not None:
        ranges[name] = magnitudes


def _spliced(table: pl.DataFrame, lo: int, hi: int, share: pl.DataFrame) -> pl.DataFrame:
    """*table* with its rows ``[lo, hi)`` replaced by *share*."""
    return pl.concat([table.slice(0, lo), share, table.slice(hi)])


def _respliced(matrix: pl.DataFrame, starts: Ints, lo: int, hi: int, share: pl.DataFrame) -> tuple[pl.DataFrame, Ints]:
    """The CSR *matrix* and its *starts* with rows ``[lo, hi)`` owning *share* instead.

    *share* is ``(InternalColumn.ROW, InternalColumn.COL, InternalColumn.COEFFICIENT)`` in ``(InternalColumn.ROW, InternalColumn.COL)`` order, every row in
    ``[lo, hi)``: a coefficient that falls to zero leaves the matrix, so the
    rows after *hi* move by the difference.
    """
    first, last = int(starts[lo]), int(starts[hi])
    spliced = pl.concat(
        [matrix.slice(0, first), share.select(InternalColumn.COL, InternalColumn.COEFFICIENT), matrix.slice(last)]
    ).rechunk()
    owned = _row_starts(share.with_columns(pl.col(InternalColumn.ROW) - lo), hi - lo) + first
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
        for dependency in [n for n in variables if where is not None and n in where.names_read]:
            place(dependency)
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
        pl.min_horizontal(InternalColumn.COL, InternalColumn.SECOND_COL)
        .cast(_DTYPES[InternalColumn.SMALLER_COL])
        .alias(InternalColumn.SMALLER_COL),
        pl.max_horizontal(InternalColumn.COL, InternalColumn.SECOND_COL)
        .cast(_DTYPES[InternalColumn.LARGER_COL])
        .alias(InternalColumn.LARGER_COL),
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

    Those are the coefficients [`_collapsed_share`][] drops after the collect. A null and
    a NaN are not zero, so the refusals that read them still see them, and an
    infinite coefficient times a zero is a NaN already. A constraint's rows come
    from its index, not its terms, so a row whose every term is zero is still built.
    """
    return terms.filter(pl.col(InternalColumn.COEFFICIENT).ne_missing(0.0))


def _magnitude_facts(columns: tuple[str, ...]) -> list[pl.Expr]:
    """The four extremes [`_magnitudes`][] reads, per column.

    Expressions rather than a query, so they ride on whichever collect reads the table.
    """
    asked: list[pl.Expr] = []
    for i, column in enumerate(columns):
        value = pl.col(column)
        finite, up, down = value.is_finite(), value > 0, value < 0
        asked += [
            value.filter(finite & up).min().alias(InternalColumn.LOW.of('positive', i)),
            value.filter(finite & up).max().alias(InternalColumn.HIGH.of('positive', i)),
            value.filter(finite & down).max().alias(InternalColumn.LOW.of('negative', i)),
            value.filter(finite & down).min().alias(InternalColumn.HIGH.of('negative', i)),
        ]
    return asked


def _magnitudes(facts: Mapping[str, float | None]) -> tuple[float, float] | None:
    """The smallest and largest magnitude among the facts [`_magnitude_facts`][] asks for, or ``None`` where none has one.

    Zero and infinity are dropped, as in the ``Bound`` and ``RHS`` lines a solver prints.
    """
    lows = [
        abs(bound) for name, bound in facts.items() if name.startswith(f'{InternalColumn.LOW} ') and bound is not None
    ]
    highs = [
        abs(bound) for name, bound in facts.items() if name.startswith(f'{InternalColumn.HIGH} ') and bound is not None
    ]
    return (min(lows), max(highs)) if lows else None


def _coefficient_facts() -> list[pl.Expr]:
    """What a share's coefficients say in whatever order its rows run.

    [`InternalColumn.NULLS`][] and [`InternalColumn.NON_FINITE`][], the undefined coefficients
    [`refuse_undefined_coefficients`][specsolve._engine.coverage.refuse_undefined_coefficients]
    counts; [`InternalColumn.HAS_ZERO`][], whether a coefficient is exactly zero; and
    [`_magnitude_facts`][] of them.
    """
    coeff = pl.col(InternalColumn.COEFFICIENT)
    return [
        coeff.null_count().alias(InternalColumn.NULLS),
        coeff.is_finite().not_().sum().alias(InternalColumn.NON_FINITE),
        coeff.eq(0).any().alias(InternalColumn.HAS_ZERO),
        *_magnitude_facts((InternalColumn.COEFFICIENT,)),
    ]


def _share_facts(share: pl.LazyFrame, keys: tuple[str, ...]) -> pl.LazyFrame:
    """One row read off *share* in one collect: what [`_collapsed_share`][] and the coverage check decide on.

    [`_coefficient_facts`][], and the order of its rows: [`InternalColumn.ORDERED`][],
    whether they run in key order; [`InternalColumn.REPEATED`][], whether two neighbours
    share every key; and [`InternalColumn.LARGEST`][] of each key.
    """
    return share.select(
        *_coefficient_facts(),
        _in_key_order(keys).all().alias(InternalColumn.ORDERED),
        _tied(keys).any().alias(InternalColumn.REPEATED),
        *(pl.col(k).max().alias(InternalColumn.LARGEST.of(k)) for k in keys),
    )


def _collapsed_share(
    share: pl.DataFrame,
    facts: Mapping[str, float],
    keys: tuple[str, ...],
    *,
    space: int | None = None,
) -> tuple[pl.DataFrame, tuple[float, float] | None]:
    """*share* in key order, repeated keys summed and zeros dropped, with polars asked only for what *facts* say changes.

    *facts* are [`_share_facts`][] of *share*, or [`_coefficient_facts`][]
    alone where *space* is given. An unordered share is sorted
    and read again; a repeat, once in order, is summed by
    [`_summed_in_order`][] without asking polars again; a zero alone is
    filtered out. A cancelling pair becomes a zero only at the sum, so the
    zeros are dropped again there. Given *space*, the count of contiguous
    indices its one key ranges over, the share needs no order: a repeat is
    probed over that space rather than found by sorting.

    Returns:
        The collapsed share and the magnitude range of its coefficients.
    """
    coeff = pl.col(InternalColumn.COEFFICIENT)
    if space is not None:
        assert len(keys) == 1, 'an unordered probe counts one contiguous integer key'
        repeated = _repeats_an_index(share.get_column(keys[0]), space)
    else:
        if not facts[InternalColumn.ORDERED]:
            ordered = _sorted_query(share.lazy(), keys, [int(facts[InternalColumn.LARGEST.of(k)]) for k in keys])
            share = collected(ordered)
            facts = collected(_share_facts(share.lazy(), keys)).row(0, named=True)
        repeated = facts[InternalColumn.REPEATED]
    if not repeated:
        if facts[InternalColumn.HAS_ZERO]:
            share = collected(share.lazy().filter(coeff != 0))
        return share, _magnitudes(facts)
    if space is None:
        share = _summed_in_order(share, keys).filter(coeff != 0)
    else:
        summed = share.lazy().filter(coeff != 0).group_by(*keys).agg(coeff.sum())
        share = collected(summed.filter(coeff != 0))
    facts = collected(share.lazy().select(_magnitude_facts((InternalColumn.COEFFICIENT,)))).row(0, named=True)
    return share, _magnitudes(facts)


def _summed_in_order(ordered: pl.DataFrame, keys: tuple[str, ...]) -> pl.DataFrame:
    """*ordered*, already in key order, with each run of tied *keys* summed into one row, still in key order.

    The order already holds every repeat beside its first, so the run starts
    are read off neighbouring rows: a group-by would hash them apart again and
    hand them back in no order, for a second sort to undo.
    """
    starts = ordered.select(_tied(keys).not_().fill_null(value=True)).to_series()
    sums = np.add.reduceat(ordered.get_column(InternalColumn.COEFFICIENT).to_numpy(), starts.arg_true().to_numpy())
    return (
        ordered.select(*keys).filter(starts).with_columns(pl.Series(InternalColumn.COEFFICIENT, sums, dtype=pl.Float64))
    )


def _tied(keys: tuple[str, ...]) -> pl.Expr:
    """Whether each row carries the same *keys* as the one before it; null on the first row."""
    return pl.all_horizontal([pl.col(k) == pl.col(k).shift(1) for k in keys])


def _sorted_query(share: pl.LazyFrame, keys: tuple[str, ...], largest: list[int]) -> pl.LazyFrame:
    """*share* sorted by *keys*, on one integer that orders as they do where one can hold them all.

    The keys are solver indices, never negative, so each is a digit in a base
    one past *largest*, its largest value.
    """
    if math.prod(value + 1 for value in largest) >= 2**63:
        return share.sort(*keys)
    position: pl.Expr = pl.lit(0, dtype=pl.Int64)
    for key, value in zip(keys, largest, strict=True):
        position = position * (value + 1) + pl.col(key).cast(pl.Int64)
    return share.sort(position)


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


def _row_starts(ordered: pl.DataFrame, row_count: int) -> Ints:
    """Each row's first coefficient in the row-ordered *ordered* — CSR's own index.

    *ordered* must ascend in ``InternalColumn.ROW``: a row in two runs silently gets wrong
    spans. The search runs on one chunk, since polars searches a column of
    several chunks one chunk at a time.
    """
    rows = ordered.get_column(InternalColumn.ROW).cast(pl.Int64).rechunk()
    wanted = pl.int_range(0, row_count + 1, dtype=pl.Int64, eager=True)
    return rows.search_sorted(wanted, side='left').to_numpy().astype(np.int64)


def _stack(tables: list[pl.DataFrame], columns: tuple[InternalColumn, ...]) -> pl.DataFrame:
    """Concatenate *tables*, or an empty table of *columns* when there are none."""
    if tables:
        return pl.concat(tables)
    return pl.DataFrame(schema={name: _DTYPES[name] for name in columns})
