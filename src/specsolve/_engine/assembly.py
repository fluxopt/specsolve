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
from specsolve._collect import ask, ask_all, ask_groups, attempted, collected, in_memory, run
from specsolve._engine import coverage, indices, positional
from specsolve._engine.queries import QueryBuilder, shared_expressions
from specsolve._engine.scope import Scope, join_on
from specsolve._engine.specialize import is_empty, specialized_on
from specsolve._engine.terms import ExpressionTerms, Term, presences_of
from specsolve._names import COEFF, COL, COL_2, COL_L, COL_R, CONSTANT, POSITION, ROW
from specsolve._sinks.tables import SENSE

if TYPE_CHECKING:
    from collections.abc import Callable, Collection, Iterator, Mapping, Sequence

    from mathspec.program import Program
    from polars._typing import PolarsDataType

    from specsolve._attached import AttachedSources
    from specsolve._clock import Lap, Step
    from specsolve._collect import Collects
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
_ROWS = (ROW, 'sense', 'constant')
_MATRIX = (ROW, COL, COEFF)
_QMATRIX = (ROW, COL_L, COL_R, COEFF)
_SOS = ('set', 'type', COL, 'weight')

#: The dtype of each of those columns. ``COL``, ``set`` and ``weight`` are the
#: solver's ``Int32``; a row index stays ``Int64``, a position in the full
#: coordinate product, which can pass 2^31.
_DTYPES = {
    COL: pl.Int32, ROW: pl.Int64,
    'lb': pl.Float64, 'ub': pl.Float64, 'constant': pl.Float64, COEFF: pl.Float64,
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
        lap: Ends a lap of ``build`` at each step.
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

        The variables build in batches ([`_batches`][]) and the constraints at
        once, a lap each; a set and the objective are a lap of their own. The
        matrix and ``rows`` leave in ``(row, col)`` order, as ``SinkTables``
        promises its sinks. A build whose [`_reach`][] is at most
        [`IN_MEMORY_REACH`][] collects [`in_memory`][].
        """
        with in_memory(self._reach() <= IN_MEMORY_REACH):
            cols = [
                col
                for batch in _batches(self.program.variables)
                for col in self._timed('variables', None, self._build_variables, batch)
            ]
            sets = [
                self._timed('sos', name, self._build_sos, s, self.program.variables[s.variable])
                for name, s in self.program.sos.items()
            ]
            built: list[_ConstraintShare] = (
                self._timed('constraints', None, self._build_constraints) if self.program.constraints else []
            )
            o = self.program.objective
            obj, quad, constant = (
                (_stack([], _OBJ), _stack([], _QUAD), 0.0)
                if o is None
                else self._timed('objective', None, run, self._build_objective(o))
            )

        stacked = indices.in_position_order(_stack([m for _, m, _ in built if m is not None], _MATRIX), ROW)
        matrix_starts = _row_starts(stacked, self.n_rows)
        matrix = stacked.select(COL, COEFF).rechunk()
        self.lap('build', 'matrix', None)
        self._order_measured()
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
        """*standing* with every bound, constant, linear coefficient and objective that reads *changed* read again.

        The build takes up *standing*'s index tables and counts, and each
        share read again is spliced over the run of indices its entry owns;
        [`spliced_model`][] says what that guarantees. The entries are read
        one after another, each through the step a build runs for it, so
        each has a lap of its own.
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
                obj, quad, constant = self._timed('objective', None, run, self._build_objective(o))

        self.measured.nonzeros = matrix.height
        self._order_measured()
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

    def _order_measured(self) -> None:
        """Key what the build measured per entry as the entries are ordered.

        Entries built at once measure in the order they finish, and one read
        again measures last; the diagnostics list them in build order.
        """
        measured = self.measured
        measured.bounds = _in_build_order(measured.bounds, self.variables)
        measured.omitted = _in_build_order(measured.omitted, self.constraints)
        measured.coefficients = _in_build_order(measured.coefficients, self.constraints)
        measured.constant = _in_build_order(measured.constant, self.constraints)

    def _spliced_bounds(self, cols: pl.DataFrame, name: str) -> pl.DataFrame:
        """*cols* with the share of variable *name* read again off the data attached now, collected in memory as [`_bounds`][] asks."""
        placement = self.variables[name]
        with in_memory():
            share = run(self._bounds(name, self.program.variables[name], placement))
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
        share, coefficients, _ = run(self._constant_and_coefficients(name, c, placement, affected))
        at = rows.get_column(ROW)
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
        """*build* on *args*, then a lap of the build as *step* of *entry*, even if it raises."""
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

    def _build_variables(self, names: list[str]) -> list[pl.DataFrame]:
        """Each of the variables *names*' share of ``cols``: their columns found at once and assigned in their order, then their bounds read off the data at once.

        One whose columns fail to be found leaves the ones before it to be
        assigned and their bounds read before it is raised ([`attempted`][]).
        The bounds are collected in memory, as [`_bounds`][] asks.
        """
        entries = [(name, self.program.variables[name]) for name in names]
        indexes, failed = attempted([self._column_index(v) for _, v in entries])
        assigned = [
            (name, v, self._column_placement(name, v, index))
            for (name, v), index in zip(entries, indexes, strict=False)
        ]
        with in_memory():
            shares, failed_later = attempted([self._bounds(*entry) for entry in assigned])
        if (error := failed_later or failed) is not None:
            raise error
        return shares

    def _column_index(self, v: program.Variable) -> Collects[pl.DataFrame]:
        """The coordinates *v* is built at, each with its column, counted from zero."""
        if is_empty(v, self.attached):
            return self._empty_table(v.dims, COL)
        return (yield from indices.table(self.scope, v.dims, v.where, COL))

    def _column_placement(self, name: str, v: program.Variable, index: pl.DataFrame) -> indices.Placement:
        """The columns *index* lists, counted from the next free one and assigned to variable *name*.

        An entry built later finds it there, and the next free column moves past them.
        """
        placement = self.variables[name] = indices.placement(
            self.scope, ('variable', name), v.dims, v.where, _counted_from(index, COL, self.n_cols), self.n_cols
        )
        self.n_cols += placement.height
        return placement

    def _bounds(self, name: str, v: program.Variable, placement: indices.Placement) -> Collects[pl.DataFrame]:
        """Variable *name*'s share of ``cols``, one row per column of *placement*: its bounds read off the data attached now, and its domain.

        The share leaves in index order: ``cols`` carries no ``COL``, so a row's
        position is its solver column index. Whoever drives it collects
        [`in_memory`][]: the bounds are parameters looked up onto column
        indices already in memory. Read alone, polars 2.0's streaming engine
        ran that ordered join 4.6 to 5.5 times slower than its in-memory one,
        on the nodal benchmark at sizes m and l (#1857); with eight variables
        of 200,000 columns read at once, their step ran 1.2 to 1.8 times
        slower (#2308).
        """
        if not placement.height:
            return _stack([], _COLS)
        lb, ub = pl.col('lb').cast(pl.Float64), pl.col('ub').cast(pl.Float64)
        if v.domain != 'continuous':
            lb, ub = _whole(lb, lb.ceil()), _whole(ub, ub.floor())
        bounds = self.builder.bounds(placement.table, name, v).select(COL, lb.alias('lb'), ub.alias('ub'))
        bounded = indices.in_position_order((yield from ask(bounds)), COL)
        facts = (yield from ask(bounded.lazy().select(_magnitude_facts(('lb', 'ub'))))).row(0, named=True)
        _record(self.measured.bounds, name, _magnitudes(facts))
        return bounded.select('lb', 'ub', pl.lit(v.domain, dtype=_DTYPES['vtype']).alias('vtype'))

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
            table = pl.select(pl.int_range(placement.height, dtype=pl.Int64).alias('#position')).lazy()
            place, col = pl.col('#position'), (pl.col('#position') + placement.start)
        else:
            table = placement.table
            place, col = self.attached.positions(v.dims).of(self.scope.position_of), pl.col(COL)
        placed = table.select(
            ((place // span) * stride + place % stride).alias('#set position'),
            ((place // stride) % along + 1).cast(_DTYPES['weight']).alias('weight'),
            col.cast(_DTYPES[COL]).alias(COL),
        ).pipe(collected)

        position = pl.col('#set position')
        grouped = placed if placed.get_column('#set position').is_sorted() else placed.sort('#set position', 'weight')
        contiguous = position if placement.dense else (position != position.shift(1)).fill_null(True).cum_sum() - 1
        built = grouped.select(
            (contiguous + self.n_sets).cast(_DTYPES['set']).alias('set'),
            pl.lit(s.sos_type, dtype=_DTYPES['type']).alias('type'),
            COL,
            'weight',
        )
        if built.height:
            self.n_sets = built.item(-1, 'set') + 1
        return built

    def _build_constraints(self) -> list[_ConstraintShare]:
        """Every constraint's rows found at once and assigned in build order, then their constants and coefficients read off the data at once.

        Quadratic constraints build last, so their rows are a contiguous tail
        a sink takes as a slice; the sort is stable, so file order survives in
        each half. One whose rows fail to be found leaves the ones before it
        to be assigned and filled before it is raised
        ([`attempted`][]). The constraints are filled a share of them at a
        time ([`_within_a_collect`][]).
        """
        ordered = sorted(self.program.constraints.items(), key=lambda item: declares_quadratic(item[1]))
        indexes, failed = attempted([self._row_index(name, c) for name, c in ordered])
        assigned = [
            (name, c, self._row_placement(name, c, index), terms)
            for (name, c), (index, terms) in zip(ordered, indexes, strict=False)
        ]
        shares: list[_ConstraintShare] = []
        for entries in _within_a_collect(assigned):
            filled, failed_later = attempted([self._constant_and_coefficients(*entry) for entry in entries])
            shares += filled
            if failed_later is not None:
                failed = failed_later
                break
        if failed is not None:
            raise failed
        return shares

    def _row_index(self, name: str, c: program.Constraint) -> Collects[tuple[pl.DataFrame, ExpressionTerms | None]]:
        """The coordinates *c* is built at, each with its row, counted from zero, and the terms that narrow them.

        A constraint without a ``where`` is indexed only once the presences of
        its terms are known, so a sparse absence never meets the full product
        of its dimensions. The rows they take are counted under *name* as
        omitted. A constraint whose ``where`` admits no row is handed no terms
        and has no query built: its terms could only narrow its rows further,
        and each query planned costs a fixed time that an entry without a row
        never earns back.
        """
        if is_empty(c, self.attached) or not self._admitted_rows(c):
            return self._empty_table(c.dims, ROW), None
        terms = self._lhs_minus_rhs(name, c)
        presences = presences_of(terms.every)
        index = yield from indices.table(self.scope, c.dims, c.where, ROW, presences)
        if presences and (omitted := self._admitted_rows(c) - index.height):
            self.measured.omitted[name] = self.measured.omitted.get(name, 0) + omitted
        return index, terms

    def _row_placement(self, name: str, c: program.Constraint, index: pl.DataFrame) -> indices.Placement:
        """The rows *index* lists, counted from the next free one and assigned to constraint *name*.

        A read of the solution finds it there, and the next free row moves past them.
        """
        placement = self.constraints[name] = indices.placement(
            self.scope, ('constraint', name), c.dims, c.where, _counted_from(index, ROW, self.n_rows), self.n_rows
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

    def _lhs_minus_rhs(self, name: str, c: program.Constraint) -> ExpressionTerms:
        """*c* as the terms of ``lhs - rhs``, which its sense compares with zero."""
        admits = declares_quadratic(c)
        lhs = self.builder.expression(c.lhs, f"constraint '{name}' lhs", admits_quadratic=admits)
        rhs = self.builder.expression(c.rhs, f"constraint '{name}' rhs", admits_quadratic=admits)
        return lhs - rhs

    def _constant_and_coefficients(
        self, name: str, c: program.Constraint, placement: indices.Placement, terms: ExpressionTerms | None
    ) -> Collects[_ConstraintShare]:
        """Constraint *name*'s ``rows``, its share of the matrix and its quadratic share, read off the data attached now.

        *terms* are those of ``lhs - rhs`` ([`_lhs_minus_rhs`][]), and a share is read
        only for the kinds handed over: an update that leaves the coefficients
        alone hands over no linear term. The queries are planned, asked for in one collect, then checked: the
        [`coverage`][] checks run in the index table's order, before an
        aggregate can hide a gap. The rows leave in row order, which the joins
        of the constant do not keep: sorted here, one entry at a time,
        the stack of every entry's rows needs no sort. A constraint built at
        every coordinate whose one linear term is a variable or a sum of one
        computes its coefficients ([`_computed_coefficients`][]) and asks for
        none. Both shares are ``None`` for a constraint handed neither a
        linear nor a quadratic term. Every row absence leaves is built, a row
        with no variable term too: ``0 >= 10`` is infeasible. One handed no
        *terms* holds no row and asks for nothing.
        """
        if terms is None:
            return _stack([], _ROWS), None, None
        linear = terms.linear
        subject = f"constraint '{name}'"
        divisors = program.parameters_of(*coverage.divisors_of(c.lhs, c.rhs))
        counted = coverage.undefined_constant_counts(
            coverage.narrowed_to_rows(placement.table, terms.constant), divisors
        )
        rows_query, gaps = self._constant(c, placement, terms.constant)
        computed = (
            self._computed_coefficients(c, placement.start, linear[0]) if placement.dense and len(linear) == 1 else None
        )
        linear_query, known = (
            (None, dict[str, bool]()) if computed is not None else self._linear_query(placement, linear)
        )
        queries = (
            ((ROW, COL), linear_query),
            ((ROW, COL_L, COL_R), self._quadratic_query(placement, terms.quadratic)),
        )
        asked = {keys: query for keys, query in queries if query is not None}
        constants, (built,), stacked = yield from ask_groups(counted, [rows_query], asked.values())
        coverage.refuse_undefined_constants(constants, divisors, subject)
        rows = indices.in_position_order(coverage.refuse_uncovered(built, gaps, subject), ROW)
        (constant_facts,), facts_tables = yield from ask_groups(
            [rows.lazy().select(_magnitude_facts(('constant',)))],
            [
                _share_facts(share.lazy(), keys, **(known if keys == (ROW, COL) else {}))
                for keys, share in zip(asked, stacked, strict=True)
            ],
        )
        _record(self.measured.constant, name, _magnitudes(constant_facts.row(0, named=True)))
        if not linear and not terms.quadratic:
            return rows, None, None
        collapsed = {}
        for keys, share, facts_table in zip(asked, stacked, facts_tables, strict=True):
            facts = facts_table.row(0, named=True)
            coverage.refuse_undefined_coefficients(facts['#null'], facts['#non_finite'], subject, c.lhs, c.rhs)
            collapsed[keys] = yield from _collapsed_share(share, facts, keys)
        matrix, magnitudes = collapsed.get((ROW, COL), (_stack([], _MATRIX), None))
        if computed is not None:
            matrix, magnitudes = computed, (1.0, 1.0)
        _record(self.measured.coefficients, name, magnitudes)
        return rows, matrix, collapsed[ROW, COL_L, COL_R][0] if terms.quadratic else None

    def _at_positions(self, placement: indices.Placement) -> tuple[pl.LazyFrame, Positions]:
        """The rows *placement* indexes as ``(ROW, POSITION)``, in row order, and how a term read by position is read there.

        The one table every read by position of an entry runs on: its
        coefficients ([`_linear_query`][]) and its constant
        ([`_constant`][]). A row's position is its place in the product
        of the entry's dimensions, which an entry built at every coordinate
        counts from its first row.
        """
        positions = self.attached.positions(placement.dims)
        position = pl.col(ROW) - placement.start if placement.dense else positions.of(self.scope.position_of)
        coordinates = placement.table.select(ROW, position.alias(POSITION))
        return coordinates, positions

    def _constant(
        self, c: program.Constraint, placement: indices.Placement, constant: Sequence[Term]
    ) -> tuple[pl.LazyFrame, dict[str, frozenset[str]]]:
        """The rows *placement* indexes as ``(row, sense, constant)``, and the gap columns [`refuse_uncovered`][specsolve._engine.coverage.refuse_uncovered] reads.

        *constant* are the constant terms of ``lhs - rhs``, so the row's
        constant is their sum, negated. Terms all read by position have a value
        at every row, so they are summed at the rows' positions with no join
        and no row is owed one. Any other term is joined
        ([`constant_query`][specsolve._engine.coverage.constant_query]).
        """
        by_position = positional.all_by_position(constant)
        if by_position is None:
            return coverage.constant_query(self.scope, placement.table, constant, c)
        coordinates, at = self._at_positions(placement)
        total = pl.lit(0.0, dtype=pl.Float64) - positional.constant_sum(by_position, at)
        return coordinates.select(ROW, pl.lit(c.sense, dtype=SENSE).alias('sense'), total.alias('constant')), {}

    def _linear_query(
        self, placement: indices.Placement, linear: Sequence[Term]
    ) -> tuple[pl.LazyFrame | None, dict[str, bool]]:
        """*linear* placed on the rows *placement* indexes as ``(row, col, coeff)``, and what [`_share_facts`][] is told of it unread.

        No query without a term. Terms all read by position are read at the
        rows' positions: the rows run in position order and each lists its
        terms in column order, so the share is in key order with no sort, and
        two coefficients share a row and a column only where two terms end
        on one variable. Any other term is joined ([`_placed`][]) and the
        stack sorted in its query, on one integer ordered as ``(row, col)``
        is while the row and column counts multiply under 2^63, so its facts
        find it in order and it is not asked for again.
        """
        if not linear:
            return None, {}
        by_position = positional.all_by_position(linear)
        if by_position is not None:
            distinct = len({p.last_column for p in by_position}) == len(by_position)
            placed = positional.coefficients(by_position, *self._at_positions(placement))
            return placed, {'in_order': True, 'distinct': distinct}
        tables = [
            self._placed(placement, p).select(
                ROW,
                pl.col(COL).cast(_DTYPES[COL]).alias(COL),
                pl.col(COEFF).cast(pl.Float64),
            )
            for p in linear
        ]
        return pl.concat(tables).sort(pl.col(ROW) * self.n_cols + pl.col(COL).cast(pl.Int64)), {}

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
                ROW: np.repeat(
                    np.arange(start, start + math.prod(sizes[d] for d in c.dims)), math.prod(sizes[d] for d in over)
                ),
                COL: placement.start
                + Positions(placement.dims, tuple(sizes[d] for d in placement.dims)).grid((*c.dims, *over)),
                COEFF: np.full(placement.height, sign),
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
            return terms.with_columns(row.alias(ROW))
        return join_on(placement.table, terms, p.dims, 'inner')

    def _quadratic_query(self, placement: indices.Placement, quadratic: Sequence[Term]) -> pl.LazyFrame | None:
        """*quadratic* placed on the rows *placement* indexes as ``(row, col_l, col_r, coeff)``, stacked; ``None`` without a term.

        Pairs are ordered by column index, for [`_build_objective`][]'s
        reason: one row per unordered pair.
        """
        if not quadratic:
            return None
        tables = [
            self._placed(placement, p).select(
                ROW,
                *_ordered_pair(),
                pl.col(COEFF).cast(pl.Float64),
            )
            for p in quadratic
        ]
        return pl.concat(tables)

    def _build_objective(self, o: program.Objective) -> Collects[tuple[pl.DataFrame, pl.DataFrame, float]]:
        """The objective's linear part as ``(col, coeff)``, its quadratic part as ``(col_l, col_r, coeff)`` and its constant.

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
        sums = [p.table.select(pl.col(CONSTANT).sum()) for p in terms.constant]
        parts = (
            (
                (COL_L, COL_R),
                [_without_zeros(p.table).select(*_ordered_pair(), pl.col(COEFF)) for p in terms.quadratic],
            ),
            (
                (COL,),
                [
                    _without_zeros(p.table).select(pl.col(COL).cast(_DTYPES[COL]).alias(COL), pl.col(COEFF))
                    for p in terms.linear
                ],
            ),
        )
        asked = {keys: pl.concat(tables) for keys, tables in parts if tables}
        constants, totals, stacked = yield from ask_groups(counted, sums, asked.values())
        coverage.refuse_undefined_constants(constants, divisors, 'objective')
        constant = sum((total.item() or 0.0 for total in totals), 0.0)
        facts_tables = yield from ask_all(
            [
                share.lazy().select(_coefficient_facts()) if keys == (COL,) else _share_facts(share.lazy(), keys)
                for keys, share in zip(asked, stacked, strict=True)
            ]
        )
        collapsed = {}
        for keys, share, facts_table in zip(asked, stacked, facts_tables, strict=True):
            facts = facts_table.row(0, named=True)
            coverage.refuse_undefined_coefficients(facts['#null'], facts['#non_finite'], 'objective', o.expression)
            collapsed[keys] = yield from _collapsed_share(
                share, facts, keys, space=self.n_cols if keys == (COL,) else None
            )
        linear, self.measured.objective_range = collapsed.get((COL,), (_stack([], _OBJ), None))
        quad, _ = collapsed.get((COL_L, COL_R), (_stack([], _QUAD), None))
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
    one ``variables`` or ``constraints`` row per entry, the ``objective``, then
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


def _in_build_order[V](measured: dict[str, V], built: Mapping[str, object]) -> dict[str, V]:
    """*measured* keyed as *built* is ordered: what an entry measured goes to its place in the diagnostics."""
    return {name: measured[name] for name in built if name in measured}


def _counted_from(table: pl.DataFrame, index: str, start: int) -> pl.DataFrame:
    """*table*, its *index* counted from zero, counted from *start* instead.

    Entries indexed at once learn where they start only once the entries
    before them are counted, so each is indexed from zero and moved here.
    """
    return table.with_columns((pl.col(index) + start).set_sorted()) if start else table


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
        for dependency in [n for n in variables if where is not None and n in where.names_read]:
            place(dependency)
        order.append(name)

    for name in variables:
        place(name)
    return order


type _Assigned = tuple[str, program.Constraint, indices.Placement, ExpressionTerms | None]


def _within_a_collect(assigned: list[_Assigned]) -> Iterator[list[_Assigned]]:
    """*assigned* in order, cut before a constraint whose rows would take the rows of its share past [`IN_MEMORY_REACH`][].

    The constraints of one share are read in one collect, each with its joins
    in memory beside the others': 24 constraints of 200,000 rows each peaked
    at 1.5 GB in one collect and at 0.85 GB a constraint at a time (#2308). A
    constraint of more rows than the reach is a share of its own.
    """
    share: list[_Assigned] = []
    rows = 0
    for entry in assigned:
        if share and rows + entry[2].height > IN_MEMORY_REACH:
            yield share
            share = []
            rows = 0
        share.append(entry)
        rows += entry[2].height
    if share:
        yield share


def _batches(variables: Mapping[str, program.Variable]) -> list[list[str]]:
    """*variables* in [`_variable_order`][], cut before each one whose ``where`` names a variable of the batch it would join.

    A ``where`` that names a variable reads where that variable is placed,
    so the variables of one batch build at once and the next batch reads them.
    """
    batches: list[list[str]] = [[]]
    for name in _variable_order(variables):
        where = variables[name].where
        if where is not None and where.names_read & set(batches[-1]):
            batches.append([])
        batches[-1].append(name)
    return [batch for batch in batches if batch]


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

    Those are the coefficients [`_collapsed_share`][] drops after the collect. A null and
    a NaN are not zero, so the refusals that read them still see them, and an
    infinite coefficient times a zero is a NaN already. A constraint's rows come
    from its index, not its terms, so a row whose every term is zero is still built.
    """
    return terms.filter(pl.col(COEFF).ne_missing(0.0))


def _magnitude_facts(columns: tuple[str, ...]) -> list[pl.Expr]:
    """The four extremes [`_magnitudes`][] reads, per column.

    Expressions rather than a query, so they ride on whichever collect reads the table.
    """
    asked: list[pl.Expr] = []
    for i, column in enumerate(columns):
        value = pl.col(column)
        finite, up, down = value.is_finite(), value > 0, value < 0
        asked += [
            value.filter(finite & up).min().alias(f'#low+{i}'),
            value.filter(finite & up).max().alias(f'#high+{i}'),
            value.filter(finite & down).max().alias(f'#low-{i}'),
            value.filter(finite & down).min().alias(f'#high-{i}'),
        ]
    return asked


def _magnitudes(facts: Mapping[str, float | None]) -> tuple[float, float] | None:
    """The smallest and largest magnitude among the facts [`_magnitude_facts`][] asks for, or ``None`` where none has one.

    Zero and infinity are dropped, as in the ``Bound`` and ``RHS`` lines a solver prints.
    """
    lows = [abs(bound) for name, bound in facts.items() if name.startswith('#low') and bound is not None]
    highs = [abs(bound) for name, bound in facts.items() if name.startswith('#high') and bound is not None]
    return (min(lows), max(highs)) if lows else None


def _coefficient_facts() -> list[pl.Expr]:
    """What a share's coefficients say in whatever order its rows run.

    ``#null`` and ``#non_finite``, the undefined coefficients
    [`refuse_undefined_coefficients`][specsolve._engine.coverage.refuse_undefined_coefficients]
    counts; ``#zero``, whether a coefficient is exactly zero; and
    [`_magnitude_facts`][] of them.
    """
    coeff = pl.col(COEFF)
    return [
        coeff.null_count().alias('#null'),
        coeff.is_finite().not_().sum().alias('#non_finite'),
        coeff.eq(0).any().alias('#zero'),
        *_magnitude_facts((COEFF,)),
    ]


def _share_facts(
    share: pl.LazyFrame, keys: tuple[str, ...], *, in_order: bool = False, distinct: bool = False
) -> pl.LazyFrame:
    """One row read off *share* in one collect: what [`_collapsed_share`][] and the coverage check decide on.

    [`_coefficient_facts`][], and the order of its rows: ``#ordered``,
    whether they run in key order; ``#repeated``, whether two neighbours
    share every key; and ``#max <key>``, each key's largest value. A share
    placed *in_order*, or one whose keys are *distinct*, is taken at its word
    and not read for it.
    """
    return share.select(
        *_coefficient_facts(),
        (pl.lit(True) if in_order else _in_key_order(keys).all()).alias('#ordered'),
        (pl.lit(False) if distinct else _tied(keys).any()).alias('#repeated'),
        *(pl.col(k).max().alias(f'#max {k}') for k in keys),
    )


def _collapsed_share(
    share: pl.DataFrame,
    facts: Mapping[str, float],
    keys: tuple[str, ...],
    *,
    space: int | None = None,
) -> Collects[tuple[pl.DataFrame, tuple[float, float] | None]]:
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
    coeff = pl.col(COEFF)
    if space is not None:
        assert len(keys) == 1, 'an unordered probe counts one contiguous integer key'
        repeated = _repeats_an_index(share.get_column(keys[0]), space)
    else:
        if not facts['#ordered']:
            ordered = _sorted_query(share.lazy(), keys, [int(facts[f'#max {k}']) for k in keys])
            share = yield from ask(ordered)
            facts = (yield from ask(_share_facts(share.lazy(), keys))).row(0, named=True)
        repeated = facts['#repeated']
    if not repeated:
        if facts['#zero']:
            share = yield from ask(share.lazy().filter(coeff != 0))
        return share, _magnitudes(facts)
    if space is None:
        share = _summed_in_order(share, keys).filter(coeff != 0)
    else:
        summed = share.lazy().filter(coeff != 0).group_by(*keys).agg(coeff.sum())
        share = yield from ask(summed.filter(coeff != 0))
    facts = (yield from ask(share.lazy().select(_magnitude_facts((COEFF,))))).row(0, named=True)
    return share, _magnitudes(facts)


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
