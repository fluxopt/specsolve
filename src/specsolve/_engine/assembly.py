"""One build: every entry into its share of the sink tables, and the checks that the data is there where it is read.

[`build`][] is the whole of it, and [`spliced_model`][] is an update that
keeps a build's indices. The variable and constraint index tables fill during
a build, because an entry built later reads what earlier ones produced.

Elsewhere a missing row of a ``missing: 0`` parameter reads as a zero
coefficient. A divisor and a constant term have no such reading, so each is
asked at the last moment the gap is still visible:

=============================  ===================================  ==========================================
position                       the gap looks like                   asked
=============================  ===================================  ==========================================
a divisor under a linear term  a null coefficient in the share      before the terminal aggregate reads it as 0
a divisor under a constant     a null value in the term             before the term is summed away
a constant term the row sees   a null after the join onto the rows  on the rows pass itself
=============================  ===================================  ==========================================

A coefficient that is not finite, from a divisor that is zero or a value that
is infinite, has no reading either. It is asked at the same two moments.
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, get_args

import numpy as np
import polars as pl
from mathspec import program

from specsolve import _sinks as sinks
from specsolve._answer.result import Diagnostics
from specsolve._attached import Positions
from specsolve._collect import collected, collected_all, collected_groups, in_memory
from specsolve._engine import conditions
from specsolve._engine.attaching import is_empty, specialized_on
from specsolve._engine.queries import QueryBuilder
from specsolve._engine.scope import Scope, join_on, missing_value
from specsolve._engine.terms import ExpressionTerms, Term, constant_scalar, presences_of
from specsolve._messages import non_finite_message, sparse_divisor_message, uncovered_constant_message
from specsolve._names import COEFF, COL, COL_2, COL_L, COL_R, CONSTANT, ROW
from specsolve._sinks.tables import SENSE
from specsolve.errors import DataError

if TYPE_CHECKING:
    from collections.abc import Callable, Collection, Mapping, Sequence

    from mathspec.program import Program
    from polars._typing import PolarsDataType

    from specsolve._attached import AttachedSources
    from specsolve._clock import Lap, Step
    from specsolve._engine.conditions import Placement
    from specsolve._sinks.tables import Ints


#: The most columns or rows a model may reach for its build to collect in memory.
IN_MEMORY_REACH = 250_000

#: The columns of each table a sink reads.
_SCHEMAS = {
    'cols': ('lb', 'ub', 'vtype'),
    'obj': (COL, COEFF),
    'quad': (COL_L, COL_R, COEFF),
    'rows': (ROW, 'sense', 'constant'),
    'matrix': (ROW, COL, COEFF),
    'qmatrix': (ROW, COL_L, COL_R, COEFF),
    'sos': ('set', 'type', COL, 'weight'),
}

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

        def per_name(kind: str, measured: Mapping[str, object], **columns: PolarsDataType) -> pl.DataFrame:
            values = [v if isinstance(v, tuple) else (v,) for v in measured.values()]
            table = {kind: list(measured), **{c: [v[i] for v in values] for i, c in enumerate(columns)}}
            return pl.DataFrame(table, schema={kind: pl.String, **columns})

        ranges = {'smallest': pl.Float64, 'largest': pl.Float64}
        return Diagnostics(
            omissions=per_name('constraint', self.omitted, rows_not_built=pl.UInt32),
            coefficient_range=per_name('constraint', self.coefficients, **ranges),
            bound_range=per_name('variable', self.bounds, **ranges),
            constant_range=per_name('constraint', self.constant, **ranges),
            sparse_parameters=per_name(
                'parameter',
                {name: (reach, rows, reach - rows) for name, (reach, rows) in self.sparse.items()},
                coordinates=pl.UInt64,
                rows=pl.UInt64,
                missing=pl.UInt64,
            ),
            objective_range=self.objective_range,
        )


@dataclass(frozen=True)
class BuiltModel:
    """One build's product: the sink tables, and what reads a solve of them back."""

    attached: AttachedSources
    #: One placement per entry ([`Placement`][specsolve._engine.conditions.Placement]),
    #: in build order, one map per index space: a variable and a constraint may share a name.
    variables: dict[str, Placement]
    constraints: dict[str, Placement]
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
        """Start a build of the program *attached* holds.

        The builder holds in memory the named expressions the program reads
        more than once, counted over every entry and nested reads included.
        """
        self.program = attached.program
        self.lap = lap
        self.attached = attached
        self.measured = measured
        self.variables: dict[str, Placement] = {}
        self.constraints: dict[str, Placement] = {}
        self.scope = Scope(self.program, attached, self.variables)
        reads = Counter(n.name for n in program.walk(*self.program.roots) if isinstance(n, program.ExpressionReference))
        shared = frozenset(name for name, count in reads.items() if count > 1)
        self.builder = QueryBuilder(self.scope, builds=True, shared=shared)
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
        ``(row, col)`` order, as ``SinkTables`` promises its sinks. A build
        whose [`_reach`][] is at most [`IN_MEMORY_REACH`][] collects
        [`in_memory`][].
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
                (_stack([], 'obj'), _stack([], 'quad'), 0.0)
                if o is None
                else self._timed('objective', None, self._build_objective, o)
            )

        stacked = conditions.in_position_order(_stack([m for _, m, _ in built if m is not None], 'matrix'), ROW)
        matrix_starts = _row_starts(stacked, self.n_rows)
        matrix = stacked.select(COL, COEFF).rechunk()
        self.lap('build', 'matrix', None)
        self.measured.columns = self.n_cols
        self.measured.rows = self.n_rows
        self.measured.nonzeros = matrix.height
        qmatrix = _stack([q for _, _, q in built if q is not None], 'qmatrix')
        tables = sinks.SinkTables(
            cols=_stack(cols, 'cols'),
            obj=obj,
            quad=quad,
            qmatrix=conditions.in_position_order(qmatrix, ROW),
            rows=conditions.in_position_order(_stack([r for r, _, _ in built], 'rows'), ROW),
            matrix=matrix,
            sos=_stack(sets, 'sos'),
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
                placement = self.variables[name]
                if placement.height:
                    share = self._timed('variable', name, self._bounds, name, self.program.variables[name], placement)
                    cols = pl.concat(
                        [cols.slice(0, placement.start), share, cols.slice(placement.start + placement.height)]
                    )
            for name in _entries_reading(
                self.program.constraints, changed, lambda c: program.parameters_of(c.lhs, c.rhs)
            ):
                if self.constraints[name].height:
                    rows, matrix, starts = self._timed(
                        'constraint', name, self._spliced_constraint, rows, matrix, starts, name, changed
                    )
            o = self.program.objective
            if o is not None and program.parameters_of(o.expression) & set(changed):
                obj, quad, constant = self._timed('objective', None, self._build_objective, o)

        measured = self.measured
        measured.nonzeros = matrix.height
        for ranges, entries in (
            (measured.bounds, self.variables),
            (measured.coefficients, self.constraints),
            (measured.constant, self.constraints),
        ):
            in_order = {name: ranges[name] for name in entries if name in ranges}
            ranges.clear()
            ranges.update(in_order)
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

    def _spliced_constraint(
        self, rows: pl.DataFrame, matrix: pl.DataFrame, starts: Ints, name: str, changed: Collection[str]
    ) -> tuple[pl.DataFrame, pl.DataFrame, Ints]:
        """*rows*, *matrix* and its row *starts* with the share of constraint *name* read again.

        Its coefficients are read again only where *changed* scales a variable
        in it. *share* replaces the CSR rows ``[lo, hi)``, every row of them
        in ``(ROW, COL)`` order: a coefficient that falls to zero leaves the
        matrix, so the rows after *hi* move by the difference.
        """
        placement, c = self.constraints[name], self.program.constraints[name]
        terms = self._lhs_minus_rhs(name, c)
        scaled = _coefficient_parameters(c) & set(changed)
        affected = ExpressionTerms((terms.linear if scaled else ()) + terms.constant)
        share, coefficients, _ = self._constant_and_coefficients(name, c, placement, affected)
        lo, hi = placement.start, placement.start + placement.height
        at = rows.get_column(ROW)
        first_row, last_row = at.search_sorted(lo, 'left'), at.search_sorted(hi, 'left')
        rows = pl.concat([rows.slice(0, first_row), share, rows.slice(last_row)])
        if coefficients is not None:
            first, last = int(starts[lo]), int(starts[hi])
            matrix = pl.concat([matrix.slice(0, first), coefficients.select(COL, COEFF), matrix.slice(last)]).rechunk()
            owned = _row_starts(coefficients.with_columns(pl.col(ROW) - lo), hi - lo) + first
            starts = np.concatenate([starts[:lo], owned, starts[hi + 1 :] + (int(owned[-1]) - last)])
        return rows, matrix, starts

    def _timed[**P, R](
        self, step: Step, entry: str | None, build: Callable[P, R], *args: P.args, **kwargs: P.kwargs
    ) -> R:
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

        An entry built later finds the variable's placement, and the next free
        column moves past it. The share leaves in index order: ``cols`` carries
        no ``COL``, so a row's position is its solver column index.
        """
        if is_empty(v, self.attached):
            index = self._empty_table(v.dims, COL)
        else:
            index = conditions.table(self.scope, v.dims, v.where, COL, self.n_cols)
        placement = conditions.placement(self.scope, ('variable', name), v.dims, v.where, index, self.n_cols)
        self.variables[name] = placement
        self.n_cols += placement.height
        return self._bounds(name, v, placement)

    def _bounds(self, name: str, v: program.Variable, placement: Placement) -> pl.DataFrame:
        """Variable *name*'s share of ``cols``, one row per column of *placement*: its bounds read off the data attached now, and its domain.

        The bounds are collected in memory: they are parameters looked up onto
        column indices already in memory, and polars 2.0's streaming engine
        runs that ordered join 4.6 to 5.5 times slower than its in-memory one
        on the nodal benchmark at sizes m and l (#1857). HiGHS answers a
        fractional bound on an integer column as optimal with no feasible
        values, so an integer column's bound is the nearest whole number
        within 1e-6, HiGHS's default ``mip_feasibility_tolerance``, and
        otherwise its rounding into the range.
        """
        if not placement.height:
            return _stack([], 'cols')
        lb, ub = pl.col('lb').cast(pl.Float64), pl.col('ub').cast(pl.Float64)
        if v.domain != 'continuous':
            lb, ub = (
                pl.when((bound - bound.round()).abs() <= 1e-6).then(bound.round()).otherwise(inward)
                for bound, inward in ((lb, lb.ceil()), (ub, ub.floor()))
            )
        with in_memory():
            bounds = self.builder.bounds(placement.table, name, v).select(COL, lb.alias('lb'), ub.alias('ub'))
            bounded = conditions.in_position_order(bounds.pipe(collected), COL)
        facts = bounded.select(_magnitude_facts(('lb', 'ub'))).row(0, named=True)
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

    def _build_constraint(
        self, name: str, c: program.Constraint
    ) -> tuple[pl.DataFrame, pl.DataFrame | None, pl.DataFrame | None]:
        """One constraint's ``rows``, its share of the matrix and its quadratic share: its rows found and placed, then their constants and coefficients read off the data.

        Every row absence leaves is built, a row with no variable term too:
        ``0 >= 10`` is infeasible. A constraint that holds no row has no query
        built for its terms: they could only narrow its rows further, and each
        query planned costs a fixed time such an entry never earns back. One
        without a ``where`` is indexed only once its terms' presences are
        known, so a sparse absence never meets the full product of its
        dimensions; the rows they take are counted as omitted.
        """
        if is_empty(c, self.attached):
            admitted = 0
        elif c.where is None:
            admitted = self.attached.product_size(c.dims)
        else:
            admitted = conditions.admitted(self.scope, c.dims, c.where).height
        terms = self._lhs_minus_rhs(name, c) if admitted else None
        if terms is None:
            index = self._empty_table(c.dims, ROW)
        else:
            presences = presences_of(terms.every)
            index = conditions.table(self.scope, c.dims, c.where, ROW, self.n_rows, presences)
            if presences and (omitted := admitted - index.height):
                self.measured.omitted[name] = self.measured.omitted.get(name, 0) + omitted
        placement = conditions.placement(self.scope, ('constraint', name), c.dims, c.where, index, self.n_rows)
        self.constraints[name] = placement
        self.n_rows += placement.height
        if terms is None:
            return _stack([], 'rows'), None, None
        return self._constant_and_coefficients(name, c, placement, terms)

    def _empty_table(self, dims: tuple[str, ...], index: str) -> pl.DataFrame:
        """What an empty entry gets in place of its index table: its columns, no rows.

        One per dimensions and index column, shared, since building it is most
        of what such an entry costs.
        """
        if (dims, index) not in self._empty_tables:
            self._empty_tables[dims, index] = conditions.nothing(self.attached, dims, index)
        return self._empty_tables[dims, index]

    def _lhs_minus_rhs(self, name: str, c: program.Constraint) -> ExpressionTerms:
        """*c* as the terms of ``lhs - rhs``, which its sense compares with zero."""
        admits = declares_quadratic(c)
        lhs = self.builder.expression(c.lhs, f"constraint '{name}' lhs", admits_quadratic=admits)
        rhs = self.builder.expression(c.rhs, f"constraint '{name}' rhs", admits_quadratic=admits)
        return lhs - rhs

    def _constant_and_coefficients(
        self, name: str, c: program.Constraint, placement: Placement, terms: ExpressionTerms
    ) -> tuple[pl.DataFrame, pl.DataFrame | None, pl.DataFrame | None]:
        """Constraint *name*'s ``rows``, its share of the matrix and its quadratic share, read off the data attached now.

        *terms* are those of ``lhs - rhs`` ([`_lhs_minus_rhs`][]), and a share
        is read only for the kinds handed over: an update that leaves the
        coefficients alone hands over no linear term. The queries are planned,
        gathered into one collect, then checked, before an aggregate can hide a
        gap. A constant term is asked of only where the entry builds a row; one
        that lost the row's dimensions to a reduction is asked whole. The rows
        leave in row order, which the joins of the constant do not keep:
        sorted here, one entry at a time, the stack of every entry's rows
        needs no sort. A constraint built at every coordinate whose one linear
        term is a variable or a sum of one computes its coefficients
        ([`_computed_coefficients`][]) and asks for none. Quadratic pairs are
        ordered by column index, one row per unordered pair. Both shares are
        ``None`` for a constraint handed neither a linear nor a quadratic term.

        Raises:
            DataError: A divisor without a value where the model divided, a
                coefficient or constant that is not finite, or a constant term
                with no value at a row it is owed.
        """
        linear, quadratic = terms.linear, terms.quadratic
        subject = f"constraint '{name}'"
        divisors = divisor_parameters(c.lhs, c.rhs)
        built_rows = [
            p.table.join(placement.table.select(*p.dims), on=list(p.dims), how='semi')
            if p.dims
            else p.table.join(placement.table.select(ROW).head(1), how='cross')
            for p in terms.constant
        ]
        rows_query, gaps = constant_query(self.scope, placement.table, terms.constant, c)
        computed = (
            self._computed_coefficients(c, placement.start, linear[0]) if placement.dense and len(linear) == 1 else None
        )
        quadratic_query = (
            pl.concat(
                self._placed(placement, p).select(ROW, *_ordered_pair(), pl.col(COEFF).cast(pl.Float64))
                for p in quadratic
            )
            if quadratic
            else None
        )
        queries = (
            ((ROW, COL), None if computed is not None else self._linear_query(placement, linear)),
            ((ROW, COL_L, COL_R), quadratic_query),
        )
        asked = {keys: query for keys, query in queries if query is not None}
        constants, (built,), stacked = collected_groups(
            undefined_constant_counts(built_rows, divisors), [rows_query], asked.values()
        )
        refuse_undefined(constants, divisors, subject)
        if gaps:
            owed = [parameters for column, parameters in gaps.items() if built.get_column(column).any()]
            if owed:
                uncovered = int(built.select(pl.any_horizontal(list(gaps)).sum()).item())
                names = ', '.join(sorted(frozenset[str]().union(*owed)))
                raise DataError(uncovered_constant_message(names, uncovered, subject))
            built = built.drop(list(gaps))
        rows = conditions.in_position_order(built, ROW)
        (constant_facts,), facts_tables = collected_groups(
            [rows.lazy().select(_magnitude_facts(('constant',)))],
            [_share_facts(share.lazy(), keys) for keys, share in zip(asked, stacked, strict=True)],
        )
        _record(self.measured.constant, name, _magnitudes(constant_facts.row(0, named=True)))
        if not linear and not quadratic:
            return rows, None, None
        collapsed = {}
        for keys, share, facts_table in zip(asked, stacked, facts_tables, strict=True):
            refuse_undefined([facts_table], divisors, subject)
            collapsed[keys] = _collapsed_share(share, facts_table.row(0, named=True), keys)
        matrix, magnitudes = collapsed.get((ROW, COL), (_stack([], 'matrix'), None))
        if computed is not None:
            matrix, magnitudes = computed, (1.0, 1.0)
        _record(self.measured.coefficients, name, magnitudes)
        return rows, matrix, collapsed[ROW, COL_L, COL_R][0] if quadratic else None

    def _linear_query(self, placement: Placement, linear: Sequence[Term]) -> pl.LazyFrame | None:
        """*linear* placed on the rows *placement* indexes as ``(row, col, coeff)``, stacked; ``None`` without a term.

        The stack is sorted in its query, on one integer ordered as
        ``(row, col)`` is while the row and column counts multiply under 2^63,
        so its facts find it in order and it is not asked for again.
        """
        if not linear:
            return None
        tables = [
            self._placed(placement, p).select(
                ROW, pl.col(COL).cast(_DTYPES[COL]).alias(COL), pl.col(COEFF).cast(pl.Float64)
            )
            for p in linear
        ]
        return pl.concat(tables).sort(pl.col(ROW) * self.n_cols + pl.col(COL).cast(pl.Int64))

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

    def _placed(self, placement: Placement, p: Term) -> pl.LazyFrame:
        """*p*'s nonzero coefficients beside the row of *placement* each lands on.

        A term over every dimension of a dense constraint computes its row
        from its own coordinate: the row-major position, which is how
        [`table`][specsolve._engine.conditions.table] numbers a product.
        [`tidy_sources`][specsolve._sources.tidy_sources] admits no label
        outside its dimension, so every coordinate the term carries is a row
        of the constraint, as a join would find. Any other term joins the
        index table: one over fewer dimensions is on every row that shares
        its coordinate.
        """
        terms = _without_zeros(p.table)
        if placement.dense and set(p.dims) == set(placement.dims):
            position = self.attached.positions(placement.dims).of(self.scope.position_of)
            return terms.with_columns((pl.lit(placement.start, dtype=pl.Int64) + position).alias(ROW))
        return join_on(placement.table, terms, p.dims, 'inner')

    def _build_objective(self, o: program.Objective) -> tuple[pl.DataFrame, pl.DataFrame, float]:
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
        divisors = divisor_parameters(o.expression)
        counted = undefined_constant_counts([p.table for p in terms.constant], divisors)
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
        constants, totals, stacked = collected_groups(counted, sums, asked.values())
        refuse_undefined(constants, divisors, 'objective')
        constant = sum((total.item() or 0.0 for total in totals), 0.0)
        facts_tables = collected_all(
            share.lazy().select(_coefficient_facts()) if keys == (COL,) else _share_facts(share.lazy(), keys)
            for keys, share in zip(asked, stacked, strict=True)
        )
        collapsed = {}
        for keys, share, facts_table in zip(asked, stacked, facts_tables, strict=True):
            refuse_undefined([facts_table], divisors, 'objective')
            space = self.n_cols if keys == (COL,) else None
            collapsed[keys] = _collapsed_share(share, facts_table.row(0, named=True), keys, space=space)
        linear, self.measured.objective_range = collapsed.get((COL,), (_stack([], 'obj'), None))
        quad, _ = collapsed.get((COL_L, COL_R), (_stack([], 'quad'), None))
        return linear, quad, constant


def sparse_parameters(attached: AttachedSources) -> dict[str, tuple[int, int]]:
    """Which parameters are attached sparse, and by how much: ``name -> (coordinates, rows)``.

    [`tidy_sources`][specsolve._sources.tidy_sources] refuses duplicates and strangers, so a parameter's height is the
    number of coordinates it covers.
    """
    return {
        name: (attached.product_size(p.dims), attached.parameter_rows[name])
        for name, p in attached.program.parameters.items()
        if p.dims and not attached.is_dense(name)
    }


def numbers_only(
    compiled: Program,
    built: BuiltModel,
    measured: Measured,
    attached: AttachedSources,
    changed: Collection[str],
) -> bool:
    """Whether *changed* changes only numbers [`spliced_model`][] can read again, so *built* keeps its indices.

    Every name must be a parameter that no build reads for which columns, rows
    or coefficients exist, nor for a quadratic row, nor one *compiled* is
    [`specialized_on`][], attached now at exactly the coordinates *built*
    attached it at. Those a ``where`` reads, or a ``cases`` region's
    condition, or a shift or a window as its amount, decide which coordinates
    exist; a coefficient of a quadratic constraint is part of a row a sink
    takes whole. Every other use is a bound, a constant, a linear coefficient
    or the objective, which [`spliced_model`][] reads again. Both are asked of
    *compiled*, the program as written: *built* keeps the program the data
    specialized, which no longer names a condition the old data settled. A
    constraint it feeds must have built every row it indexed: its checks ran
    on rows the stored table no longer holds once a row is dropped.
    [`tidy_sources`][specsolve._sources.tidy_sources] refuses a repeated
    coordinate, so equal heights and nothing new is the same set.
    """
    structural: set[str] = set(specialized_on(compiled))
    for entry in (*compiled.variables.values(), *compiled.constraints.values()):
        if entry.where is not None:
            structural |= entry.where.names_read
    for c in compiled.constraints.values():
        if declares_quadratic(c):
            structural |= _coefficient_parameters(c)
        for node in program.walk(c.lhs, c.rhs):
            if isinstance(node, program.Cases):
                structural.update(*(region.when.names_read for region in node.regions))
            elif isinstance(node, (program.Translate, program.WindowSum)):
                amount = node.offset if isinstance(node, program.Translate) else node.width
                if isinstance(amount, str):
                    structural.add(amount)
    specialized = built.program
    if not set(changed) <= set(specialized.parameters) or set(changed) & structural:
        return False
    reading = _entries_reading(specialized.constraints, changed, lambda c: program.parameters_of(c.lhs, c.rhs))
    if any(name in measured.omitted for name in reading):
        return False

    def same_coordinates(name: str) -> bool:
        dims = specialized.parameters[name].dims
        if built.attached.parameter_rows[name] != attached.parameter_rows[name]:
            return False
        if not dims:
            return True
        before = built.attached.parameters[name].select(*dims)
        new = attached.parameters[name].select(*dims).join(before, on=list(dims), how='anti')
        return new.select(pl.len()).pipe(collected).item() == 0

    return all(same_coordinates(name) for name in changed)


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


def declares_quadratic(c: program.Constraint) -> bool:
    """Whether constraint *c* multiplies two variable-carrying operands, either side."""
    return program.is_quadratic(c.lhs) or program.is_quadratic(c.rhs)


def divisor_parameters(*expressions: program.Expression) -> frozenset[str]:
    """The parameters read under a divisor anywhere in *expressions*."""
    return program.parameters_of(*(n.divisor for n in program.walk(*expressions) if isinstance(n, program.Divide)))


def undefined_constant_counts(tables: Sequence[pl.LazyFrame], divisors: Collection[str]) -> list[pl.LazyFrame]:
    """The ``#null`` and ``#non_finite`` count of each of *tables*, constant terms, for [`refuse_undefined`][]; none where nothing divides.

    A null value in a constant term means a divisor had no value where the
    model divided. The counts are read before the term is summed, which reads
    a null as zero.
    """
    if not divisors:
        return []
    value = pl.col(CONSTANT)
    return [
        table.select(
            value.null_count().alias('#null'), value.cast(pl.Float64).is_finite().not_().sum().alias('#non_finite')
        )
        for table in tables
    ]


def refuse_undefined(
    counts: Sequence[pl.DataFrame],
    divisors: Collection[str],
    subject: str,
    message: Callable[[str, int], str] = sparse_divisor_message,
) -> None:
    """Refuse the nulls *counts* hold, each a quotient by one of *divisors* with no value, then the values not finite.

    *counts* are tables of one row that carry ``#null`` and ``#non_finite``,
    such as [`undefined_constant_counts`][] gives and a share's facts hold,
    counted before repeated keys are summed. *message* words a null for the
    position.

    Raises:
        DataError: Naming *divisors* and the count of undefined values.
    """
    undefined = sum(int(count.item(0, '#null')) for count in counts)
    non_finite = sum(int(count.item(0, '#non_finite')) for count in counts)
    names = ', '.join(sorted(divisors))
    if undefined:
        raise DataError(f'{subject}: {message(names, undefined)}')
    if non_finite:
        raise DataError(f'{subject}: {non_finite_message(names, non_finite)}')


def constant_query(
    scope: Scope,
    rows: pl.LazyFrame,
    terms: Sequence[Term],
    c: program.Constraint,
) -> tuple[pl.LazyFrame, dict[str, frozenset[str]]]:
    """One constraint's rows as ``(row, sense, constant)``, and a gap column per constant term that is owed its rows.

    *terms* are the constant terms of ``lhs - rhs``, so the constraint's
    constant is their sum, negated. A coordinate a term has no row for
    contributes zero, and the coverage check rides on the same collect. Only a
    term with a parameter under it is owed: one whose parameters all stand
    beside a variable is a coefficient, and its zero is not a bound. A term
    with a parameter that declares a ``missing:`` value is not owed either: a
    missing row of it is that value. A term built under a ``cases:`` region is
    owed only inside it. A gap a reduction summed away leaves the sum one term
    fewer, as it is for a ``missing: 0`` row anywhere inside a sum.

    Returns:
        The query, and each gap column with the parameters it is owed.
    """
    accumulated = pl.lit(0.0, dtype=pl.Float64)
    gaps: dict[str, frozenset[str]] = {}
    for i, p in enumerate(terms):
        column = f'__const {i}__'
        rows = join_on(rows, constant_scalar(p).rename({CONSTANT: column}), p.dims, 'left')
        accumulated = accumulated - pl.col(column).fill_null(0.0)
        if not p.parameters or any(missing_value(scope.program, name) is not None for name in p.parameters):
            continue
        gap = pl.col(column).is_null()
        if p.region is not None:
            inside = f'__inside {i}__'
            claimed = conditions.narrowed(scope, c.dims, p.region).select(*c.dims)
            rows = join_on(rows, claimed.with_columns(pl.lit(True).alias(inside)), c.dims, 'left')
            gap = gap & pl.col(inside).fill_null(False)
        rows = rows.with_columns(gap.alias(f'__gap {i}__'))
        gaps[f'__gap {i}__'] = p.parameters
    built = rows.select(
        ROW,
        pl.lit(c.sense, dtype=SENSE).alias('sense'),
        accumulated.cast(pl.Float64).alias('constant'),
        *gaps,
    )
    return built, gaps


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


def _entries_reading[D](
    entries: Mapping[str, D], changed: Collection[str], reads: Callable[[D], frozenset[str]]
) -> list[str]:
    """The names of *entries* that *reads* says read a name in *changed*, in the order they are written."""
    return [name for name, d in entries.items() if reads(d) & set(changed)]


def _record(ranges: dict[str, tuple[float, float]], name: str, magnitudes: tuple[float, float] | None) -> None:
    """Keep *magnitudes* under *name* as its magnitude range, and no range where *magnitudes* is ``None``."""
    ranges.pop(name, None)
    if magnitudes is not None:
        ranges[name] = magnitudes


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


def _ordered_pair() -> tuple[pl.Expr, pl.Expr]:
    """A quadratic pair canonicalised by column index, so ``x·y`` and ``y·x`` land in one row."""
    return (
        pl.min_horizontal(COL, COL_2).cast(_DTYPES[COL_L]).alias(COL_L),
        pl.max_horizontal(COL, COL_2).cast(_DTYPES[COL_R]).alias(COL_R),
    )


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
    [`refuse_undefined`][] counts; ``#zero``, whether a coefficient is exactly
    zero; and [`_magnitude_facts`][] of them.
    """
    coeff = pl.col(COEFF)
    return [
        coeff.null_count().alias('#null'),
        coeff.is_finite().not_().sum().alias('#non_finite'),
        coeff.eq(0).any().alias('#zero'),
        *_magnitude_facts((COEFF,)),
    ]


def _share_facts(share: pl.LazyFrame, keys: tuple[str, ...]) -> pl.LazyFrame:
    """One row read off *share* in one collect: what [`_collapsed_share`][] and the coverage check decide on.

    [`_coefficient_facts`][], and the order of its rows: ``#ordered``,
    whether they run in key order; ``#repeated``, whether two neighbours
    share every key; and ``#max <key>``, each key's largest value.
    """
    return share.select(
        *_coefficient_facts(),
        _in_key_order(keys).all().alias('#ordered'),
        _tied(keys).any().alias('#repeated'),
        *(pl.col(k).max().alias(f'#max {k}') for k in keys),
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
    alone where *space* is given. An unordered share is sorted and read
    again. A repeat, once in order, sits beside its first, so each run of tied
    keys is summed off neighbouring rows: a group-by would hash them apart and
    hand them back in no order, for a second sort to undo. A zero alone is
    filtered out; a cancelling pair becomes a zero only at the sum, so the
    zeros are dropped again there. Given *space*, the count of contiguous
    indices its one key ranges over, the share needs no order: a repeat is
    probed over that space rather than found by sorting.

    Returns:
        The collapsed share and the magnitude range of its coefficients.
    """
    coeff = pl.col(COEFF)
    if space is not None:
        assert len(keys) == 1, 'an unordered probe counts one contiguous integer key'
        seen = np.zeros(space, dtype=bool)
        seen[share.get_column(keys[0]).to_numpy()] = True
        repeated = int(np.count_nonzero(seen)) != share.height
    else:
        if not facts['#ordered']:
            share = collected(_sorted_query(share.lazy(), keys, [int(facts[f'#max {k}']) for k in keys]))
            facts = collected(_share_facts(share.lazy(), keys)).row(0, named=True)
        repeated = facts['#repeated']
    if not repeated:
        if facts['#zero']:
            share = collected(share.lazy().filter(coeff != 0))
        return share, _magnitudes(facts)
    if space is None:
        starts = share.select(_tied(keys).not_().fill_null(value=True)).to_series()
        sums = np.add.reduceat(share.get_column(COEFF).to_numpy(), starts.arg_true().to_numpy())
        share = share.select(*keys).filter(starts).with_columns(pl.Series(COEFF, sums, dtype=pl.Float64))
        share = share.filter(coeff != 0)
    else:
        summed = share.lazy().filter(coeff != 0).group_by(*keys).agg(coeff.sum())
        share = collected(summed.filter(coeff != 0))
    facts = collected(share.lazy().select(_magnitude_facts((COEFF,)))).row(0, named=True)
    return share, _magnitudes(facts)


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


def _row_starts(ordered: pl.DataFrame, row_count: int) -> Ints:
    """Each row's first coefficient in the row-ordered *ordered* — CSR's own index.

    *ordered* must ascend in ``ROW``: a row in two runs silently gets wrong
    spans. The search runs on one chunk, since polars searches a column of
    several chunks one chunk at a time.
    """
    rows = ordered.get_column(ROW).cast(pl.Int64).rechunk()
    wanted = pl.int_range(0, row_count + 1, dtype=pl.Int64, eager=True)
    return rows.search_sorted(wanted, side='left').to_numpy().astype(np.int64)


def _stack(tables: list[pl.DataFrame], kind: str) -> pl.DataFrame:
    """Concatenate *tables*, or an empty table of sink table *kind* when there are none."""
    if tables:
        return pl.concat(tables)
    return pl.DataFrame(schema={name: _DTYPES[name] for name in _SCHEMAS[kind]})
