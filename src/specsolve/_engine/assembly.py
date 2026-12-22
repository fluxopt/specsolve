"""One build: every entry into its share of the sink tables, and the checks that the data is there where it is read.

A missing row of a ``missing: 0`` parameter reads as a zero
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
from specsolve._names import InternalColumn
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


@dataclass(frozen=True)
class _ConstraintShare:
    """A constraint's share of the sink tables: its ``rows``, and its parts of the matrix and the quadratic matrix, ``None`` where it has none."""

    rows: pl.DataFrame
    matrix: pl.DataFrame | None
    quadratic: pl.DataFrame | None


@dataclass(frozen=True)
class _ObjectiveShare:
    """The objective's share of the sink tables: its linear part ``(COL, COEFFICIENT)``, quadratic part ``(SMALLER_COL, LARGER_COL, COEFFICIENT)`` and constant."""

    linear: pl.DataFrame
    quadratic: pl.DataFrame
    constant: float

    @classmethod
    def empty(cls) -> _ObjectiveShare:
        """The share of a spec that declares no objective."""
        return cls(_stack([], 'obj'), _stack([], 'quad'), 0.0)


@dataclass(frozen=True)
class _CollapsedShare:
    """A part of a share with its repeats summed and its zeros dropped, and the range of its coefficients' magnitudes."""

    table: pl.DataFrame
    #: ``None`` where it has no coefficient.
    magnitude_range: tuple[float, float] | None


#: The most columns or rows a model may reach for its build to collect in memory.
IN_MEMORY_REACH = 250_000

#: The columns of each table a sink reads.
_SCHEMAS = {
    'cols': (InternalColumn.LB, InternalColumn.UB, InternalColumn.DOMAIN),
    'obj': (InternalColumn.COL, InternalColumn.COEFFICIENT),
    'quad': (InternalColumn.SMALLER_COL, InternalColumn.LARGER_COL, InternalColumn.COEFFICIENT),
    'rows': (InternalColumn.ROW, InternalColumn.SENSE, InternalColumn.CONSTANT),
    'matrix': (InternalColumn.ROW, InternalColumn.COL, InternalColumn.COEFFICIENT),
    'qmatrix': (InternalColumn.ROW, InternalColumn.SMALLER_COL, InternalColumn.LARGER_COL, InternalColumn.COEFFICIENT),
    'sos': (InternalColumn.SOS_SET, InternalColumn.SOS_TYPE, InternalColumn.COL, InternalColumn.SOS_WEIGHT),
}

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
    """What one build measured about itself, written as measured, so a build that raises still reports what it got to.

    It outlives ``close()``, so it holds counts and small tables, never a read
    of the model. A magnitude range is ``(smallest, largest)``, or ``None``
    where an entry has none.
    """

    #: ``name -> (coordinates, rows)`` for each parameter attached short of its product.
    sparse: dict[str, tuple[int, int]] = field(default_factory=dict)
    #: ``name -> rows not built``, because every term they had vanished.
    omitted: dict[str, int] = field(default_factory=dict)
    #: Each constraint's coefficient magnitude range.
    coefficients: dict[str, tuple[float, float] | None] = field(default_factory=dict)
    #: Each variable's bound magnitude range.
    bounds: dict[str, tuple[float, float] | None] = field(default_factory=dict)
    #: Each constraint's constant magnitude range, over the rows built.
    constant: dict[str, tuple[float, float] | None] = field(default_factory=dict)
    objective_range: tuple[float, float] | None = None
    columns: int = 0
    rows: int = 0
    nonzeros: int = 0

    def diagnostics(self) -> Diagnostics:
        """What the build did that the answer does not show, as the tables a caller reads."""

        def per_name(kind: str, measured: Mapping[str, object], **columns: PolarsDataType) -> pl.DataFrame:
            measured = {name: v for name, v in measured.items() if v is not None}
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
    #: Each entry's placement in build order, one map per index space: a variable and a constraint may share a name.
    variables: dict[str, Placement]
    constraints: dict[str, Placement]
    tables: sinks.SinkTables


class Assembly:
    """One build in progress: the mutable half, discarded once [`run`][] or [`splice`][] has frozen it.

    The index tables fill as it goes, because an entry built later reads what
    earlier ones produced.
    """

    def __init__(self, attached: AttachedSources, measured: Measured, lap: Lap) -> None:
        """Start a build of the program *attached* holds, the expressions it reads twice collected into memory.

        *measured* takes the parameters attached short of their product now,
        and what the build measures as it goes; *lap* ends a lap of ``build``
        at each step. It collects in memory where the columns or the rows the
        model would have with no ``where``, whichever is more, stay within
        [`IN_MEMORY_REACH`][].
        """
        measured.sparse = {
            name: (attached.product_size(p.dims), attached.parameter_rows[name])
            for name, p in attached.program.parameters.items()
            if p.dims and not attached.is_dense(name)
        }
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
        self.n_sets = 0
        self._empty_tables = {}
        reach = max(
            sum(attached.product_size(entry.dims) for entry in entries.values())
            for entries in (self.program.variables, self.program.constraints)
        )
        self.collects_in_memory = reach <= IN_MEMORY_REACH

    def run(self, standing: BuiltModel | None = None, measured: Measured | None = None) -> BuiltModel:
        """Build every entry, then freeze what they produced; one that raises returns no model.

        Variables build in [`_variable_order`][]. Quadratic constraints build
        last, so their rows are a contiguous tail a sink takes as a slice. The
        matrix and ``rows`` leave in ``(ROW, COL)`` order, as ``SinkTables`` promises.

        Where *standing* is the build before this one and *measured* what it
        measured, its columns are taken whole when no variable reads anything
        attached anew ([`_columns_unmoved`][]). Beside them, a linear
        constraint that reads nothing attached anew ([`_rows_unmoved`][]) takes
        its rows from it, moved to where it starts now, and the objective too;
        each lap is ``kept``.
        """
        variables = self.program.variables
        unmoved = standing is not None and measured is not None and _columns_unmoved(standing, self.attached)
        with in_memory(self.collects_in_memory):
            if unmoved:
                assert standing is not None and measured is not None, 'unmoved only beside the build it keeps'
                self.variables.update(standing.variables)
                self.n_cols = standing.tables.column_count
                self.measured.bounds = dict(measured.bounds)
                cols = [standing.tables.cols]
                self.lap('build', 'kept', None)
            else:
                cols = [
                    self._timed('variables', name, self._build_variable, name, variables[name])
                    for name in _variable_order(variables)
                ]
            sets = [
                self._timed('sos', name, self._build_sos, s, variables[s.variable])
                for name, s in self.program.sos.items()
            ]
            ordered = sorted(self.program.constraints.items(), key=lambda item: declares_quadratic(item[1]))
            built = [
                self._kept_constraint(standing, measured, name)
                if unmoved
                and standing is not None
                and measured is not None
                and _rows_unmoved(standing, self.attached, name)
                else self._timed('constraints', name, self._build_constraint, name, c)
                for name, c in ordered
            ]
            o = self.program.objective
            if unmoved and _objective_unmoved(standing, self.attached):
                assert standing is not None and measured is not None, 'unmoved only beside the build it keeps'
                tables = standing.tables
                objective = _ObjectiveShare(tables.obj, tables.quad, tables.objective_constant)
                self.measured.objective_range = measured.objective_range
                self.lap('build', 'kept', None)
            else:
                objective = (
                    _ObjectiveShare.empty() if o is None else self._timed('objective', None, self._build_objective, o)
                )

        stacked = _stacked_in_row_order([share.matrix for share in built], 'matrix')
        matrix_starts = _row_starts(stacked, self.n_rows)
        matrix = stacked.select(InternalColumn.COL, InternalColumn.COEFFICIENT).rechunk()
        self.lap('build', 'matrix', None)
        self.measured.columns = self.n_cols
        self.measured.rows = self.n_rows
        self.measured.nonzeros = matrix.height
        tables = sinks.SinkTables(
            cols=_stack(cols, 'cols'),
            obj=objective.linear,
            quad=objective.quadratic,
            qmatrix=_stacked_in_row_order([share.quadratic for share in built], 'qmatrix'),
            rows=_stacked_in_row_order([share.rows for share in built], 'rows'),
            matrix=matrix,
            sos=_stack(sets, 'sos'),
            row_starts=matrix_starts,
            column_count=self.n_cols,
            row_count=self.n_rows,
            objective_sense=None if o is None else o.sense,
            objective_constant=objective.constant,
        )
        model = BuiltModel(self.attached, self.variables, self.constraints, tables)
        self.lap('build', 'sink_tables', None)
        return model

    def splice(self, standing: BuiltModel, changed: Collection[str]) -> BuiltModel:
        """*standing* with every bound, constant, linear coefficient and objective that reads *changed* read again.

        Where [`numbers_only`][] holds, the tables a full build of the data
        gives. The laps are ``splice``, one per entry read again, ``sink_tables``.

        Raises:
            DataError: A value the new data leaves out, as a full build would.
        """
        self.variables.update(standing.variables)
        self.constraints.update(standing.constraints)
        tables = standing.tables
        self.n_cols, self.n_rows = tables.column_count, tables.row_count
        cols, rows, matrix, starts = tables.cols, tables.rows, tables.matrix, tables.row_starts
        objective = _ObjectiveShare(tables.obj, tables.quad, tables.objective_constant)
        with in_memory(self.collects_in_memory):
            self.lap('build', 'splice', None)
            for name, v in self.program.variables.items():
                placement = self.variables[name]
                bounds = program.parameters_of(*(side for side in (v.lower, v.upper) if side is not None))
                if placement.height and bounds & set(changed):
                    share = self._timed('variables', name, self._bounds, name, v, placement)
                    cols = _spliced(cols, placement.start, placement.start + placement.height, share)
            for name, c in self.program.constraints.items():
                if self.constraints[name].height and program.parameters_of(c.lhs, c.rhs) & set(changed):
                    rows, matrix, starts = self._timed(
                        'constraints', name, self._spliced_constraint, rows, matrix, starts, name, changed
                    )
            o = self.program.objective
            if o is not None and program.parameters_of(o.expression) & set(changed):
                objective = self._timed('objective', None, self._build_objective, o)

        self.measured.nonzeros = matrix.height
        spliced = replace(
            tables,
            cols=cols,
            rows=rows,
            matrix=matrix,
            row_starts=starts,
            obj=objective.linear,
            quad=objective.quadratic,
            objective_constant=objective.constant,
        )
        model = BuiltModel(self.attached, self.variables, self.constraints, spliced)
        self.lap('build', 'sink_tables', None)
        return model

    def _kept_constraint(self, standing: BuiltModel, measured: Measured, name: str) -> _ConstraintShare:
        """Constraint *name*'s share of *standing*, moved to start where this build's rows have reached; the lap is ``kept``.

        Only a linear constraint is kept, so the share has no quadratic part.
        """
        was = standing.constraints[name]
        lo, hi, moved = was.start, was.start + was.height, self.n_rows - was.start
        tables = standing.tables
        at = tables.rows.get_column(InternalColumn.ROW)
        first, last = at.search_sorted(lo, 'left'), at.search_sorted(hi, 'left')
        rows = tables.rows.slice(first, last - first)
        matrix = tables.matrix_chunk(lo, hi).select(_SCHEMAS['matrix'])
        row = pl.col(InternalColumn.ROW) + moved
        self.constraints[name] = replace(was, table=was.table.with_columns(row), start=self.n_rows)
        self.n_rows += was.height
        for counts in ('omitted', 'coefficients', 'constant'):
            if name in (earlier := getattr(measured, counts)):
                getattr(self.measured, counts)[name] = earlier[name]
        self.lap('build', 'kept', name)
        return _ConstraintShare(rows.with_columns(row), matrix.with_columns(row), None)

    def _spliced_constraint(
        self, rows: pl.DataFrame, matrix: pl.DataFrame, starts: Ints, name: str, changed: Collection[str]
    ) -> tuple[pl.DataFrame, pl.DataFrame, Ints]:
        """*rows*, *matrix* and its row *starts* with constraint *name*'s share read again, its coefficients where *changed* scales one."""
        placement, c = self.constraints[name], self.program.constraints[name]
        terms = self._lhs_minus_rhs(name, c)
        scaled = _coefficient_parameters(c) & set(changed)
        affected = ExpressionTerms((terms.linear if scaled else ()) + terms.constant)
        read = self._constant_and_coefficients(name, c, placement, affected)
        share, coefficients = read.rows, read.matrix
        lo, hi = placement.start, placement.start + placement.height
        at = rows.get_column(InternalColumn.ROW)
        first_row, last_row = at.search_sorted(lo, 'left'), at.search_sorted(hi, 'left')
        rows = _spliced(rows, first_row, last_row, share)
        if coefficients is not None:
            matrix, starts = _respliced(matrix, starts, lo, hi, coefficients)
        return rows, matrix, starts

    def _timed[**P, R](
        self, step: Step, entry: str | None, build: Callable[P, R], *args: P.args, **kwargs: P.kwargs
    ) -> R:
        """*build* on *args*, then a lap of *step* of *entry*, even if it raises; each entry collects its own share."""
        try:
            return build(*args, **kwargs)
        finally:
            self.lap('build', step, entry)

    def _build_variable(self, name: str, v: program.Variable) -> pl.DataFrame:
        """One variable's share of ``cols``, in index order: ``cols`` carries no ``InternalColumn.COL``, so a row's position is its column."""
        if is_empty(v, self.attached):
            index = self._empty_table(v.dims, InternalColumn.COL)
        else:
            index = conditions.table(self.scope, v.dims, v.where, InternalColumn.COL, self.n_cols)
        placement = conditions.placement(self.scope, ('variable', name), v.dims, v.where, index, self.n_cols)
        self.variables[name] = placement
        self.n_cols += placement.height
        return self._bounds(name, v, placement)

    def _bounds(self, name: str, v: program.Variable, placement: Placement) -> pl.DataFrame:
        """Variable *name*'s share of ``cols``: its bounds read off the data attached now, and its domain.

        Collected in memory: polars 2.0's streaming engine runs that ordered
        join 4.6 to 5.5 times slower on the nodal benchmark at sizes m and l
        (#1857). HiGHS answers a fractional bound on an integer column as
        optimal with no feasible values, so such a bound is the nearest whole
        number within 1e-6, HiGHS's ``mip_feasibility_tolerance``, and
        otherwise rounded into the range.
        """
        if not placement.height:
            return _stack([], 'cols')
        lb, ub = pl.col(InternalColumn.LB).cast(pl.Float64), pl.col(InternalColumn.UB).cast(pl.Float64)
        if v.domain != 'continuous':
            lb, ub = (
                pl.when((bound - bound.round()).abs() <= 1e-6).then(bound.round()).otherwise(inward)
                for bound, inward in ((lb, lb.ceil()), (ub, ub.floor()))
            )
        with in_memory():
            bounds = self.builder.bounds(placement.table, name, v).select(
                InternalColumn.COL, lb.alias(InternalColumn.LB), ub.alias(InternalColumn.UB)
            )
            bounded = conditions.in_position_order(bounds.pipe(collected), InternalColumn.COL)
        self.measured.bounds[name] = _magnitude_range(bounded, InternalColumn.LB, InternalColumn.UB)
        return bounded.select(
            InternalColumn.LB,
            InternalColumn.UB,
            pl.lit(v.domain, dtype=_DTYPES[InternalColumn.DOMAIN]).alias(InternalColumn.DOMAIN),
        )

    def _build_sos(self, s: program.Sos, v: program.Variable) -> pl.DataFrame:
        """One entry's sets as ``(set, type, col, weight)``, grouped by set and ascending in weight.

        A set and a weight are the two halves of a coordinate's row-major
        position, split at ``along``; the sets are numbered contiguously.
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
        """One constraint's ``rows``, its share of the matrix and its quadratic share.

        A row with no variable term is built: ``0 >= 10`` is infeasible. One
        that holds no row plans no query, a fixed cost it never earns back.
        The rows its terms' presences take are counted as omitted.
        """
        if is_empty(c, self.attached):
            admitted = 0
        elif c.where is None:
            admitted = self.attached.product_size(c.dims)
        else:
            admitted = conditions.admitted(self.scope, c.dims, c.where).height
        terms = self._lhs_minus_rhs(name, c) if admitted else None
        if terms is None:
            index = self._empty_table(c.dims, InternalColumn.ROW)
        else:
            presences = presences_of(terms.every)
            index = conditions.table(self.scope, c.dims, c.where, InternalColumn.ROW, self.n_rows, presences)
            if presences and (omitted := admitted - index.height):
                self.measured.omitted[name] = self.measured.omitted.get(name, 0) + omitted
        placement = conditions.placement(self.scope, ('constraint', name), c.dims, c.where, index, self.n_rows)
        self.constraints[name] = placement
        self.n_rows += placement.height
        if terms is None:
            return _ConstraintShare(_stack([], 'rows'), None, None)
        return self._constant_and_coefficients(name, c, placement, terms)

    def _empty_table(self, dims: tuple[str, ...], index: str) -> pl.DataFrame:
        """An empty entry's index table, one shared per dimensions and index: building it is most of such an entry's cost."""
        if (dims, index) not in self._empty_tables:
            schema = (
                {d: self.attached.dimensions[d].labels.dtype for d in dims} if dims else {InternalColumn.UNIT: pl.Int64}
            )
            self._empty_tables[dims, index] = pl.DataFrame(schema=schema | {index: pl.Int64})
        return self._empty_tables[dims, index]

    def _lhs_minus_rhs(self, name: str, c: program.Constraint) -> ExpressionTerms:
        """*c* as the terms of ``lhs - rhs``, which its sense compares with zero."""
        admits = declares_quadratic(c)
        lhs = self.builder.expression(c.lhs, f"constraint '{name}' lhs", admits_quadratic=admits)
        rhs = self.builder.expression(c.rhs, f"constraint '{name}' rhs", admits_quadratic=admits)
        return lhs - rhs

    def _constant_and_coefficients(
        self, name: str, c: program.Constraint, placement: Placement, terms: ExpressionTerms
    ) -> _ConstraintShare:
        """Constraint *name*'s ``rows``, matrix share and quadratic share, read off *terms* of ``lhs - rhs``.

        A share is read only for the kinds of term handed over, so an update
        that leaves the coefficients alone hands over no linear term; both are
        ``None`` without one. The queries are gathered into one collect and
        checked before an aggregate can hide a gap. The rows are sorted here,
        so the stack of every entry's rows needs no sort.

        Raises:
            DataError: A divisor without a value where the model divided, a
                coefficient or constant that is not finite, or a constant term
                with no value at a row it is owed.
        """
        linear, quadratic = terms.linear, terms.quadratic
        subject = f"constraint '{name}'"
        divisors = divisor_parameters(c.lhs, c.rhs)
        counted = undefined_constant_counts(_narrowed_to_rows(placement.table, terms.constant), divisors)
        rows_query, gaps = constant_query(self.scope, placement.table, terms.constant, c)
        computed = self._computed_coefficients(c, placement, linear)
        queries = (
            (
                (InternalColumn.ROW, InternalColumn.COL),
                None if computed is not None else self._linear_query(placement, linear),
            ),
            (
                (InternalColumn.ROW, InternalColumn.SMALLER_COL, InternalColumn.LARGER_COL),
                self._quadratic_query(placement, quadratic),
            ),
        )
        asked = {keys: query for keys, query in queries if query is not None}
        constants, (built,), shares = collected_groups(counted, [rows_query], asked.values())
        refuse_undefined(constants, divisors, subject)
        rows = conditions.in_position_order(_without_gap_columns(built, gaps, subject), InternalColumn.ROW)
        constant_range, *facts = collected_all(
            [
                rows.lazy().select(_magnitude_extremes(InternalColumn.CONSTANT)),
                *(_share_facts(share, keys) for keys, share in zip(asked, shares, strict=True)),
            ]
        )
        self.measured.constant[name] = _read_range(constant_range)
        if not linear and not quadratic:
            return _ConstraintShare(rows, None, None)
        collapsed = {
            keys: _collapsed(share, fact, keys, divisors, subject)
            for keys, share, fact in zip(asked, shares, facts, strict=True)
        }
        coefficients = collapsed.get(
            (InternalColumn.ROW, InternalColumn.COL), _CollapsedShare(_stack([], 'matrix'), None)
        )
        if computed is not None:
            coefficients = _CollapsedShare(computed, (1.0, 1.0))
        self.measured.coefficients[name] = coefficients.magnitude_range
        return _ConstraintShare(
            rows,
            coefficients.table,
            collapsed[InternalColumn.ROW, InternalColumn.SMALLER_COL, InternalColumn.LARGER_COL].table
            if quadratic
            else None,
        )

    def _linear_query(self, placement: Placement, linear: Sequence[Term]) -> pl.LazyFrame | None:
        """*linear* placed on *placement*'s rows as ``(ROW, COL, COEFFICIENT)``, sorted in its query; ``None`` without a term."""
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
        return _sorted_query(
            pl.concat(tables),
            (InternalColumn.ROW, InternalColumn.COL),
            (placement.start + placement.height, self.n_cols),
        )

    def _quadratic_query(self, placement: Placement, quadratic: Sequence[Term]) -> pl.LazyFrame | None:
        """*quadratic* placed on *placement*'s rows as ``(ROW, SMALLER_COL, LARGER_COL, COEFFICIENT)``, one row per unordered pair, sorted in its query; ``None`` without a term."""
        if not quadratic:
            return None
        stacked = pl.concat(
            self._placed(placement, p).select(
                InternalColumn.ROW, *_ordered_pair(), pl.col(InternalColumn.COEFFICIENT).cast(pl.Float64)
            )
            for p in quadratic
        )
        sizes = (placement.start + placement.height, self.n_cols, self.n_cols)
        return _sorted_query(
            stacked, (InternalColumn.ROW, InternalColumn.SMALLER_COL, InternalColumn.LARGER_COL), sizes
        )

    def _computed_coefficients(
        self, c: program.Constraint, rows: Placement, linear: Sequence[Term]
    ) -> pl.DataFrame | None:
        """The coefficients of *c*, built at every coordinate of *rows*, whose one *linear* term is a signed variable or a sum of one, computed in row order.

        ``None`` unless that term has *c*'s dimensions and the variable's
        columns list in row order under the sum ([`_sums_in_row_order`][]).
        """
        if not rows.dense or len(linear) != 1:
            return None
        signed = linear[0].signed_variable
        if signed is None or set(linear[0].dims) != set(c.dims):
            return None
        name, sign = signed
        placement = self.variables[name]
        if not _sums_in_row_order(placement, c.dims):
            return None
        return self._coefficient_grid(placement, c.dims, rows.start, sign)

    def _coefficient_grid(self, placement: Placement, dims: tuple[str, ...], start: int, sign: float) -> pl.DataFrame:
        """Each column of *placement* beside the row over *dims* it sums into, from *start*, at coefficient *sign*.

        A row and a column are both row-major positions, listed by
        [`Positions.grid`][specsolve._attached.Positions.grid] with no join
        and no sort; the coordinates a condition keeps count as one digit, on
        the first dimension it reads.
        """
        condition_dims = () if placement.present is None else placement.present.keys
        over = tuple(d for d in placement.dims if d not in dims)
        sizes = {d: self.attached.dimensions[d].size for d in placement.dims}
        kept = placement.height // math.prod(sizes[d] for d in placement.dims if d not in condition_dims)
        sizes |= dict.fromkeys(condition_dims[1:], 1) | dict.fromkeys(condition_dims[:1], kept)
        rows = np.arange(start, start + math.prod(sizes[d] for d in dims))
        return pl.DataFrame(
            {
                InternalColumn.ROW: np.repeat(rows, math.prod(sizes[d] for d in over)),
                InternalColumn.COL: placement.start
                + Positions(placement.dims, tuple(sizes[d] for d in placement.dims)).grid((*dims, *over)),
                InternalColumn.COEFFICIENT: np.full(placement.height, sign),
            }
        )

    def _placed(self, placement: Placement, p: Term) -> pl.LazyFrame:
        """*p*'s nonzero coefficients beside the row of *placement* each lands on.

        A term over every dimension of a dense constraint computes its row as
        its row-major position, as [`table`][specsolve._engine.conditions.table]
        numbers it; any other joins the index table.
        """
        terms = _without_zeros(p.table)
        if placement.dense and set(p.dims) == set(placement.dims):
            position = self.attached.positions(placement.dims).of(self.scope.position_of)
            return terms.with_columns((pl.lit(placement.start, dtype=pl.Int64) + position).alias(InternalColumn.ROW))
        return join_on(placement.table, terms, p.dims, 'inner')

    def _build_objective(self, o: program.Objective) -> _ObjectiveShare:
        """The objective's share of the sink tables.

        A column's rows are summed here, as the sinks' scatter keeps the last
        write. The linear part needs no order; the quadratic part is sorted for
        [`structure`][specsolve._sinks.tables.SinkTables.structure]'s hash, a
        pair one row at the coefficient written, not halved.
        """
        terms = self.builder.expression(o.expression, 'objective', admits_quadratic=True)
        for p in terms.constant:
            assert not p.dims, (
                f'objective constant term has dimensions {list(p.dims)} — the language refuses a '
                f'variable-free term of an objective that carries any'
            )
        divisors = divisor_parameters(o.expression)
        counted = undefined_constant_counts([p.table for p in terms.constant], divisors)
        sums = [p.table.select(pl.col(InternalColumn.CONSTANT_TERM).sum()) for p in terms.constant]
        asked = self._objective_queries(terms)
        constants, totals, shares = collected_groups(counted, sums, asked.values())
        refuse_undefined(constants, divisors, 'objective')
        constant = sum((total.item() or 0.0 for total in totals), 0.0)
        column_space: dict[tuple[str, ...], int] = {(InternalColumn.COL,): self.n_cols}
        spaces = [column_space.get(keys) for keys in asked]
        facts = collected_all(map(_share_facts, shares, asked, spaces))
        collapsed = {
            keys: _collapsed(share, fact, keys, divisors, 'objective', space)
            for keys, share, fact, space in zip(asked, shares, facts, spaces, strict=True)
        }
        linear = collapsed.get((InternalColumn.COL,), _CollapsedShare(_stack([], 'obj'), None))
        self.measured.objective_range = linear.magnitude_range
        quadratic = collapsed.get(
            (InternalColumn.SMALLER_COL, InternalColumn.LARGER_COL), _CollapsedShare(_stack([], 'quad'), None)
        )
        return _ObjectiveShare(linear.table, quadratic.table, constant)

    def _objective_queries(self, terms: ExpressionTerms) -> dict[tuple[str, ...], pl.LazyFrame]:
        """The objective's quadratic part sorted by its pair, and its linear part in no order, each only where it has a term."""
        parts = {
            (InternalColumn.SMALLER_COL, InternalColumn.LARGER_COL): [
                _without_zeros(p.table).select(*_ordered_pair(), pl.col(InternalColumn.COEFFICIENT))
                for p in terms.quadratic
            ],
            (InternalColumn.COL,): [
                _without_zeros(p.table).select(
                    pl.col(InternalColumn.COL).cast(_DTYPES[InternalColumn.COL]).alias(InternalColumn.COL),
                    pl.col(InternalColumn.COEFFICIENT),
                )
                for p in terms.linear
            ],
        }
        return {
            keys: pl.concat(tables)
            if keys == (InternalColumn.COL,)
            else _sorted_query(pl.concat(tables), keys, (self.n_cols,) * 2)
            for keys, tables in parts.items()
            if tables
        }


def _columns_unmoved(standing: BuiltModel, attached: AttachedSources) -> bool:
    """Whether every variable of *attached* builds the columns *standing* holds, so they are taken rather than built.

    Each variable must be specialized as before, and every dimension, table
    and parameter its columns read must be the object *standing* read: a
    source read anew is a new object even where its rows are the same, so
    identity alone says nothing moved. A set reads a variable's placement and
    is built again either way.
    """
    old = standing.attached
    if attached.program.variables != old.program.variables:
        return False
    for v in attached.program.variables.values():
        read = _names_read(*(side for side in (v.lower, v.upper) if side is not None))
        read |= v.where.names_read if v.where is not None else frozenset()
        dims = {*v.dims, *(v.where.dims if v.where is not None else ())}
        if not _same_reads(old, attached, dims, read & attached.parameters.keys()):
            return False
    return True


def _objective_unmoved(standing: BuiltModel | None, attached: AttachedSources) -> bool:
    """Whether the objective of *attached* is *standing*'s, over columns [`_columns_unmoved`][] kept.

    Its definition must be the one *standing* built, and every dimension a
    node of it is over, every parameter it names and every table must be the
    object *standing* read.
    """
    if standing is None:
        return False
    old = standing.attached
    o, was = attached.program.objective, old.program.objective
    if o is None or o != was:
        return o is None and was is None
    nodes = list(program.walk(o.expression))
    dims = {d for node in nodes for d in getattr(node, 'dims', ())}
    return _same_reads(old, attached, dims, _names_read(o.expression) & attached.parameters.keys())


def _rows_unmoved(standing: BuiltModel, attached: AttachedSources, name: str) -> bool:
    """Whether constraint *name* of *attached* builds the rows *standing* holds, over columns [`_columns_unmoved`][] kept.

    It must be linear and defined as *standing* built it, and every dimension
    a node of it or its condition is over and every parameter it or its
    condition reads must be the object *standing* read.
    """
    old = standing.attached
    c, was = attached.program.constraints[name], old.program.constraints[name]
    if c != was or declares_quadratic(c):
        return False
    nodes = list(program.walk(c.lhs, c.rhs))
    dims = {*c.dims, *(d for node in nodes for d in getattr(node, 'dims', ()))}
    names = _names_read(c.lhs, c.rhs) | (c.where.names_read if c.where else set())
    return _same_reads(old, attached, dims, names & attached.parameters.keys())


def _names_read(*expressions: program.Expression) -> set[str]:
    """Every parameter and table the data supplies for *expressions*, as a mask's ``names_read`` counts them.

    ``program.parameters_of`` names only the parameters that stand as nodes. A
    condition, a cased value's regions, a lookup's table, and a shift's or a
    window's amount and partition stand as fields of a node.
    """
    names = set(program.parameters_of(*expressions))
    for node in program.walk(*expressions):
        names.update(*(value.names_read for value in vars(node).values() if isinstance(value, program.Mask)))
        if isinstance(node, program.Cases):
            names.update(*(region.when.names_read for region in node.regions))
        elif isinstance(node, program.Join):
            names.add(node.columns.name)
        elif isinstance(node, program.Translate | program.WindowSum):
            if node.partition is not None:
                names.add(node.partition.name)
            amount = node.offset if isinstance(node, program.Translate) else node.width
            if isinstance(amount, str):
                names.add(amount)
    return names


def _same_reads(old: AttachedSources, new: AttachedSources, dims: Collection[str], parameters: Collection[str]) -> bool:
    """Whether *new* holds the object *old* had for each of *dims*, their members and the dimensions they alias, their tables, and *parameters*.

    A lookup or a grouping reads the table of a dimension its operand spans,
    and a condition the table of a dimension it compares, so every table of a
    dimension in *dims* counts as read.
    """
    declared = new.program.dimensions
    every = {*dims, *(m for d in dims for m in declared[d].over)}
    every |= {alias for d in dims if (alias := declared[d].alias) is not None}
    return (
        all(new.dimensions[d] is old.dimensions.get(d) for d in every)
        and all(new.tables.get(d) is old.tables.get(d) for d in every)
        and all(new.parameters[p] is old.parameters.get(p) for p in parameters)
    )


def numbers_only(
    compiled: Program,
    built: BuiltModel,
    measured: Measured,
    attached: AttachedSources,
    changed: Collection[str],
) -> bool:
    """Whether *changed* changes only numbers [`Assembly.splice`][] can read again, so *built* keeps its indices.

    No name may decide which coordinates exist (a ``where``, a region, a
    shift's or window's amount, what *compiled* is [`specialized_on`][]) or
    scale a quadratic row, which a sink takes whole; each is asked of
    *compiled* as written, since *built*'s program no longer names what the
    old data settled. Each must be attached at the coordinates *built* had,
    and a constraint it feeds must have built every row it indexed, as its
    checks ran on those rows.
    """
    specialized = built.attached.program
    if not set(changed) <= set(specialized.parameters) or set(changed) & _structural_parameters(compiled):
        return False
    if any(
        name in measured.omitted and program.parameters_of(c.lhs, c.rhs) & set(changed)
        for name, c in specialized.constraints.items()
    ):
        return False
    return all(_same_coordinates(built.attached, attached, name, specialized.parameters[name].dims) for name in changed)


def _structural_parameters(compiled: Program) -> frozenset[str]:
    """The parameters that decide which coordinates exist or scale a quadratic row, which a splice cannot read again.

    Those *compiled* is [`specialized_on`][], the amount of a shift or a
    window, and a coefficient of a quadratic constraint.
    """
    names: set[str] = set(specialized_on(compiled))
    for c in compiled.constraints.values():
        if declares_quadratic(c):
            names |= _coefficient_parameters(c)
        for node in program.walk(c.lhs, c.rhs):
            if isinstance(node, program.Translate | program.WindowSum):
                amount = node.offset if isinstance(node, program.Translate) else node.width
                if isinstance(amount, str):
                    names.add(amount)
    return frozenset(names)


def _same_coordinates(before: AttachedSources, now: AttachedSources, name: str, dims: tuple[str, ...]) -> bool:
    """Whether parameter *name* is attached at the coordinates it was: a repeated coordinate is refused, so equal heights and nothing new is the same set."""
    if before.parameter_rows[name] != now.parameter_rows[name]:
        return False
    if not dims:
        return True
    new = now.parameters[name].select(*dims).join(before.parameters[name].select(*dims), on=list(dims), how='anti')
    return new.select(pl.len()).pipe(collected).item() == 0


def _variable_order(variables: Mapping[str, program.Variable]) -> list[str]:
    """The names of *variables*, each after those its ``where:`` reads and in *variables*' order otherwise.

    A ``where:`` that names a variable reads the coordinates it was built at,
    so it cannot build first. A name is placed once, so a cycle ends the ordering.
    """
    seen, order = set[str](), list[str]()

    def place(name: str) -> None:
        if name not in seen:
            seen.add(name)
            where = variables[name].where
            for read in [n for n in variables if where is not None and n in where.names_read]:
                place(read)
            order.append(name)

    for name in variables:
        place(name)
    return order


def _sums_in_row_order(placement: Placement, dims: tuple[str, ...]) -> bool:
    """Whether a variable's columns, summed onto *dims*, list in row order with no join and no sort.

    It must have a column, and be built at every coordinate or have its
    presence keyed by adjacent dimensions the sum removes.
    """
    condition_dims = () if placement.present is None else placement.present.keys
    over = tuple(d for d in placement.dims if d not in dims)
    first = placement.dims.index(condition_dims[0]) if condition_dims else 0
    return (
        bool(placement.height)
        and set(condition_dims) <= set(over)
        and placement.dims[first : first + len(condition_dims)] == condition_dims
    )


def _spliced(table: pl.DataFrame, lo: int, hi: int, share: pl.DataFrame) -> pl.DataFrame:
    """*table* with its rows ``[lo, hi)`` replaced by *share*."""
    return pl.concat([table.slice(0, lo), share, table.slice(hi)])


def _respliced(matrix: pl.DataFrame, starts: Ints, lo: int, hi: int, share: pl.DataFrame) -> tuple[pl.DataFrame, Ints]:
    """The CSR *matrix* and its *starts* with rows ``[lo, hi)`` owning *share*, ``(ROW, COL, COEFFICIENT)`` in that order.

    A coefficient that falls to zero leaves the matrix, so the rows after
    *hi* move by the difference.
    """
    first, last = int(starts[lo]), int(starts[hi])
    spliced = pl.concat(
        [matrix.slice(0, first), share.select(InternalColumn.COL, InternalColumn.COEFFICIENT), matrix.slice(last)]
    ).rechunk()
    owned = _row_starts(share.with_columns(pl.col(InternalColumn.ROW) - lo), hi - lo) + first
    return spliced, np.concatenate([starts[:lo], owned, starts[hi + 1 :] + (int(owned[-1]) - last)])


def declares_quadratic(c: program.Constraint) -> bool:
    """Whether constraint *c* multiplies two variable-carrying operands, either side."""
    return program.is_quadratic(c.lhs) or program.is_quadratic(c.rhs)


def divisor_parameters(*expressions: program.Expression) -> frozenset[str]:
    """The parameters read under a divisor anywhere in *expressions*."""
    return program.parameters_of(*(n.divisor for n in program.walk(*expressions) if isinstance(n, program.Divide)))


def undefined_constant_counts(tables: Sequence[pl.LazyFrame], divisors: Collection[str]) -> list[pl.LazyFrame]:
    """The [`InternalColumn.NULLS`][] and [`InternalColumn.NON_FINITE`][] count of each constant term in *tables*, read before a sum hides a null."""
    if not divisors:
        return []
    value = pl.col(InternalColumn.CONSTANT_TERM)
    return [
        table.select(
            value.null_count().alias(InternalColumn.NULLS),
            value.cast(pl.Float64).is_finite().not_().sum().alias(InternalColumn.NON_FINITE),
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

    Raises:
        DataError: Naming *divisors* and the count of undefined values.
    """
    undefined = sum(int(count.item(0, InternalColumn.NULLS)) for count in counts)
    non_finite = sum(int(count.item(0, InternalColumn.NON_FINITE)) for count in counts)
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
    """One constraint's rows as ``(row, sense, constant)``, and each gap column with the parameters it is owed.

    The constant is the constant *terms* of ``lhs - rhs`` summed and negated.
    A term is owed its rows, inside its region, where it carries a parameter
    with no ``missing:`` value; a gap a reduction summed away is one term fewer.
    """
    accumulated = pl.lit(0.0, dtype=pl.Float64)
    gaps: dict[str, frozenset[str]] = {}
    for i, p in enumerate(terms):
        column = InternalColumn.CONSTANT_TERM.of(i)
        rows = join_on(rows, constant_scalar(p).rename({InternalColumn.CONSTANT_TERM: column}), p.dims, 'left')
        accumulated = accumulated - pl.col(column).fill_null(0.0)
        if not p.parameters or any(missing_value(scope.program, name) is not None for name in p.parameters):
            continue
        gap = pl.col(column).is_null()
        if p.region is not None:
            inside = InternalColumn.IN_REGION.of(i)
            claimed = conditions.narrowed(scope, c.dims, p.region).select(*c.dims)
            rows = join_on(rows, claimed.with_columns(pl.lit(True).alias(inside)), c.dims, 'left')
            gap = gap & pl.col(inside).fill_null(False)
        rows = rows.with_columns(gap.alias(InternalColumn.UNCOVERED.of(i)))
        gaps[InternalColumn.UNCOVERED.of(i)] = p.parameters
    built = rows.select(
        InternalColumn.ROW,
        pl.lit(c.sense, dtype=SENSE).alias(InternalColumn.SENSE),
        accumulated.cast(pl.Float64).alias(InternalColumn.CONSTANT),
        *gaps,
    )
    return built, gaps


def _narrowed_to_rows(rows: pl.LazyFrame, terms: Sequence[Term]) -> list[pl.LazyFrame]:
    """Each constant term cut to the *rows* built, before a sum hides a null; one with no dimensions only where a row is."""
    return [
        p.table.join(rows.select(*p.dims), on=list(p.dims), how='semi')
        if p.dims
        else p.table.join(rows.select(InternalColumn.ROW).head(1), how='cross')
        for p in terms
    ]


def _without_gap_columns(built: pl.DataFrame, gaps: Mapping[str, frozenset[str]], subject: str) -> pl.DataFrame:
    """[`constant_query`][]'s rows, collected, without their gap columns.

    Raises:
        DataError: A constant term with no value at a row it is owed.
    """
    if not gaps:
        return built
    owed = [parameters for column, parameters in gaps.items() if built.get_column(column).any()]
    if owed:
        uncovered = int(built.select(pl.any_horizontal(list(gaps)).sum()).item())
        names = ', '.join(sorted(frozenset[str]().union(*owed)))
        raise DataError(uncovered_constant_message(names, uncovered, subject))
    return built.drop(list(gaps))


def _coefficient_parameters(c: program.Constraint) -> frozenset[str]:
    """The parameters that scale a variable in *c*."""
    names: set[str] = set()
    for node in program.walk(c.lhs, c.rhs):
        if isinstance(node, program.Multiply):
            for side, other in ((node.left, node.right), (node.right, node.left)):
                if program.carries_variable(other):
                    names |= program.parameters_of(side)
        elif isinstance(node, program.Divide) and program.carries_variable(node.numerator):
            names |= program.parameters_of(node.divisor)
    return frozenset(names)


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


def _without_zeros(terms: pl.LazyFrame) -> pl.LazyFrame:
    """*terms* without an exactly zero coefficient; a null or a NaN stays for the refusals to see."""
    return terms.filter(pl.col(InternalColumn.COEFFICIENT).ne_missing(0.0))


def _magnitude_range(table: pl.DataFrame, *columns: str) -> tuple[float, float] | None:
    """The smallest and largest finite nonzero magnitude in *columns*, as a solver prints them, or ``None``."""
    return _read_range(table.select(_magnitude_extremes(*columns)))


def _magnitude_extremes(*columns: str) -> list[pl.Expr]:
    """[`InternalColumn.LOW`][] and [`InternalColumn.HIGH`][], the extremes [`_magnitude_range`][] reads.

    Expressions rather than a query, so they ride on whichever collect reads the table.
    """
    values = [pl.col(c).filter(pl.col(c).is_finite() & (pl.col(c) != 0)).abs() for c in columns]
    return [
        pl.min_horizontal([v.min() for v in values]).alias(InternalColumn.LOW),
        pl.max_horizontal([v.max() for v in values]).alias(InternalColumn.HIGH),
    ]


def _read_range(extremes: pl.DataFrame) -> tuple[float, float] | None:
    """The range one row of [`_magnitude_extremes`][] holds, or ``None`` where it found no magnitude."""
    extreme = extremes.row(0, named=True)
    return None if extreme[InternalColumn.LOW] is None else (extreme[InternalColumn.LOW], extreme[InternalColumn.HIGH])


def _tied(keys: tuple[str, ...]) -> pl.Expr:
    """Whether each row carries the same *keys* as the one before it; null on the first row."""
    return pl.all_horizontal([pl.col(k) == pl.col(k).shift(1) for k in keys])


def _share_facts(share: pl.DataFrame, keys: tuple[str, ...], space: int | None = None) -> pl.LazyFrame:
    """The one row [`_collapsed`][] decides on, as a query, so every share of a build step is read in one collect.

    Without *space*, it also says whether two neighbouring rows tie on *keys*.
    """
    coeff = pl.col(InternalColumn.COEFFICIENT)
    return share.lazy().select(
        coeff.null_count().alias(InternalColumn.NULLS),
        coeff.is_finite().not_().sum().alias(InternalColumn.NON_FINITE),
        coeff.eq(0).any().alias(InternalColumn.HAS_ZERO),
        *([] if space is not None else [_tied(keys).any().alias(InternalColumn.REPEATED)]),
        *_magnitude_extremes(InternalColumn.COEFFICIENT),
    )


def _sorted_query(share: pl.LazyFrame, keys: tuple[str, ...], sizes: tuple[int, ...]) -> pl.LazyFrame:
    """*share* sorted by *keys*, each an index below its size, on one integer where their product fits under 2^63."""
    order = Positions(keys, sizes)
    return share.sort(order.of(pl.col)) if order.size < 2**63 else share.sort(*keys)


def _collapsed(
    share: pl.DataFrame,
    facts: pl.DataFrame,
    keys: tuple[str, ...],
    divisors: Collection[str],
    subject: str,
    space: int | None = None,
) -> _CollapsedShare:
    """*share* collapsed, read off *facts*, its [`_share_facts`][].

    Without *space*, *share* runs in key order and a run of tied keys is summed
    off neighbouring rows, since a group-by would hand them back in no order.
    Given *space*, the count of indices its one key ranges over, *share* needs
    no order: a repeat is found by marking that space, which costs no sort.

    Raises:
        DataError: A coefficient without a value or not finite ([`refuse_undefined`][]).
    """
    coeff = pl.col(InternalColumn.COEFFICIENT)
    refuse_undefined([facts], divisors, subject)
    if space is not None:
        seen = np.zeros(space, dtype=bool)
        seen[share.get_column(keys[0]).to_numpy()] = True
        repeated = int(np.count_nonzero(seen)) != share.height
        if repeated:
            share = share.group_by(*keys).agg(coeff.sum())
    elif repeated := bool(facts.item(0, InternalColumn.REPEATED)):
        starts = share.select(_tied(keys).not_().fill_null(value=True)).to_series()
        sums = np.add.reduceat(share.get_column(InternalColumn.COEFFICIENT).to_numpy(), starts.arg_true().to_numpy())
        share = (
            share.select(*keys)
            .filter(starts)
            .with_columns(pl.Series(InternalColumn.COEFFICIENT, sums, dtype=pl.Float64))
        )
    if repeated or facts.item(0, InternalColumn.HAS_ZERO):
        share = share.filter(coeff != 0)
    # a sum makes new magnitudes; dropping a zero alone changes none, since the extremes skip zeros
    magnitude_range = _magnitude_range(share, InternalColumn.COEFFICIENT) if repeated else _read_range(facts)
    return _CollapsedShare(share, magnitude_range)


def _row_starts(ordered: pl.DataFrame, row_count: int) -> Ints:
    """Each row's first coefficient in *ordered*, which ascends in ``InternalColumn.ROW``, searched as one chunk."""
    rows = ordered.get_column(InternalColumn.ROW).cast(pl.Int64).rechunk()
    wanted = pl.int_range(0, row_count + 1, dtype=pl.Int64, eager=True)
    return rows.search_sorted(wanted, side='left').to_numpy().astype(np.int64)


def _stacked_in_row_order(shares: Sequence[pl.DataFrame | None], kind: str) -> pl.DataFrame:
    """Every constraint's share of sink table *kind* stacked, then put in row order; a constraint without one adds none."""
    return conditions.in_position_order(
        _stack([share for share in shares if share is not None], kind), InternalColumn.ROW
    )


def _stack(tables: list[pl.DataFrame], kind: str) -> pl.DataFrame:
    """Concatenate *tables*, or an empty table of sink table *kind* when there are none."""
    if tables:
        return pl.concat(tables)
    return pl.DataFrame(schema={name: _DTYPES[name] for name in _SCHEMAS[kind]})
