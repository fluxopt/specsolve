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
from specsolve._engine.scope import UNIT, Scope, join_on, missing_value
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

    @property
    def program(self) -> Program:
        """The program this build read: the one [`attached`][] holds, specialized to its data."""
        return self.attached.program


def build(attached: AttachedSources, measured: Measured, lap: Lap) -> BuiltModel:
    """Build every entry of the program *attached* holds into the sink tables; one that raises returns no model.

    *measured* takes what the build measures as it goes, and *lap* ends a lap
    of ``build`` at each step.
    """
    measured.sparse = sparse_parameters(attached)
    return Assembly(attached, measured, lap).run()


class Assembly:
    """One build in progress: the mutable half, discarded once [`run`][] or [`splice`][] has frozen it.

    The index tables fill as it goes, because an entry built later reads what
    earlier ones produced.
    """

    def __init__(self, attached: AttachedSources, measured: Measured, lap: Lap) -> None:
        """Start a build of the program *attached* holds, the expressions it reads twice collected into memory."""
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

    def run(self) -> BuiltModel:
        """Build every entry, then freeze what they produced.

        A variable builds after the variables its ``where:`` reads, a cycle
        ending the walk, and in the program's order otherwise. Quadratic
        constraints build last, so their rows are a contiguous tail a sink
        takes as a slice. The matrix and ``rows`` leave in ``(row, col)``
        order, as ``SinkTables`` promises its sinks.
        """
        variables, seen, order = self.program.variables, set[str](), list[str]()

        def place(name: str) -> None:
            if name not in seen:
                seen.add(name)
                where = variables[name].where
                for read in [n for n in variables if where is not None and n in where.names_read]:
                    place(read)
                order.append(name)

        for name in variables:
            place(name)
        with in_memory(self._reach() <= IN_MEMORY_REACH):
            cols = [self._timed('variable', name, self._build_variable, name, variables[name]) for name in order]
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
        """*standing* with every share that reads *changed* read again and spliced over its entry's run of indices."""
        self.variables.update(standing.variables)
        self.constraints.update(standing.constraints)
        tables = standing.tables
        self.n_cols, self.n_rows = tables.column_count, tables.row_count
        cols, rows, matrix, starts = tables.cols, tables.rows, tables.matrix, tables.row_starts
        obj, quad, constant = tables.obj, tables.quad, tables.objective_constant
        with in_memory(self._reach() <= IN_MEMORY_REACH):
            self.lap('build', 'splice', None)
            for name, v in self.program.variables.items():
                placement = self.variables[name]
                bounds = (b for b in (v.lower, v.upper) if b is not None)
                if placement.height and program.parameters_of(*bounds) & set(changed):
                    share = self._timed('variable', name, self._bounds, name, v, placement)
                    cols = pl.concat(
                        [cols.slice(0, placement.start), share, cols.slice(placement.start + placement.height)]
                    )
            for name, c in self.program.constraints.items():
                if self.constraints[name].height and program.parameters_of(c.lhs, c.rhs) & set(changed):
                    rows, matrix, starts = self._timed(
                        'constraint', name, self._spliced_constraint, rows, matrix, starts, name, changed
                    )
            o = self.program.objective
            if o is not None and program.parameters_of(o.expression) & set(changed):
                obj, quad, constant = self._timed('objective', None, self._build_objective, o)

        self.measured.nonzeros = matrix.height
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
        """*rows*, *matrix* and its row *starts* with constraint *name*'s share read again, its coefficients where *changed* scales one.

        A coefficient that falls to zero leaves the matrix, so the rows after
        the share move by the difference.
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
        """*build* on *args*, then a lap of *step* of *entry*, even if it raises; each entry collects its own share."""
        try:
            return build(*args, **kwargs)
        finally:
            self.lap('build', step, entry)

    def _reach(self) -> int:
        """The columns or the rows the model would have with no ``where``, whichever is more, known before the build."""
        return max(
            sum(self.attached.product_size(entry.dims) for entry in entries.values())
            for entries in (self.program.variables, self.program.constraints)
        )

    def _build_variable(self, name: str, v: program.Variable) -> pl.DataFrame:
        """One variable's share of ``cols``, in index order: ``cols`` carries no ``COL``, so a row's position is its column."""
        if is_empty(v, self.attached):
            index = self._empty_table(v.dims, COL)
        else:
            index = conditions.table(self.scope, v.dims, v.where, COL, self.n_cols)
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
        self.measured.bounds[name] = _magnitudes(facts)
        return bounded.select('lb', 'ub', pl.lit(v.domain, dtype=_DTYPES['vtype']).alias('vtype'))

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
        """An empty entry's index table, one shared per dimensions and index: building it is most of such an entry's cost."""
        if (dims, index) not in self._empty_tables:
            schema = {d: self.attached.dimensions[d].dtype for d in dims} if dims else {UNIT: pl.Int64}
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
    ) -> tuple[pl.DataFrame, pl.DataFrame | None, pl.DataFrame | None]:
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
        self.measured.constant[name] = _magnitudes(constant_facts.row(0, named=True))
        if not linear and not quadratic:
            return rows, None, None
        collapsed = {}
        for keys, share, facts_table in zip(asked, stacked, facts_tables, strict=True):
            refuse_undefined([facts_table], divisors, subject)
            collapsed[keys] = _collapsed_share(share, facts_table.row(0, named=True), keys)
        matrix, magnitudes = collapsed.get((ROW, COL), (_stack([], 'matrix'), None))
        if computed is not None:
            matrix, magnitudes = computed, (1.0, 1.0)
        self.measured.coefficients[name] = magnitudes
        return rows, matrix, collapsed[ROW, COL_L, COL_R][0] if quadratic else None

    def _linear_query(self, placement: Placement, linear: Sequence[Term]) -> pl.LazyFrame | None:
        """*linear* placed on *placement*'s rows as ``(row, col, coeff)``, sorted in its query; ``None`` without a term.

        One integer orders as ``(row, col)`` while the counts multiply under 2^63.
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
        """The coefficients of *c*, whose one term *p* is a signed variable or a sum of one, computed in row order.

        ``None`` unless *p* has *c*'s dimensions and the variable has a column
        and is dense, or its presence is keyed by adjacent dimensions the sum
        removes. Then a row and a column are both row-major positions, listed
        by [`Positions.grid`][specsolve._attached.Positions.grid] with no join
        and no sort; the kept coordinates count as one digit, on the first
        dimension the condition reads.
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

        A term over every dimension of a dense constraint computes its row as
        its row-major position, as [`table`][specsolve._engine.conditions.table]
        numbers it; any other joins the index table.
        """
        terms = _without_zeros(p.table)
        if placement.dense and set(p.dims) == set(placement.dims):
            position = self.attached.positions(placement.dims).of(self.scope.position_of)
            return terms.with_columns((pl.lit(placement.start, dtype=pl.Int64) + position).alias(ROW))
        return join_on(placement.table, terms, p.dims, 'inner')

    def _build_objective(self, o: program.Objective) -> tuple[pl.DataFrame, pl.DataFrame, float]:
        """The objective's linear part ``(col, coeff)``, quadratic part ``(col_l, col_r, coeff)`` and constant.

        A column's rows are summed here, as the sinks' scatter keeps the last
        write. A quadratic pair is one row at the coefficient written, not
        halved, sorted for [`structure`][specsolve._sinks.tables.SinkTables.structure]'s hash.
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
    """``name -> (coordinates, rows)`` for each parameter attached sparse."""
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

    No name may decide which coordinates exist (a ``where``, a region, a
    shift's or window's amount, what *compiled* is [`specialized_on`][]) or
    scale a quadratic row, which a sink takes whole; each is asked of
    *compiled* as written, since *built*'s program no longer names what the
    old data settled. Each must be attached at the coordinates *built* had,
    and a constraint it feeds must have built every row it indexed, as its
    checks ran on those rows.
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
    if any(
        name in measured.omitted and program.parameters_of(c.lhs, c.rhs) & set(changed)
        for name, c in specialized.constraints.items()
    ):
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

    The tables a full build of the same data gives where [`numbers_only`][]
    holds. *measured* is *built*'s, updated for what was read. *lap* logs
    ``splice``, a row per entry read again, the ``objective``, then
    ``sink_tables``; a constraint's coefficients are spliced within its row.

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
    """The ``#null`` and ``#non_finite`` count of each constant term in *tables*, read before a sum hides a null."""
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
    """One constraint's rows as ``(row, sense, constant)``, and each gap column with the parameters it is owed.

    The constant is the constant *terms* of ``lhs - rhs`` summed and negated.
    A term is owed its rows, inside its region, where it carries a parameter
    with no ``missing:`` value; a gap a reduction summed away is one term fewer.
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
        pl.min_horizontal(COL, COL_2).cast(_DTYPES[COL_L]).alias(COL_L),
        pl.max_horizontal(COL, COL_2).cast(_DTYPES[COL_R]).alias(COL_R),
    )


def _without_zeros(terms: pl.LazyFrame) -> pl.LazyFrame:
    """*terms* without an exactly zero coefficient; a null or a NaN stays for the refusals to see."""
    return terms.filter(pl.col(COEFF).ne_missing(0.0))


def _magnitude_facts(columns: tuple[str, ...]) -> list[pl.Expr]:
    """The four extremes [`_magnitudes`][] reads, per column, as expressions that ride on any collect."""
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
    """The smallest and largest finite nonzero magnitude in *facts*, as a solver prints them, or ``None``."""
    lows = [abs(bound) for name, bound in facts.items() if name.startswith('#low') and bound is not None]
    highs = [abs(bound) for name, bound in facts.items() if name.startswith('#high') and bound is not None]
    return (min(lows), max(highs)) if lows else None


def _coefficient_facts() -> list[pl.Expr]:
    """A share's ``#null``, ``#non_finite``, ``#zero`` and magnitude facts, in whatever order its rows run."""
    coeff = pl.col(COEFF)
    return [
        coeff.null_count().alias('#null'),
        coeff.is_finite().not_().sum().alias('#non_finite'),
        coeff.eq(0).any().alias('#zero'),
        *_magnitude_facts((COEFF,)),
    ]


def _share_facts(share: pl.LazyFrame, keys: tuple[str, ...]) -> pl.LazyFrame:
    """[`_coefficient_facts`][] of *share*, ``#ordered``, ``#repeated`` neighbours, and ``#max <key>``, in one row."""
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
    """*share* in key order, repeats summed and zeros dropped, and its magnitude range, asking only what *facts* say changes.

    A run of tied keys is summed off neighbouring rows: a group-by would hand
    them back in no order. Given *space*, the contiguous indices its one key
    ranges over, a repeat is probed there rather than found by sorting, and
    *facts* are [`_coefficient_facts`][] alone.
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
    """*share* sorted by *keys*, each a non-negative digit in a base one past its *largest*, where one integer holds them."""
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
    """Each row's first coefficient in *ordered*, which ascends in ``ROW``, searched as one chunk."""
    rows = ordered.get_column(ROW).cast(pl.Int64).rechunk()
    wanted = pl.int_range(0, row_count + 1, dtype=pl.Int64, eager=True)
    return rows.search_sorted(wanted, side='left').to_numpy().astype(np.int64)


def _stack(tables: list[pl.DataFrame], kind: str) -> pl.DataFrame:
    """Concatenate *tables*, or an empty table of sink table *kind* when there are none."""
    if tables:
        return pl.concat(tables)
    return pl.DataFrame(schema={name: _DTYPES[name] for name in _SCHEMAS[kind]})
