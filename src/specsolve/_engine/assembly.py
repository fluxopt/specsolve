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
from dataclasses import dataclass, field, is_dataclass, replace
from typing import TYPE_CHECKING, get_args

import numpy as np
import polars as pl
from mathspec import program

from specsolve import _sinks as sinks
from specsolve._answer.result import Diagnostics
from specsolve._attached import Positions
from specsolve._clock import untimed
from specsolve._collect import IN_MEMORY_REACH, collected, collected_all, collected_groups, in_memory
from specsolve._engine import conditions
from specsolve._engine.attaching import is_empty
from specsolve._engine.linear_maps import EntryMap, LinearMap, ParametersAsVariables, degree_in, positions_among
from specsolve._engine.queries import QueryBuilder
from specsolve._engine.scope import Scope, join_on, missing_value
from specsolve._engine.terms import ExpressionTerms, Term, constant_scalar, presences_of, where_present
from specsolve._messages import non_finite_message, sparse_divisor_message, uncovered_constant_message
from specsolve._names import InternalColumn
from specsolve._sinks.tables import SENSE
from specsolve.errors import DataError

if TYPE_CHECKING:
    from collections.abc import Callable, Collection, Mapping, Sequence

    from polars._typing import PolarsDataType

    from specsolve._attached import AttachedSources
    from specsolve._clock import Lap, Step
    from specsolve._engine.conditions import Placement
    from specsolve._engine.renewing import Renewed
    from specsolve._sinks.tables import Floats, Ints


@dataclass(frozen=True)
class _ConstraintShare:
    """A constraint's share of the sink tables: its ``rows``, its part of the matrix, how many coefficients each row owns there, and its part of the quadratic matrix."""

    rows: pl.DataFrame
    matrix: pl.DataFrame
    row_sizes: Ints
    quadratic: pl.DataFrame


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


#: An entry by its kind and its name, ``''`` for the objective's.
type EntryKey = tuple[str, str]

#: The bounds a variable has.
_BOUNDS: tuple[InternalColumn, InternalColumn] = (InternalColumn.LB, InternalColumn.UB)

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
    #: What the build measured about itself, and about the new numbers it took since.
    measured: Measured
    #: What each entry reads.
    reads: Mapping[EntryKey, Reads]
    #: The map each entry's last new numbers came from, for the next update of the same parameters.
    maps: Mapping[EntryKey, EntryMap]
    #: The named expressions read more than once.
    shared: frozenset[str]


class Assembly:
    """One build in progress: the mutable half, discarded once [`run`][] has frozen it.

    The index tables fill as it goes, because an entry built later reads what
    earlier ones produced. Given the standing build *renewed*, each entry that
    stands there is kept, with the new numbers it was given, and only the
    others are built.
    """

    def __init__(
        self,
        attached: AttachedSources,
        measured: Measured,
        lap: Lap,
        renewed: Renewed | None = None,
    ) -> None:
        """Start a build of the program *attached* holds, the expressions it reads twice collected into memory.

        *measured* takes the parameters attached short of their product now,
        and what the build measures as it goes; *lap* ends a lap of ``build``
        at each step. It collects in memory where the columns or the rows the
        model would have with no ``where``, whichever is more, stay within
        [`IN_MEMORY_REACH`][]. *renewed* is left out where its variables were
        built in another order, as its rows would then list their columns out
        of order.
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
        build = None if renewed is None else renewed.build
        if build is not None and build.attached.program is self.program:
            self.shared, self.order = build.shared, list(build.variables)
        else:
            self.shared, self.order = _shared_expressions(self.program), _variable_order(self.program.variables)
        self.builder = QueryBuilder(self.scope, builds=True, shared=self.shared)
        self.n_cols = 0
        self.n_rows = 0
        self.n_sets = 0
        self._empty_tables = {}
        reach = max(
            sum(attached.product_size(entry.dims) for entry in entries.values())
            for entries in (self.program.variables, self.program.constraints)
        )
        self.collects_in_memory = reach <= IN_MEMORY_REACH
        self.reads: dict[EntryKey, Reads] = {}
        self.maps: dict[EntryKey, EntryMap] = {}
        #: The sink tables with a share that is not the standing build's.
        self.changed_tables = set[str]()
        self.standing: BuiltModel | None = None
        self.to_build = frozenset[EntryKey]()
        #: The sets of [`Change`][specsolve._attached.Change]. A variable built at other coordinates than it had joins both.
        self.changed, self.changed_coordinates = set[str](), set[str]()
        if renewed is not None and (change := attached.change) and list(renewed.build.variables) == self.order:
            self.standing, self.to_build = renewed.build, renewed.to_build
            self.changed, self.changed_coordinates = {*change.names}, {*change.at_other_coordinates}

    @classmethod
    def reading(cls, build: BuiltModel, attached: AttachedSources) -> Assembly:
        """An assembly that numbers columns as *build* does, for reading its entries again over *attached*."""
        made = cls(attached, Measured(), untimed)
        made.variables |= build.variables
        made.n_cols = build.tables.column_count
        return made

    def run(self) -> BuiltModel:
        """Build every entry, then freeze what they produced; one that raises returns no model.

        Variables build in [`_variable_order`][]. Quadratic constraints build
        last, so their rows are a contiguous tail a sink takes as a slice. The
        matrix and ``rows`` leave in ``(ROW, COL)`` order, as ``SinkTables``
        promises: each constraint's share is in that order, over the rows after
        the last one's. The result is what a build of the same data from the start gives.
        """
        variables = self.program.variables
        with in_memory(self.collects_in_memory):
            cols = {name: self._variable(name, variables[name]) for name in self.order}
            self.column_moves = self._column_moves()
            if self.column_moves is not None:
                self.changed_tables.add('matrix')
            sos = self._sos()
            constraints = self.program.constraints
            ordered = sorted(constraints.items(), key=lambda item: declares_quadratic(item[1]))
            built = {name: self._constraint(name, c) for name, c in ordered}
            objective = self._objective()

        shares = list(built.values()) or [_NO_ROWS]
        rows = self._stacked([share.rows for share in shares], 'rows')
        matrix = self._stacked([share.matrix for share in shares], 'matrix')
        self.lap('build', 'matrix', None)
        self.measured.columns = self.n_cols
        self.measured.rows = self.n_rows
        self.measured.nonzeros = matrix.height
        o = self.program.objective
        tables = sinks.SinkTables(
            cols=self._stacked(list(cols.values()), 'cols'),
            obj=objective.linear,
            quad=objective.quadratic,
            qmatrix=_stack([share.quadratic for share in shares], 'qmatrix').rechunk(),
            rows=rows,
            matrix=matrix,
            sos=sos,
            row_starts=np.concatenate([np.zeros(1, dtype=np.int64), *(share.row_sizes for share in shares)]).cumsum(),
            column_count=self.n_cols,
            row_count=self.n_rows,
            objective_sense=None if o is None else o.sense,
            objective_constant=objective.constant,
        )
        model = BuiltModel(
            self.attached, self.variables, self.constraints, tables, self.measured, self.reads, self.maps, self.shared
        )
        self.lap('build', 'sink_tables', None)
        return model

    def _stacked(self, shares: Sequence[pl.DataFrame], kind: str) -> pl.DataFrame:
        """Sink table *kind*: *shares* stacked, or the standing build's, the same object, where none of them is new."""
        if self.standing is not None and kind not in self.changed_tables:
            return getattr(self.standing.tables, kind)
        return _stack(shares, kind).rechunk()

    def _variable(self, name: str, v: program.Variable) -> pl.DataFrame:
        """Variable *name*'s share of ``cols``: kept or built.

        One built again at the coordinates it had counts as unchanged for the entries that read it.
        """
        key = 'variable', name
        if (standing := self._standing_with(key, v)) is None:
            self.changed_tables.add('cols')
            share = self._timed('variables', name, self._build_variable, name, v)
            if (before := self.standing) and not _at_the_same_coordinates(self.variables[name], before.variables[name]):
                self.changed.add(name)
                self.changed_coordinates.add(name)
            return share
        was = standing.variables[name]
        placement = self.variables[name] = _renumbered(was, InternalColumn.COL, self.n_cols)
        self.n_cols += placement.height
        self._carry_over(key, 'bounds')
        self.lap('build', 'kept', name)
        return standing.tables.cols.slice(was.start, was.height)

    def _constraint(self, name: str, c: program.Constraint) -> _ConstraintShare:
        """Constraint *name*'s share: kept or built."""
        key = 'constraint', name
        if (standing := self._standing_with(key, c)) is None:
            self.changed_tables |= {'rows', 'matrix'}
            return self._timed('constraints', name, self._build_constraint, name, c)
        was = standing.constraints[name]
        placement = self.constraints[name] = _renumbered(was, InternalColumn.ROW, self.n_rows)
        self.n_rows += placement.height
        self._carry_over(key, 'omitted', 'coefficients', 'constant')
        self.lap('build', 'kept', name)
        return self._kept_constraint(was, placement)

    def _kept_constraint(self, was: Placement, now: Placement) -> _ConstraintShare:
        """The standing share of the constraint built at *was*, its rows and columns numbered as this build has them."""
        assert self.standing is not None, 'only a constraint built before is kept'
        tables, move = self.standing.tables, now.start - was.start
        lo, hi = was.start, was.start + was.height
        matrix, starts = tables.row_chunk(lo, hi)
        first, last = np.searchsorted(tables.qmatrix.get_column(InternalColumn.ROW).to_numpy(), [lo, hi]).tolist()
        rows, quadratic = tables.rows.slice(lo, was.height), tables.qmatrix.slice(first, last - first)
        if move:
            rows, quadratic = (t.with_columns(pl.col(InternalColumn.ROW) + move) for t in (rows, quadratic))
        return _ConstraintShare(rows, self._at_new_columns(matrix), np.diff(starts), self._at_new_columns(quadratic))

    def _objective(self) -> _ObjectiveShare:
        """The objective's share: kept or built."""
        o = self.program.objective
        if o is None:
            return _ObjectiveShare.empty()
        key = 'objective', ''
        if (standing := self._standing_with(key, o)) is None:
            return self._timed('objective', None, self._build_objective, o)
        self.measured.objective_range = standing.measured.objective_range
        tables = standing.tables
        self._carry_over(key)
        self.lap('build', 'kept', 'objective')
        return _ObjectiveShare(
            self._at_new_columns(tables.obj), self._at_new_columns(tables.quad), tables.objective_constant
        )

    def _sos(self) -> pl.DataFrame:
        """Every set: the standing build's where no column moved, else built."""
        if self.standing is not None and self.column_moves is None and not self.changed_coordinates:
            return self.standing.tables.sos
        return _stack(
            [
                self._timed('sos', name, self._build_sos, s, self.program.variables[s.variable])
                for name, s in self.program.sos.items()
            ],
            'sos',
        )

    def _standing_with(self, key: EntryKey, entry: object) -> BuiltModel | None:
        """The standing build where it holds *entry* as this one would build it: defined as it was, its structure as it was, with the numbers it has now."""
        reads, standing = self._reads(key, entry), self.standing
        if standing is None or key in self.to_build:
            return None
        if not reads.structure_stands(self.changed, self.changed_coordinates):
            return None
        was = entry_of(standing.attached.program, key)
        return standing if entry is was or entry == was else None

    def _reads(self, key: EntryKey, entry: object) -> Reads:
        """What *entry* reads, worked out once for as long as it is the same object."""
        if key not in self.reads:
            had = None if self.standing is None else self.standing.reads.get(key)
            self.reads[key] = had if had is not None and had.entry is entry else Reads.of(entry)
        return self.reads[key]

    def _carry_over(self, key: EntryKey, *measured: str) -> None:
        """What the standing build knew of an entry kept: each of *measured*, a field of [`Measured`][], and its map.

        The objective's map counts columns from the first, so it holds only where none moved.
        """
        assert self.standing is not None, 'only an entry built before is kept'
        kind, name = key
        for known in measured:
            if name in (had := getattr(self.standing.measured, known)):
                getattr(self.measured, known)[name] = had[name]
        entry_map, moves = self.standing.maps.get(key), None if kind == 'variable' else self.column_moves
        if entry_map is not None and not (kind == 'objective' and moves is not None):
            self.maps[key] = entry_map if moves is None else entry_map.at_columns(lambda at: at + moves[at])

    def _column_moves(self) -> np.ndarray | None:
        """How far each column of the standing build moves in this one, or ``None`` where none does; read only at a variable that kept its coordinates."""
        if self.standing is None:
            return None
        moves = [(self.variables[name].start - was.start, was.height) for name, was in self.standing.variables.items()]
        if not any(move for move, height in moves if height):
            return None
        return np.repeat(*np.array(moves, dtype=np.int32).T)

    def _at_new_columns(self, table: pl.DataFrame) -> pl.DataFrame:
        """*table* of the standing build, each column index in it the one this build gives."""
        if self.column_moves is None:
            return table
        indices = [
            c for c in table.columns if c in {InternalColumn.COL, InternalColumn.SMALLER_COL, InternalColumn.LARGER_COL}
        ]
        moves = pl.Series(self.column_moves)
        return table.with_columns(table.get_column(c) + moves.gather(table.get_column(c)) for c in indices)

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
        placement = self.variables[name] = self._variable_placement(name, v)
        self.n_cols += placement.height
        return self._bounds(name, v, placement)

    def _variable_placement(self, name: str, v: program.Variable) -> Placement:
        """The coordinates of variable *name*, numbered after the columns there are."""
        if is_empty(v, self.attached):
            index = self._empty_table(v.dims, InternalColumn.COL)
        else:
            index = conditions.table(self.scope, v.dims, v.where, InternalColumn.COL, self.n_cols)
        return conditions.placement(self.scope, ('variable', name), v.dims, v.where, index, self.n_cols)

    def moves(self, name: str, build: BuiltModel) -> bool:
        """Whether variable *name* has other coordinates over the data attached now than in *build*."""
        now = self._variable_placement(name, self.program.variables[name])
        return not _at_the_same_coordinates(now, build.variables[name])

    def _bounds(self, name: str, v: program.Variable, placement: Placement) -> pl.DataFrame:
        """Variable *name*'s share of ``cols``: its bounds read off the data attached now, and its domain.

        Collected in memory: polars 2.0's streaming engine runs that ordered
        join 4.6 to 5.5 times slower on the nodal benchmark at sizes m and l
        (#1857). A bound on an integer column is a [`whole_bound`][].
        """
        if not placement.height:
            return _stack([], 'cols')
        with in_memory():
            bounds = self.builder.bounds(placement.table, name, v).select(
                InternalColumn.COL, *(pl.col(c).cast(pl.Float64) for c in _BOUNDS)
            )
            bounded = conditions.in_position_order(bounds.pipe(collected), InternalColumn.COL)
        if v.domain != 'continuous':
            bounded = bounded.with_columns(pl.Series(c, whole_bound(c, _numbers(bounded, c))) for c in _BOUNDS)
        self.measured.bounds[name] = magnitude_range(*(_numbers(bounded, c) for c in _BOUNDS))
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
            return _NO_ROWS
        return self._constant_and_coefficients(name, c, placement, terms)

    def _empty_table(self, dims: tuple[str, ...], index: str) -> pl.DataFrame:
        """An empty entry's index table, one shared per dimensions and index: building it is most of such an entry's cost."""
        if (dims, index) not in self._empty_tables:
            schema = (
                {d: self.attached.dimensions[d].labels.dtype for d in dims} if dims else {InternalColumn.UNIT: pl.Int64}
            )
            self._empty_tables[dims, index] = pl.DataFrame(schema=schema | {index: pl.Int64})
        return self._empty_tables[dims, index]

    def _lhs_minus_rhs(
        self, name: str, c: program.Constraint, builder: ParametersAsVariables | None = None
    ) -> ExpressionTerms:
        """*c* as the terms of ``lhs - rhs``, which its sense compares with zero, read by *builder* where given."""
        reader, admits = builder or self.builder, builder is not None or declares_quadratic(c)
        lhs = reader.expression(c.lhs, f"constraint '{name}' lhs", admits_quadratic=admits)
        rhs = reader.expression(c.rhs, f"constraint '{name}' rhs", admits_quadratic=admits)
        return lhs - rhs

    def entry_map(self, key: EntryKey, names: tuple[str, ...], build: BuiltModel) -> EntryMap | None:
        """The map of the parameters *names* to the numbers of an entry of *build*, read off the entry with each of them as a variable; ``None`` where that makes a term of a higher degree than two."""
        kind, name = key
        entry, builder = entry_of(self.program, key), ParametersAsVariables.of(self.builder, names, self.n_cols)
        if isinstance(entry, program.Variable):
            sides = zip(_BOUNDS, (entry.lower, entry.upper), strict=True)
            return EntryMap(names, _given({column: self._bound_map(name, side, builder) for column, side in sides}))
        if isinstance(entry, program.Objective):
            if degree_in(names, entry.expression) > 2:
                return None
            terms = builder.expression(entry.expression, 'objective', admits_quadratic=True)
            constants = [
                p.table.select(_ONLY_ROW, pl.col(InternalColumn.CONSTANT_TERM).fill_null(0.0)) for p in terms.constant
            ]
            linear, pairs, products = self._terms_for_a_map(_ONE_ROW, terms, names)
            constant, costs = self._constant_map(_ONE_ROW, linear, constants), self._coefficient_map(0, linear, pairs)
            maps = {InternalColumn.CONSTANT: constant, InternalColumn.COEFFICIENT: costs}
            return EntryMap(names, _given(maps), products=products)
        assert isinstance(entry, program.Constraint), f'the {kind} {name!r} has no number that a value gives'
        if max(degree_in(names, side) for side in (entry.lhs, entry.rhs)) > 2:
            return None
        rows, terms = build.constraints[name], self._lhs_minus_rhs(name, entry, builder)
        query, _ = constant_query(self.scope, rows.table, terms.constant, entry)
        beside = [query.select(InternalColumn.ROW, InternalColumn.CONSTANT)]
        linear, pairs, products = self._terms_for_a_map(rows, terms, names)
        constants = self._constant_map(rows, linear, beside, sign=-1.0)
        if (coefficients := self._coefficient_map(rows.start, linear, pairs)) is None:
            return EntryMap(names, _given({InternalColumn.CONSTANT: constants}), products=products)
        position, there = positions_among(build.tables.cells(rows.start, rows.start + rows.height), coefficients.at)
        cells = np.divmod(coefficients.at, self.n_cols)
        coefficients = replace(coefficients, at=position[there])
        maps = {InternalColumn.CONSTANT: constants, InternalColumn.COEFFICIENT: coefficients}
        return EntryMap(names, _given(maps), np.flatnonzero(there), cells, products)

    def _bound_map(
        self, name: str, side: program.Expression | None, builder: ParametersAsVariables
    ) -> LinearMap | None:
        """The map of the parameters *builder* reads as variables to one *side* of variable *name*'s bounds: a value is a bound as it stands, and a number a lookup is given for no row is no value's."""
        if side is None:
            return None
        placement = self.variables[name]
        rows = replace(placement, table=placement.table.rename({InternalColumn.COL: InternalColumn.ROW}))
        read = replace(side, fill=None) if isinstance(side, program.Join) else side
        terms = builder.expression(read, f"bounds of variable '{name}'")
        return self._constant_map(rows, self._linear_query(rows, terms.linear), [])

    def _terms_for_a_map(
        self, rows: Placement, terms: ExpressionTerms, names: tuple[str, ...]
    ) -> tuple[pl.LazyFrame | None, pl.LazyFrame | None, tuple[Ints, Ints] | None]:
        """What *terms*, read with the parameters *names* as variables, give at each of *rows*, for [`_constant_map`][] and [`_coefficient_map`][].

        The linear terms, a product of two values among them as one column more
        after those of *names*; the products of a value and a variable of the
        model; and the positions of the two values in each of the first.
        """
        linear, quadratic = self._linear_query(rows, terms.linear), self._quadratic_query(rows, terms.quadratic)
        if quadratic is None:
            return linear, None, None
        n, smaller = self.n_cols, pl.col(InternalColumn.SMALLER_COL)
        pairs = collected(quadratic.filter(pl.col(InternalColumn.LARGER_COL) >= n))
        products = pairs.filter(smaller >= n)
        if not products.height:
            return linear, pairs.lazy(), None
        first = n + sum(self.attached.parameter_rows[name] for name in names)
        columns = pl.Series(InternalColumn.COL, np.arange(first, first + products.height), _DTYPES[InternalColumn.COL])
        placed = products.lazy().select(InternalColumn.ROW, columns, InternalColumn.COEFFICIENT)
        one, other = (
            products.get_column(column).cast(pl.Int64).to_numpy() - n
            for column in (InternalColumn.SMALLER_COL, InternalColumn.LARGER_COL)
        )
        linear = placed if linear is None else pl.concat([linear, placed])
        return linear, pairs.lazy().filter(smaller < n), (one, other)

    def _constant_map(
        self, rows: Placement, linear: pl.LazyFrame | None, beside: Sequence[pl.LazyFrame], sign: float = 1.0
    ) -> LinearMap | None:
        """The map of the values in *linear* to the number each of *rows* has with no variable, times *sign*, offset by *beside*, each as ``(ROW, number)``."""
        n, row = self.n_cols, pl.col(InternalColumn.ROW) - rows.start
        column, number = pl.col(InternalColumn.COL).cast(pl.Int64), pl.col(InternalColumn.COEFFICIENT) * sign
        return LinearMap.read(
            None if linear is None else linear.filter(column >= n).select(row, column - n, number),
            pl.concat(beside).with_columns(row) if beside else None,
        )

    def _coefficient_map(self, start: int, linear: pl.LazyFrame | None, pairs: pl.LazyFrame | None) -> LinearMap | None:
        """The map of the values in *pairs* to the coefficients of the model's own columns, offset by *linear*, each at its row, counted from *start*, times the columns there are, plus its column."""
        n, row, number = self.n_cols, pl.col(InternalColumn.ROW) - start, pl.col(InternalColumn.COEFFICIENT)
        column, smaller, larger = (
            pl.col(c).cast(pl.Int64)
            for c in (InternalColumn.COL, InternalColumn.SMALLER_COL, InternalColumn.LARGER_COL)
        )
        return LinearMap.read(
            None if pairs is None else pairs.select(row * n + smaller, larger - n, number),
            None if linear is None else linear.filter(column < n).select(row * n + column, number),
        )

    def _constant_and_coefficients(
        self, name: str, c: program.Constraint, placement: Placement, terms: ExpressionTerms
    ) -> _ConstraintShare:
        """Constraint *name*'s ``rows``, matrix share and quadratic share, read off *terms* of ``lhs - rhs``.

        The queries are gathered into one collect and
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
        pairs = (InternalColumn.ROW, InternalColumn.SMALLER_COL, InternalColumn.LARGER_COL)
        return _ConstraintShare(
            rows,
            coefficients.table.select(InternalColumn.COL, InternalColumn.COEFFICIENT),
            _row_sizes(coefficients.table, placement),
            collapsed[pairs].table if quadratic else _stack([], 'qmatrix'),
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
        write. The linear part needs no order; the quadratic part is sorted so that
        [`same_structure`][specsolve._sinks.tables.SinkTables.same_structure]
        compares it, a pair one row at the coefficient written, not halved.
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
        ordered = conditions.in_position_order(linear.table, InternalColumn.COL)
        return _ObjectiveShare(ordered, quadratic.table, constant)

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


@dataclass(frozen=True)
class Reads:
    """The names an *entry* of a program reads, by what a change of one does to it."""

    entry: object
    #: Those that may decide its structure, the coordinates it is built at and the places of its coefficients: everything but `arithmetic`.
    structure: frozenset[str]
    #: The parameters it only does arithmetic with, so new values at the same coordinates change numbers alone.
    arithmetic: frozenset[str]

    @classmethod
    def of(cls, entry: object) -> Reads:
        """What *entry*, a part of a program, reads.

        Every string anywhere in it counts, so a name cannot be missed. One
        that names nothing, such as a label a condition compares with, costs
        at most a build that was not needed. A parameter a condition reads is
        part of the structure, whichever way the condition reads it.
        """
        structure, arithmetic, seen = set[str](), set[str](), set[tuple[int, bool]]()

        def visit(node: object, in_condition: bool) -> None:
            if isinstance(node, str):
                structure.add(node)
            elif isinstance(node, tuple):
                for part in node:
                    visit(part, in_condition)
            elif isinstance(node, program.ParameterReference) and not in_condition:
                arithmetic.add(node.name)
                visit(node.dims, in_condition)
            elif is_dataclass(node) and (id(node), in_condition) not in seen:
                seen.add((id(node), in_condition))
                for part in vars(node).values():
                    visit(part, in_condition or isinstance(node, program.Mask))

        visit(entry, False)
        return cls(entry, frozenset(structure), frozenset(arithmetic))

    def structure_stands(self, changed: Collection[str], changed_coordinates: Collection[str]) -> bool:
        """Whether an entry with these reads has the structure it had, once those *changed* read otherwise, some with other labels or with rows at other coordinates."""
        return self.structure.isdisjoint(changed) and self.arithmetic.isdisjoint(changed_coordinates)


def entry_of(
    compiled: program.Program, key: EntryKey
) -> program.Variable | program.Constraint | program.Objective | None:
    """The entry of *compiled* under *key*, or ``None`` without one."""
    kind, name = key
    if kind == 'objective':
        return compiled.objective
    return (compiled.variables if kind == 'variable' else compiled.constraints).get(name)


def _shared_expressions(compiled: program.Program) -> frozenset[str]:
    """The named expressions the math of *compiled* reads more than once."""
    reads = Counter(n.name for n in program.walk(*compiled.roots) if isinstance(n, program.ExpressionReference))
    return frozenset(name for name, count in reads.items() if count > 1)


def _at_the_same_coordinates(placement: Placement, was: Placement) -> bool:
    """Whether an entry holds the coordinates it *was* built at, in the same order."""
    if placement.height != was.height:
        return False
    keys = placement.dims or (InternalColumn.UNIT,)
    now, before = (p.table.select(*keys).pipe(collected) for p in (placement, was))
    return now.schema == before.schema and now.equals(before)


def _renumbered(was: Placement, index: str, start: int) -> Placement:
    """*was* with its *index* running from *start*."""
    if was.start == start:
        return was
    return replace(was, table=was.table.with_columns(pl.col(index) + (start - was.start)), start=start)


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
    A term is owed its rows, inside its regions, where it carries a parameter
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
        if p.regions:
            inside = InternalColumn.IN_REGION.of(i)
            claimed = where_present(scope.product(c.dims), p.regions).select(*c.dims)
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


def _numbers(table: pl.DataFrame, column: str) -> Floats:
    """*column* of *table*, whole and with no null, as numpy reads it."""
    return table.get_column(column).to_numpy()


def whole_bound(side: str, bounds: Floats) -> Floats:
    """Each of *bounds*, the lower or the upper ones by *side*, as a whole number.

    HiGHS answers a fractional bound on an integer column as optimal with no
    feasible values, so such a bound is the nearest whole number within 1e-6,
    HiGHS's ``mip_feasibility_tolerance``, and otherwise rounded into the range.
    """
    nearest, inward = np.round(bounds), (np.ceil if side == InternalColumn.LB else np.floor)(bounds)
    with np.errstate(invalid='ignore'):
        return np.where(np.abs(bounds - nearest) <= 1e-6, nearest, inward)


def _given(maps: Mapping[InternalColumn, LinearMap | None]) -> dict[InternalColumn, LinearMap]:
    """Those of *maps* that give a number."""
    return {column: m for column, m in maps.items() if m is not None}


def magnitude_range(*numbers: Floats) -> tuple[float, float] | None:
    """The smallest and largest finite nonzero magnitude in *numbers*, as a solver prints them, or ``None``."""
    kept = [m[np.isfinite(m) & (m != 0)] for m in map(np.abs, numbers)]
    extremes = [(float(m.min()), float(m.max())) for m in kept if m.size]
    return (min(low for low, _ in extremes), max(high for _, high in extremes)) if extremes else None


def _magnitude_extremes(column: str) -> list[pl.Expr]:
    """[`InternalColumn.LOW`][] and [`InternalColumn.HIGH`][], what [`magnitude_range`][] gives of *column*.

    Expressions rather than a query, so they ride on whichever collect reads the table.
    """
    magnitudes = pl.col(column).filter(pl.col(column).is_finite() & (pl.col(column) != 0)).abs()
    return [magnitudes.min().alias(InternalColumn.LOW), magnitudes.max().alias(InternalColumn.HIGH)]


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
    extremes = magnitude_range(_numbers(share, InternalColumn.COEFFICIENT)) if repeated else _read_range(facts)
    return _CollapsedShare(share, extremes)


def _row_sizes(coefficients: pl.DataFrame, placement: Placement) -> Ints:
    """How many of *coefficients*, which ascend in ``InternalColumn.ROW``, each row of *placement* owns."""
    rows = coefficients.get_column(InternalColumn.ROW).to_numpy()
    return np.bincount(rows - placement.start, minlength=placement.height)


def _stack(tables: Sequence[pl.DataFrame], kind: str) -> pl.DataFrame:
    """Concatenate *tables*, or an empty table of sink table *kind* when there are none."""
    if tables:
        return pl.concat(tables)
    return pl.DataFrame(schema={name: _DTYPES[name] for name in _SCHEMAS[kind]})


#: The share of a constraint with no row.
_NO_ROWS = _ConstraintShare(
    _stack([], 'rows'),
    _stack([], 'matrix').drop(InternalColumn.ROW),
    np.zeros(0, dtype=np.int64),
    _stack([], 'qmatrix'),
)

#: The objective as a constraint of one row, for its map.
_ONLY_ROW = pl.lit(0, dtype=pl.Int64).alias(InternalColumn.ROW)
_ONE_ROW = conditions.Placement((), pl.select(_ONLY_ROW).lazy(), 0, 1, None)
