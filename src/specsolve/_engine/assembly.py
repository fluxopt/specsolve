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
from functools import cached_property
from typing import TYPE_CHECKING, Any, get_args

import numpy as np
import polars as pl
from mathspec import program

from specsolve import _sinks as sinks
from specsolve._answer.result import Diagnostics
from specsolve._attached import Positions, declares_quadratic, nodes_in
from specsolve._collect import collected, collected_all, collected_groups, in_memory
from specsolve._engine import conditions
from specsolve._engine.attaching import is_empty
from specsolve._engine.factored import Factored, coefficient_columns, holds_factors, places_of, values_of
from specsolve._engine.queries import QueryBuilder
from specsolve._engine.scope import Scope, join_on, missing_value
from specsolve._engine.terms import NO_ROW, ExpressionTerms, Term, constant_scalar, presences_of, where_present
from specsolve._messages import non_finite_message, sparse_divisor_message, uncovered_constant_message
from specsolve._names import InternalColumn
from specsolve._sinks.tables import SENSE, rows_of
from specsolve.errors import DataError

if TYPE_CHECKING:
    from collections.abc import Callable, Collection, Iterator, Mapping, Sequence

    from polars._typing import PolarsDataType

    from specsolve._attached import AttachedSources
    from specsolve._clock import Lap, Step
    from specsolve._engine.conditions import Placement
    from specsolve._engine.factored import NumberColumns
    from specsolve._engine.terms import Values
    from specsolve._sinks.tables import Floats, Ints


@dataclass(frozen=True)
class _ConstraintShare:
    """A constraint's share of the sink tables: its ``rows``, its part of the matrix, how many coefficients each row owns there, and its part of the quadratic matrix."""

    rows: pl.DataFrame
    matrix: pl.DataFrame
    row_sizes: Ints
    quadratic: pl.DataFrame

    def numbers(self) -> NumberColumns:
        """The columns of the share a parameter may be in, each coefficient with its row in the constraint."""
        return {
            InternalColumn.CONSTANT: _numbers(self.rows, InternalColumn.CONSTANT),
            InternalColumn.ROW: rows_of(self.row_sizes),
            InternalColumn.COL: _numbers(self.matrix, InternalColumn.COL),
            InternalColumn.COEFFICIENT: _numbers(self.matrix, InternalColumn.COEFFICIENT),
        }


@dataclass(frozen=True)
class _ObjectiveShare:
    """The objective's share of the sink tables: its linear part ``(COL, COEFFICIENT)``, quadratic part ``(SMALLER_COL, LARGER_COL, COEFFICIENT)`` and constant."""

    linear: pl.DataFrame
    quadratic: pl.DataFrame
    constant: float

    def numbers(self) -> NumberColumns:
        """The columns of the share a parameter may be in, the objective as a constraint of one row."""
        return {
            InternalColumn.CONSTANT: np.array([self.constant]),
            InternalColumn.ROW: np.zeros(self.linear.height, dtype=np.int64),
            InternalColumn.COL: _numbers(self.linear, InternalColumn.COL),
            InternalColumn.COEFFICIENT: _numbers(self.linear, InternalColumn.COEFFICIENT),
        }

    @classmethod
    def empty(cls) -> _ObjectiveShare:
        """The share of a spec that declares no objective."""
        return cls(_EMPTY['obj'], _EMPTY['quad'], 0.0)


@dataclass(frozen=True)
class _CollapsedShare:
    """A part of a share with its repeats summed and its zeros dropped, and the range of its coefficients' magnitudes."""

    table: pl.DataFrame
    #: ``None`` where it has no coefficient.
    magnitude_range: tuple[float, float] | None


#: An entry by its kind and its name, ``''`` for the objective's.
type EntryKey = tuple[str, str]

type Entry = program.Variable | program.Constraint | program.Objective

#: What each share of an entry is keyed by: a constraint's coefficients, its products of two variables and its constants, then the objective's.
_CELL = (InternalColumn.ROW, InternalColumn.COL)
_ROW_PAIR = (InternalColumn.ROW, InternalColumn.SMALLER_COL, InternalColumn.LARGER_COL)
_ROW = (InternalColumn.ROW,)
_COLUMN = (InternalColumn.COL,)
_PAIR = (InternalColumn.SMALLER_COL, InternalColumn.LARGER_COL)
_NO_KEY: tuple[str, ...] = ()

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

#: Each of those tables with no row, built once, since a small build would spend its time on them.
_EMPTY = {kind: pl.DataFrame(schema={name: _DTYPES[name] for name in names}) for kind, names in _SCHEMAS.items()}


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

    def keep(self, was: Measured, kind: str, name: str) -> None:
        """What *was* measured of an entry this build takes from the one before."""
        if kind == 'objective':
            self.objective_range = was.objective_range
            return
        for known in ('bounds',) if kind == 'variable' else ('omitted', 'coefficients', 'constant'):
            if name in (had := getattr(was, known)):
                getattr(self, known)[name] = had[name]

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
    #: What the build measured about itself.
    measured: Measured
    #: What each entry reads.
    reads: Mapping[EntryKey, Reads]
    #: The shares of each entry a build read by row, by what a share is keyed by, for an update that gives the factors other values: none of an entry whose terms hold no factor, and no entry of a build no other stood before.
    factored: Mapping[EntryKey, Mapping[tuple[str, ...], Factored]]


class Assembly:
    """One build in progress: the mutable half, discarded once [`run`][] has frozen it.

    The index tables fill as it goes, because an entry built later reads what
    earlier ones produced. Given the *standing* build of an update, it takes
    from that each entry whose structure stands, *kept* as it is or *revalued*
    with the numbers it has now, and builds the others. The new numbers of the
    revalued ones go into the stacked tables in one step.

    A build with no standing one reads no value by row, which takes a build
    of 2.1 million columns 17% longer (#2552): it multiplies each value into
    its number and keeps no share. The first update that gives an entry other
    numbers builds it by row, and the updates after revalue it.
    """

    def __init__(
        self, attached: AttachedSources, measured: Measured, lap: Lap, standing: BuiltModel | None = None
    ) -> None:
        """Start a build of the program *attached* holds, the expressions it reads twice collected into memory.

        *measured* takes the parameters attached short of their product now,
        and what the build measures as it goes; *lap* ends a lap of ``build``
        at each step.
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
        self.builder = QueryBuilder(self.scope, builds=True, shared=attached.plan.shared, by_row=standing is not None)
        #: The sets of [`Change`][specsolve._attached.Change]. A variable built at other coordinates than it had joins both.
        self.changed, self.changed_coordinates = set[str](), set[str]()
        if attached.change is not None:
            self.changed |= attached.change.names
            self.changed_coordinates |= attached.change.at_other_coordinates
        #: Reads the terms of an entry whose structure stands, for their factors and constants: none of its queries of a variable runs.
        self.reader = QueryBuilder(self.scope, builds=True, changed=self.changed)
        self.n_cols = 0
        self.n_rows = 0
        self.n_sets = 0
        self._empty_tables = {}
        #: How far each column of the standing build moves in this one, or `None` where none does.
        self.column_moves: Ints | None = None
        self.reads = _reads_of(self.program, standing)
        self.factored: dict[EntryKey, dict[tuple[str, ...], Factored]] = {}
        #: What each pair of a factor's values now and in the standing build came to, as entries share factors.
        self._compared_values: dict[tuple[int, int], Values | None] = {}
        #: Whether each pair of a factor's values now and in the standing build leaves the rows of a share standing, read under a divisor or not.
        self._rows_standing: dict[tuple[int, int, bool], bool] = {}
        #: The values of each parameter an update read off its table, as attached now.
        self._values_now: dict[str, Values] = {}
        #: The new share of products of two variables of each revalued entry that has one.
        self.new_products: dict[EntryKey, pl.DataFrame] = {}
        self.standing = standing
        #: The kinds with an entry that is built, so every kind without a standing build.
        self.kinds_built = {'variable', 'constraint', 'objective'} if standing is None else set[str]()
        #: The columns with new numbers of each revalued entry, in the order the entries have in the tables.
        self.new_numbers: dict[EntryKey, NumberColumns] = {}

    def run(self) -> BuiltModel:
        """Build every entry, then freeze what they produced; one that raises returns no model.

        Variables and constraints build in the order of the [`AttachPlan`][specsolve._attached.AttachPlan]. Quadratic constraints build
        last, so their rows are a contiguous tail a sink takes as a slice. The
        matrix and ``rows`` leave in ``(ROW, COL)`` order, as ``SinkTables``
        promises: each constraint's share is in that order, over the rows after
        the last one's. The result is what a build of the same data from the start gives.
        """
        variables = self.program.variables
        cols = {name: self._variable(name, variables[name]) for name in self.attached.plan.variable_order}
        self.column_moves = self._column_moves()
        sos = self._sos()
        constraints = self.program.constraints
        shares = {name: self._constraint(name, constraints[name]) for name in self.attached.plan.constraint_order}
        objective = self._objective()

        tables = self._revalued(self._stacked(cols, sos, shares, objective))
        self.measured.columns = self.n_cols
        self.measured.rows = self.n_rows
        self.measured.nonzeros = tables.matrix.height
        model = BuiltModel(
            self.attached, self.variables, self.constraints, tables, self.measured, self.reads, self.factored
        )
        self.lap('build', 'sink_tables', None)
        return model

    def _stacked(
        self,
        cols: Mapping[str, pl.DataFrame | None],
        sos: pl.DataFrame | None,
        constraints: Mapping[str, _ConstraintShare | None],
        objective: _ObjectiveShare | None,
    ) -> sinks.SinkTables:
        """The sink tables of these shares, ``None`` for one taken from the standing build, at the numbers it has there.

        A table none of whose shares is new is the standing build's, the same
        object. A build from the start leaves all but the matrix in the pieces
        they came in, as a solver reads them once.
        """

        def whole(shares: Sequence[pl.DataFrame], kind: str) -> pl.DataFrame:
            table = _stack(shares, kind)
            return table if self.standing is None and kind != 'matrix' else table.rechunk()

        moved = self.column_moves is not None
        tables = dict[str, Any]()  # pyrefly: ignore[explicit-any] — each a field's own type
        if 'constraint' in self.kinds_built or moved:
            shares = [share or self._standing_constraint(name) for name, share in constraints.items()] or [_NO_ROWS]
            tables |= {
                'rows': whole([share.rows for share in shares], 'rows'),
                'matrix': whole([share.matrix for share in shares], 'matrix'),
                'qmatrix': whole([share.quadratic for share in shares], 'qmatrix'),
                'row_starts': _row_starts([share.row_sizes for share in shares]),
                'row_count': self.n_rows,
            }
        self.lap('build', 'matrix', None)
        if 'variable' in self.kinds_built:
            columns = [self._standing_cols(name) if share is None else share for name, share in cols.items()]
            tables |= {'cols': whole(columns, 'cols'), 'column_count': self.n_cols}
        if sos is not None:
            tables['sos'] = sos
        if 'objective' in self.kinds_built or moved:
            share = objective or self._standing_objective()
            tables |= {'obj': share.linear, 'quad': share.quadratic, 'objective_constant': share.constant}
        if self.standing is None:
            o = self.program.objective
            return sinks.SinkTables(**tables, objective_sense=None if o is None else o.sense)
        return replace(self.standing.tables, **tables) if tables else self.standing.tables

    def _revalued(self, tables: sinks.SinkTables) -> sinks.SinkTables:
        """*tables* with the new numbers of each revalued entry in the place of the ones it had."""
        if not self.new_numbers and not self.new_products:
            return tables
        if ('objective', '') in self.new_products:
            tables = replace(tables, quad=self.new_products['objective', ''])
        if any(kind == 'constraint' for kind, _ in self.new_products):
            tables = replace(tables, qmatrix=self._with_new_products(tables.qmatrix))
        new: dict[str, object] = {}
        if bounds := {c: runs for c in _BOUNDS if (runs := self._new_runs('variable', c))}:
            new['cols'] = _with_columns(tables.cols, bounds)
        if constants := self._new_runs('constraint', InternalColumn.CONSTANT):
            new['rows'] = _with_columns(tables.rows, {InternalColumn.CONSTANT: constants})
        if self._new_runs('constraint', InternalColumn.COEFFICIENT):
            new['matrix'], new['row_starts'] = self._revalued_matrix(tables)
        objective = self.new_numbers.get(('objective', ''), {})
        if InternalColumn.COEFFICIENT in objective:
            new['obj'] = _coefficients(objective)
        if InternalColumn.CONSTANT in objective:
            new['objective_constant'] = float(objective[InternalColumn.CONSTANT][0])
        return tables.with_numbers(new)

    def _with_new_products(self, qmatrix: pl.DataFrame) -> pl.DataFrame:
        """*qmatrix* with the new share of each revalued constraint in the place of the one it had."""
        rows = qmatrix.get_column(InternalColumn.ROW).to_numpy()
        pieces, end = list[pl.DataFrame](), 0
        for name, placement in self.constraints.items():
            if ('constraint', name) in self.new_products:
                first, last = np.searchsorted(rows, [placement.start, placement.start + placement.height]).tolist()
                pieces += [
                    qmatrix.slice(end, first - end),
                    self.new_products['constraint', name].select(qmatrix.columns),
                ]
                end = last
        return pl.concat([*pieces, qmatrix.slice(end)]).rechunk()

    def _new_runs(self, kind: str, column: InternalColumn) -> list[tuple[slice, np.ndarray]]:
        """The new numbers in *column* of each entry of *kind* that has some, at the run of solver indices it takes."""
        placements = self.variables if kind == 'variable' else self.constraints
        new = {
            name: numbers[column]
            for (of, name), numbers in self.new_numbers.items()
            if of == kind and column in numbers
        }
        return [(slice(p.start, p.start + p.height), new[name]) for name, p in placements.items() if name in new]

    def _revalued_matrix(self, tables: sinks.SinkTables) -> tuple[pl.DataFrame, Ints]:
        """The matrix and its row starts, a constraint's new coefficients in the place of all it had.

        A coefficient that became zero leaves the matrix, and one that was zero
        enters it, so a constraint with either gives each with its column, and
        the rows are counted again. Where none has, the matrix keeps its
        columns and its rows.
        """
        starts = tables.row_starts

        def at_new_coefficients(column: InternalColumn) -> np.ndarray:
            runs = self._new_runs('constraint', column)
            of_each = [(slice(int(starts[at.start]), int(starts[at.stop])), new) for at, new in runs]
            return _with_runs(_numbers(tables.matrix, column), of_each)

        if not self._new_runs('constraint', InternalColumn.COL):
            coefficients = pl.Series(InternalColumn.COEFFICIENT, at_new_coefficients(InternalColumn.COEFFICIENT))
            return tables.matrix.with_columns(coefficients), starts
        columns = {c: at_new_coefficients(c) for c in (InternalColumn.COL, InternalColumn.COEFFICIENT)}
        rows = self._new_runs('constraint', InternalColumn.ROW)
        sizes = [(at, np.bincount(row, minlength=at.stop - at.start)) for at, row in rows]
        return _coefficients(columns), _row_starts([_with_runs(np.diff(starts), sizes)])

    def _variable(self, name: str, v: program.Variable) -> pl.DataFrame | None:
        """Variable *name*'s share of ``cols``, built, or ``None`` where it is taken from the standing build.

        One built again at the coordinates it had counts as unchanged for the entries that read it.
        """
        key = 'variable', name
        if self._structure_stands(key):
            placement = _renumbered(self._standing_build.variables[name], InternalColumn.COL, self.n_cols)
            self.variables[name] = placement
            new = self._take_over(key, placement.height)
            if new is not None:
                self.n_cols += placement.height
                if new:
                    bounds = self._standing_numbers(key) | new
                    self.measured.bounds[name] = magnitude_range(*(bounds[c] for c in _BOUNDS))
                return None
        self.kinds_built.add('variable')
        share = self._timed('variables', name, self.scope.most_rows(v.dims), self._build_variable, name, v)
        standing = self.standing
        if standing is not None and not self.variables[name].holds_the_coordinates_of(standing.variables[name]):
            self.changed.add(name)
            self.changed_coordinates.add(name)
        return share

    def _constraint(self, name: str, c: program.Constraint) -> _ConstraintShare | None:
        """Constraint *name*'s share, built, or ``None`` where it is taken from the standing build."""
        key = 'constraint', name
        if self._structure_stands(key):
            placement = _renumbered(self._standing_build.constraints[name], InternalColumn.ROW, self.n_rows)
            self.constraints[name] = placement
            new = self._take_over(key, placement.height)
            if new is not None:
                self.n_rows += placement.height
                if InternalColumn.CONSTANT in new:
                    self.measured.constant[name] = magnitude_range(new[InternalColumn.CONSTANT])
                if InternalColumn.COEFFICIENT in new:
                    self.measured.coefficients[name] = magnitude_range(new[InternalColumn.COEFFICIENT])
                return None
        self._to_build(key)
        return self._timed(
            'constraints', name, self.scope.most_rows(c.dims, c.lhs, c.rhs), self._build_constraint, name, c
        )

    def _objective(self) -> _ObjectiveShare | None:
        """The objective's share, built, or ``None`` where it is taken from the standing build."""
        o, key = self.program.objective, ('objective', '')
        if o is None:
            return _ObjectiveShare.empty()
        if self._structure_stands(key):
            new = self._take_over(key, 1)
            if new is not None:
                if InternalColumn.COEFFICIENT in new:
                    self.measured.objective_range = magnitude_range(new[InternalColumn.COEFFICIENT])
                return None
        self._to_build(key)
        return self._timed('objective', None, self.scope.most_rows((), o.expression), self._build_objective, o)

    def _to_build(self, key: EntryKey) -> None:
        """Note that entry *key* is built, and that it is read by row where this build reads so, whatever shares it then has."""
        self.kinds_built.add(key[0])
        if self.builder.by_row:
            self.factored[key] = {}

    def _sos(self) -> pl.DataFrame | None:
        """Every set, built, or ``None`` where no column moved, so the standing build has them."""
        if self.standing is not None and self.column_moves is None and not self.changed_coordinates:
            return None
        return _stack(
            [
                self._timed('sos', name, self.variables[s.variable].height, self._build_sos, s)
                for name, s in self.program.sos.items()
            ],
            'sos',
        )

    @property
    def _standing_build(self) -> BuiltModel:
        """The standing build, where an entry's structure stands in it."""
        assert self.standing is not None, 'no structure stands without a standing build'
        return self.standing

    def _standing_cols(self, name: str) -> pl.DataFrame:
        """Variable *name*'s share of ``cols`` in the standing build."""
        placement = self._standing_build.variables[name]
        return self._standing_build.tables.cols.slice(placement.start, placement.height)

    def _standing_constraint(self, name: str) -> _ConstraintShare:
        """Constraint *name*'s share in the standing build, its rows and columns numbered as this build has them."""
        tables, placement = self._standing_build.tables, self._standing_build.constraints[name]
        lo, hi = placement.start, placement.start + placement.height
        matrix, starts = tables.row_chunk(lo, hi)
        first, last = np.searchsorted(tables.qmatrix.get_column(InternalColumn.ROW).to_numpy(), [lo, hi]).tolist()
        rows, quadratic = tables.rows.slice(lo, placement.height), tables.qmatrix.slice(first, last - first)
        if move := self.constraints[name].start - lo:
            rows, quadratic = (t.with_columns(pl.col(InternalColumn.ROW) + move) for t in (rows, quadratic))
        return _ConstraintShare(rows, self._at_new_columns(matrix), np.diff(starts), self._at_new_columns(quadratic))

    def _standing_objective(self) -> _ObjectiveShare:
        """The objective's share in the standing build, its columns numbered as this build has them.

        A build leaves the linear part in no order, and this sorts it: at 1.2
        million variables a later change of costs then takes 50 ms, and 350 ms
        without (#2507).
        """
        tables = self._standing_build.tables
        linear, quadratic = (self._at_new_columns(t) for t in (tables.obj, tables.quad))
        linear = conditions.in_position_order(linear, InternalColumn.COL)
        return _ObjectiveShare(linear, quadratic, tables.objective_constant)

    def _standing_numbers(self, key: EntryKey) -> NumberColumns:
        """The numbers entry *key* has in the standing build, in the columns a parameter may be in."""
        kind, name = key
        if kind == 'variable':
            cols = self._standing_cols(name)
            return {c: _numbers(cols, c) for c in _BOUNDS}
        return (self._standing_objective() if kind == 'objective' else self._standing_constraint(name)).numbers()

    def _structure_stands(self, key: EntryKey) -> bool:
        """Whether the standing build holds entry *key* as this one would build it but for its numbers: defined as it was, its structure as it was."""
        reads = self.reads[key]
        return (
            self.standing is not None
            and reads is self.standing.reads[key]
            and reads.structure_stands(self.changed, self.changed_coordinates)
        )

    @in_memory()
    def _take_over(self, key: EntryKey, height: int) -> NumberColumns | None:
        """Take an entry of *height* rows or columns whose structure stands from the standing build, or return ``None`` where it is to be built: its factors are not the ones it had, or its numbers changed and the standing build read it by no row.

        Returns the columns with new numbers, none for an entry that is kept.
        What the standing build knew of the entry carries over to this one. It
        collects in memory at any size, since the values it reads are there.
        """
        standing = self._standing_build
        by_row = key in standing.factored
        factored = {keys: self._at_new_places(share) for keys, share in standing.factored.get(key, {}).items()}
        new: NumberColumns | None = {}
        if height and self.reads[key].arithmetic & self.changed:
            new = self._numbers_now(key, factored) if by_row or key[0] == 'variable' else None
        if new is None:
            return None
        self.measured.keep(standing.measured, *key)
        if by_row:
            self.factored[key] = factored
        if new:
            self.new_numbers[key] = new
        kind, name = key
        self.lap('build', 'revalued' if new or key in self.new_products else 'kept', name or kind)
        return new

    def _numbers_now(self, key: EntryKey, factored: dict[tuple[str, ...], Factored]) -> NumberColumns | None:
        """The columns in which entry *key*, whose structure stands, has other numbers at the data attached now, with those numbers.

        A variable's bounds are read as a build reads them. Any other entry's
        numbers are the *factored* shares of the standing build at the values
        they read now, which it leaves in *factored*. Where every one is a
        parameter's own table and the constants are among the shares, no query
        of the entry is formed. Otherwise its terms are, for the values a
        query derives and for the constants. ``None`` where the values are not
        at the rows the shares hold them at, or a coefficient reads a value
        that leaves the share without a row a build has ([`_rows_stand`][specsolve._engine.assembly.Assembly._rows_stand]),
        or a share gives a number that is undefined, which the build of the
        entry then refuses in its own words.
        """
        name = key[1]
        entry = self.reads[key].entry
        if isinstance(entry, program.Variable):
            cols, had = self._bounds(name, entry, self.variables[name]), self._standing_cols(name)
            bounds = {c: _numbers(cols, c) for c in _BOUNDS}
            return {c: new for c, new in bounds.items() if not np.array_equal(new, _numbers(had, c))}
        is_objective = isinstance(entry, program.Objective)
        constants = _NO_KEY if is_objective else _ROW
        divisors = divisor_parameters(entry.expression) if is_objective else divisor_parameters(entry.lhs, entry.rhs)
        by_row = constants in factored and all(
            v.parameter or v.reads.isdisjoint(self.changed) for share in factored.values() for v in share.values
        )
        of_share = None if by_row else self._terms_now(key, entry)
        new: NumberColumns = {}
        for keys, share in list(factored.items()):
            if of_share is None:
                now = [self._parameter_now(had) for had in share.values]
            else:
                read = values_of(of_share[keys])
                now = [
                    had if had.reads.isdisjoint(self.changed) else self._aligned(values, had)
                    for values, had in zip(read, share.values, strict=True)
                ]
            if (at := share.at(now)) is None or (keys != constants and not self._rows_stand(share, at, divisors)):
                return None
            if at is not share:
                factored[keys] = at
                changed = [
                    i for i, (had, has) in enumerate(zip(share.values, at.values, strict=True)) if had is not has
                ]
                try:
                    self._take_numbers(key, keys, at, changed, divisors, new)
                except DataError:
                    return None
        if constants not in factored:
            assert of_share is not None, 'an entry with no constants read by row has its terms formed'
            self._take_constants(key, self._constants_now(key, entry, of_share), new)
        return new

    def _terms_now(
        self, key: EntryKey, entry: program.Constraint | program.Objective
    ) -> dict[tuple[str, ...], tuple[Term, ...]]:
        """The terms of *entry* at the data attached now, by what the share each gives is keyed by; no query of them is run."""
        if isinstance(entry, program.Objective):
            terms = self.reader.expression(entry.expression, key[0], admits_quadratic=True)
            return {_COLUMN: terms.linear, _PAIR: terms.quadratic, _NO_KEY: terms.constant}
        terms = self._lhs_minus_rhs(key[1], entry, self.reader)
        return {_CELL: terms.linear, _ROW_PAIR: terms.quadratic, _ROW: terms.constant}

    def _constants_now(
        self,
        key: EntryKey,
        entry: program.Constraint | program.Objective,
        of_share: Mapping[tuple[str, ...], tuple[Term, ...]],
    ) -> Floats:
        """The constants of *entry* as a build reads them, off its terms formed now: of each row of a constraint, or the one of an objective."""
        terms = ExpressionTerms(tuple(p for of in of_share.values() for p in of))
        if isinstance(entry, program.Objective):
            return np.array([-self._objective_constant(entry, terms)[0]])
        subject, placement = f"constraint '{key[1]}'", self.constraints[key[1]]
        return _numbers(self._constants(subject, entry, placement, terms)[0], InternalColumn.CONSTANT)

    def _parameter_now(self, had: Values) -> Values | None:
        """The values *had* were as attached now, at *had*'s rows: *had* itself where they stand, ``None`` at other coordinates."""
        if had.reads.isdisjoint(self.changed):
            return had
        assert had.parameter is not None, 'only values no query derived are read off a parameter'
        if had.parameter not in self._values_now:
            self._values_now[had.parameter] = self.reader.parameter_values(had.parameter)
        return self._aligned(self._values_now[had.parameter], had)

    def _aligned(self, new: Values, had: Values) -> Values | None:
        """*new* at the rows of *had*: *had* itself where every value stands, ``None`` where they are over other coordinates; a pair is compared once, as entries read the same values."""
        pair = id(new), id(had)
        if pair not in self._compared_values:
            ordered = new.at_the_rows_of(had)
            self._compared_values[pair] = had if ordered is not None and ordered.are_those_of(had) else ordered
        return self._compared_values[pair]

    def _rows_stand(self, had: Factored, now: Factored, divisors: Collection[str]) -> bool:
        """Whether *had*, a share of coefficients, has a row for every number its values in *now* give ([`Values.keep_the_rows_of`][specsolve._engine.terms.Values.keep_the_rows_of]); a pair of values is asked once, as entries read the same."""
        for new, was in zip(now.values, had.values, strict=True):
            if new is not was:
                asked = id(new), id(was), not new.reads.isdisjoint(divisors)
                if asked not in self._rows_standing:
                    self._rows_standing[asked] = new.keep_the_rows_of(was, divide=asked[2])
                if not self._rows_standing[asked]:
                    return False
        return True

    def _take_numbers(
        self,
        key: EntryKey,
        keys: tuple[str, ...],
        share: Factored,
        changed: Sequence[int],
        divisors: Collection[str],
        new: NumberColumns,
    ) -> None:
        """Put into *new* the numbers *share*, keyed by *keys*, gives entry *key* at the values it holds now; a share of products goes to ``new_products``.

        *changed* are the positions of the values that are not the ones the
        standing build had. Coefficients that read none of them are taken
        from it ([`_coefficients_now`][specsolve._engine.assembly.Assembly._coefficients_now]).

        Raises:
            DataError: A divisor without a value where the model divided, or a number that is not finite.
        """
        kind, name = key
        is_objective = kind == 'objective'
        subject = kind if is_objective else f"constraint '{name}'"
        if keys in (_ROW, _NO_KEY):
            height = None if is_objective else self.constraints[name].height
            self._take_constants(key, _constants_by_row(share, height, divisors, subject, changed), new)
            return
        if keys in (_CELL, _COLUMN) and (now := self._coefficients_now(key, share, changed, divisors, subject)):
            new |= now
            return
        table = _factored_share(share, divisors, subject).table
        if keys == _ROW_PAIR:
            moved = pl.col(InternalColumn.ROW) + (self.constraints[name].start - share.start)
            self.new_products[key] = table.with_columns(moved)
        elif keys == _PAIR:
            self.new_products[key] = table
        else:
            new[InternalColumn.COL] = _numbers(table, InternalColumn.COL)
            new[InternalColumn.COEFFICIENT] = _numbers(table, InternalColumn.COEFFICIENT)
            if keys == _CELL:
                new[InternalColumn.ROW] = _numbers(table, InternalColumn.ROW) - share.start

    def _coefficients_now(
        self, key: EntryKey, share: Factored, changed: Sequence[int], divisors: Collection[str], subject: str
    ) -> NumberColumns | None:
        """The coefficients of entry *key* with only those read again that *share* gives off the values at the positions *changed*, the others as the standing build has them.

        ``None`` where one read again is zero, or the standing build does not
        hold the share's coefficients column for column, in its order: a
        coefficient then leaves or enters the tables, or they were put in
        another order, so all of them are read again.

        Raises:
            DataError: A divisor without a value where the model divided, or a coefficient that is not finite.
        """
        tables, is_objective = self._standing_build.tables, key[0] == 'objective'
        was = None if is_objective else self._standing_build.constraints[key[1]]
        had = tables.obj if was is None else tables.row_chunk(was.start, was.start + was.height)[0]
        columns = _numbers(self._at_new_columns(had), InternalColumn.COL)
        if had.height != share.size or not np.array_equal(columns, share.columns()):
            return None
        runs, of_runs, firsts = share.runs_with(share.reading(changed))
        given = share.numbers(of_runs, changed)
        _refuse_undefined_numbers(given, divisors, subject)
        numbers = given.to_numpy()
        if firsts is not None:
            numbers = np.add.reduceat(numbers, firsts) if firsts.size else numbers[:0]
        if not numbers.all():
            return None
        coefficients = _numbers(had, InternalColumn.COEFFICIENT).copy()
        coefficients[runs] = numbers
        if was is None:
            return {InternalColumn.COL: columns, InternalColumn.COEFFICIENT: coefficients}
        return {InternalColumn.COEFFICIENT: coefficients}

    def _take_constants(self, key: EntryKey, constants: Floats, new: NumberColumns) -> None:
        """Put *constants* of entry *key* into *new* where they are not the ones the standing build has."""
        tables = self._standing_build.tables
        if key[0] == 'objective':
            had, constants = np.array([tables.objective_constant]), -constants
        else:
            was = self._standing_build.constraints[key[1]]
            had = _numbers(tables.rows.slice(was.start, was.height), InternalColumn.CONSTANT)
        if not np.array_equal(constants, had):
            new[InternalColumn.CONSTANT] = constants

    def _at_new_places(self, share: Factored) -> Factored:
        """*share* of the standing build, its columns numbered as this build has them."""
        keys = self._at_new_columns(share.keys)
        return share if keys is share.keys else replace(share, keys=keys)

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
        self, step: Step, entry: str | None, rows: int, build: Callable[P, R], *args: P.args, **kwargs: P.kwargs
    ) -> R:
        """*build* on *args*, then a lap of *step* of *entry*, even if it raises.

        Each entry collects its own share, whose tables have at most *rows* rows.
        """
        try:
            with in_memory(rows):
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

        A bound on an integer column is a [`whole_bound`][]. A bound that is one
        number is read once and not at each column, which would write it out as
        an array.
        """
        if not placement.height:
            return _EMPTY['cols']
        bounds = self.builder.bounds(placement.table, name, v).select(
            InternalColumn.COL, *(pl.col(c).cast(pl.Float64) for c in _BOUNDS)
        )
        bounded = conditions.in_position_order(bounds.pipe(collected), InternalColumn.COL)
        is_one_number = {
            c: e is None or isinstance(e, program.Constant) for c, e in zip(_BOUNDS, (v.lower, v.upper), strict=True)
        }
        numbers = {c: _numbers(bounded.head(1) if one else bounded, c) for c, one in is_one_number.items()}
        if v.domain != 'continuous':
            numbers = {c: whole_bound(c, n) for c, n in numbers.items()}
            bounded = bounded.with_columns(
                (pl.lit(numbers[c].item()) if one else pl.Series(numbers[c])).alias(c)
                for c, one in is_one_number.items()
            )
        self.measured.bounds[name] = magnitude_range(*numbers.values())
        return bounded.select(
            InternalColumn.LB,
            InternalColumn.UB,
            pl.lit(v.domain, dtype=_DTYPES[InternalColumn.DOMAIN]).alias(InternalColumn.DOMAIN),
        )

    def _build_sos(self, s: program.Sos) -> pl.DataFrame:
        """One entry's sets as ``(set, type, col, weight)``, grouped by set and ascending in weight.

        A set and a weight are the two halves of a coordinate's row-major
        position, split at ``along``; the sets are numbered contiguously.
        """
        placement, v = self.variables[s.variable], self.program.variables[s.variable]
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

    def _lhs_minus_rhs(self, name: str, c: program.Constraint, builder: QueryBuilder | None = None) -> ExpressionTerms:
        """*c* as the terms of ``lhs - rhs``, which its sense compares with zero, read by *builder* where given."""
        reader, admits = builder or self.builder, declares_quadratic(c)
        lhs = reader.expression(c.lhs, f"constraint '{name}' lhs", admits_quadratic=admits)
        rhs = reader.expression(c.rhs, f"constraint '{name}' rhs", admits_quadratic=admits)
        return lhs - rhs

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
        computed = self._computed_coefficients(c, placement, linear)
        queries = (
            (_CELL, linear, None if computed is not None else self._linear_query(placement, linear)),
            (_ROW_PAIR, quadratic, self._quadratic_query(placement, quadratic)),
        )
        asked = {keys: (of_share, query) for keys, of_share, query in queries if query is not None}
        by_row = self._constant_places(terms.constant, placement)
        beside = [query for _, query in asked.values()] + ([] if by_row is None else [by_row])
        rows, shares = self._constants(subject, c, placement, terms, beside)
        if by_row is not None:
            constants = Factored.read(shares.pop(), _ROW, terms.constant, placement.start)
            self._hold_constants(('constraint', name), _ROW, constants, _numbers(rows, InternalColumn.CONSTANT))
        self.measured.constant[name] = magnitude_range(_numbers(rows, InternalColumn.CONSTANT))
        collapsed = self._collapsed_shares(
            ('constraint', name), {keys: of_share for keys, (of_share, _) in asked.items()}, shares, divisors, subject
        )
        coefficients = collapsed.get(_CELL, _CollapsedShare(_EMPTY['matrix'], None))
        matrix, row_sizes = computed or (
            coefficients.table.select(InternalColumn.COL, InternalColumn.COEFFICIENT),
            _row_sizes(coefficients.table, placement),
        )
        self.measured.coefficients[name] = coefficients.magnitude_range if computed is None else (1.0, 1.0)
        return _ConstraintShare(
            rows,
            matrix,
            row_sizes,
            collapsed[_ROW_PAIR].table if quadratic else _EMPTY['qmatrix'],
        )

    def _constants(
        self,
        subject: str,
        c: program.Constraint,
        placement: Placement,
        terms: ExpressionTerms,
        beside: Sequence[pl.LazyFrame] = (),
    ) -> tuple[pl.DataFrame, list[pl.DataFrame]]:
        """The ``rows`` of constraint *c* on *placement*, sorted, read off the constant *terms* of ``lhs - rhs``, and the queries *beside* them collected in the same pass.

        Raises:
            DataError: A divisor without a value where the model divided, a
                constant that is not finite, or a constant term with no value
                at a row it is owed.
        """
        divisors = divisor_parameters(c.lhs, c.rhs)
        counted = undefined_constant_counts(_narrowed_to_rows(placement.table, terms.constant), divisors)
        rows_query, gaps = constant_query(self.scope, placement.table, terms.constant, c)
        constants, (built,), shares = collected_groups(counted, [rows_query], beside)
        refuse_undefined(constants, divisors, subject)
        return conditions.in_position_order(_without_gap_columns(built, gaps, subject), InternalColumn.ROW), shares

    def _collapsed_shares(
        self,
        key: EntryKey,
        terms: Mapping[tuple[str, ...], Sequence[Term]],
        shares: Sequence[pl.DataFrame],
        divisors: Collection[str],
        subject: str,
        spaces: Mapping[tuple[str, ...], int] | None = None,
    ) -> dict[tuple[str, ...], _CollapsedShare]:
        """Each of entry *key*'s *shares*, collected for the *terms* it is keyed by, collapsed; one whose terms hold factors is kept as a [`Factored`][specsolve._engine.factored.Factored] for the updates after.

        A constraint's factored share counts its rows from the constraint's
        first. One over a space of *spaces*, which is in no order, is sorted
        where two of its keys tie, as an update sums a run of them.
        """
        spaces, tables = dict(spaces or {}), dict(zip(terms, shares, strict=True))
        start = self.constraints[key[1]].start if key[0] == 'constraint' else 0
        factored = dict[tuple[str, ...], Factored]()
        for keys, of_share in terms.items():
            if holds_factors(of_share):
                share, space = tables[keys], spaces.pop(keys, None)
                if space is not None and _names_one_twice(share.get_column(keys[0]), space):
                    share = share.sort(keys)
                factored[keys] = Factored.read(share, keys, of_share, start)
                tables[keys] = factored[keys].coefficients()
        facts = collected_all(_share_facts(tables[keys], keys, spaces.get(keys)) for keys in terms)
        for keys, fact in zip(terms, facts, strict=True):
            if keys in factored:
                tied = bool(fact.item(0, InternalColumn.REPEATED))
                self.factored.setdefault(key, {})[keys] = factored[keys].with_runs() if tied else factored[keys]
        return {
            keys: _collapsed(tables[keys], fact, keys, divisors, subject, spaces.get(keys))
            for keys, fact in zip(terms, facts, strict=True)
        }

    def _constant_places(self, constant: Sequence[Term], placement: Placement | None = None) -> pl.LazyFrame | None:
        """The constant terms of an entry as a factored share, each value beside the row of *placement* it adds to, or beside none for an objective's.

        ``None`` in a build that reads by no row, and where a term holds
        neither its factors nor a number the model wrote: its values are read
        by no row, so an update reads them as a build does. So it is where a
        term over fewer dimensions than *placement* has two rows at one
        coordinate, as a sum has: every row of the entry there would read
        every one of them. The zero of an empty sum
        reads no value and has no row here, which keeps the share to the
        numbers the data is in; any other zero the model wrote has, as the
        value beside it may make it a number to refuse.
        """
        if not self.builder.by_row or not all(p.factors or p.literal for p in constant):
            return None
        if placement is not None and any(set(p.dims) < set(placement.dims) and _has_ties(p) for p in constant):
            return None
        keys = {} if placement is None else {InternalColumn.ROW: _DTYPES[InternalColumn.ROW]}
        if not constant:
            return pl.LazyFrame(schema={**keys, InternalColumn.SCALE: pl.Float64})
        written = [p.table.filter(_reads_a_value(p)) for p in constant]
        return pl.concat(
            (table if placement is None else join_on(placement.table, table, p.dims, 'inner')).select(*keys, *places)
            for p, table, places in zip(constant, written, places_of(constant), strict=True)
        )

    def _hold_constants(self, key: EntryKey, keys: tuple[str, ...], share: Factored, built: Floats) -> None:
        """Hold *share*, the constants of entry *key* read by row, for the updates after, where it gives the numbers the entry was *built* with, but for rounding."""
        if _are_close(_constants_by_row(share, built.size if keys else None), built):
            self.factored.setdefault(key, {})[keys] = share

    def _linear_query(self, placement: Placement, linear: Sequence[Term]) -> pl.LazyFrame | None:
        """*linear* placed on *placement*'s rows as ``(ROW, COL, COEFFICIENT)``, sorted in its query; ``None`` without a term."""
        if not linear:
            return None
        tables = [
            self._placed(placement, p).select(
                InternalColumn.ROW,
                pl.col(InternalColumn.COL).cast(_DTYPES[InternalColumn.COL]).alias(InternalColumn.COL),
                *coefficient,
            )
            for p, coefficient in zip(linear, coefficient_columns(linear), strict=True)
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
            self._placed(placement, p).select(InternalColumn.ROW, *_ordered_pair(), *coefficient)
            for p, coefficient in zip(quadratic, coefficient_columns(quadratic), strict=True)
        )
        sizes = (placement.start + placement.height, self.n_cols, self.n_cols)
        return _sorted_query(
            stacked, (InternalColumn.ROW, InternalColumn.SMALLER_COL, InternalColumn.LARGER_COL), sizes
        )

    def _computed_coefficients(
        self, c: program.Constraint, rows: Placement, linear: Sequence[Term]
    ) -> tuple[pl.DataFrame, Ints] | None:
        """The coefficients of *c*, built at every coordinate of *rows*, whose one *linear* term is a signed variable or a sum of one, computed in row order, and how many each row owns.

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
        return self._coefficient_grid(placement, c.dims, sign)

    def _coefficient_grid(self, placement: Placement, dims: tuple[str, ...], sign: float) -> tuple[pl.DataFrame, Ints]:
        """Each column of *placement* at coefficient *sign*, in the order of the rows over *dims* they sum into, and how many each row owns.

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
        columns = Positions(placement.dims, tuple(sizes[d] for d in placement.dims)).grid((*dims, *over))
        coefficients = pl.DataFrame(
            {
                InternalColumn.COL: placement.start + columns,
                InternalColumn.COEFFICIENT: np.full(placement.height, sign),
            }
        )
        per_row = np.int64(math.prod(sizes[d] for d in over))
        return coefficients, np.broadcast_to(per_row, math.prod(sizes[d] for d in dims))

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
        divisors = divisor_parameters(o.expression)
        asked = self._objective_queries(terms)
        by_row = self._constant_places(terms.constant)
        constant, shares = self._objective_constant(o, terms, [*asked.values(), *([] if by_row is None else [by_row])])
        if by_row is not None:
            constants = Factored.read(shares.pop(), _NO_KEY, terms.constant)
            self._hold_constants(('objective', ''), _NO_KEY, constants, np.array([-constant]))
        of_share: dict[tuple[str, ...], tuple[Term, ...]] = {_COLUMN: terms.linear, _PAIR: terms.quadratic}
        collapsed = self._collapsed_shares(
            ('objective', ''),
            {keys: of_share[keys] for keys in asked},
            shares,
            divisors,
            'objective',
            {_COLUMN: self.n_cols},
        )
        linear = collapsed.get(_COLUMN, _CollapsedShare(_EMPTY['obj'], None))
        self.measured.objective_range = linear.magnitude_range
        quadratic = collapsed.get(_PAIR, _CollapsedShare(_EMPTY['quad'], None))
        return _ObjectiveShare(linear.table, quadratic.table, constant)

    def _objective_constant(
        self, o: program.Objective, terms: ExpressionTerms, beside: Collection[pl.LazyFrame] = ()
    ) -> tuple[float, list[pl.DataFrame]]:
        """The constant of objective *o*, its constant *terms* added up, and the queries *beside* them collected in the same pass.

        Raises:
            DataError: A divisor without a value where the model divided, or a constant that is not finite.
        """
        for p in terms.constant:
            assert not p.dims, (
                f'objective constant term has dimensions {list(p.dims)} — the language refuses a '
                f'variable-free term of an objective that carries any'
            )
        divisors = divisor_parameters(o.expression)
        counted = undefined_constant_counts([p.table for p in terms.constant], divisors)
        sums = [p.table.select(pl.col(InternalColumn.CONSTANT_TERM).sum()) for p in terms.constant]
        constants, totals, shares = collected_groups(counted, sums, beside)
        refuse_undefined(constants, divisors, 'objective')
        return sum((total.item() or 0.0 for total in totals), 0.0), shares

    def _objective_queries(self, terms: ExpressionTerms) -> dict[tuple[str, ...], pl.LazyFrame]:
        """The objective's quadratic part sorted by its pair, and its linear part in no order, each only where it has a term."""
        column = pl.col(InternalColumn.COL).cast(_DTYPES[InternalColumn.COL]).alias(InternalColumn.COL)
        parts = {
            _PAIR: [
                _without_zeros(p.table).select(*_ordered_pair(), *coefficient)
                for p, coefficient in zip(terms.quadratic, coefficient_columns(terms.quadratic), strict=True)
            ],
            _COLUMN: [
                _without_zeros(p.table).select(column, *coefficient)
                for p, coefficient in zip(terms.linear, coefficient_columns(terms.linear), strict=True)
            ],
        }
        return {
            keys: pl.concat(tables) if keys == _COLUMN else _sorted_query(pl.concat(tables), keys, (self.n_cols,) * 2)
            for keys, tables in parts.items()
            if tables
        }


@dataclass(frozen=True)
class Reads:
    """The names an *entry* of a program reads, by what a change of one does to it; only an update asks for them."""

    entry: Entry

    @property
    def structure(self) -> frozenset[str]:
        """Those that may decide its structure, the coordinates it is built at and the places of its coefficients: everything but `arithmetic`."""
        return self._names[0]

    @property
    def arithmetic(self) -> frozenset[str]:
        """The parameters it only does arithmetic with, so new values at the same coordinates change numbers alone."""
        return self._names[1]

    @cached_property
    def _names(self) -> tuple[frozenset[str], frozenset[str]]:
        """The names in `structure` and in `arithmetic`.

        Every string anywhere in it is of the structure, so a name cannot be
        missed, but for the name in each read of a parameter outside a condition.
        One that names nothing, such as a label a condition compares with, costs
        at most a build that was not needed.
        """
        nodes = [*nodes_in(self.entry)]
        inside = [part for node in nodes if isinstance(node, program.Mask) for part in nodes_in(node)]
        read, in_conditions = (
            Counter(node.name for node in part if isinstance(node, program.ParameterReference))
            for part in (nodes, inside)
        )
        arithmetic = read - in_conditions
        structure = Counter(node for node in nodes if isinstance(node, str)) - arithmetic
        return frozenset(structure), frozenset(arithmetic)

    def structure_stands(self, changed: Collection[str], changed_coordinates: Collection[str]) -> bool:
        """Whether an entry with these reads has the structure it had, once those *changed* read otherwise, some with other labels or with rows at other coordinates."""
        return self.structure.isdisjoint(changed) and self.arithmetic.isdisjoint(changed_coordinates)


def _reads_of(compiled: program.Program, standing: BuiltModel | None) -> dict[EntryKey, Reads]:
    """What each entry of *compiled* reads: the *standing* build's own for one defined as it was there, as its names are worked out once."""
    entries: dict[EntryKey, Entry] = {('variable', name): v for name, v in compiled.variables.items()}
    entries |= {('constraint', name): c for name, c in compiled.constraints.items()}
    if compiled.objective is not None:
        entries['objective', ''] = compiled.objective
    known: Mapping[EntryKey, Reads] = {} if standing is None else standing.reads
    return {key: known[key] if key in known and known[key].entry == e else Reads(e) for key, e in entries.items()}


def _renumbered(was: Placement, index: str, start: int) -> Placement:
    """*was* with its *index* running from *start*."""
    if was.start == start:
        return was
    return replace(was, table=was.table.with_columns(pl.col(index) + (start - was.start)), start=start)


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


def _refuse_undefined_numbers(given: pl.Series, divisors: Collection[str], subject: str) -> None:
    """Refuse *given*, the numbers a factored share gives, where one is null or not finite ([`refuse_undefined`][]).

    Raises:
        DataError: A divisor without a value where the model divided, or a number that is not finite.
    """
    counts = {InternalColumn.NULLS: [given.null_count()], InternalColumn.NON_FINITE: [given.is_finite().not_().sum()]}
    refuse_undefined([pl.DataFrame(counts)], divisors, subject)


def _factored_share(factored: Factored, divisors: Collection[str], subject: str) -> _CollapsedShare:
    """*factored* at the values it holds, collapsed as the share of a build is ([`_collapsed`][]).

    Raises:
        DataError: A divisor without a value where the model divided, or a coefficient that is not finite.
    """
    share, keys = factored.coefficients(), tuple(factored.keys.columns)
    return _collapsed(share, collected(_share_facts(share, keys)), keys, divisors, subject)


def _constants_by_row(
    factored: Factored,
    height: int | None,
    divisors: Collection[str] = (),
    subject: str = '',
    changed: Sequence[int] = (),
) -> Floats:
    """The constants *factored* gives at the values it holds, as ``rows`` has them: of each of an entry's *height* rows, or the one of an objective, negated.

    A value that is null adds nothing, as in the constants a build reads,
    unless the model divides, which a build refuses as this does. *changed*
    is as [`Factored.numbers`][specsolve._engine.factored.Factored.numbers] takes it.

    Raises:
        DataError: With *divisors*, a divisor without a value, or a constant that is not finite.
    """
    given = factored.numbers(changed=changed)
    if divisors:
        _refuse_undefined_numbers(given, divisors, subject)
    numbers = (given.fill_null(0.0) if given.null_count() else given).to_numpy()
    if height is None:
        return np.array([-numbers.sum()])
    rows = np.subtract(factored.keys.get_column(InternalColumn.ROW).to_numpy(), factored.start, dtype=np.intp)
    constants = np.bincount(rows, weights=numbers, minlength=height)
    return np.negative(constants, out=constants)


def _are_close(given: Floats, had: Floats) -> bool:
    """Whether two vectors have the same numbers to 1e-9 of each and of the largest."""
    if np.array_equal(given, had):
        return True
    largest = np.abs(had[np.isfinite(had)]).max(initial=0.0)
    return given.shape == had.shape and np.allclose(given, had, rtol=1e-9, atol=1e-9 * largest)


def _reads_a_value(p: Term) -> pl.Expr:
    """Where a row of constant term *p* is not a zero that reads no value, as an empty sum's is; a zero beside a divisor reads it."""
    unread = [pl.col(factor.column) == NO_ROW for factor in p.factors] or [pl.lit(value=True)]
    return (pl.col(p.scale_column).eq_missing(0.0) & pl.all_horizontal(unread)).not_()


def _has_ties(p: Term) -> bool:
    """Whether two rows of *p* are at one coordinate."""
    tied = pl.struct(p.dims).is_duplicated().any() if p.dims else pl.len() > 1
    return bool(collected(p.table.select(tied)).item())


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


def _blocks[T: np.generic](
    numbers: np.ndarray[tuple[int, ...], np.dtype[T]],
) -> Iterator[np.ndarray[tuple[int, ...], np.dtype[T]]]:
    """*numbers* in pieces small enough that what is computed of one stays in the processor's cache."""
    for start in range(0, numbers.size, 65_536):
        yield numbers[start : start + 65_536]


def magnitude_range(*numbers: Floats) -> tuple[float, float] | None:
    """The smallest and largest finite nonzero magnitude in *numbers*, as a solver prints them, or ``None``.

    Read in blocks: 10 million upper bounds take 23 ms so, and 72 ms whole (#2537).
    """
    low, high = np.inf, 0.0
    for column in numbers:
        for block in _blocks(column):
            magnitudes = np.abs(block)
            magnitudes = magnitudes[np.isfinite(magnitudes) & (magnitudes != 0)]
            if magnitudes.size:
                low, high = min(low, float(magnitudes.min())), max(high, float(magnitudes.max()))
    return (low, high) if high else None


def _tied(keys: tuple[str, ...]) -> pl.Expr:
    """Whether each row carries the same *keys* as the one before it; null on the first row."""
    return pl.all_horizontal([pl.col(k) == pl.col(k).shift(1) for k in keys])


def _share_facts(share: pl.DataFrame, keys: tuple[str, ...], space: int | None = None) -> pl.LazyFrame:
    """The one row [`_collapsed`][] decides on, as a query, so every share of a build step is read in one collect.

    A coefficient of zero counts as its smallest magnitude, since a filter that
    skips it doubles the time 12 million coefficients take (#2541). Without
    *space*, it also says whether two neighbouring rows tie on *keys*.
    """
    coeff = pl.col(InternalColumn.COEFFICIENT)
    return share.lazy().select(
        coeff.null_count().alias(InternalColumn.NULLS),
        coeff.is_finite().not_().sum().alias(InternalColumn.NON_FINITE),
        coeff.abs().min().alias(InternalColumn.LOW),
        coeff.abs().max().alias(InternalColumn.HIGH),
        *([] if space is not None else [_tied(keys).any().alias(InternalColumn.REPEATED)]),
    )


def _sorted_query(share: pl.LazyFrame, keys: tuple[str, ...], sizes: tuple[int, ...]) -> pl.LazyFrame:
    """*share* sorted by *keys*, each an index below its size, on one integer where their product fits under 2^63."""
    order = Positions(keys, sizes)
    return share.sort(order.of(pl.col)) if order.size < 2**63 else share.sort(*keys)


def _names_one_twice(indices: pl.Series, space: int) -> bool:
    """Whether two of *indices*, each below *space*, are the same, found by marking that space, which costs no sort."""
    seen = np.zeros(space, dtype=bool)
    seen[indices.to_numpy()] = True
    return int(np.count_nonzero(seen)) != indices.len()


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
    no order ([`_names_one_twice`][]).

    Raises:
        DataError: A coefficient without a value or not finite ([`refuse_undefined`][]).
    """
    coeff = pl.col(InternalColumn.COEFFICIENT)
    refuse_undefined([facts], divisors, subject)
    if space is not None:
        repeated = _names_one_twice(share.get_column(keys[0]), space)
        if repeated:
            share = share.group_by(*keys).agg(coeff.sum())
    elif repeated := bool(facts.item(0, InternalColumn.REPEATED)):
        starts = share.select(_tied(keys).not_().fill_null(value=True)).to_series()
        sums = np.add.reduceat(
            share.get_column(InternalColumn.COEFFICIENT).to_numpy(), np.flatnonzero(starts.to_numpy())
        )
        share = (
            share.select(*keys)
            .filter(starts)
            .with_columns(pl.Series(InternalColumn.COEFFICIENT, sums, dtype=pl.Float64))
        )
    low, high = facts.item(0, InternalColumn.LOW), facts.item(0, InternalColumn.HIGH)
    if repeated or low == 0:
        share = share.filter(coeff != 0)
        return _CollapsedShare(share, magnitude_range(_numbers(share, InternalColumn.COEFFICIENT)))
    return _CollapsedShare(share, None if low is None else (low, high))


def _with_columns(
    table: pl.DataFrame, runs_by_column: Mapping[InternalColumn, Sequence[tuple[slice, np.ndarray]]]
) -> pl.DataFrame:
    """*table* with other numbers in the runs given of some columns, without the query that ``DataFrame.with_columns`` runs."""
    table = table.clone()
    for column, runs in runs_by_column.items():
        numbers = _with_runs(_numbers(table, column), runs)
        table.replace_column(table.get_column_index(column), pl.Series(column, numbers))
    return table


def _with_runs(numbers: np.ndarray, runs: Sequence[tuple[slice, np.ndarray]]) -> np.ndarray:
    """*numbers* with others in the place of each run, however many; the *runs* ascend."""
    pieces, end = list[np.ndarray](), 0
    for at, new in runs:
        pieces += [numbers[end : at.start], new]
        end = at.stop
    return np.concatenate([*pieces, numbers[end:]], dtype=numbers.dtype, casting='same_kind')


def _coefficients(new: NumberColumns) -> pl.DataFrame:
    """The coefficients in *new* as ``(COL, COEFFICIENT)``."""
    columns = {c: _DTYPES[c] for c in (InternalColumn.COL, InternalColumn.COEFFICIENT)}
    return pl.DataFrame([pl.Series(c, new[c], dtype) for c, dtype in columns.items()])


def _row_sizes(coefficients: pl.DataFrame, placement: Placement) -> Ints:
    """How many of *coefficients*, which ascend in ``InternalColumn.ROW``, each row of *placement* owns.

    Counted in blocks: on 8 million coefficients that takes 19 to 21 ms, and 31 to 44 ms whole (#2537).
    """
    sizes = np.zeros(placement.height, dtype=np.int64)
    for piece in coefficients.get_column(InternalColumn.ROW).get_chunks():
        for rows in _blocks(piece.to_numpy()):
            first = int(rows[0]) - placement.start
            counts = np.bincount(rows - rows[0])
            sizes[first : first + counts.size] += counts
    return sizes


def _row_starts(sizes: Sequence[Ints]) -> Ints:
    """Where the coefficients of each row start and those of the last one end, as each constraint's *sizes* count them."""
    starts = np.concatenate([np.zeros(1, dtype=np.int64), *sizes])
    return starts.cumsum(out=starts)


def _stack(tables: Sequence[pl.DataFrame], kind: str) -> pl.DataFrame:
    """Concatenate *tables*, or an empty table of sink table *kind* when there are none."""
    return pl.concat(tables) if tables else _EMPTY[kind]


#: The share of a constraint with no row.
_NO_ROWS = _ConstraintShare(
    _EMPTY['rows'],
    _EMPTY['matrix'].drop(InternalColumn.ROW),
    np.zeros(0, dtype=np.int64),
    _EMPTY['qmatrix'],
)
