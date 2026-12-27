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
from collections import Counter, defaultdict
from dataclasses import dataclass, field, is_dataclass, replace
from functools import partial
from typing import TYPE_CHECKING, Any, get_args

import numpy as np
import polars as pl
from mathspec import program

from specsolve import _sinks as sinks
from specsolve._answer.result import Diagnostics
from specsolve._attached import Positions
from specsolve._collect import IN_MEMORY_REACH, collected, collected_all, collected_groups, in_memory
from specsolve._engine import conditions
from specsolve._engine.attaching import is_empty
from specsolve._engine.linear_maps import EntryMap, LinearMap, ParametersAsVariables, degree_in
from specsolve._engine.queries import QueryBuilder
from specsolve._engine.scope import Scope, join_on, missing_value
from specsolve._engine.terms import ExpressionTerms, Term, constant_scalar, presences_of, where_present
from specsolve._messages import non_finite_message, sparse_divisor_message, uncovered_constant_message
from specsolve._names import InternalColumn
from specsolve._sinks.tables import SENSE, rows_of
from specsolve.errors import DataError

if TYPE_CHECKING:
    from collections.abc import Callable, Collection, Mapping, Sequence

    from polars._typing import PolarsDataType

    from specsolve._attached import AttachedSources
    from specsolve._clock import Lap, Step
    from specsolve._engine.conditions import Placement
    from specsolve._engine.linear_maps import NumberColumns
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

    def keep(self, was: Measured, kind: str, name: str) -> None:
        """What *was* measured of an entry this build takes from the one before."""
        if kind == 'objective':
            self.objective_range = was.objective_range
            return
        for known in ('bounds',) if kind == 'variable' else ('omitted', 'coefficients', 'constant'):
            if name in (had := getattr(was, known)):
                getattr(self, known)[name] = had[name]

    def copy(self) -> Measured:
        """One that takes other ranges without changing these."""
        return replace(
            self, coefficients=dict(self.coefficients), bounds=dict(self.bounds), constant=dict(self.constant)
        )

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
    #: The map each entry's last new numbers came from, for the next update of the same parameters.
    maps: Mapping[EntryKey, EntryMap]
    #: The named expressions read more than once.
    shared: frozenset[str]

    @property
    def nonzeros(self) -> int:
        """How many coefficients the matrix has."""
        return self.measured.nonzeros

    @property
    def objective_constant(self) -> float:
        """What the objective has beside its terms."""
        return self.tables.objective_constant


def at_new_numbers(
    tables: sinks.SinkTables,
    new_numbers: Mapping[EntryKey, NumberColumns],
    variables: Mapping[str, Placement],
    constraints: Mapping[str, Placement],
    measured: Measured,
) -> sinks.SinkTables:
    """*tables* with each entry's *new_numbers* in the place of the ones it had, and the range of each measured.

    The coefficients of an entry are replaced as a run, each with its
    column, and so is how many each of its rows owns: one that became zero
    leaves the matrix, and one that was zero enters it.
    """
    parts: dict[InternalColumn, list[tuple[slice, np.ndarray]]] = defaultdict(list)
    new_tables: dict[str, object] = {}
    for (kind, name), new in new_numbers.items():
        coefficients, constant = new.get(InternalColumn.COEFFICIENT), new.get(InternalColumn.CONSTANT)
        if kind == 'objective':
            if coefficients is not None:
                new_tables['obj'] = _coefficients(new)
                measured.objective_range = magnitude_range(coefficients)
            if constant is not None:
                new_tables['objective_constant'] = float(constant[0])
            continue
        placement = (variables if kind == 'variable' else constraints)[name]
        at = slice(placement.start, placement.start + placement.height)
        for column in new.keys() & {*_BOUNDS, InternalColumn.CONSTANT}:
            parts[column].append((at, new[column]))
        if kind == 'variable':
            bounds = (new.get(c, _numbers(tables.cols, c)[at]) for c in _BOUNDS)
            measured.bounds[name] = magnitude_range(*bounds)
        if constant is not None:
            measured.constant[name] = magnitude_range(constant)
        if coefficients is not None:
            run = slice(int(tables.row_starts[at.start]), int(tables.row_starts[at.stop]))
            parts[InternalColumn.ROW].append((at, np.bincount(new[InternalColumn.ROW], minlength=placement.height)))
            parts[InternalColumn.COL].append((run, new[InternalColumn.COL]))
            parts[InternalColumn.COEFFICIENT].append((run, coefficients))
            measured.coefficients[name] = magnitude_range(coefficients)
    if InternalColumn.ROW in parts:
        sizes = _with_runs(np.diff(tables.row_starts), parts.pop(InternalColumn.ROW))
        new_tables['row_starts'] = _starts(sizes)
    for kind in ('cols', 'rows', 'matrix'):
        table: pl.DataFrame = getattr(tables, kind)
        columns = {c: _with_runs(_numbers(table, c), parts[c]) for c in table.columns if c in parts}
        if columns:
            new_tables[kind] = _with_columns(table, columns)
    return tables.at_other_numbers(new_tables)


class Assembly:
    """One build in progress: the mutable half, discarded once [`run`][] has frozen it.

    The index tables fill as it goes, because an entry built later reads what
    earlier ones produced. Given the *standing* build of an update, it takes
    from that each entry whose structure stands, and builds the others. The
    numbers a taken entry has now go into the finished tables, in one step.
    """

    def __init__(
        self, attached: AttachedSources, measured: Measured, lap: Lap, standing: BuiltModel | None = None
    ) -> None:
        """Start a build of the program *attached* holds, the expressions it reads twice collected into memory.

        *measured* takes the parameters attached short of their product now,
        and what the build measures as it goes; *lap* ends a lap of ``build``
        at each step. It collects in memory where the columns or the rows the
        model would have with no ``where``, whichever is more, stay within
        [`IN_MEMORY_REACH`][]. *standing* is left out where its variables were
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
        if standing is not None and standing.attached.program is self.program:
            self.shared, self.order = standing.shared, list(standing.variables)
            self.row_order = list(standing.constraints)
        else:
            constraints = self.program.constraints
            self.shared, self.order = _shared_expressions(self.program), _variable_order(self.program.variables)
            self.row_order = sorted(constraints, key=lambda name: declares_quadratic(constraints[name]))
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
        self.standing = standing if standing is not None and list(standing.variables) == self.order else None
        #: The kinds with an entry that is built, so every kind without a standing build.
        self.built = {'variable', 'constraint', 'objective'} if self.standing is None else set[str]()
        #: The columns with new numbers of each entry taken from the standing build.
        self.new_numbers: dict[EntryKey, NumberColumns] = {}
        #: The sets of [`Change`][specsolve._attached.Change]. A variable built at other coordinates than it had joins both.
        self.changed, self.changed_coordinates = set[str](), set[str]()
        if attached.change is not None:
            self.changed |= attached.change.names
            self.changed_coordinates |= attached.change.at_other_coordinates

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
            sos = self._sos()
            constraints = self.program.constraints
            rows = {name: self._constraint(name, constraints[name]) for name in self.row_order}
            objective = self._objective()

        tables = at_new_numbers(
            self._stacked(cols, sos, rows, objective),
            self.new_numbers,
            self.variables,
            self.constraints,
            self.measured,
        )
        self.measured.columns = self.n_cols
        self.measured.rows = self.n_rows
        self.measured.nonzeros = tables.matrix.height
        model = BuiltModel(
            self.attached, self.variables, self.constraints, tables, self.measured, self.reads, self.maps, self.shared
        )
        self.lap('build', 'sink_tables', None)
        return model

    def _stacked(
        self,
        cols: Mapping[str, pl.DataFrame | None],
        sos: pl.DataFrame | None,
        rows: Mapping[str, _ConstraintShare | None],
        objective: _ObjectiveShare | None,
    ) -> sinks.SinkTables:
        """The sink tables of these shares, ``None`` for one the standing build has, which comes at the numbers it had there.

        A table none of whose shares is new is the standing build's, the same object.
        """
        moved = self.column_moves is not None
        tables = dict[str, Any]()  # pyrefly: ignore[explicit-any] — each a field's own type
        if 'constraint' in self.built or moved:
            shares = [self._standing_constraint(name) if share is None else share for name, share in rows.items()]
            shares = shares or [_NO_ROWS]
            tables |= {
                'rows': _stack([share.rows for share in shares], 'rows').rechunk(),
                'matrix': _stack([share.matrix for share in shares], 'matrix').rechunk(),
                'qmatrix': _stack([share.quadratic for share in shares], 'qmatrix').rechunk(),
                'row_starts': _starts(np.concatenate([share.row_sizes for share in shares])),
                'row_count': self.n_rows,
            }
        self.lap('build', 'matrix', None)
        if 'variable' in self.built:
            columns = [self._standing_cols(name) if share is None else share for name, share in cols.items()]
            tables |= {'cols': _stack(columns, 'cols').rechunk(), 'column_count': self.n_cols}
        if sos is not None:
            tables['sos'] = sos
        if 'objective' in self.built or moved:
            share = objective or self._standing_objective()
            tables |= {'obj': share.linear, 'quad': share.quadratic, 'objective_constant': share.constant}
        if self.standing is None:
            o = self.program.objective
            return sinks.SinkTables(**tables, objective_sense=None if o is None else o.sense)
        return replace(self.standing.tables, **tables) if tables else self.standing.tables

    def _variable(self, name: str, v: program.Variable) -> pl.DataFrame | None:
        """Variable *name*'s share of ``cols``, built, or ``None`` where the standing build has it.

        One built again at the coordinates it had counts as unchanged for the entries that read it.
        """
        if self._stands(('variable', name), v):
            return None
        share = self._timed('variables', name, self._build_variable, name, v)
        if (before := self.standing) and not _at_the_same_coordinates(self.variables[name], before.variables[name]):
            self.changed.add(name)
            self.changed_coordinates.add(name)
        return share

    def _constraint(self, name: str, c: program.Constraint) -> _ConstraintShare | None:
        """Constraint *name*'s share, built, or ``None`` where the standing build has it."""
        if self._stands(('constraint', name), c):
            return None
        return self._timed('constraints', name, self._build_constraint, name, c)

    def _objective(self) -> _ObjectiveShare | None:
        """The objective's share, built, or ``None`` where the standing build has it."""
        o = self.program.objective
        if o is None:
            return _ObjectiveShare.empty()
        return None if self._stands(('objective', ''), o) else self._timed('objective', None, self._build_objective, o)

    def _sos(self) -> pl.DataFrame | None:
        """Every set, built, or ``None`` where no column moved, so the standing build has them."""
        if self.standing is not None and self.column_moves is None and not self.changed_coordinates:
            return None
        return _stack(
            [
                self._timed('sos', name, self._build_sos, s, self.program.variables[s.variable])
                for name, s in self.program.sos.items()
            ],
            'sos',
        )

    def _standing_cols(self, name: str) -> pl.DataFrame:
        """Variable *name*'s share of ``cols`` in the standing build."""
        was = self._before.variables[name]
        return self._before.tables.cols.slice(was.start, was.height)

    def _standing_constraint(self, name: str) -> _ConstraintShare:
        """Constraint *name*'s share in the standing build, its rows and columns numbered as this build has them."""
        tables, was = self._before.tables, self._before.constraints[name]
        lo, hi, move = was.start, was.start + was.height, self.constraints[name].start - was.start
        matrix, starts = tables.row_chunk(lo, hi)
        first, last = np.searchsorted(tables.qmatrix.get_column(InternalColumn.ROW).to_numpy(), [lo, hi]).tolist()
        rows, quadratic = tables.rows.slice(lo, was.height), tables.qmatrix.slice(first, last - first)
        if move:
            rows, quadratic = (t.with_columns(pl.col(InternalColumn.ROW) + move) for t in (rows, quadratic))
        return _ConstraintShare(rows, self._at_new_columns(matrix), np.diff(starts), self._at_new_columns(quadratic))

    def _standing_objective(self) -> _ObjectiveShare:
        """The objective's share in the standing build, its columns numbered as this build has them."""
        tables = self._before.tables
        linear, quadratic = (self._at_new_columns(t) for t in (tables.obj, tables.quad))
        return _ObjectiveShare(linear, quadratic, tables.objective_constant)

    @property
    def _before(self) -> BuiltModel:
        """The standing build, where an entry is taken from it."""
        assert self.standing is not None, 'only an entry built before is taken over'
        return self.standing

    def _stands(self, key: EntryKey, entry: object) -> bool:
        """Whether the standing build holds *entry* as this one would build it but for its numbers, and a map gives the new ones.

        Then the entry has its place in this build, and its ``new_numbers``
        are read. Otherwise it is to be built.
        """
        (kind, name), standing = key, self.standing
        had = None if standing is None else standing.reads.get(key)
        reads = self.reads[key] = had if had is not None and had.entry is entry else Reads.of(entry)
        is_same = had is not None and (had.entry is entry or had.entry == entry)
        new, height = None, 1
        if standing is not None and is_same and reads.structure_stands(self.changed, self.changed_coordinates):
            if kind == 'variable':
                now = self.variables[name] = _renumbered(standing.variables[name], InternalColumn.COL, self.n_cols)
                height = now.height
            elif kind == 'constraint':
                now = self.constraints[name] = _renumbered(standing.constraints[name], InternalColumn.ROW, self.n_rows)
                height = now.height
            new = self._numbers_now(key, height)
        if new is None:
            self.built.add(kind)
            return False
        if new:
            self.new_numbers[key] = new
        self.n_cols += height if kind == 'variable' else 0
        self.n_rows += height if kind == 'constraint' else 0
        self.lap('build', 'revalued' if new else 'kept', name or kind)
        return True

    def _numbers_now(self, key: EntryKey, height: int) -> NumberColumns | None:
        """The columns with new numbers of an entry of *height* rows or columns whose structure stands, or ``None`` where it is to be built for them.

        The first change of a parameter reads the entry for its map, and later
        changes apply that map. What the standing build knew of the entry
        carries over to this one.
        """
        (kind, name), standing, change = key, self._before, self.attached.change
        entry_map, moves = standing.maps.get(key), None if kind == 'variable' else self.column_moves
        if entry_map is not None and moves is not None:
            entry_map = entry_map.at_columns(lambda at: at + moves[at])
        names = self.reads[key].arithmetic & change.names if change is not None and height else frozenset[str]()
        new: NumberColumns | None = {}
        if names and change is not None:
            if not names.isdisjoint(change.in_other_order):
                return None
            if entry_map is None or not names <= {*entry_map.parameters}:
                entry_map = self._map_of(key, names, () if entry_map is None else entry_map.parameters)
            new = None if entry_map is None else entry_map.apply(self.attached.parameters)
        if new is not None:
            self.measured.keep(standing.measured, kind, name)
            if entry_map is not None:
                self.maps[key] = entry_map
        return new

    def _numbers_before(self, key: EntryKey) -> NumberColumns:
        """The numbers the entry has in the standing build, in the columns a parameter may be in."""
        kind, name = key
        if kind == 'variable':
            cols = self._standing_cols(name)
            return {c: _numbers(cols, c) for c in _BOUNDS}
        return (self._standing_objective() if kind == 'objective' else self._standing_constraint(name)).numbers()

    def _map_of(self, key: EntryKey, names: frozenset[str], known: tuple[str, ...]) -> EntryMap | None:
        """The map of *names* to the numbers of the entry *key*, or ``None`` where none gives them.

        The parameters *known* from its last map join them where one map gives
        the numbers of all, so parameters that take turns share one map. A map
        that does not give what the entry had from the values behind it is
        none either.
        """
        had = self._numbers_before(key)
        for together in dict.fromkeys((tuple(sorted(names.union(known))), tuple(sorted(names)))):
            with in_memory():
                entry_map = self.entry_map(key, together, had)
            if entry_map is not None:
                return entry_map if entry_map.holds_at(self._before.attached.parameters) else None
        return None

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

    def entry_map(self, key: EntryKey, names: tuple[str, ...], had: NumberColumns) -> EntryMap | None:
        """The map of the parameters *names* to the numbers of an entry that *had* these, read off the entry with each of them as a variable; ``None`` where that makes a term of a higher degree than two."""
        kind, name = key
        entry, builder = entry_of(self.program, key), ParametersAsVariables.of(self.builder, names, self.n_cols)
        if isinstance(entry, program.Variable):
            sides = zip(_BOUNDS, (entry.lower, entry.upper), strict=True)
            bounds = {column: self._bound_map(name, entry, column, side, builder, had) for column, side in sides}
            return EntryMap(names, _given(bounds))
        assert entry is not None, f'the {kind} {name!r} is in no build'
        sides = (entry.expression,) if isinstance(entry, program.Objective) else (entry.lhs, entry.rhs)
        if max(degree_in(names, side) for side in sides) > 2:
            return None
        if isinstance(entry, program.Objective):
            rows, sign, terms = _ONE_ROW, 1.0, builder.expression(entry.expression, kind, admits_quadratic=True)
            number = pl.col(InternalColumn.CONSTANT_TERM).fill_null(0.0)
            beside = [p.table.select(_ONLY_ROW, number) for p in terms.constant]
        else:
            rows, sign, terms = self.constraints[name], -1.0, self._lhs_minus_rhs(name, entry, builder)
            query, _ = constant_query(self.scope, rows.table, terms.constant, entry)
            beside = [query.select(InternalColumn.ROW, InternalColumn.CONSTANT)]
        linear, pairs, products = self._terms_for_a_map(rows, terms, names)
        constants = self._constant_map(rows, linear, beside, had[InternalColumn.CONSTANT], sign)
        coefficients, cells = self._coefficient_map(rows.start, linear, pairs, had) or (None, None)
        maps = {InternalColumn.CONSTANT: constants, InternalColumn.COEFFICIENT: coefficients}
        return EntryMap(names, _given(maps), cells, products)

    def _bound_map(
        self,
        name: str,
        v: program.Variable,
        column: InternalColumn,
        side: program.Expression | None,
        builder: ParametersAsVariables,
        had: NumberColumns,
    ) -> LinearMap | None:
        """The map of the parameters *builder* reads as variables to one *side* of variable *name*'s bounds, in *column*: a value is a bound as it stands, and a number a lookup is given for no row is no value's."""
        if side is None:
            return None
        placement = self.variables[name]
        rows = replace(placement, table=placement.table.rename({InternalColumn.COL: InternalColumn.ROW}))
        read = replace(side, fill=None) if isinstance(side, program.Join) else side
        terms = builder.expression(read, f"bounds of variable '{name}'")
        bounds = self._constant_map(rows, self._linear_query(rows, terms.linear), [], had[column])
        if bounds is None or v.domain == 'continuous':
            return bounds
        return replace(bounds, rounded=partial(whole_bound, column))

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
        self,
        rows: Placement,
        linear: pl.LazyFrame | None,
        beside: Sequence[pl.LazyFrame],
        had: Floats,
        sign: float = 1.0,
    ) -> LinearMap | None:
        """The map of the values in *linear* to the number each of *rows* has with no variable, times *sign*, offset by *beside*, each as ``(ROW, number)``."""
        n, row = self.n_cols, pl.col(InternalColumn.ROW) - rows.start
        column, number = pl.col(InternalColumn.COL).cast(pl.Int64), pl.col(InternalColumn.COEFFICIENT) * sign
        read = LinearMap.read(
            None if linear is None else linear.filter(column >= n).select(row, column - n, number),
            pl.concat(beside).with_columns(row) if beside else None,
            np.arange(rows.height),
            had,
        )
        return None if read is None else read[0]

    def _coefficient_map(
        self, start: int, linear: pl.LazyFrame | None, pairs: pl.LazyFrame | None, had: NumberColumns
    ) -> tuple[LinearMap, tuple[Ints, Ints]] | None:
        """The map of the values in *pairs* to the coefficients of the model's own columns, offset by *linear*, and the row, counted from *start*, and the column of each."""
        n, row, number = self.n_cols, pl.col(InternalColumn.ROW) - start, pl.col(InternalColumn.COEFFICIENT)
        column, smaller, larger = (
            pl.col(c).cast(pl.Int64)
            for c in (InternalColumn.COL, InternalColumn.SMALLER_COL, InternalColumn.LARGER_COL)
        )
        read = LinearMap.read(
            None if pairs is None else pairs.select(row * n + smaller, larger - n, number),
            None if linear is None else linear.filter(column < n).select(row * n + column, number),
            had[InternalColumn.ROW] * n + had[InternalColumn.COL],
            had[InternalColumn.COEFFICIENT],
        )
        if read is None:
            return None
        rows, columns = np.divmod(read[1], n)
        return read[0], (rows, columns)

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
        sums = np.add.reduceat(
            share.get_column(InternalColumn.COEFFICIENT).to_numpy(), np.flatnonzero(starts.to_numpy())
        )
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


def _with_columns(table: pl.DataFrame, columns: Mapping[InternalColumn, np.ndarray]) -> pl.DataFrame:
    """*table* with others in the place of the *columns* it has, without the query that ``DataFrame.with_columns`` runs."""
    return pl.DataFrame(
        [pl.Series(c, columns[InternalColumn(c)]) if c in columns else table.get_column(c) for c in table.columns]
    )


def _with_runs(had: np.ndarray, runs: Sequence[tuple[slice, np.ndarray]]) -> np.ndarray:
    """*had*, each run of it in *runs*, which ascend, with other values in its place, as many as there are."""
    pieces, end = list[np.ndarray](), 0
    for at, values in runs:
        pieces += [had[end : at.start], values]
        end = at.stop
    return np.concatenate([*pieces, had[end:]], dtype=had.dtype, casting='same_kind')


def _starts(sizes: Ints) -> Ints:
    """Where the coefficients of each row start, and the last one's end, with *sizes* of them in each."""
    return np.concatenate([np.zeros(1, dtype=np.int64), sizes]).cumsum()


def _coefficients(new: NumberColumns) -> pl.DataFrame:
    """The coefficients in *new* as ``(COL, COEFFICIENT)``."""
    columns = {c: _DTYPES[c] for c in (InternalColumn.COL, InternalColumn.COEFFICIENT)}
    return pl.DataFrame([pl.Series(c, new[c], dtype) for c, dtype in columns.items()])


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
