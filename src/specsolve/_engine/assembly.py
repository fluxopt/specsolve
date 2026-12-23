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
from specsolve._collect import collected, collected_all, collected_groups, in_memory
from specsolve._engine import conditions
from specsolve._engine.attaching import is_empty, relabelled
from specsolve._engine.landings import (
    Landing,
    LandingBuilder,
    is_linear_in,
    linear_map,
    values_of,
)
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
    from specsolve._engine.landings import LinearMap
    from specsolve._sinks.tables import Floats, Ints


@dataclass(frozen=True)
class _ConstraintShare:
    """A constraint's share of the sink tables: its ``rows``, its part of the matrix, how many coefficients each row owns there, and its part of the quadratic matrix."""

    rows: pl.DataFrame
    matrix: pl.DataFrame
    row_sizes: Ints
    quadratic: pl.DataFrame


@dataclass(frozen=True)
class _Kept:
    """An entry at the coordinates it *was* built at, with the *numbers* that are new by sink table and column."""

    was: Placement
    now: Placement
    numbers: Mapping[tuple[str, InternalColumn], Floats] = field(default_factory=dict)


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

#: The bounds a variable has.
_BOUNDS = (InternalColumn.LB, InternalColumn.UB)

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
    #: Each entry by kind and name, with what it reads.
    reads: Mapping[tuple[str, str], tuple[object, Reads]]
    #: What is known of where a parameter's values land in an entry's numbers.
    landings: Mapping[tuple[str, str], Landing]
    #: The named expressions read more than once.
    shared: frozenset[str]


class Assembly:
    """One build in progress: the mutable half, discarded once [`run`][] has frozen it.

    The index tables fill as it goes, because an entry built later reads what
    earlier ones produced. Given the *standing* build, an entry takes from it
    whatever the data attached now leaves as it was.
    """

    def __init__(
        self,
        attached: AttachedSources,
        measured: Measured,
        lap: Lap,
        standing: tuple[BuiltModel, Measured] | None = None,
    ) -> None:
        """Start a build of the program *attached* holds, the expressions it reads twice collected into memory.

        *measured* takes the parameters attached short of their product now,
        and what the build measures as it goes; *lap* ends a lap of ``build``
        at each step. It collects in memory where the columns or the rows the
        model would have with no ``where``, whichever is more, stay within
        [`IN_MEMORY_REACH`][]. *standing* is the build before this one and
        what it measured, left out where its variables were built in another
        order, as its rows would then list their columns out of order.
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
        if standing is not None and standing[0].attached.program is self.program:
            self.shared = standing[0].shared
        else:
            self.shared = _shared_expressions(self.program)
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
        self.reads: dict[tuple[str, str], tuple[object, Reads]] = {}
        self.landings: dict[tuple[str, str], Landing] = {}
        self.order = _variable_order(self.program.variables) if standing is None else list(standing[0].variables)
        if standing is not None and standing[0].attached.program is not self.program:
            self.order = _variable_order(self.program.variables)
        self.standing: BuiltModel | None
        self.standing, self.earlier = standing or (None, Measured())
        if self.standing is not None and list(self.standing.variables) != self.order:
            self.standing = None
        #: The names of every dimension and parameter that is not as the standing build read it, and those of them whose
        #: labels or coordinates differ. A variable built at other coordinates than it had joins both.
        self.changed, self.moved = set[str](), set[str]()
        if self.standing is not None:
            self.changed, self.moved = _changes(self.standing.attached, attached)

    def run(self) -> BuiltModel:
        """Build every entry, then freeze what they produced; one that raises returns no model.

        Variables build in [`_variable_order`][]. Quadratic constraints build
        last, so their rows are a contiguous tail a sink takes as a slice. The
        matrix and ``rows`` leave in ``(ROW, COL)`` order, as ``SinkTables``
        promises: each constraint's share is in that order, over the rows after
        the last one's. The result is what a build with no *standing* gives.
        """
        variables = self.program.variables
        with in_memory(self.collects_in_memory):
            cols = {name: self._variable(name, variables[name]) for name in self.order}
            self.column_moves = self._column_moves()
            sos = self._sos()
            constraints = self.program.constraints
            for name, c in constraints.items():
                self._reads('constraint', name, c)
            ordered = sorted(constraints.items(), key=lambda item: self.reads['constraint', item[0]][1].quadratic)
            built = {name: self._constraint(name, c) for name, c in ordered}
            objective = self._objective()

        rows, matrix, qmatrix, row_starts = self._stacked_rows(list(built.values()))
        self.lap('build', 'matrix', None)
        self.measured.columns = self.n_cols
        self.measured.rows = self.n_rows
        self.measured.nonzeros = matrix.height
        o, standing = self.program.objective, self.standing
        in_place = standing is not None and all(isinstance(share, _Kept) for share in (*cols.values(), *built.values()))
        tables = sinks.SinkTables(
            cols=self._stacked_columns(list(cols.values())),
            obj=objective.linear,
            quad=objective.quadratic,
            qmatrix=qmatrix,
            rows=rows,
            matrix=matrix,
            sos=sos,
            row_starts=row_starts,
            column_count=self.n_cols,
            row_count=self.n_rows,
            objective_sense=None if o is None else o.sense,
            objective_constant=objective.constant,
            pattern=standing.tables.pattern if standing is not None and in_place else object(),
        )
        model = BuiltModel(
            self.attached, self.variables, self.constraints, tables, self.reads, self.landings, self.shared
        )
        self.lap('build', 'sink_tables', None)
        return model

    def _stacked_columns(self, shares: Sequence[_Kept | pl.DataFrame]) -> pl.DataFrame:
        """``cols``: the standing build's with the new numbers written in where every variable is kept, else *shares* stacked."""
        kept = [share for share in shares if isinstance(share, _Kept)]
        if self.standing is not None and len(kept) == len(shares):
            return _patched(self.standing.tables.cols, 'cols', [(share, share.was.start) for share in kept])
        return _stack([self._kept_columns(s) if isinstance(s, _Kept) else s for s in shares], 'cols').rechunk()

    def _stacked_rows(
        self, shares: Sequence[_Kept | _ConstraintShare]
    ) -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame, Ints]:
        """``rows``, ``matrix``, ``qmatrix`` and where each row starts in ``matrix``, as [`_stacked_columns`][] gives ``cols``."""
        kept = [share for share in shares if isinstance(share, _Kept)]
        if self.standing is not None and len(kept) == len(shares) and self.column_moves is None:
            tables = self.standing.tables
            rows = _patched(tables.rows, 'rows', [(share, share.was.start) for share in kept])
            starts = [(share, int(tables.row_starts[share.was.start])) for share in kept if share.numbers]
            return rows, _patched(tables.matrix, 'matrix', starts), tables.qmatrix, tables.row_starts
        built = [self._kept_rows(s) if isinstance(s, _Kept) else s for s in shares] or [_NO_ROWS]
        return (
            _stack([share.rows for share in built], 'rows').rechunk(),
            _stack([share.matrix for share in built], 'matrix').rechunk(),
            _stack([share.quadratic for share in built], 'qmatrix').rechunk(),
            np.concatenate([np.zeros(1, dtype=np.int64), *(share.row_sizes for share in built)]).cumsum(),
        )

    def _variable(self, name: str, v: program.Variable) -> _Kept | pl.DataFrame:
        """Variable *name*'s share of ``cols``: kept, its bounds read again where they changed, or built where its coordinates may have.

        One built again at the coordinates it had counts as unchanged for the entries that read it.
        """
        standing = self.standing
        if standing is None:
            return self._timed('variables', name, self._build_variable, name, v)
        was, reads = standing.variables[name], self._reads('variable', name, v)
        if v != standing.attached.program.variables[name] or not self._is_placed_as_before(reads):
            share = self._timed('variables', name, self._build_variable, name, v)
            if not _at_the_same_coordinates(self.variables[name], was):
                self.changed.add(name)
                self.moved.add(name)
                return share
            return _Kept(was, self.variables[name], {('cols', c): _numbers(share, c) for c in _BOUNDS})
        placement = self.variables[name] = _renumbered(was, InternalColumn.COL, self.n_cols)
        self.n_cols += placement.height
        if placement.height and reads.arithmetic & self.changed:
            bounds = self._timed('variables', name, self._bounds, name, v, placement)
            return _Kept(was, placement, {('cols', c): _numbers(bounds, c) for c in _BOUNDS})
        self._keep_measured(name, 'bounds')
        self.lap('build', 'kept', name)
        return _Kept(was, placement)

    def _constraint(self, name: str, c: program.Constraint) -> _Kept | _ConstraintShare:
        """Constraint *name*'s share: kept, its constants or its coefficients too as the data has them now where they changed, or built where its rows may have."""
        standing, reads = self.standing, self._reads('constraint', name, c)
        if standing is None or c != standing.attached.program.constraints[name] or not self._is_placed_as_before(reads):
            share = self._timed('constraints', name, self._build_constraint, name, c)
            if standing is None or not _at_the_same_coordinates(self.constraints[name], standing.constraints[name]):
                return share
            return self._as_kept(share, _Kept(standing.constraints[name], self.constraints[name]))
        was = standing.constraints[name]
        placement = self.constraints[name] = _renumbered(was, InternalColumn.ROW, self.n_rows)
        self.n_rows += placement.height
        self._keep_measured(name, 'omitted', 'coefficients', 'constant')
        kept = _Kept(was, placement)
        if placement.height and reads.arithmetic & self.changed:
            return self._timed('constraints', name, self._renewed_constraint, name, c, kept, reads)
        self._keep_landing('constraint', name)
        self.lap('build', 'kept', name)
        return kept

    def _renewed_constraint(
        self, name: str, c: program.Constraint, kept: _Kept, reads: Reads
    ) -> _Kept | _ConstraintShare:
        """The *kept* constraint *name* with the numbers the data attached now gives: where they land, or read again."""
        assert self.standing is not None, 'only a constraint built before is renewed'
        tables, was = self.standing.tables, kept.was
        at = slice(*tables.row_starts[[was.start, was.start + was.height]].tolist())
        constants = _numbers(tables.rows, InternalColumn.CONSTANT)[was.start : was.start + was.height]
        coefficients = _numbers(tables.matrix, InternalColumn.COEFFICIENT)[at]
        scales = bool(reads.scaling & self.changed)

        def find(parameter: str) -> Landing | None:
            if not (is_linear_in(c.lhs, parameter) and is_linear_in(c.rhs, parameter)):
                return None
            if scales and reads.quadratic:
                return None
            return self._landing_in(parameter, name, c, kept, at)

        landed = self._landed(('constraint', name), reads, (constants, coefficients), find)
        if landed is not None:
            numbers = {('rows', InternalColumn.CONSTANT): landed[0], ('matrix', InternalColumn.COEFFICIENT): landed[1]}
            for measured, new in zip((self.measured.constant, self.measured.coefficients), landed, strict=True):
                if new is not None:
                    measured[name] = _magnitudes(new)
            return replace(kept, numbers={place: new for place, new in numbers.items() if new is not None})
        terms = self._lhs_minus_rhs(name, c)
        share = self._constant_and_coefficients(name, c, kept.now, terms if scales else ExpressionTerms(terms.constant))
        if scales:
            return self._as_kept(share, kept)
        constant = InternalColumn.CONSTANT
        return replace(kept, numbers={('rows', constant): _numbers(share.rows, constant)})

    def _as_kept(self, share: _ConstraintShare, kept: _Kept) -> _Kept | _ConstraintShare:
        """*share* as new numbers for the *kept* constraint at the same coordinates, or itself where its coefficients are at other places."""
        before = self._kept_rows(kept)
        if not (
            np.array_equal(share.row_sizes, before.row_sizes)
            and share.matrix.get_column(InternalColumn.COL).equals(before.matrix.get_column(InternalColumn.COL))
            and share.quadratic.equals(before.quadratic)
        ):
            return share
        places = (('rows', InternalColumn.CONSTANT), ('matrix', InternalColumn.COEFFICIENT))
        numbers = (_numbers(share.rows, places[0][1]), _numbers(share.matrix, places[1][1]))
        return replace(kept, numbers=dict(zip(places, numbers, strict=True)))

    def _landing_in(self, parameter: str, name: str, c: program.Constraint, kept: _Kept, at: slice) -> Landing:
        """Where *parameter* lands in the *kept* constraint *name*, whose coefficients are *at* that slice of the standing matrix."""
        standing, placement = self.standing, kept.now
        assert standing is not None, 'only a constraint built before has numbers to land in'
        terms = self._lhs_minus_rhs(name, c, LandingBuilder.beside(self.builder, parameter, self.n_cols))
        row = (pl.col(InternalColumn.ROW) - placement.start).cast(pl.Int64)
        of_row, coefficient = row * self.n_cols, InternalColumn.COEFFICIENT
        landing = Landing(parameter)
        if (alone := self._linear_query(placement, _within(terms.linear, self.n_cols))) is not None:
            value = pl.col(InternalColumn.COL).cast(pl.Int64) - self.n_cols
            rows, source, scale = _triples(alone.select(row, value, coefficient).pipe(collected))
            others = None
            if rows.size and terms.constant:
                query, _ = constant_query(self.scope, placement.table, terms.constant, c)
                built = conditions.in_position_order(query.pipe(collected), InternalColumn.ROW)
                others = _numbers(built, InternalColumn.CONSTANT)[np.unique(rows)]
            landing = replace(landing, constants=linear_map(rows, source, -scale, others))
        if (pairs := self._quadratic_query(placement, terms.quadratic)) is None:
            return landing
        value = pl.col(InternalColumn.LARGER_COL).cast(pl.Int64) - self.n_cols
        at_value = pairs.select(of_row + pl.col(InternalColumn.SMALLER_COL), value, coefficient)
        coefficients = _triples(at_value.filter(pl.col(InternalColumn.LARGER_COL) >= 0).pipe(collected))
        if not coefficients[0].size:
            return landing
        scaled = coefficients[0] % self.n_cols
        beside = self._linear_query(placement, _within(terms.linear, int(scaled.min()), int(scaled.max())))
        if beside is not None:
            beside = beside.select(of_row + pl.col(InternalColumn.COL), coefficient)
        starts = standing.tables.row_starts[kept.was.start : kept.was.start + kept.was.height + 1]
        columns = self._at_new_columns(standing.tables.matrix[at].select(InternalColumn.COL)).to_series().to_numpy()
        places = np.repeat(np.arange(placement.height), np.diff(starts)) * self.n_cols + columns
        return _landing_among(landing, places, coefficients, beside)

    def _landed(
        self,
        key: tuple[str, str],
        reads: Reads,
        had: tuple[Floats, Floats],
        find: Callable[[str], Landing | None],
    ) -> tuple[Floats | None, Floats | None] | None:
        """Entry *key*'s new constants and coefficients where its one changed parameter lands in those it *had*, each ``None`` where it does not.

        ``None`` for both together where they have to be read again. *find*
        reads the entry for where the values land, once for as long as no other
        parameter it reads changes.
        """
        assert self.standing is not None, 'only an entry built before has numbers to land in'
        names = reads.arithmetic & self.changed
        if len(names) != 1:
            return None
        (name,) = names
        values = values_of(self.attached.parameters[name])
        if values is None:
            return None
        landing = self.standing.landings.get(key)
        if landing is None or landing.parameter != name or name not in self.attached.in_place:
            landing = find(name)
        if landing is None or (landing.dropped is not None and landing.dropped.of(values).any()):
            return None
        constants, coefficients = had
        new = None if landing.coefficients is None else landing.coefficients.over(values, coefficients)
        if new is not None and not new.all():
            return None
        self.landings[key] = landing
        return None if landing.constants is None else landing.constants.over(values, constants), new

    def _keep_landing(self, kind: str, name: str) -> None:
        """What the standing build knew of where values land in the entry, which reads nothing that changed."""
        if self.standing is not None and (kind, name) in self.standing.landings:
            self.landings[kind, name] = self.standing.landings[kind, name]

    def _kept_columns(self, kept: _Kept) -> pl.DataFrame:
        """The share of ``cols`` of the variable *kept*."""
        assert self.standing is not None, 'only a variable built before is kept'
        share = self.standing.tables.cols.slice(kept.was.start, kept.was.height)
        return share.with_columns(pl.Series(column, new) for (_, column), new in kept.numbers.items())

    def _kept_rows(self, kept: _Kept) -> _ConstraintShare:
        """The share of the constraint *kept*, its rows and columns numbered as this build has them."""
        assert self.standing is not None, 'only a constraint built before is kept'
        tables, was, move = self.standing.tables, kept.was, kept.now.start - kept.was.start
        lo, hi = was.start, was.start + was.height
        coefficients, starts = tables.row_chunk(lo, hi)
        first, last = np.searchsorted(tables.qmatrix.get_column(InternalColumn.ROW).to_numpy(), [lo, hi]).tolist()
        shares = {'rows': tables.rows.slice(lo, was.height), 'matrix': coefficients}
        quadratic = tables.qmatrix.slice(first, last - first)
        for (kind, column), new in kept.numbers.items():
            shares[kind] = shares[kind].with_columns(pl.Series(column, new))
        rows = shares['rows']
        if move:
            rows, quadratic = (t.with_columns(pl.col(InternalColumn.ROW) + move) for t in (rows, quadratic))
        return _ConstraintShare(
            rows, self._at_new_columns(shares['matrix']), np.diff(starts), self._at_new_columns(quadratic)
        )

    def _objective(self) -> _ObjectiveShare:
        """The objective's share: the standing build's where nothing it reads changed, else built."""
        o = self.program.objective
        if o is None:
            return _ObjectiveShare.empty()
        standing, reads = self.standing, self._reads('objective', '', o)
        if standing is None or o != standing.attached.program.objective or not self._is_placed_as_before(reads):
            return self._timed('objective', None, self._build_objective, o)
        self.measured.objective_range = self.earlier.objective_range
        tables = standing.tables
        kept = _ObjectiveShare(
            self._at_new_columns(tables.obj), self._at_new_columns(tables.quad), tables.objective_constant
        )
        if reads.arithmetic & self.changed:
            return self._timed('objective', None, self._renewed_objective, o, kept, reads)
        self._keep_landing('objective', '')
        self.lap('build', 'kept', 'objective')
        return kept

    def _renewed_objective(self, o: program.Objective, kept: _ObjectiveShare, reads: Reads) -> _ObjectiveShare:
        """The share *kept* with the numbers the data attached now gives: where they land, or built again."""
        costs = _numbers(kept.linear, InternalColumn.COEFFICIENT)

        def find(parameter: str) -> Landing | None:
            if not is_linear_in(o.expression, parameter):
                return None
            builder = LandingBuilder.beside(self.builder, parameter, self.n_cols)
            terms = builder.expression(o.expression, 'objective', admits_quadratic=True)
            column, coefficient = pl.col(InternalColumn.COL).cast(pl.Int64), InternalColumn.COEFFICIENT

            def costs_of(linear: Sequence[Term]) -> pl.LazyFrame:
                return pl.concat(_without_zeros(p.table).select(column, coefficient) for p in linear)

            landing = Landing(parameter)
            if terms.linear:
                table = costs_of(_within(terms.linear, self.n_cols)).pipe(collected)
                source, scale = (table.to_series(i).to_numpy() for i in range(2))
                sums = [p.table.select(pl.col(InternalColumn.CONSTANT_TERM).sum()) for p in terms.constant]
                others = np.array([sum(total.item() or 0.0 for total in collected_all(sums))])
                at = np.zeros(source.size, dtype=np.int64)
                landing = replace(landing, constants=linear_map(at, source - self.n_cols, scale, others))
            pairs = [
                _without_zeros(p.table)
                .select(*_ordered_pair(), coefficient)
                .filter(pl.col(InternalColumn.LARGER_COL) >= self.n_cols)
                .select(
                    pl.col(InternalColumn.SMALLER_COL).cast(pl.Int64),
                    pl.col(InternalColumn.LARGER_COL).cast(pl.Int64) - self.n_cols,
                    coefficient,
                )
                for p in terms.quadratic
            ]
            if not pairs:
                return landing
            coefficients = _triples(pl.concat(pairs).pipe(collected))
            beside = None
            if terms.linear and coefficients[0].size:
                lowest, highest = int(coefficients[0].min()), int(coefficients[0].max())
                beside = costs_of(_within(terms.linear, lowest, highest))
            places = kept.linear.get_column(InternalColumn.COL).to_numpy()
            return _landing_among(landing, places, coefficients, beside)

        landed = self._landed(('objective', ''), reads, (np.array([kept.constant]), costs), find)
        if landed is None:
            return self._build_objective(o)
        constant, new = landed
        if new is not None:
            kept = replace(kept, linear=kept.linear.with_columns(pl.Series(InternalColumn.COEFFICIENT, new)))
            self.measured.objective_range = _magnitudes(new)
        return kept if constant is None else replace(kept, constant=float(constant[0]))

    def _sos(self) -> pl.DataFrame:
        """Every set: the standing build's where no column moved, else built."""
        if self.standing is not None and self.column_moves is None and not self.moved:
            return self.standing.tables.sos
        return _stack(
            [
                self._timed('sos', name, self._build_sos, s, self.program.variables[s.variable])
                for name, s in self.program.sos.items()
            ],
            'sos',
        )

    def _reads(self, kind: str, name: str, entry: object) -> Reads:
        """What *entry* reads, worked out once for as long as it is the same object."""
        if (kind, name) in self.reads:
            return self.reads[kind, name][1]
        had = None if self.standing is None else self.standing.reads.get((kind, name))
        self.reads[kind, name] = had if had is not None and had[0] is entry else (entry, Reads.of(entry))
        return self.reads[kind, name][1]

    def _is_placed_as_before(self, reads: Reads) -> bool:
        """Whether an entry with these *reads*, defined as it was, is built at the coordinates it was, with coefficients at the places they were."""
        return not reads.placing & self.changed and not reads.arithmetic & self.moved

    def _keep_measured(self, name: str, *kinds: str) -> None:
        """What the standing build measured of entry *name* for each of *kinds*, a field of [`Measured`][]."""
        for kind in kinds:
            if name in (earlier := getattr(self.earlier, kind)):
                getattr(self.measured, kind)[name] = earlier[name]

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
        self, name: str, c: program.Constraint, landing: LandingBuilder | None = None
    ) -> ExpressionTerms:
        """*c* as the terms of ``lhs - rhs``, which its sense compares with zero, with the parameter of *landing* as a variable."""
        builder, admits = landing or self.builder, landing is not None or declares_quadratic(c)
        lhs = builder.expression(c.lhs, f"constraint '{name}' lhs", admits_quadratic=admits)
        rhs = builder.expression(c.rhs, f"constraint '{name}' rhs", admits_quadratic=admits)
        return lhs - rhs

    def _constant_and_coefficients(
        self, name: str, c: program.Constraint, placement: Placement, terms: ExpressionTerms
    ) -> _ConstraintShare:
        """Constraint *name*'s ``rows``, matrix share and quadratic share, read off *terms* of ``lhs - rhs``.

        A share is read only for the kinds of term handed over, so an update
        that leaves the coefficients alone hands over the constant terms alone,
        and both are empty. The queries are gathered into one collect and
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
            return replace(_NO_ROWS, rows=rows, row_sizes=np.zeros(placement.height, dtype=np.int64))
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
    """The names an entry of a program reads, by what a change of one does to it."""

    #: Those that decide which coordinates it is built at or which coefficients it has: everything but `arithmetic`.
    placing: frozenset[str]
    #: The parameters it only does arithmetic with, so new values at the same coordinates change numbers alone.
    arithmetic: frozenset[str]
    #: Those of `arithmetic` that scale a variable in a constraint.
    scaling: frozenset[str] = frozenset()
    #: Whether it is a constraint that multiplies two variables.
    quadratic: bool = False

    @classmethod
    def of(cls, entry: object) -> Reads:
        """What *entry*, a part of a program, reads.

        Every string anywhere in it counts, so a name cannot be missed. One
        that names nothing, such as a label a condition compares with, costs
        at most a build that was not needed. A parameter a condition reads
        places, whichever way the condition reads it.
        """
        placing, arithmetic, seen = set[str](), set[str](), set[tuple[int, bool]]()

        def visit(node: object, in_condition: bool) -> None:
            if isinstance(node, str):
                placing.add(node)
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
        reads = cls(frozenset(placing), frozenset(arithmetic))
        if not isinstance(entry, program.Constraint):
            return reads
        return replace(reads, scaling=_coefficient_parameters(entry), quadratic=declares_quadratic(entry))


def _shared_expressions(compiled: program.Program) -> frozenset[str]:
    """The named expressions the math of *compiled* reads more than once."""
    reads = Counter(n.name for n in program.walk(*compiled.roots) if isinstance(n, program.ExpressionReference))
    return frozenset(name for name, count in reads.items() if count > 1)


def _changes(before: AttachedSources, now: AttachedSources) -> tuple[set[str], set[str]]:
    """The dimensions and parameters *now* holds otherwise than *before*, and those of them that differ in more than a parameter's values.

    A parameter read again is a new object, and counts as changed whatever it
    holds: a caller who writes into an array and passes it again changed
    *before*'s values with it.
    """
    reread = {name for name, table in now.parameters.items() if table is not before.parameters[name]}
    moved = {name for name in reread - now.in_place if not _same_coordinates(before, now, name)}
    labels = relabelled(before, now)
    return labels | reread, labels | moved


def _same_coordinates(before: AttachedSources, now: AttachedSources, name: str) -> bool:
    """Whether parameter *name* is attached at the coordinates it was: a repeated coordinate is refused, so equal heights and nothing new is the same set."""
    dims = now.program.parameters[name].dims
    if before.parameter_rows[name] != now.parameter_rows[name]:
        return False
    if not dims:
        return True
    was, new = (side.parameters[name].select(*dims).pipe(collected) for side in (before, now))
    return new.schema == was.schema and (new.equals(was) or not new.join(was, on=list(dims), how='anti').height)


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


def _numbers(table: pl.DataFrame, column: str) -> Floats:
    """*column* of *table*, whole and with no null, as numpy reads it."""
    return table.get_column(column).to_numpy()


def _triples(table: pl.DataFrame) -> tuple[Ints, Ints, Floats]:
    """The three columns of *table*: where a value lands, which value, and its scale."""
    at, source, scale = (table.to_series(i).to_numpy() for i in range(3))
    return at, source, scale


def _patched(table: pl.DataFrame, kind: str, shares: Sequence[tuple[_Kept, int]]) -> pl.DataFrame:
    """Sink table *kind* with each share's new numbers written in from where it starts; *table* itself where none has any.

    A bound may be the caller's own array, written into since, so only a
    computed number is taken to be the one it was.
    """
    new: dict[InternalColumn, Floats] = {}
    for share, start in shares:
        for (of, column), numbers in share.numbers.items():
            if of != kind:
                continue
            if kind != 'cols' and np.array_equal(_numbers(table, column)[start : start + numbers.size], numbers):
                continue
            if column not in new:
                new[column] = _numbers(table, column).copy()
            new[column][start : start + numbers.size] = numbers
    return table.with_columns(pl.Series(column, numbers) for column, numbers in new.items()) if new else table


def _within(linear: Sequence[Term], first: int, last: int | None = None) -> list[Term]:
    """*linear* at the columns from *first*, to *last* where given, alone."""
    column = pl.col(InternalColumn.COL)
    near = column >= first if last is None else column.is_between(first, last)
    return [replace(p, table=p.table.filter(near)) for p in linear]


def _landing_among(
    landing: Landing, places: Ints, coefficients: tuple[Ints, Ints, Floats], beside: pl.LazyFrame | None
) -> Landing:
    """*landing* with the *coefficients*, each a place, the value that lands there and its scale, by where they stand among the ascending *places* built.

    *beside* has the place and the number of what else adds to a coefficient.
    """
    at, source, scale = coefficients
    if not at.size:
        return landing
    adds = None
    if beside is not None and (table := beside.pipe(collected)).height:
        place, number = (table.to_series(i).to_numpy() for i in range(2))
        adds = place, number
    place = np.minimum(np.searchsorted(places, at), max(places.size - 1, 0))
    there = places[place] == at if places.size else np.zeros(at.size, dtype=bool)

    def mapped(among: np.ndarray, to: Ints) -> LinearMap | None:
        return linear_map(
            to[among], source[among], scale[among], None if adds is None else _added(np.unique(at[among]), *adds)
        )

    return replace(landing, coefficients=mapped(there, place), dropped=None if there.all() else mapped(~there, at))


def _added(places: Ints, at: Ints, numbers: Floats) -> Floats | None:
    """The sum of *numbers* at each of the ascending *places*, or ``None`` where none is *at* one."""
    if not places.size:
        return None
    place = np.minimum(np.searchsorted(places, at), places.size - 1)
    there = places[place] == at
    return np.bincount(place[there], numbers[there], places.size) if there.any() else None


def _magnitudes(numbers: Floats) -> tuple[float, float] | None:
    """The smallest and largest finite nonzero magnitude in *numbers*, as [`_magnitude_range`][] reads a table's."""
    if not numbers.size:
        return None
    magnitudes = np.abs(numbers)
    low, high = float(magnitudes.min()), float(magnitudes.max())
    if low > 0 and high < math.inf:
        return low, high
    return _magnitude_range(pl.DataFrame({InternalColumn.COEFFICIENT: numbers}), InternalColumn.COEFFICIENT)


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
