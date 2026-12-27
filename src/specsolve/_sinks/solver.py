"""What every solver sink is: a loaded model that takes new numbers and re-solves warm. Imports no solver."""

from __future__ import annotations

import importlib.util
import math
from abc import ABC, abstractmethod
from dataclasses import dataclass, replace
from functools import cached_property
from typing import TYPE_CHECKING, Any, ClassVar, Literal, Self

import numpy as np
import polars as pl

from specsolve._names import InternalColumn, PublicColumn
from specsolve._sinks.tables import SENSE_CODES, Appended, ChangedNumbers, Coefficients, Compressed, EarlierIndices
from specsolve.errors import SpecsolveError

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence, Sized

    from specsolve._answer import SolveStatus
    from specsolve._sinks.capabilities import Capabilities
    from specsolve._sinks.tables import ColumnVectors, Floats, Ints, RowVectors, SinkTables


#: The dtype of a basis status, the one vocabulary every solver's is read
#: into, each category at the index that is its code. A row's bound is its constant, so a binding
#: ``<=`` row is ``at_upper``, a binding ``>=`` row ``at_lower``, and a
#: nonbasic ``==`` row, like a column whose bounds are equal, ``fixed``.
#: ``superbasic`` is nonbasic between its bounds.
BASIS_STATUSES = pl.Enum(['basic', 'at_lower', 'at_upper', 'fixed', 'superbasic'])
BASIC, AT_LOWER, AT_UPPER, FIXED, SUPERBASIC = range(len(BASIS_STATUSES.categories))

#: The largest share of a model's coefficients that [`Solver.take`][] pushes to
#: a solver in another order than the model's. A member's ``_push`` may take the
#: whole matrix, which is in the model's order, for a larger share alone.
SMALL_SHARE = 1 / 16


@dataclass(frozen=True)
class Basis:
    """A [`BASIS_STATUSES`][] code per column and per row, in index order."""

    columns: np.ndarray[tuple[int], np.dtype[np.int8]]
    rows: np.ndarray[tuple[int], np.dtype[np.int8]]


@dataclass(frozen=True)
class Loaded:
    """What [`Solver._load`][] hands back: the native model, and what [`Solver.close`][] calls to release it."""

    handle: Any
    release: Callable[[], object]


@dataclass(frozen=True)
class SolutionVectors:
    """What [`Solver._solution`][] reads off the model, each vector as the solver hands it back, in its own order.

    ``dual`` is ``None`` where not asked for or where the solve left none.
    """

    #: With the model's constant in it.
    objective: float
    primal: Any
    #: Each row's terms' value.
    activity: Any
    dual: Any = None


@dataclass(frozen=True)
class SolveAnswer:
    """What a solve concluded, and the vectors it left, under rules [`Solver.run`][] holds for every member.

    - No primal (``status.is_readable`` false): a ``nan`` objective, no vector, no basis.
    - A discrete model has no dual and no basis: Gurobi hands back an empty
      dual vector for one with no rows, and Xpress a trivial basis after
      branching on a set.
    - A ``dual_ray`` only after an infeasible solve.
    - A ``dual_bound`` only from a search that proved one, after an ``ok``
      solve, and only finite: after an infeasible or unbounded stop HiGHS
      reports ``0.0`` and Xpress ``-1e40``.

    ``objective`` and ``dual_bound`` hold the objective constant. A dual has
    the sign [`Result.dual`][specsolve._answer.result.Result.dual] states.
    """

    status: SolveStatus
    objective: float
    primal: pl.Series | None
    dual: pl.Series | None
    activity: pl.Series | None
    dual_ray: pl.Series | None = None
    basis: Basis | None = None
    dual_bound: float | None = None


@dataclass(frozen=True)
class InfeasibleSubsystemIndices:
    """An irreducible infeasible subsystem, by index of its rows and columns."""

    rows: Ints
    #: The columns whose lower bound is in it.
    lower: Ints
    #: The columns whose upper bound is in it.
    upper: Ints


@dataclass(frozen=True)
class _SolverOrder:
    """Where a solver holds the columns of a model, or its rows: the model's own order until some are added, which it holds after all it had."""

    #: The solver's index of each, ``None`` where that is the model's.
    index: Ints | None = None

    @cached_property
    def of_model(self) -> Ints | slice:
        """The model's index of each, in the solver's order.

        A stable sort is the fast one here: added ones leave long runs ascending.
        """
        return slice(None) if self.index is None else np.argsort(self.index, kind='stable')

    def to_solver(self, index: Ints) -> Ints:
        """The solver's index of each *index* of the model."""
        return index if self.index is None else self.index[index]

    def to_model(self, index: Ints) -> Ints:
        """The model's index of each *index* of the solver, ascending."""
        return index if self.index is None else np.flatnonzero(np.isin(self.index, index))

    def in_model_order(self, values: Any) -> Any:  # pyrefly: ignore[explicit-any] — a solver's own vector
        """*values*, one of each in the solver's order or ``None``, in the model's."""
        return values if values is None or self.index is None else np.asarray(values)[self.index]

    def with_added(self, earlier: Ints) -> _SolverOrder:
        """The order of a model whose indices had those of *earlier*, ``-1`` for an added one."""
        is_added = earlier < 0
        index = np.where(is_added, np.count_nonzero(~is_added) + is_added.cumsum() - 1, self.to_solver(earlier))
        return _SolverOrder(None if np.array_equal(index, np.arange(index.size)) else index)


@dataclass(frozen=True)
class _CoefficientDiff:
    """Where the coefficients of new tables differ from the ones a solver holds."""

    #: The one it holds at each position of the new ``matrix``, zero where it has none.
    before: Floats
    #: The positions there of the ones to push.
    changed: Ints
    #: The positions in the ``matrix`` it holds of the ones the new tables have no more.
    dropped: Ints
    #: How many the new tables have where it holds none, and those dropped.
    pattern_changes: int

    @classmethod
    def at_one_pattern(cls, tables: SinkTables, before: Floats) -> _CoefficientDiff:
        """Where *tables* have another coefficient than *before*, which has one at each position of ``matrix``.

        One within 1e-12 relative is the same: a coefficient summed over rows in
        another order moves in its last bits. It is compared with what the
        solver holds, so changes too small to push are pushed once they add up.
        """
        new = tables.matrix[InternalColumn.COEFFICIENT].to_numpy()
        changed = np.flatnonzero(new != before)
        changed = changed[np.abs(new[changed] - before[changed]) > 1e-12 * np.abs(before[changed])]
        return cls(before, changed, np.empty(0, dtype=np.int64), 0)

    @property
    def is_small(self) -> bool:
        """Whether each coefficient stays in its place, and at most a [`SMALL_SHARE`][] of them is new."""
        return not self.pattern_changes and self.changed.size <= SMALL_SHARE * self.before.size

    def is_linear(self, tables: SinkTables, loaded: SinkTables) -> bool:
        """Whether every difference is in a linear row of *tables* and of the *loaded* ones."""
        rows = tables.linear_row_count
        return bool((self.changed < tables.row_starts[rows]).all() and (self.dropped < loaded.row_starts[rows]).all())


class Solver(ABC):
    """One solver holding one model, subclassed once per member of ``SOLVERS``.

    A driver gets one from [`loaded`][specsolve._sinks.loaded], runs it and
    closes it. The base calls each abstract method only where its docstring
    says, so a member never tests the status or the model.
    """

    #: Its key in ``SOLVERS``.
    name: ClassVar[str]
    #: The packages this member imports lazily, all needed for it to run; the first is its own library.
    requires: ClassVar[tuple[str, ...]]
    capabilities: ClassVar[Capabilities]
    #: What to tell a caller when [`is_available`][] says no.
    unavailable_message: ClassVar[str]

    #: What a start of values does for an LP, given for every column or for
    #: some: ``used``, ``no_gain`` where the member takes them and no gain is
    #: known, so the solve warns, or ``refused``.
    lp_values: ClassVar[Mapping[Literal['complete', 'partial'], Literal['used', 'no_gain', 'refused']]]

    #: The clause a refusal ends on: what makes this member leave a
    #: [`_dual_ray`][] on an infeasible solve. ``None`` where no option does.
    dual_ray_advice: ClassVar[str | None] = None

    #: Option names, casefolded, whose value an answer records: the ones that
    #: change what a solve returns. Any other option is recorded by name
    #: alone, so a credential passed as an option never reaches an archive.
    recorded_options: ClassVar[frozenset[str]]

    handle: Any
    """The native object the load handed back, released by [`close`][] and ``None`` after it."""

    def __init__(self, tables: SinkTables, solver_options: Mapping[str, Any] | None = None) -> None:
        self._options = dict(solver_options or {})
        loaded = self._load(tables)
        self.handle = loaded.handle
        self._release: Callable[[], object] | None = loaded.release
        #: The model the solver holds, let go of by [`close`][], and its numbers in memory no caller can write into.
        self._tables: SinkTables | None = tables
        #: The coefficients the solver holds, in the order of ``matrix``, less the changes too small to push.
        self._coefficients = tables.matrix[InternalColumn.COEFFICIENT].to_numpy()
        #: The numbers of each column and of each row, in the solver's own order.
        self._columns, self._rows = tables.dense_columns(self._infinity()), tables.dense_rows(self._infinity())
        self._column_order, self._row_order = _SolverOrder(), _SolverOrder()

    @property
    def _is_discrete(self) -> bool:
        """Whether the loaded model is discrete: every rule that depends on it reads this, never the solver's own attribute."""
        return self._tables is not None and self._tables.is_discrete

    def has_options(self, solver_options: Mapping[str, Any] | None) -> bool:
        """Whether this solver was loaded with *solver_options*."""
        return self._options == dict(solver_options or {})

    def take(self, tables: SinkTables, earlier: Callable[[], EarlierIndices] | None = None) -> bool:
        """Bring the loaded model to *tables* where it stands, or say that it has to be loaded again.

        New numbers are pushed onto a model of the same
        [`structure`][specsolve._sinks.tables.SinkTables.same_structure]; a
        coefficient in a new place, and one that is no more, are among them. The
        columns and rows that *tables* add to all the model had are appended
        first, and *earlier* says which those are.

        A new number in a quadratic constraint needs a load, since a sink loads
        that row whole. So do coefficients in other places, or more than a
        [`SMALL_SHARE`][] new, in a model with a column or a row appended before
        others: a member that hands over the whole matrix has to find the
        model's own order.
        """
        loaded = self._tables
        if loaded is None:
            return False
        if tables.same_structure(loaded):
            diff = self._coefficient_diff(tables, loaded)
            in_model_order = self._column_order.index is None and self._row_order.index is None
            if not (diff.is_linear(tables, loaded) if in_model_order else diff.is_small):
                return False
        elif earlier is None or (diff := self._append_added(tables, loaded, earlier())) is None:
            return False
        self._push_changed(tables, loaded, diff)
        return True

    def _append_added(self, tables: SinkTables, loaded: SinkTables, earlier: EarlierIndices) -> _CoefficientDiff | None:
        """Append what *tables* add to the *loaded* ones, and give the coefficients still to push, or ``None`` where a load is needed."""
        if not tables.extends(loaded, earlier):
            return None
        column, loaded_column = (t.matrix[InternalColumn.COL].to_numpy() for t in (tables, loaded))
        had_row, had_column = np.repeat(earlier.rows, np.diff(tables.row_starts)), earlier.columns[column]
        is_added = (had_row < 0) | (had_column < 0)
        stays = ~is_added
        sizes = np.bincount(had_row[stays], minlength=loaded.row_count)
        if not np.array_equal(sizes, np.diff(loaded.row_starts)) or not np.array_equal(
            had_column[stays], loaded_column
        ):
            return None
        before = tables.matrix[InternalColumn.COEFFICIENT].to_numpy().copy()
        before[stays] = self._coefficients
        diff = _CoefficientDiff.at_one_pattern(tables, before)
        if not diff.is_small:
            return None
        self._column_order = self._column_order.with_added(earlier.columns)
        self._row_order = self._row_order.with_added(earlier.rows)
        had_columns, had_rows = loaded.column_count, loaded.row_count
        at = self._coefficients_at(tables, np.flatnonzero(is_added))
        new, old = at.rows >= had_rows, at.rows < had_rows
        self._append(
            Appended(
                self._columns_of(tables).at(slice(had_columns, None)),
                Compressed.by(at.columns[old], at.rows[old], at.values[old], had_columns, tables.column_count),
                self._rows_of(tables).at(slice(had_rows, None)),
                Compressed.by(at.rows[new], at.columns[new], at.values[new], had_rows, tables.row_count),
            )
        )
        return diff

    def _push_changed(self, tables: SinkTables, loaded: SinkTables, diff: _CoefficientDiff) -> None:
        """Push the numbers of *tables* other than the ones the solver holds, which it was given with the *loaded* ones and since."""
        was, rows_were = self._columns, self._rows
        columns = was if tables.cols is loaded.cols and tables.obj is loaded.obj else self._columns_of(tables)
        rows = rows_were if tables.rows is loaded.rows else self._rows_of(tables)
        first, first_rows = slice(was.cost.size), slice(rows_were.constant.size)
        new, dropped = self._coefficients_at(tables, diff.changed), self._coefficients_at(loaded, diff.dropped)
        changed = ChangedNumbers(
            columns=columns,
            rows=rows,
            costs=np.flatnonzero(columns.cost[first] != was.cost),
            bounds=np.flatnonzero((columns.lb[first] != was.lb) | (columns.ub[first] != was.ub)),
            constants=np.flatnonzero(rows.constant[first_rows] != rows_were.constant),
            coefficients=new.and_zeros_at(dropped),
            pattern_changes=diff.pattern_changes,
            quadratic=not tables.quad[InternalColumn.COEFFICIENT].equals(loaded.quad[InternalColumn.COEFFICIENT]),
        )
        self._push(tables, changed)
        self._coefficients = diff.before
        if diff.changed.size:
            self._coefficients = diff.before.copy()
            self._coefficients[diff.changed] = new.values
        self._tables, self._columns, self._rows = tables, columns, rows

    def _columns_of(self, tables: SinkTables) -> ColumnVectors:
        """The column vectors of *tables* in the solver's order."""
        return tables.dense_columns(self._infinity()).at(self._column_order.of_model)

    def _rows_of(self, tables: SinkTables) -> RowVectors:
        """The row vectors of *tables* in the solver's order."""
        return tables.dense_rows(self._infinity()).at(self._row_order.of_model)

    def _coefficients_at(self, tables: SinkTables, at: Ints) -> Coefficients:
        """The coefficients at the positions *at* of ``matrix``, by the solver's rows and columns."""
        rows, columns = tables.coordinates(at)
        values = tables.matrix[InternalColumn.COEFFICIENT].to_numpy()[at]
        return Coefficients(self._row_order.to_solver(rows), self._column_order.to_solver(columns), values)

    def _coefficient_diff(self, tables: SinkTables, loaded: SinkTables) -> _CoefficientDiff:
        """Where *tables*, of one structure with the *loaded* ones, has other coefficients than the solver holds."""
        if tables.matrix is loaded.matrix:
            nowhere = np.empty(0, dtype=np.int64)
            return _CoefficientDiff(self._coefficients, nowhere, nowhere, 0)
        if tables.same_pattern(loaded):
            return _CoefficientDiff.at_one_pattern(tables, self._coefficients)
        _, stay, stood = np.intersect1d(tables.cells, loaded.cells, assume_unique=True, return_indices=True)
        before, dropped = np.zeros(tables.matrix.height), np.delete(np.arange(self._coefficients.size), stood)
        before[stay] = self._coefficients[stood]
        added = before.size - stay.size
        return replace(
            _CoefficientDiff.at_one_pattern(tables, before), dropped=dropped, pattern_changes=added + dropped.size
        )

    @classmethod
    def is_available(cls) -> bool:
        """Whether this environment can run this solver, probed without importing it or raising.

        Probed at the top-level name: ``find_spec`` on a dotted one imports the parent.
        """
        return all(importlib.util.find_spec(package.partition('.')[0]) is not None for package in cls.requires)

    def start(self, given: Basis | np.ndarray[tuple[int], np.dtype[np.float64]] | None) -> None:
        """Start the next [`run`][] from *given*: a [`Basis`][] for an LP, a value per column, NaN where none is given, or ``None``.

        A mixed-integer model takes values as a starting incumbent, which the
        solver completes and repairs as far as it can; an LP as
        [`lp_values`][] says. ``None`` makes the next run begin as if the
        loaded model had never been solved.

        Raises:
            SpecsolveError: A start that does not span the loaded model.
        """
        if isinstance(given, Basis):
            self._spans('column basis', given.columns, self._columns.cost.size)
            self._spans('row basis', given.rows, self._rows.constant.size)
            given = Basis(given.columns[self._column_order.of_model], given.rows[self._row_order.of_model])
        elif given is not None:
            self._spans('start', given, self._columns.cost.size)
            given = given[self._column_order.of_model]
        self._start(given)

    def run(self, tables: SinkTables, *, basis: bool = False) -> SolveAnswer:
        """Solve what is loaded and read it back, with the [`Basis`][] it ended on where *basis* asks.

        Asks the member only for what [`SolveAnswer`][]'s rules let the answer carry.

        Raises:
            SpecsolveError: A solver vector that does not span the model.
        """
        status = self._solve(tables)
        read = self._solution_if_readable(tables, status)
        ray = self._dual_ray() if status.termination_condition == 'infeasible' else None
        bound = self._dual_bound(tables) if status.is_ok else None
        ended_on = self.basis() if basis and status.is_readable else None
        for what, values, expected in (
            ('primal', read.primal, tables.column_count),
            ('dual', read.dual, tables.row_count),
            ('activity', read.activity, tables.row_count),
            ('dual ray', ray, tables.row_count),
        ):
            self._spans(what, values, expected)
        of_columns, of_rows = self._column_order.in_model_order, self._row_order.in_model_order
        return SolveAnswer(
            status,
            read.objective,
            _solver_vector(of_columns(read.primal)),
            _solver_vector(of_rows(read.dual)),
            _solver_vector(of_rows(read.activity)),
            dual_ray=_solver_vector(of_rows(ray)),
            basis=None if ended_on is None else seated(tables, ended_on.columns, ended_on.rows),
            dual_bound=_finite(bound),
        )

    def basis(self) -> Basis | None:
        """The basis the last [`run`][] ended on, as the library reports it, in the model's order.

        A nonbasic row may have any nonbasic code, and a column at equal bounds
        either bound's: [`seated`][] reads both off a model. ``None`` for a
        discrete model, for a closed solver, and where the library has none, as
        after a barrier method without crossover.

        Raises:
            SpecsolveError: A basis that does not span the model.
        """
        if self._tables is None or self._is_discrete or (found := self._basis()) is None:
            return None
        columns, rows = found
        self._spans('column basis', columns, self._columns.cost.size)
        self._spans('row basis', rows, self._rows.constant.size)
        columns, rows = self._column_order.in_model_order(columns), self._row_order.in_model_order(rows)
        return Basis(columns.astype(np.int8), rows.astype(np.int8))

    def _solution_if_readable(self, tables: SinkTables, status: SolveStatus) -> SolutionVectors:
        """What [`_solution`][] reads, asked only where the solve left a primal: a ``nan`` objective and nothing else where not.

        A discrete model is not asked for a dual, which [`SolveAnswer`][] does
        not carry for one.
        """
        if not status.is_readable:
            return SolutionVectors(float('nan'), None, None)
        return self._solution(tables, dual=not self._is_discrete)

    def _spans(self, what: str, values: Sized | None, expected: int) -> None:
        if values is not None and len(values) != expected:
            raise SpecsolveError(
                f'{self.name} has {len(values)} {what} values for a model with {expected}. A solver vector is '
                f'positional, so one that does not span the model describes a different one. This is an engine '
                f'bug rather than a problem with the model — please report it.'
            )

    def infeasible_subsystem(self) -> InfeasibleSubsystemIndices | None:
        """The rows and bounds that cannot hold together, after an infeasible solve, or ``None`` where none was proved."""
        found = self._infeasible_subsystem()
        if found is None:
            return None
        rows, columns = self._row_order.to_model, self._column_order.to_model
        return InfeasibleSubsystemIndices(rows(found.rows), columns(found.lower), columns(found.upper))

    def close(self) -> None:
        """Release the loaded model, and anything outside this process with it. Idempotent.

        A solver dropped without closing releases the same: the native object
        is collected with it, or [`_load`][] hands back a finalizer.
        """
        if self._release is not None:
            self._release()
        self.handle = self._release = self._tables = None

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc: object) -> Literal[False]:
        self.close()
        return False

    @abstractmethod
    def _load(self, tables: SinkTables) -> Loaded:
        """Hand *tables* to the solver.

        A member whose library does not release on collection hands back a
        ``weakref.finalize`` on this solver over the native objects, never over
        the solver itself.
        """

    @abstractmethod
    def _push(self, tables: SinkTables, changed: ChangedNumbers) -> None:
        """The numbers of *tables* at the indices in *changed* onto the loaded model, which holds every other one; a basis it has stays."""

    @abstractmethod
    def _append(self, added: Appended) -> None:
        """The columns of *added*, then its rows, after the ones the loaded model has; a basis it has stays, the new columns nonbasic and the new rows basic."""

    @classmethod
    @abstractmethod
    def _infinity(cls) -> float:
        """The magnitude the library reads as no bound."""

    @abstractmethod
    def _start(self, given: Basis | np.ndarray[tuple[int], np.dtype[np.float64]] | None) -> None:
        """Hand *given*, whose span is checked, to the solver: a basis in its own statuses, or the values given; ``None`` discards the last solve's work and keeps the model."""

    @abstractmethod
    def _solve(self, tables: SinkTables) -> SolveStatus:
        """Solve what is loaded and say how it ended, reading nothing back."""

    @abstractmethod
    def _solution(self, tables: SinkTables, *, dual: bool) -> SolutionVectors:
        """What the solve left, read only after one that left a primal; the dual only where asked."""

    @abstractmethod
    def _basis(self) -> tuple[np.ndarray, np.ndarray] | None:
        """The [`BASIS_STATUSES`][] codes of the columns and of the rows the last solve left, in the solver's order, or ``None`` where it left none."""

    @abstractmethod
    def _dual_bound(self, tables: SinkTables) -> float | None:
        """The bound the solver's search proved on the optimum, with the objective constant in it, after an ``ok`` solve.

        ``None`` where no search ran, which is the library's to say.
        """

    @abstractmethod
    def _dual_ray(self) -> Any:
        """A weight per row certifying that this infeasible model has no solution, or ``None``.

        Called only after an infeasible solve. A row's weight carries the sign
        the row is written with, HiGHS's and Xpress's convention.
        """

    @abstractmethod
    def _infeasible_subsystem(self) -> InfeasibleSubsystemIndices | None:
        """The rows and bounds that cannot hold together, after an infeasible solve, or ``None`` where none was proved.

        Integrality, and any constraint that is neither a row nor a bound, is
        left out.
        """


def _solver_vector(values: Any) -> pl.Series | None:  # pyrefly: ignore[explicit-any] — a solver hands back its own array type
    """One quantity a solver produced, in its own index, as a float column; ``None`` where it produced none."""
    return None if values is None else pl.Series(PublicColumn.VALUE, values, dtype=pl.Float64)


def _finite(bound: float | None) -> float | None:
    """*bound* unless it is infinite or ``nan``: what a search reports before it has proved anything."""
    return bound if bound is not None and math.isfinite(bound) else None


def carried(basis: Basis, earlier: EarlierIndices, tables: SinkTables) -> Basis:
    """*basis*, which a solver ended on for an earlier model, laid onto *tables*.

    A column only *tables* has starts at a bound and a row basic, which enters
    without moving the vertex.
    """
    columns = np.append(basis.columns, AT_LOWER)[earlier.columns]
    rows = np.append(basis.rows, BASIC)[earlier.rows]
    return seated(tables, *counted(columns, rows))


def shifted(basis: Basis, earlier: EarlierIndices, tables: SinkTables) -> Basis | None:
    """*basis* moved to where the coordinates of its columns and rows went, or ``None`` where none did or *tables* have more of them.

    A column or row only *tables* has keeps the status of the one it replaces:
    where every label is another, as in the next day of a daily pattern, the
    places say more than the labels.
    """
    places = tuple(np.arange(had.size) for had in (earlier.columns, earlier.rows))
    at = [np.where(had < 0, place, had) for had, place in zip((earlier.columns, earlier.rows), places, strict=True)]
    grew = (basis.columns.size, basis.rows.size) != tuple(place.size for place in places)
    if grew or all(map(np.array_equal, at, places)):
        return None
    return carried(basis, EarlierIndices(*at), tables)


def counted(columns: np.ndarray, rows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """*columns* and *rows* with exactly as many basic statuses as rows, the count every solver's simplex needs.

    The surplus leaves from the last basic columns, the shortfall from the
    last nonbasic rows; a basis that makes singular, each solver repairs.
    """
    columns, rows = columns.copy(), rows.copy()
    surplus = int((columns == BASIC).sum() + (rows == BASIC).sum()) - len(rows)
    if surplus > 0:
        leaving = np.flatnonzero(columns == BASIC)[-surplus:]
        columns[leaving] = AT_LOWER
    elif surplus < 0:
        entering = np.flatnonzero(rows != BASIC)[surplus:]
        rows[entering] = BASIC
    return columns, rows


def seated(tables: SinkTables, columns: np.ndarray, rows: np.ndarray) -> Basis:
    """*columns* and *rows*, [`BASIS_STATUSES`][] codes, with each nonbasic one at a bound *tables* has.

    A member reads only basic or not and which bound a column sits at, and a
    basis carried from another model may name a bound this one lacks. So a
    column keeps its side where that bound is finite, else takes the other,
    else is ``superbasic`` (free, at zero), and is ``fixed`` where its bounds
    are equal. A row's bound follows from its sense.
    """
    cols = tables.dense_columns(np.inf)
    lb, ub = cols.lb, cols.ub
    lower, upper = np.isfinite(lb), np.isfinite(ub)
    side = np.where(upper & ((columns == AT_UPPER) | ~lower), AT_UPPER, np.where(lower, AT_LOWER, SUPERBASIC))
    side = np.where(lb == ub, FIXED, side)
    columns = np.where(np.isin(columns, (AT_LOWER, AT_UPPER, FIXED)), side, columns)
    bound = np.asarray([{'<=': AT_UPPER, '>=': AT_LOWER, '==': FIXED}[sense] for sense in SENSE_CODES])
    rows = np.where(np.isin(rows, (BASIC, SUPERBASIC)), rows, bound[tables.dense_rows(np.inf).sense])
    return Basis(columns.astype(np.int8), rows.astype(np.int8))


def recoded(values: Any, table: Sequence[int] | Mapping[int, int]) -> np.ndarray[tuple[int], np.dtype[np.int64]]:  # pyrefly: ignore[explicit-any] — a solver hands back its own array type
    """``table[value]`` for each of *values*; a mapping that leaves out a value from 0 up raises ``KeyError``."""
    return np.asarray([table[value] for value in range(len(table))], dtype=np.int64)[np.asarray(values, dtype=np.int64)]
