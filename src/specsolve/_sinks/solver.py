"""What every solver sink is: a loaded model that takes new numbers and re-solves warm. Imports no solver."""

from __future__ import annotations

import importlib.util
import math
from abc import ABC, abstractmethod
from dataclasses import dataclass
from time import perf_counter
from typing import TYPE_CHECKING, Any, ClassVar, Literal, Self

import numpy as np
import polars as pl

from specsolve._clock import Tally
from specsolve._names import InternalColumn, PublicColumn
from specsolve._sinks.tables import SENSE_CODES
from specsolve.errors import SpecsolveError

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence, Sized

    from specsolve._answer import SolveStatus
    from specsolve._sinks.capabilities import Capabilities
    from specsolve._sinks.tables import Ints, SinkTables


#: The dtype of a basis status, the one vocabulary every solver's is read
#: into, each category at the index that is its code. A row's bound is its constant, so a binding
#: ``<=`` row is ``at_upper``, a binding ``>=`` row ``at_lower``, and a
#: nonbasic ``==`` row, like a column whose bounds are equal, ``fixed``.
#: ``superbasic`` is nonbasic between its bounds.
BASIS_STATUSES = pl.Enum(['basic', 'at_lower', 'at_upper', 'fixed', 'superbasic'])
BASIC, AT_LOWER, AT_UPPER, FIXED, SUPERBASIC = range(len(BASIS_STATUSES.categories))


@dataclass(frozen=True)
class Basis:
    """A [`BASIS_STATUSES`][] code per column and per row, in index order."""

    columns: np.ndarray[tuple[int], np.dtype[np.int8]]
    rows: np.ndarray[tuple[int], np.dtype[np.int8]]


class Timed:
    """A solver library's object, each attribute read or set on it and each call of a method read off it added to a [`Tally`][].

    A method is wrapped on its first read and kept on the proxy, so a loop of
    calls pays two clock reads a call and no lookup. What a call returns is
    not wrapped, since it may be handed back to the library, which reads only
    its own types: a gurobipy ``Var`` from ``getVars()``, highspy's
    ``HighsSolution`` and the lists its fields convert to on each read, and
    an Xpress problem's ``controls`` and ``attributes`` are reached directly.
    """

    def __init__(self, native: Any, tally: Tally) -> None:  # pyrefly: ignore[explicit-any] — any library's object
        object.__setattr__(self, '_native', native)
        object.__setattr__(self, '_tally', tally)

    def __getattr__(self, name: str) -> Any:  # pyrefly: ignore[explicit-any] — whatever the library's attribute is
        began = perf_counter()
        try:
            value = getattr(self._native, name)
        finally:
            self._tally.seconds += perf_counter() - began
        if not callable(value):
            return value
        timed = _timed(value, self._tally)
        object.__setattr__(self, name, timed)
        return timed

    def __setattr__(self, name: str, value: object) -> None:
        began = perf_counter()
        try:
            setattr(self._native, name, value)
        finally:
            self._tally.seconds += perf_counter() - began


def _timed(method: Callable[..., Any], tally: Tally) -> Callable[..., Any]:  # pyrefly: ignore[explicit-any] — any library's method
    """*method*, each call's wall time added to *tally*, the call that raised included."""

    def timed(*args: object, **kwargs: object) -> Any:  # pyrefly: ignore[explicit-any] — whatever the method returns
        began = perf_counter()
        try:
            return method(*args, **kwargs)
        finally:
            tally.seconds += perf_counter() - began

    return timed


@dataclass(frozen=True)
class Loaded:
    """What [`Solver._load`][] hands back: the native model behind [`Solver.timed`][], and what [`Solver.close`][] calls to release it."""

    handle: Any
    release: Callable[[], object]


@dataclass(frozen=True)
class SolutionVectors:
    """What [`Solver._solution`][] reads off the model, each vector as the solver hands it back, in index order.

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
    """An irreducible infeasible subsystem, in the solver's own row and column indices."""

    rows: Ints
    #: The columns whose lower bound is in it.
    lower: Ints
    #: The columns whose upper bound is in it.
    upper: Ints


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
    """The native object the load handed back, behind [`timed`][], released by [`close`][] and ``None`` after it."""

    def __init__(
        self, tables: SinkTables, solver_options: Mapping[str, Any] | None = None, tally: Tally | None = None
    ) -> None:
        """Load *tables*, the import of [`requires`][] and every call [`timed`][] added to *tally*, or to a tally of its own."""
        self._options = dict(solver_options or {})
        self._tally = Tally() if tally is None else tally
        for package in self.requires:
            self.timed(importlib).import_module(package)
        loaded = self._load(tables)
        self.handle = loaded.handle
        self._release: Callable[[], object] | None = loaded.release
        self._structure: SinkTables | bytes = tables
        self._coefficients = tables.matrix[InternalColumn.COEFFICIENT].to_numpy()
        self._column_count = tables.column_count
        self._row_count = tables.row_count
        self._row_starts = tables.row_starts
        #: Every rule that depends on it reads this, never the solver's own attribute.
        self._is_discrete = tables.is_discrete

    def timed(self, native: Any) -> Timed:  # pyrefly: ignore[explicit-any] — any library's object
        """*native* behind a [`Timed`][] proxy, its time added to the tally this solver was given.

        A member reaches its library only through one: [`_load`][] wraps the
        module and each object it creates before calling them, and hands its
        model back wrapped as ``handle``.
        """
        return Timed(native, self._tally)

    def structure(self) -> bytes:
        """The loaded model's digest, read off its tables once, after which the tables are let go."""
        if not isinstance(self._structure, bytes):
            self._structure = self._structure.structure
        return self._structure

    def keeps(self, tables: SinkTables, solver_options: Mapping[str, Any] | None) -> bool:
        """Whether this solver may keep its load and take *tables* by value.

        The same options and [`structure`][], and each quadratic constraint's
        linear coefficients as loaded: a sink loads that row whole, so only a
        linear row takes a coefficient in place.
        """
        if self._options != dict(solver_options or {}) or self.structure() != tables.structure:
            return False
        tail = int(tables.row_starts[tables.linear_row_count])
        return bool(
            _unchanged(tables.matrix[InternalColumn.COEFFICIENT].to_numpy()[tail:], self._coefficients[tail:]).all()
        )

    def extends(self, tables: SinkTables, solver_options: Mapping[str, Any] | None, previous: Ints | None) -> bool:
        """Whether *tables* is the loaded model with rows added among its own, which [`append`][] takes in place.

        *previous* gives each row of *tables* its row in the loaded model, or
        ``-1`` for a new one; ``None`` reads the loaded rows as the first of
        *tables*. The same options, and the loaded rows' pattern and
        comparisons unchanged; their numbers may move. A member that cannot add
        rows to what it holds answers no.
        """
        return False

    def append(self, tables: SinkTables, previous: Ints | None) -> None:
        """*tables*' new rows added to the loaded model and every other number pushed, once [`extends`][] said yes."""
        raise NotImplementedError(f'{self.name} adds no rows to a loaded model')

    def push(self, tables: SinkTables) -> None:
        """*tables*' bounds, costs, constants and changed coefficients onto the loaded model, once [`keeps`][] said yes."""
        new = tables.matrix[InternalColumn.COEFFICIENT].to_numpy()
        unchanged = _unchanged(new, self._coefficients)
        changed = np.flatnonzero(~unchanged)
        rows = np.searchsorted(tables.row_starts, changed, side='right') - 1
        self._push(tables, rows, tables.matrix[InternalColumn.COL].to_numpy()[changed], new[changed])
        if changed.size:
            self._coefficients = np.where(unchanged, self._coefficients, new)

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
            self._spans('column basis', given.columns, self._column_count)
            self._spans('row basis', given.rows, self._row_count)
        else:
            self._spans('start', given, self._column_count)
        self._start(given)

    def run(self, tables: SinkTables, *, basis: bool = False) -> SolveAnswer:
        """Solve what is loaded and read it back, with the [`Basis`][] it ended on where *basis* asks.

        Asks the member only for what [`SolveAnswer`][]'s rules let the answer carry.

        Raises:
            SpecsolveError: A solver vector that does not span the model.
        """
        status = self._solve(tables)
        read = self._solution_if_readable(tables, status)
        ended = self.basis() if basis and status.is_readable else None
        ray = self._dual_ray() if status.termination_condition == 'infeasible' else None
        bound = self._dual_bound(tables) if status.is_ok else None
        for what, values, expected in (
            ('primal', read.primal, tables.column_count),
            ('dual', read.dual, tables.row_count),
            ('activity', read.activity, tables.row_count),
            ('dual ray', ray, tables.row_count),
            ('column basis', None if ended is None else ended.columns, tables.column_count),
            ('row basis', None if ended is None else ended.rows, tables.row_count),
        ):
            self._spans(what, values, expected)
        return SolveAnswer(
            status,
            read.objective,
            _solver_vector(read.primal),
            _solver_vector(read.dual),
            _solver_vector(read.activity),
            dual_ray=_solver_vector(ray),
            basis=None if ended is None else seated(tables, ended.columns, ended.rows),
            dual_bound=_finite(bound),
        )

    def _solution_if_readable(self, tables: SinkTables, status: SolveStatus) -> SolutionVectors:
        """What [`_solution`][] reads, asked only where the solve left a primal: a ``nan`` objective and nothing else where not.

        A discrete model is not asked for a dual, which [`SolveAnswer`][] does
        not carry for one.
        """
        if not status.is_readable:
            return SolutionVectors(float('nan'), None, None)
        return self._solution(tables, dual=not self._is_discrete)

    def basis(self) -> Basis | None:
        """The basis the solver holds, over the last tables taken, or ``None`` where it holds none.

        A discrete model holds none, which [`SolveAnswer`][] does not carry for
        one. A nonbasic row may carry any nonbasic code and a column at equal
        bounds either bound's: [`seated`][] reads both off a model.
        """
        return None if self._is_discrete else self._basis()

    def _spans(self, what: str, values: Sized | None, expected: int) -> None:
        if values is not None and len(values) != expected:
            raise SpecsolveError(
                f'{self.name} has {len(values)} {what} values for a model with {expected}. A solver vector is '
                f'positional, so one that does not span the model describes a different one. This is an engine '
                f'bug rather than a problem with the model — please report it.'
            )

    def close(self) -> None:
        """Release the loaded model, and anything outside this process with it. Idempotent.

        A solver dropped without closing releases the same: the native object
        is collected with it, or [`_load`][] hands back a finalizer.
        """
        if self._release is not None:
            self._release()
        self.handle = self._release = None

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
    def _push(
        self, tables: SinkTables, rows: Ints, cols: Ints, values: np.ndarray[tuple[int], np.dtype[np.float64]]
    ) -> None:
        """*tables*' bounds, costs and constants onto the loaded model, and each existing ``(rows[i], cols[i])`` coefficient set to ``values[i]``."""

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
    def _basis(self) -> Basis | None:
        """The [`BASIS_STATUSES`][] code of each column and row, in index order, or ``None`` where the solver says it holds no basis."""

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
    def infeasible_subsystem(self) -> InfeasibleSubsystemIndices | None:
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


def counted(columns: np.ndarray, rows: np.ndarray) -> Basis:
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
    return Basis(columns, rows)


def carried(basis: Basis, tables: SinkTables, columns: Ints, rows: Ints) -> Basis:
    """*basis*, over the model a solver had loaded, laid onto *tables*: *columns* and *rows* give each of *tables*' its index in that model, or ``-1``.

    A column only *tables* holds starts at a bound, and a row only it holds
    basic, so a row gained enters without moving the vertex; the basis is
    [`counted`][] and [`seated`][].
    """
    laid = counted(_taken(basis.columns, columns, AT_LOWER), _taken(basis.rows, rows, BASIC))
    return seated(tables, laid.columns, laid.rows)


def _taken(statuses: np.ndarray, at: Ints, absent: int) -> np.ndarray[tuple[int], np.dtype[np.int8]]:
    """*statuses* at *at*, *absent* where *at* is ``-1``; *statuses* may be empty where every *at* is."""
    taken = np.full(len(at), absent, dtype=np.int8)
    hit = at >= 0
    taken[hit] = statuses[at[hit]]
    return taken


def recoded(values: Any, table: Sequence[int] | Mapping[int, int]) -> np.ndarray[tuple[int], np.dtype[np.int8]]:  # pyrefly: ignore[explicit-any] — a solver hands back its own array type
    """``table[value]`` for each of *values*, as a basis status is stored; a mapping that leaves out a value from 0 up raises ``KeyError``."""
    return np.asarray([table[value] for value in range(len(table))], dtype=np.int8)[np.asarray(values, dtype=np.int64)]


def _unchanged(
    new: np.ndarray[tuple[int], np.dtype[np.float64]], previous: np.ndarray[tuple[int], np.dtype[np.float64]]
) -> np.ndarray[tuple[int], np.dtype[np.bool_]]:
    """Which of *new* is within 1e-12 relative of *previous*: a coefficient summed over rows in another order moves in its last bits."""
    return np.isclose(new, previous, rtol=1e-12, atol=0.0)
