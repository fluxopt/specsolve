"""What every solver sink is: a loaded model that takes new numbers and re-solves warm. Imports no solver."""

from __future__ import annotations

import importlib.util
import math
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, ClassVar, Literal, Self

import numpy as np
import polars as pl

from specsolve._names import InternalColumn, PublicColumn
from specsolve._sinks.tables import SENSE_CODES, spans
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


@dataclass(frozen=True)
class Loaded:
    """What [`Solver._load`][] hands back: the native model, and what [`Solver.close`][] calls to release it."""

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
class Entries:
    """Coefficients in compressed form: run ``k`` is ``indices`` and ``values`` over ``starts[k] : starts[k + 1]``."""

    starts: Ints
    indices: Ints
    values: np.ndarray[tuple[int], np.dtype[np.float64]]


_NO_ENTRIES = Entries(np.zeros(1, dtype=np.int64), np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float64))


@dataclass(frozen=True)
class Reshape:
    """What [`Solver._reshape`][] does to the loaded model, in this order; every index but *added_columns*' and *added_rows*' is the solver's.

    The rows go, then the columns; the solver closes up what is left in its
    order. The columns are added after its last, then the rows after its
    last, as these name them.
    """

    #: Each row of the tables taken, its row in the loaded tables, or ``-1``.
    rows: Ints
    #: Each column of the tables taken, its column in the loaded tables, or ``-1``.
    columns: Ints
    #: Ascending.
    gone_rows: Ints
    #: Ascending.
    gone_columns: Ints
    #: The tables' index of each column added, in the order added.
    added_columns: Ints
    #: A run per column added: its coefficients in the rows kept, at the rows the deletions leave.
    column_entries: Entries
    #: The tables' index of each row added, in the order added.
    added_rows: Ints
    #: A run per row added, at the columns the additions leave.
    row_entries: Entries
    #: Each row of the tables taken, its solver row after, or ``None`` where each is its own.
    solver_rows: Ints | None
    #: Each column of the tables taken, its solver column after, or ``None`` where each is its own.
    solver_columns: Ints | None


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

    #: Whether [`reshape`][] deletes and adds this member's rows and columns on the loaded model.
    reshapes: ClassVar[bool] = False
    #: Whether the solver keeps its basis through a [`reshape`][]; where not,
    #: the base lays the basis from before onto the model after, [`carried`][].
    keeps_basis: ClassVar[bool] = True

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
        #: Each row of the last tables taken, its row in the solver, or ``None`` where every row is its own.
        self._solver_rows: Ints | None = None
        #: Each column of the last tables taken, its column in the solver, or ``None`` where every column is its own.
        self._solver_columns: Ints | None = None
        self._took(tables)

    def _took(self, tables: SinkTables) -> None:
        """Keep what [`keeps`][] and [`reshape`][] compare *tables*, now loaded, against; the digest is read later, once."""
        self._structure: SinkTables | bytes = tables
        self._coefficients = tables.matrix[InternalColumn.COEFFICIENT].to_numpy()
        self._entry_columns = tables.matrix[InternalColumn.COL].to_numpy()
        self._column_count = tables.column_count
        self._row_count = tables.row_count
        self._row_starts = tables.row_starts
        self._senses = tables.dense_rows(0.0).sense
        self._domains = tables.cols[InternalColumn.DOMAIN].to_physical().to_numpy()
        self._objective_sense = tables.objective_sense
        self._plain = _plain(tables)
        #: Every rule that depends on it reads this, never the solver's own attribute.
        self._is_discrete = tables.is_discrete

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

    def reshape(
        self, tables: SinkTables, solver_options: Mapping[str, Any] | None, rows: Ints | None, columns: Ints | None
    ) -> bool:
        """Take *tables* on the loaded model, deleting the rows and columns it lacks and adding the ones it gains, or say no and change nothing.

        *rows* gives each row of *tables* its row in the loaded model, or
        ``-1``, and *columns* each column its column; ``None`` reads the loaded
        ones as the first of *tables*. Yes only on a member that
        [`reshapes`][], under the same options and objective sense, where
        neither model has a quadratic part or a set, the maps are one to one,
        and each row both hold keeps its comparison, each column its domain,
        and the coefficients among them their places; their numbers may move,
        and are pushed.
        """
        if not self.reshapes:
            return False
        matched = self._matched(tables, solver_options, rows, columns)
        if matched is None:
            return False
        rows, columns, entries, loaded_entries = matched
        before = None if self.keeps_basis or tables.is_discrete else self.basis()
        plan = self._reshaping(tables, rows, columns)
        self._reshape(tables, plan)
        self._solver_rows, self._solver_columns = plan.solver_rows, plan.solver_columns
        coefficients = tables.matrix[InternalColumn.COEFFICIENT].to_numpy().copy()
        coefficients[entries] = self._coefficients[loaded_entries]
        self._took(tables)
        self._coefficients = coefficients
        self.push(tables)
        if before is not None:
            self.start(carried(before, tables, columns, rows))
        return True

    def _matched(
        self, tables: SinkTables, solver_options: Mapping[str, Any] | None, rows: Ints | None, columns: Ints | None
    ) -> tuple[Ints, Ints, Ints, Ints] | None:
        """The row and column maps [`reshape`][] reads, and each coefficient both models hold, as ``(new, loaded)`` entry indices; ``None`` where it says no.

        A quadratic objective is handed over in the tables' own indices, which
        stop being the solver's once a reshape moves them, so both models are
        plain. The pattern compares as one key per coefficient, row by column
        in the loaded model's indices.
        """
        if not (self._plain and _plain(tables)):
            return None
        if self._options != dict(solver_options or {}):
            return None
        if self._objective_sense != tables.objective_sense:
            return None
        rows = _guessed(rows, tables.row_count, self._row_count)
        columns = _guessed(columns, tables.column_count, self._column_count)
        if not (_one_to_one(rows, self._row_count) and _one_to_one(columns, self._column_count)):
            return None
        kept_rows, kept_columns = np.flatnonzero(rows >= 0), np.flatnonzero(columns >= 0)
        if not np.array_equal(tables.dense_rows(0.0).sense[kept_rows], self._senses[rows[kept_rows]]):
            return None
        domains = tables.cols[InternalColumn.DOMAIN].to_physical().to_numpy()
        if not np.array_equal(domains[kept_columns], self._domains[columns[kept_columns]]):
            return None
        if len(kept_rows) == self._row_count and np.array_equal(columns, np.arange(self._column_count)):
            return self._appended(tables, rows, columns)
        width = self._column_count
        loaded_row = np.repeat(np.arange(self._row_count, dtype=np.int64), np.diff(self._row_starts))
        survives = _hit(rows, self._row_count)[loaded_row] & _hit(columns, width)[self._entry_columns]
        loaded_entries = np.flatnonzero(survives)
        loaded_keys = loaded_row[loaded_entries] * width + self._entry_columns[loaded_entries]
        new_row = rows[np.repeat(np.arange(tables.row_count, dtype=np.int64), np.diff(tables.row_starts))]
        new_column = columns[tables.matrix[InternalColumn.COL].to_numpy()]
        entries = np.flatnonzero((new_row >= 0) & (new_column >= 0))
        keys = new_row[entries] * width + new_column[entries]
        loaded_order, order = _ascending(loaded_keys), _ascending(keys)
        if not np.array_equal(loaded_keys[loaded_order], keys[order]):
            return None
        return rows, columns, entries[order], loaded_entries[loaded_order]

    def _appended(self, tables: SinkTables, rows: Ints, columns: Ints) -> tuple[Ints, Ints, Ints, Ints] | None:
        """[`_matched`][]'s answer where *tables* keeps every loaded row and column, the columns in place: each loaded row read at its loaded length, no key sorted.

        A cut added to a Benders master each step is this update, and a key
        per coefficient is what the general match pays for it.
        """
        order = np.empty(self._row_count, dtype=np.int64)
        kept = np.flatnonzero(rows >= 0)
        order[rows[kept]] = kept
        lengths = np.diff(self._row_starts)
        if not np.array_equal(np.diff(tables.row_starts)[order], lengths):
            return None
        entries = spans(tables.row_starts[order], lengths)
        if not np.array_equal(tables.matrix[InternalColumn.COL].to_numpy()[entries], self._entry_columns):
            return None
        return rows, columns, entries, np.arange(len(entries), dtype=np.int64)

    def _reshaping(self, tables: SinkTables, rows: Ints, columns: Ints) -> Reshape:
        """The [`Reshape`][] that turns the loaded model into *tables*, *rows* and *columns* as [`_matched`][] gave them."""
        gone_rows = np.sort(_solver_of(self._solver_rows, self._row_count)[~_hit(rows, self._row_count)])
        gone_columns = np.sort(_solver_of(self._solver_columns, self._column_count)[~_hit(columns, self._column_count)])
        added_rows, added_columns = np.flatnonzero(rows < 0), np.flatnonzero(columns < 0)
        solver_rows = _placed(rows, self._solver_rows, self._row_count, gone_rows, added_rows)
        solver_columns = _placed(columns, self._solver_columns, self._column_count, gone_columns, added_columns)
        rows_after = _solver_of(solver_rows, len(rows))
        columns_after = _solver_of(solver_columns, len(columns))

        coefficients, starts = tables.rows_of(added_rows)
        return Reshape(
            rows=rows,
            columns=columns,
            gone_rows=gone_rows,
            gone_columns=gone_columns,
            added_columns=added_columns,
            column_entries=_column_entries(tables, rows, columns, rows_after) if len(added_columns) else _NO_ENTRIES,
            added_rows=added_rows,
            row_entries=Entries(
                starts.astype(np.int64),
                columns_after[coefficients[InternalColumn.COL].to_numpy()],
                coefficients[InternalColumn.COEFFICIENT].to_numpy(),
            ),
            solver_rows=solver_rows,
            solver_columns=solver_columns,
        )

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

    def _reshape(self, tables: SinkTables, plan: Reshape) -> None:
        """Delete and add what *plan* says, with each added column's bounds, cost and integrality and each added row's comparison and constant off *tables*; a member that [`reshapes`][] has one."""
        raise NotImplementedError(f'{self.name} deletes and adds no rows or columns on a loaded model')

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


def laid(loaded: Any, new: Any, at: Ints) -> Any:  # pyrefly: ignore[explicit-any] — the dtype is the vector's
    """*new*, with *loaded* at each index *at* names, ``-1`` keeping *new*'s: a vector the solver holds, put in the order of the tables taken."""
    placed = np.array(new, copy=True)
    hit = at >= 0
    placed[hit] = np.asarray(loaded)[at[hit]]
    return placed


def _taken(statuses: np.ndarray, at: Ints, absent: int) -> np.ndarray[tuple[int], np.dtype[np.int8]]:
    """*statuses* at *at*, *absent* where *at* is ``-1``; *statuses* may be empty where every *at* is."""
    taken = np.full(len(at), absent, dtype=np.int8)
    hit = at >= 0
    taken[hit] = statuses[at[hit]]
    return taken


def recoded(values: Any, table: Sequence[int] | Mapping[int, int]) -> np.ndarray[tuple[int], np.dtype[np.int8]]:  # pyrefly: ignore[explicit-any] — a solver hands back its own array type
    """``table[value]`` for each of *values*, as a basis status is stored; a mapping that leaves out a value from 0 up raises ``KeyError``."""
    return np.asarray([table[value] for value in range(len(table))], dtype=np.int8)[np.asarray(values, dtype=np.int64)]


def tables_order(values: Any, solver: Ints | None) -> Any:  # pyrefly: ignore[explicit-any] — a solver hands back its own array type
    """A value per solver index, read at each index of the tables, which *solver* places; *values* as given where *solver* is ``None``, and ``None``, as a MIP's prices are, stays ``None``."""
    return values if solver is None or values is None else np.asarray(values)[solver]


def solver_order(values: Any, solver: Ints | None) -> Any:  # pyrefly: ignore[explicit-any] — the dtype is the caller's
    """A value per index of the tables, at the solver index *solver* gives each; *values* as given where ``None``."""
    if solver is None:
        return values
    given = np.asarray(values)
    placed = np.empty_like(given)
    placed[solver] = given
    return placed


def solver_index(indices: Ints, solver: Ints | None) -> Ints:
    """The solver index of each of the tables' *indices*."""
    return indices if solver is None else solver[indices]


def tables_index(indices: Ints, solver: Ints | None) -> Ints:
    """The tables' index each solver index of *indices* holds, ascending."""
    if solver is None:
        return indices
    of = np.empty(len(solver), dtype=np.int64)
    of[solver] = np.arange(len(solver))
    return np.sort(of[indices])


def _plain(tables: SinkTables) -> bool:
    """Whether *tables* has no quadratic part and no set, so every index a sink is handed is a column or a row."""
    return not (tables.quad.height or tables.qmatrix.height or tables.sos.height)


def _guessed(at: Ints | None, count: int, loaded: int) -> Ints:
    """*at*, or where ``None`` the guess that the *loaded* indices are the first of *count*."""
    if at is not None:
        return at
    every = np.arange(count, dtype=np.int64)
    return np.where(every < loaded, every, -1)


def _one_to_one(at: Ints, loaded: int) -> bool:
    """Whether *at* names each of *loaded* indices at most once, and none beyond them."""
    hit = at[at >= 0]
    return bool(hit.max(initial=-1) < loaded) and bool(np.bincount(hit, minlength=loaded).max(initial=0) <= 1)


def _hit(at: Ints, loaded: int) -> np.ndarray[tuple[int], np.dtype[np.bool_]]:
    """Which of *loaded* indices *at* names."""
    hit = np.zeros(loaded, dtype=bool)
    hit[at[at >= 0]] = True
    return hit


def _ascending(keys: Ints) -> Ints:
    """The order that sorts *keys*, read without a sort where they already ascend, as a loaded row-major pattern does."""
    if bool((keys[1:] > keys[:-1]).all()):
        return np.arange(len(keys))
    return np.argsort(keys, kind='stable')


def _solver_of(solver: Ints | None, count: int) -> Ints:
    """Each of *count* indices' solver index, *solver* or each its own."""
    return np.arange(count, dtype=np.int64) if solver is None else solver


def _column_entries(tables: SinkTables, rows: Ints, columns: Ints, rows_after: Ints) -> Entries:
    """The coefficients each added column holds in a kept row, by column in order, each at the row's solver index *rows_after* gives.

    An added row's coefficients go with the row, so they are left out here.
    """
    entry_rows = np.repeat(np.arange(tables.row_count, dtype=np.int64), np.diff(tables.row_starts))
    entry_columns = tables.matrix[InternalColumn.COL].to_numpy()
    values = tables.matrix[InternalColumn.COEFFICIENT].to_numpy()
    added = np.flatnonzero((rows[entry_rows] >= 0) & (columns[entry_columns] < 0))
    rank = np.cumsum(columns < 0) - 1
    added = added[np.argsort(rank[entry_columns[added]], kind='stable')]
    per_column = np.bincount(rank[entry_columns[added]], minlength=int(rank[-1]) + 1)
    return Entries(
        np.concatenate([[0], np.cumsum(per_column)]).astype(np.int64), rows_after[entry_rows[added]], values[added]
    )


def _placed(at: Ints, solver: Ints | None, loaded: int, gone: Ints, added: Ints) -> Ints | None:
    """Each index of the tables taken, its solver index once *gone* is deleted and *added* added; ``None`` where each is its own.

    *at* gives each its index among the *loaded*, which *solver* places. Both solvers
    close up in order what a deletion leaves, and add after their last.
    """
    placed = np.empty(len(at), dtype=np.int64)
    kept = np.flatnonzero(at >= 0)
    before = _solver_of(solver, loaded)[at[kept]]
    placed[kept] = before - np.searchsorted(gone, before)
    placed[added] = len(kept) + np.arange(len(added))
    return None if np.array_equal(placed, np.arange(len(at))) else placed


def _unchanged(
    new: np.ndarray[tuple[int], np.dtype[np.float64]], previous: np.ndarray[tuple[int], np.dtype[np.float64]]
) -> np.ndarray[tuple[int], np.dtype[np.bool_]]:
    """Which of *new* is within 1e-12 relative of *previous*: a coefficient summed over rows in another order moves in its last bits."""
    return np.isclose(new, previous, rtol=1e-12, atol=0.0)
