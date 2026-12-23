"""What every solver sink is: a loaded model that takes new numbers and re-solves warm. Imports no solver."""

from __future__ import annotations

import importlib.util
import math
from abc import ABC, abstractmethod
from dataclasses import dataclass, fields
from typing import TYPE_CHECKING, Any, ClassVar, Literal, Self

import numpy as np
import polars as pl

from specsolve._names import InternalColumn, PublicColumn
from specsolve._sinks.reshaping import Order, in_solver_order, renamed, reshape_to, taken
from specsolve._sinks.tables import SENSE_CODES, ColumnVectors, MovedNumbers, RowVectors
from specsolve.errors import SpecsolveError

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence, Sized

    from specsolve._answer import SolveStatus
    from specsolve._sinks.capabilities import Capabilities
    from specsolve._sinks.reshaping import Reshape
    from specsolve._sinks.tables import Floats, Ints, SinkTables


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

    ``dual`` and the basis are ``None`` where not asked for or where the solve
    left none. The basis is [`BASIS_STATUSES`][] codes, where a nonbasic row
    may carry any nonbasic code and a column at equal bounds either bound's:
    [`seated`][] reads both off the model.
    """

    #: With the model's constant in it.
    objective: float
    primal: Any
    #: Each row's terms' value.
    activity: Any
    dual: Any = None
    column_basis: np.ndarray | None = None
    row_basis: np.ndarray | None = None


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
    """An irreducible infeasible subsystem, as row and column indices."""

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
    #: One coefficient in this many may move before a push takes the matrix whole; 1 never does.
    loads_past: ClassVar[int] = 1
    capabilities: ClassVar[Capabilities]
    #: What to tell a caller when [`is_available`][] says no.
    unavailable_message: ClassVar[str]

    #: Whether this member deletes and adds columns and rows on a loaded model, and so has a [`_reshape`][].
    reshapes: ClassVar[bool] = False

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
        #: Where the solver has each column and each row of the last tables it took.
        self._column_order, self._row_order = Order(), Order()
        loaded = self._load(tables)
        self.handle = loaded.handle
        self._release: Callable[[], object] | None = loaded.release
        #: The model the solver holds, let go of by [`close`][], and its vectors in the solver's order, in memory no caller can write into.
        self._tables: SinkTables | None = tables
        self._columns, self._rows = self._vectors(tables)
        self._column_count = tables.column_count
        self._row_count = tables.row_count
        #: Every rule that depends on it reads this, never the solver's own attribute.
        self._is_discrete = tables.is_discrete

    def takes(
        self,
        tables: SinkTables,
        solver_options: Mapping[str, Any] | None,
        was: Callable[[], tuple[Ints, Ints]] | None = None,
    ) -> bool:
        """Whether this solver holds *tables* now, put on the model it has loaded; it is as it was where not.

        The new numbers are pushed. Where the columns, the rows or the places
        of the coefficients differ too, a member that [`reshapes`][] first
        deletes the ones the model lost and adds the ones it gained, on a model
        that is linear before and after. *was* then gives each column and each row
        its index in the loaded tables, or ``-1``. Never under other options.
        """
        loaded = self._tables
        if loaded is None or self._options != dict(solver_options or {}):
            return False
        change = None
        if not _keeps(loaded, tables):
            if was is None or not (self.reshapes and loaded.is_linear and tables.is_linear):
                return False
            change = reshape_to(tables, *was(), loaded, self._column_order, self._row_order)
            if change is None:
                return False
            self._column_order, self._row_order = change.column_order, change.row_order
        columns, rows = self._vectors(tables, loaded if change is None else None)
        if change is not None:
            self._take_shape(change, columns, rows)
        self._take_numbers(tables, columns, rows)
        return True

    def _take_shape(self, change: Reshape, columns: ColumnVectors, rows: RowVectors) -> None:
        """The columns and rows of *change* on the loaded model, where each number both models have stays as it is; the vectors are the new model's."""
        self._reshape(change, columns, rows)
        self._columns = _after(self._columns, change.gone_columns, columns)
        self._rows = _after(self._rows, change.gone_rows, rows)
        self._tables, self._is_discrete = change.tables, change.tables.is_discrete
        self._column_count, self._row_count = change.tables.column_count, change.tables.row_count

    def _take_numbers(self, tables: SinkTables, columns: ColumnVectors, rows: RowVectors) -> None:
        """The numbers of *tables*, whose vectors these are, that moved onto the loaded model, which has its columns, rows and places of coefficients."""
        was, loaded = self._columns, self._tables
        assert loaded is not None, 'a closed solver keeps no load, so nothing is pushed onto it'
        moved = MovedNumbers(
            columns=columns,
            rows=rows,
            costs=_moved((columns.cost, was.cost)),
            bounds=_moved((columns.lb, was.lb), (columns.ub, was.ub)),
            constants=_moved((rows.constant, self._rows.constant)),
            coefficients=_moved_coefficients(tables, loaded, most=tables.matrix.height // self.loads_past),
            quadratic=not tables.quad[InternalColumn.COEFFICIENT].equals(loaded.quad[InternalColumn.COEFFICIENT]),
        )
        self._push(tables, moved)
        self._tables, self._columns, self._rows = tables, columns, rows

    def _vectors(self, tables: SinkTables, loaded: SinkTables | None = None) -> tuple[ColumnVectors, RowVectors]:
        """The column and the row vectors of *tables*, in the solver's order; those of a table that *loaded*, of its structure, holds too are the ones held."""
        like = None if loaded is None else (loaded, self._columns)
        columns = tables.dense_columns(self._infinity(), like)
        rows = self._rows if loaded is not None and tables.rows is loaded.rows else tables.dense_rows(self._infinity())
        if (at := self._column_order.in_tables) is not None:
            columns = columns.at(at, None if loaded is None else self._columns)
        if (at := self._row_order.in_tables) is not None and (loaded is None or rows is not self._rows):
            rows = rows.at(at)
        return columns, rows

    def _in_solver_order(self, tables: SinkTables) -> SinkTables:
        """[`in_solver_order`][specsolve._sinks.reshaping.in_solver_order] of *tables*, for a member that hands over every coefficient at once."""
        return in_solver_order(tables, self._column_order, self._row_order)

    def _coordinates(self, tables: SinkTables, at: Ints) -> tuple[Ints, Ints]:
        """The solver's row and column of the coefficients at positions *at* of *tables*' ``matrix``."""
        rows, columns = tables.coordinates(at)
        return renamed(rows, self._row_order.in_solver), renamed(columns, self._column_order.in_solver)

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
            columns, rows = self._column_order.in_tables, self._row_order.in_tables
            given = Basis(taken(given.columns, columns), taken(given.rows, rows))
        else:
            self._spans('start', given, self._column_count)
            given = taken(given, self._column_order.in_tables)
        self._start(given)

    def run(self, tables: SinkTables, *, basis: bool = False) -> SolveAnswer:
        """Solve what is loaded and read it back, with the [`Basis`][] it ended on where *basis* asks.

        Asks the member only for what [`SolveAnswer`][]'s rules let the answer carry.

        Raises:
            SpecsolveError: A solver vector that does not span the model.
        """
        status = self._solve(tables)
        read = self._solution_if_readable(tables, status, basis=basis)
        ray = self._dual_ray() if status.termination_condition == 'infeasible' else None
        bound = self._dual_bound(tables) if status.is_ok else None
        for what, values, expected in (
            ('primal', read.primal, tables.column_count),
            ('dual', read.dual, tables.row_count),
            ('activity', read.activity, tables.row_count),
            ('dual ray', ray, tables.row_count),
            ('column basis', read.column_basis, tables.column_count),
            ('row basis', read.row_basis, tables.row_count),
        ):
            self._spans(what, values, expected)
        in_columns, in_rows = self._column_order.in_solver, self._row_order.in_solver
        columns, rows = taken(read.column_basis, in_columns), taken(read.row_basis, in_rows)
        return SolveAnswer(
            status,
            read.objective,
            _solver_vector(taken(read.primal, in_columns)),
            _solver_vector(taken(read.dual, in_rows)),
            _solver_vector(taken(read.activity, in_rows)),
            dual_ray=_solver_vector(taken(ray, in_rows)),
            basis=None if columns is None or rows is None else seated(tables, columns, rows),
            dual_bound=_finite(bound),
        )

    def _solution_if_readable(self, tables: SinkTables, status: SolveStatus, *, basis: bool) -> SolutionVectors:
        """What [`_solution`][] reads, asked only where the solve left a primal: a ``nan`` objective and nothing else where not.

        A discrete model is not asked for a dual or a basis, which
        [`SolveAnswer`][] does not carry for one.
        """
        if not status.is_readable:
            return SolutionVectors(float('nan'), None, None)
        continuous = not self._is_discrete
        return self._solution(tables, dual=continuous, basis=basis and continuous)

    def _spans(self, what: str, values: Sized | None, expected: int) -> None:
        if values is not None and len(values) != expected:
            raise SpecsolveError(
                f'{self.name} has {len(values)} {what} values for a model with {expected}. A solver vector is '
                f'positional, so one that does not span the model describes a different one. This is an engine '
                f'bug rather than a problem with the model — please report it.'
            )

    def infeasible_subsystem(self) -> InfeasibleSubsystemIndices | None:
        """The rows and bounds that cannot hold together, after an infeasible solve, in the tables' indices, or ``None`` where none was proved.

        Integrality, and any constraint that is neither a row nor a bound, is
        left out.
        """
        found = self._infeasible_subsystem()
        if found is None:
            return None
        columns, rows = self._column_order.in_tables, self._row_order.in_tables
        return InfeasibleSubsystemIndices(
            rows=renamed(found.rows, rows),
            lower=renamed(found.lower, columns),
            upper=renamed(found.upper, columns),
        )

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
    def _push(self, tables: SinkTables, moved: MovedNumbers) -> None:
        """The numbers of *tables* at the indices in *moved* onto the loaded model, which holds every other one; a basis it has stays."""

    def _reshape(self, change: Reshape, columns: ColumnVectors, rows: RowVectors) -> None:
        """*change* on the loaded model, in the order [`Reshape`][] states, for a member that [`reshapes`][]; a basis it has stays on what stays.

        *columns* and *rows* are the vectors the model has after, the new ones last.
        """
        raise NotImplementedError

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
    def _solution(self, tables: SinkTables, *, dual: bool, basis: bool) -> SolutionVectors:
        """What the solve left, read only after one that left a primal; the dual and the basis only where asked."""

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
        """What [`infeasible_subsystem`][] hands back, in the solver's own indices."""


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


def recoded(values: Any, table: Sequence[int] | Mapping[int, int]) -> np.ndarray[tuple[int], np.dtype[np.int64]]:  # pyrefly: ignore[explicit-any] — a solver hands back its own array type
    """``table[value]`` for each of *values*; a mapping that leaves out a value from 0 up raises ``KeyError``."""
    return np.asarray([table[value] for value in range(len(table))], dtype=np.int64)[np.asarray(values, dtype=np.int64)]


def _moved(*pairs: tuple[Floats, Floats]) -> Ints:
    """The positions where a vector differs from what it was, for any of *pairs*, each now and before."""
    differ = [now != was for now, was in pairs if now is not was]
    return np.flatnonzero(np.logical_or.reduce(differ)) if differ else np.empty(0, dtype=np.int64)


def _keeps(loaded: SinkTables, tables: SinkTables) -> bool:
    """Whether *tables* has the [`structure`][specsolve._sinks.tables.SinkTables.same_structure] of *loaded*, and each quadratic constraint's linear coefficients.

    A sink loads such a constraint whole, so only a linear row takes a
    coefficient in place.
    """
    linear = int(tables.row_starts[tables.linear_row_count])
    return tables.same_structure(loaded) and not _moved_coefficients(tables, loaded, linear).size


def _after[V: (ColumnVectors, RowVectors)](was: V, gone: Ints, now: V) -> V:
    """The vectors *was* without those at *gone*, then what *now* has past them."""
    kept = {field.name: np.delete(getattr(was, field.name), gone) for field in fields(was)}
    return type(now)(**{name: np.append(vector, getattr(now, name)[vector.size :]) for name, vector in kept.items()})


def _moved_coefficients(tables: SinkTables, loaded: SinkTables, first: int = 0, most: int = 0) -> Ints:
    """The positions in ``matrix`` from *first* where *tables* has another coefficient than *loaded*, which has its structure.

    One within 1e-12 relative is the same: a coefficient summed over rows in
    another order moves in its last bits. Compared a block at a time, which
    keeps every intermediate vector in the cache, and no further once more
    than *most* have moved, as the caller then takes the matrix whole.
    """
    if tables.matrix is loaded.matrix:
        return np.empty(0, dtype=np.int64)
    new, was = (t.matrix[InternalColumn.COEFFICIENT].to_numpy() for t in (tables, loaded))
    block, count, moved = 1 << 14, 0, [np.empty(0, dtype=np.int64)]
    for lo in range(first, new.size, block):
        now, before = new[lo : lo + block], was[lo : lo + block]
        moved.append(np.flatnonzero(np.abs(now - before) > 1e-12 * np.abs(before)) + lo)
        count += moved[-1].size
        if count > most:
            break
    return np.concatenate(moved)
