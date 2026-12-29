"""What every solver sink is: a loaded model that takes new numbers and re-solves warm. Imports no solver."""

from __future__ import annotations

import importlib.util
import math
from abc import ABC, abstractmethod
from collections import defaultdict
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, ClassVar, Literal, Self

import numpy as np
import polars as pl

from specsolve._names import InternalColumn, PublicColumn
from specsolve._sinks.tables import SENSE_CODES, ChangedNumbers
from specsolve.errors import SpecsolveError

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Mapping, Sequence, Sized

    from specsolve._answer import SolveStatus
    from specsolve._sinks.capabilities import Capabilities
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
class NewNumbers:
    """The *numbers* of one entry in one column of the sink tables a solver holds, in the places *at*."""

    vector: Literal['lb', 'ub', 'cost', 'constant', 'coefficient']
    #: Columns, rows, or positions in ``matrix``, as *vector* has it.
    at: slice | Ints
    numbers: Floats


#: The sink table each vector of [`NewNumbers`][] is in, and its column there; ``obj`` lists the costs that are not zero.
_COLUMNS: Mapping[str, tuple[Literal['cols', 'obj', 'rows', 'matrix'], InternalColumn]] = {
    'lb': ('cols', InternalColumn.LB),
    'ub': ('cols', InternalColumn.UB),
    'cost': ('obj', InternalColumn.COEFFICIENT),
    'constant': ('rows', InternalColumn.CONSTANT),
    'coefficient': ('matrix', InternalColumn.COEFFICIENT),
}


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
        #: The model the solver holds, let go of by [`close`][].
        self._tables: SinkTables | None = tables

    @property
    def tables(self) -> SinkTables:
        """The model the solver holds."""
        assert self._tables is not None, 'a closed solver holds no model'
        return self._tables

    @property
    def _is_discrete(self) -> bool:
        """Whether the loaded model is discrete: every rule that depends on it reads this, never the solver's own attribute."""
        return self._tables is not None and self._tables.is_discrete

    def has_options(self, solver_options: Mapping[str, Any] | None) -> bool:
        """Whether this solver was loaded with *solver_options*."""
        return self._options == dict(solver_options or {})

    def take(self, tables: SinkTables) -> bool:
        """Push the numbers of *tables* onto the loaded model, or say that it has to be loaded again.

        It takes a model of the same
        [`structure`][specsolve._sinks.tables.SinkTables.same_structure].
        """
        loaded = self._tables
        if loaded is None or not tables.same_structure(loaded):
            return False
        constants = _changed(tables.rows, loaded.rows, InternalColumn.CONSTANT)
        changed = ChangedNumbers(
            costs=_NOWHERE if tables.obj is loaded.obj else np.flatnonzero(tables.costs != loaded.costs),
            bounds=_changed(tables.cols, loaded.cols, InternalColumn.LB, InternalColumn.UB),
            constants=tables.rows[InternalColumn.ROW].to_numpy()[constants],
            coefficients=_changed(tables.matrix, loaded.matrix, InternalColumn.COEFFICIENT),
            quadratic=bool(_changed(tables.quad, loaded.quad, InternalColumn.COEFFICIENT).size),
        )
        self._push(tables, changed)
        self._tables = tables
        return True

    def take_numbers(self, new: Iterable[NewNumbers], objective_constant: float) -> None:
        """Push those of the *new* numbers that differ from the ones the solver holds onto the loaded model.

        It is what [`take`][] does with the tables of a model that differs in
        these alone, and no other number is looked at.
        """
        loaded = self.tables
        now: dict[str, Floats] = {}
        changed: defaultdict[str, list[Ints]] = defaultdict(list)
        for n in new:
            had = now[n.vector] if n.vector in now else _vector(loaded, n.vector)
            found = np.flatnonzero(n.numbers != had[n.at])
            if not found.size:
                continue
            if n.vector not in now:
                now[n.vector] = had.copy()
            at = found + n.at.start if isinstance(n.at, slice) else n.at[found]
            now[n.vector][at] = n.numbers[found]
            changed[n.vector].append(at)
        tables: dict[str, pl.DataFrame] = {}
        for vector, numbers in now.items():
            table, column = _COLUMNS[vector]
            of = tables.get(table, getattr(loaded, table)).clone()
            if vector == 'cost':
                at = np.flatnonzero(numbers)
                of = pl.DataFrame({InternalColumn.COL: at, column: numbers[at]}, schema=of.schema)
            else:
                of.replace_column(of.get_column_index(column), pl.Series(column, numbers))
            tables[table] = of
        costs, lower, upper, constants, coefficients = (
            np.concatenate(changed[vector]) if vector in changed else _NOWHERE
            for vector in ('cost', 'lb', 'ub', 'constant', 'coefficient')
        )
        model = loaded.at_other_numbers({**tables, 'objective_constant': objective_constant})
        self._push(model, ChangedNumbers(costs, np.union1d(lower, upper), constants, coefficients, quadratic=False))
        self._tables = model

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
        assert self._tables is not None, 'a solver is started before it is closed'
        if isinstance(given, Basis):
            self._spans('column basis', given.columns, self._tables.column_count)
            self._spans('row basis', given.rows, self._tables.row_count)
        elif given is not None:
            self._spans('start', given, self._tables.column_count)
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
        return SolveAnswer(
            status,
            read.objective,
            _solver_vector(read.primal),
            _solver_vector(read.dual),
            _solver_vector(read.activity),
            dual_ray=_solver_vector(ray),
            basis=None if ended_on is None else seated(tables, ended_on.columns, ended_on.rows),
            dual_bound=_finite(bound),
        )

    def basis(self) -> Basis | None:
        """The basis the last [`run`][] ended on, as the library reports it.

        A nonbasic row may have any nonbasic code, and a column at equal bounds
        either bound's: [`seated`][] reads both off a model. ``None`` for a
        discrete model, for a closed solver, and where the library has none, as
        after a barrier method without crossover.

        Raises:
            SpecsolveError: A basis that does not span the model.
        """
        tables = self._tables
        if tables is None or tables.is_discrete or (found := self._basis(tables)) is None:
            return None
        columns, rows = found
        self._spans('column basis', columns, tables.column_count)
        self._spans('row basis', rows, tables.row_count)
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
    def _basis(self, tables: SinkTables) -> tuple[np.ndarray, np.ndarray] | None:
        """The [`BASIS_STATUSES`][] codes of the columns and of the rows the last solve left, or ``None`` where it left none."""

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


#: What is new where nothing is.
_NOWHERE: Ints = np.empty(0, dtype=np.int64)


def _vector(tables: SinkTables, vector: str) -> Floats:
    """*vector* of [`NewNumbers`][], whole, as *tables* have it."""
    if vector == 'cost':
        return tables.costs
    table, column = _COLUMNS[vector]
    return getattr(tables, table).get_column(column).to_numpy()


def _changed(table: pl.DataFrame, other: pl.DataFrame, *columns: str) -> Ints:
    """The rows of *table* with another number in one of *columns* than *other*, which is as tall, has there."""
    if table is other:
        return _NOWHERE
    return np.flatnonzero(np.any([table[c].to_numpy() != other[c].to_numpy() for c in columns], axis=0))


def _finite(bound: float | None) -> float | None:
    """*bound* unless it is infinite or ``nan``: what a search reports before it has proved anything."""
    return bound if bound is not None and math.isfinite(bound) else None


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
