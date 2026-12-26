"""What every solver sink is: a loaded model that takes new numbers and re-solves warm. Imports no solver."""

from __future__ import annotations

import importlib.util
import math
from abc import ABC, abstractmethod
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any, ClassVar, Literal, Self

import numpy as np
import polars as pl

from specsolve._names import InternalColumn, PublicColumn
from specsolve._sinks.tables import SENSE_CODES, as_index
from specsolve.errors import SpecsolveError

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence, Sized

    from specsolve._answer import SolveStatus
    from specsolve._sinks.capabilities import Capabilities
    from specsolve._sinks.tables import Bools, Floats, Ints, SinkTables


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
class Numbers:
    """Numbers of a model, each beside the solver index it stands at.

    A bound is given as the model holds it, so one past a solver's infinity
    is the member's to clip.

    Attributes:
        bounded: The columns whose bounds are given, with ``lower`` and
            ``upper`` beside them.
        priced: The columns whose cost is given, with ``cost`` beside them.
        rows: The linear rows whose constant is given, with each one's
            [`SENSE_CODES`][specsolve._sinks.tables.SENSE_CODES] code and
            ``constant`` beside them.
        coefficient_rows: The row of each coefficient given, with its column
            and ``coefficients`` beside it.
        pattern_changes: How many of those coefficients enter the matrix or
            leave it, being zero on one side of the change, or a number no
            lower where what the solver holds is not known.
        quadratic_objective: Whether the objective's quadratic part is given
            too, in the tables handed over with this.
    """

    bounded: Ints
    lower: Floats
    upper: Floats
    priced: Ints
    cost: Floats
    rows: Ints
    sense: np.ndarray[tuple[int, ...], np.dtype[np.uint8]]
    constant: Floats
    coefficient_rows: Ints
    coefficient_cols: Ints
    coefficients: Floats
    objective_constant: float
    pattern_changes: int
    quadratic_objective: bool = False

    def since(self, sent: Numbers | None) -> Numbers:
        """Those that differ from *sent*, given at the same indices, or every one without it."""
        if sent is None:
            return self
        bound = (self.lower != sent.lower) | (self.upper != sent.upper)
        cost, constant = self.cost != sent.cost, self.constant != sent.constant
        coefficient = self.coefficients != sent.coefficients
        return Numbers(
            bounded=self.bounded[bound],
            lower=self.lower[bound],
            upper=self.upper[bound],
            priced=self.priced[cost],
            cost=self.cost[cost],
            rows=self.rows[constant],
            sense=self.sense[constant],
            constant=self.constant[constant],
            coefficient_rows=self.coefficient_rows[coefficient],
            coefficient_cols=self.coefficient_cols[coefficient],
            coefficients=self.coefficients[coefficient],
            objective_constant=self.objective_constant,
            pattern_changes=int(np.count_nonzero((self.coefficients == 0) != (sent.coefficients == 0))),
        )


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
    """The native object the load handed back, released by [`close`][] and ``None`` after it."""

    def __init__(self, tables: SinkTables, solver_options: Mapping[str, Any] | None = None) -> None:
        self._options = dict(solver_options or {})
        loaded = self._load(tables)
        self.handle = loaded.handle
        self._release: Callable[[], object] | None = loaded.release
        self._structure: SinkTables | bytes = tables
        #: The matrix as loaded, with every coefficient [`push`][] read off a build since; ``None``
        #: once one was put in by its row and column, which the digest does not follow.
        self._coefficients: np.ndarray[tuple[int], np.dtype[np.float64]] | None = tables.matrix[
            InternalColumn.COEFFICIENT
        ].to_numpy()
        self._column_count = tables.column_count
        self._row_count = tables.row_count
        #: The solver's index of each row of the tables, once rows were added: [`grows`][] puts a new
        #: row last in the solver, wherever the tables hold it. ``None`` while the two agree.
        self._solver_rows: Ints | None = None
        #: Every rule that depends on it reads this, never the solver's own attribute.
        self._is_discrete = tables.is_discrete

    def structure(self) -> bytes:
        """The loaded model's digest, read off its tables once, after which the tables are let go."""
        if not isinstance(self._structure, bytes):
            self._structure = self._structure.structure
        return self._structure

    def keeps(
        self, tables: SinkTables, solver_options: Mapping[str, Any] | None, numbers: Numbers | None = None
    ) -> bool:
        """Whether this solver may keep its load and take *tables* by value.

        The same options, always. Given *numbers*, everything else is as this
        solver holds it. Otherwise the same [`structure`][], and each
        quadratic constraint's linear coefficients as loaded: a sink loads
        that row whole, so only a linear row takes a coefficient in place.
        """
        if self._options != dict(solver_options or {}):
            return False
        if numbers is not None:
            return True
        if self._coefficients is None or self.structure() != tables.structure:
            return False
        tail = int(tables.row_starts[tables.linear_row_count])
        return bool(
            _unchanged(tables.matrix[InternalColumn.COEFFICIENT].to_numpy()[tail:], self._coefficients[tail:]).all()
        )

    def push(self, tables: SinkTables, numbers: Numbers | None = None) -> None:
        """*numbers* onto the loaded model, once [`keeps`][] said yes; without it, every number of *tables* that can have moved.

        Those are every bound, cost and linear row's constant, the quadratic
        objective, and the coefficients that differ from the ones this
        solver holds.
        """
        if numbers is None:
            assert self._coefficients is not None, 'keeps() refuses a solver that no longer follows its matrix'
            new = tables.matrix[InternalColumn.COEFFICIENT].to_numpy()
            unchanged = _unchanged(new, self._coefficients)
            changed = np.flatnonzero(~unchanged)
            columns, rows = tables.dense_columns(np.inf), tables.dense_rows(np.inf)
            every, linear = np.arange(tables.column_count), np.arange(tables.linear_row_count)
            numbers = Numbers(
                bounded=every,
                lower=columns.lb,
                upper=columns.ub,
                priced=every,
                cost=columns.cost,
                rows=linear,
                sense=rows.sense[: len(linear)],
                constant=rows.constant[: len(linear)],
                coefficient_rows=np.searchsorted(tables.row_starts, changed, side='right') - 1,
                coefficient_cols=tables.matrix[InternalColumn.COL].to_numpy()[changed],
                coefficients=new[changed],
                objective_constant=tables.objective_constant,
                pattern_changes=0,
                quadratic_objective=True,
            )
            if changed.size:
                self._coefficients = np.where(unchanged, self._coefficients, new)
        elif len(numbers.coefficients):
            self._coefficients = None
        if (at := self._solver_rows) is not None:
            numbers = replace(numbers, rows=at[numbers.rows], coefficient_rows=at[numbers.coefficient_rows])
        self._push(tables, numbers)

    def grows(self, tables: SinkTables, solver_options: Mapping[str, Any] | None, added: Bools) -> bool:
        """Take *tables* where they are the loaded model with linear rows added, and say whether they were taken.

        The new rows are added after the loaded ones, and every number that
        can have moved is then pushed, as [`push`][] does. Where *tables* are
        anything else, nothing is changed.

        Args:
            tables: The model to take.
            solver_options: The options to solve it with.
            added: Which rows of *tables* are new. It is a claim, checked
                here: *tables* without them have to have the loaded
                [`structure`][], which a model with a quadratic row never
                has.
        """
        if self._coefficients is None or self._options != dict(solver_options or {}):
            return False
        if self.structure() != tables.structure_over(~added):
            return False
        self._append(tables, added)
        coefficients = tables.matrix[InternalColumn.COEFFICIENT].to_numpy().copy()
        coefficients[np.repeat(~added, as_index(np.diff(tables.row_starts)))] = self._coefficients
        at = np.empty(tables.row_count, dtype=np.int64)
        at[~added] = np.arange(self._row_count) if self._solver_rows is None else self._solver_rows
        at[added] = np.arange(self._row_count, tables.row_count)
        self._structure, self._coefficients, self._solver_rows = tables, coefficients, at
        self._row_count = tables.row_count
        self.push(tables)
        return True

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
            if (at := self._solver_rows) is not None:
                rows = np.empty_like(given.rows)
                rows[at] = given.rows
                given = Basis(given.columns, rows)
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
        dual, activity, ray, rows = (self._by_table_row(v) for v in (read.dual, read.activity, ray, read.row_basis))
        columns = read.column_basis
        return SolveAnswer(
            status,
            read.objective,
            _solver_vector(read.primal),
            _solver_vector(dual),
            _solver_vector(activity),
            dual_ray=_solver_vector(ray),
            basis=None if columns is None or rows is None else seated(tables, columns, rows),
            dual_bound=_finite(bound),
        )

    def infeasible_subsystem(self) -> InfeasibleSubsystemIndices | None:
        """The rows and bounds that cannot hold together, after an infeasible solve, or ``None`` where none was proved.

        Integrality, and any constraint that is neither a row nor a bound, is
        left out.
        """
        found = self._infeasible_subsystem()
        if found is None or self._solver_rows is None:
            return found
        return replace(found, rows=np.argsort(self._solver_rows)[found.rows])

    def _by_table_row(self, values: Any) -> Any:  # pyrefly: ignore[explicit-any] — a solver hands back its own array type
        """A vector the solver gave per row, in the order of the tables' rows; ``None`` stays ``None``."""
        if values is None or self._solver_rows is None:
            return values
        return np.asarray(values)[self._solver_rows]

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
    def _push(self, tables: SinkTables, numbers: Numbers) -> None:
        """*numbers* onto the loaded model, with *tables*' quadratic objective where *numbers* says so.

        A coefficient is set at its row and column, whether the loaded matrix
        holds one there or not.
        """

    @abstractmethod
    def _append(self, tables: SinkTables, added: Bools) -> None:
        """The rows of *tables* that *added* says yes to, each one linear, onto the loaded model after its own rows."""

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
        """What [`infeasible_subsystem`][] answers, each row by the solver's own index."""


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


def recoded(values: Any, table: Sequence[int] | Mapping[int, int]) -> np.ndarray[tuple[int], np.dtype[np.int64]]:  # pyrefly: ignore[explicit-any] — a solver hands back its own array type
    """``table[value]`` for each of *values*; a mapping that leaves out a value from 0 up raises ``KeyError``."""
    return np.asarray([table[value] for value in range(len(table))], dtype=np.int64)[np.asarray(values, dtype=np.int64)]


def _unchanged(
    new: np.ndarray[tuple[int], np.dtype[np.float64]], previous: np.ndarray[tuple[int], np.dtype[np.float64]]
) -> np.ndarray[tuple[int], np.dtype[np.bool_]]:
    """Which of *new* is within 1e-12 relative of *previous*: a coefficient summed over rows in another order moves in its last bits."""
    return np.isclose(new, previous, rtol=1e-12, atol=0.0)
