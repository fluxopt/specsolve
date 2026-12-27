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
from specsolve._sinks.tables import SENSE_CODES, ChangedNumbers, Coefficients, EarlierIndices, Run, starts_of, with_runs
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
        """Where *tables* have another coefficient than *before*, which has one at each position of ``matrix``."""
        changed = np.flatnonzero(_is_another(tables.matrix[InternalColumn.COEFFICIENT].to_numpy(), before))
        return cls(before, changed, np.empty(0, dtype=np.int64), 0)

    def is_linear(self, tables: SinkTables, loaded: SinkTables) -> bool:
        """Whether every difference is in a linear row of *tables* and of the *loaded* ones."""
        rows = tables.linear_row_count
        return bool((self.changed < tables.row_starts[rows]).all() and (self.dropped < loaded.row_starts[rows]).all())


@dataclass(frozen=True)
class NewNumbers:
    """The *numbers* of one entry in one vector of the model a solver holds, in the places *at*."""

    vector: Literal['lb', 'ub', 'cost', 'constant']
    #: Columns or rows, as *vector* has it.
    at: slice | Ints
    numbers: Floats


@dataclass(frozen=True)
class NewCoefficients:
    """The *numbers* of one constraint at each cell it may have a coefficient in, zero for none, and which of them the solver *had* one in."""

    #: The rows of the constraint.
    rows: slice
    #: The row in the constraint and the column of each cell, in that order.
    cells: tuple[Ints, Ints]
    numbers: Floats
    had: np.ndarray[tuple[int, ...], np.dtype[np.bool_]]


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
        #: The numbers of each column and of each row.
        self._columns, self._rows = tables.dense_columns(self._infinity()), tables.dense_rows(self._infinity())
        #: Whether the vectors of these numbers are this solver's alone, so that it may write into them.
        self._owns_numbers = False

    @property
    def tables(self) -> SinkTables:
        """What [`run`][] reads of the loaded model."""
        assert self._tables is not None, 'a closed solver runs nothing'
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
        [`structure`][specsolve._sinks.tables.SinkTables.same_structure]; a
        coefficient in a new place, and one that is no more, are among the
        numbers. A new number in a quadratic constraint needs a load, since a
        sink loads that row whole.
        """
        loaded = self._tables
        if loaded is None or not tables.same_structure(loaded):
            return False
        diff = self._coefficient_diff(tables, loaded)
        if not diff.is_linear(tables, loaded):
            return False
        self._push_changed(tables, loaded, diff)
        return True

    def _push_changed(self, tables: SinkTables, loaded: SinkTables, diff: _CoefficientDiff) -> None:
        """Push the numbers of *tables* other than the ones the solver holds, which it was given with the *loaded* ones and since."""
        was, rows_were = self._columns, self._rows
        same_columns = tables.cols is loaded.cols and tables.obj is loaded.obj
        columns = was if same_columns else tables.dense_columns(self._infinity())
        rows = rows_were if tables.rows is loaded.rows else tables.dense_rows(self._infinity())
        new, dropped = _coefficients_at(tables, diff.changed), _coefficients_at(loaded, diff.dropped)
        changed = ChangedNumbers(
            columns=columns,
            rows=rows,
            costs=np.flatnonzero(columns.cost != was.cost),
            bounds=np.flatnonzero((columns.lb != was.lb) | (columns.ub != was.ub)),
            constants=np.flatnonzero(rows.constant != rows_were.constant),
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
        self._owns_numbers = False

    def take_numbers(self, new: Iterable[NewNumbers | NewCoefficients], objective_constant: float) -> None:
        """Push those of the *new* numbers that differ from the ones the solver holds onto the loaded model.

        It is what [`take`][] does with the tables of a model that differs in
        these alone. [`tables`][] then has the new coefficients and objective
        constant, and the bounds, costs and row constants it had.
        """
        assert self._tables is not None, 'a closed solver takes no numbers'
        if not self._owns_numbers:
            columns, rows = self._columns, self._rows
            self._columns = replace(columns, lb=columns.lb.copy(), ub=columns.ub.copy(), cost=columns.cost.copy())
            self._rows = replace(rows, constant=rows.constant.copy())
            self._coefficients = self._coefficients.copy()
            self._owns_numbers = True
        vectors = {
            'lb': self._columns.lb,
            'ub': self._columns.ub,
            'cost': self._columns.cost,
            'constant': self._rows.constant,
        }
        changed: dict[str, list[Ints]] = {vector: [] for vector in vectors}
        constraints: list[NewCoefficients] = []
        for n in new:
            if isinstance(n, NewCoefficients):
                constraints.append(n)
                continue
            numbers, had = n.numbers, vectors[n.vector]
            if n.vector in ('lb', 'ub') and self._infinity() != math.inf:
                numbers = np.clip(numbers, -self._infinity(), self._infinity())
            if (found := np.flatnonzero(numbers != had[n.at])).size:
                at = found + n.at.start if isinstance(n.at, slice) else n.at[found]
                had[at] = numbers[found]
                changed[n.vector].append(at)
        lower, upper, costs, constants = (
            np.concatenate(at) if at else np.empty(0, dtype=np.int64) for at in changed.values()
        )
        coefficients, pattern_changes, now = self._taken_coefficients(self._tables, constraints)
        self._tables = self._tables.at_other_numbers({**now, 'objective_constant': objective_constant})
        self._push(
            self._tables,
            ChangedNumbers(
                columns=self._columns,
                rows=self._rows,
                costs=costs,
                bounds=np.union1d(lower, upper),
                constants=constants,
                coefficients=coefficients,
                pattern_changes=pattern_changes,
                quadratic=False,
            ),
        )

    def _taken_coefficients(
        self, tables: SinkTables, new: Sequence[NewCoefficients]
    ) -> tuple[Coefficients, int, dict[str, object]]:
        """The *new* coefficients other than the ones the solver holds, how many of them are in a new place or in none, and the fields of *tables* with them.

        ``_coefficients`` has them after it. Each constraint's cells say where
        its coefficients are, so none is searched for.
        """
        changed: list[Coefficients] = []
        numbers, columns, sizes = list[Run](), list[Run](), list[Run]()
        pattern_changes = 0
        for n in sorted(new, key=lambda n: n.rows.start):
            run = slice(int(tables.row_starts[n.rows.start]), int(tables.row_starts[n.rows.stop]))
            (row, column), given = n.cells, n.numbers != 0
            if np.array_equal(given, n.had):
                values = n.numbers[given]
                found = np.flatnonzero(_is_another(values, self._coefficients[run]))
                self._coefficients[run.start + found] = values[found]
                at = np.flatnonzero(given)[found]
            else:
                holds = np.zeros(n.numbers.size)
                holds[n.had] = self._coefficients[run]
                at = np.flatnonzero(_is_another(n.numbers, holds))
                holds[at] = n.numbers[at]
                pattern_changes += int(np.count_nonzero(given != n.had))
                numbers.append((run, holds[given]))
                columns.append((run, column[given]))
                sizes.append((n.rows, np.bincount(row[given], minlength=n.rows.stop - n.rows.start)))
            changed.append(Coefficients(n.rows.start + row[at], column[at].astype(np.int64), n.numbers[at]))
        if not changed:
            nowhere = np.empty(0, dtype=np.int64)
            return Coefficients(nowhere, nowhere, np.empty(0)), 0, {}
        if numbers:
            self._coefficients = with_runs(self._coefficients, numbers)
        now = {InternalColumn.COL: tables.matrix[InternalColumn.COL], InternalColumn.COEFFICIENT: self._coefficients}
        fields: dict[str, object] = {}
        if columns:
            now[InternalColumn.COL] = with_runs(tables.matrix[InternalColumn.COL].to_numpy(), columns)
            fields['row_starts'] = starts_of(with_runs(np.diff(tables.row_starts), sizes))
        fields['matrix'] = pl.DataFrame([pl.Series(name, now[InternalColumn(name)]) for name in tables.matrix.columns])
        coordinates = (np.concatenate([getattr(c, part) for c in changed]) for part in ('rows', 'columns', 'values'))
        return Coefficients(*coordinates), pattern_changes, fields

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
        elif given is not None:
            self._spans('start', given, self._columns.cost.size)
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
        if self._tables is None or self._is_discrete or (found := self._basis()) is None:
            return None
        columns, rows = found
        self._spans('column basis', columns, self._columns.cost.size)
        self._spans('row basis', rows, self._rows.constant.size)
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
    def _basis(self) -> tuple[np.ndarray, np.ndarray] | None:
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


def _finite(bound: float | None) -> float | None:
    """*bound* unless it is infinite or ``nan``: what a search reports before it has proved anything."""
    return bound if bound is not None and math.isfinite(bound) else None


def _is_another(coefficients: Floats, had: Floats) -> np.ndarray[tuple[int], np.dtype[np.bool_]]:
    """Whether each of *coefficients* is another one than the solver holds.

    One within 1e-12 relative is the same: a coefficient summed over rows in
    another order moves in its last bits. It is compared with what the
    solver holds, so changes too small to push are pushed once they add up.
    """
    return np.abs(coefficients - had) > 1e-12 * np.abs(had)


def _coefficients_at(tables: SinkTables, at: Ints) -> Coefficients:
    """The coefficients at the positions *at* of ``matrix``."""
    return Coefficients(*tables.coordinates(at), tables.matrix[InternalColumn.COEFFICIENT].to_numpy()[at])


def carried(basis: Basis, earlier: EarlierIndices, tables: SinkTables) -> Basis:
    """*basis*, which a solver ended on for an earlier model, laid onto *tables*.

    A column only *tables* has starts at a bound and a row basic, which enters
    without moving the vertex.
    """
    columns = np.append(basis.columns, AT_LOWER)[earlier.columns]
    rows = np.append(basis.rows, BASIC)[earlier.rows]
    return seated(tables, *counted(columns, rows))


def shifted(basis: Basis, earlier: EarlierIndices, tables: SinkTables) -> Basis | None:
    """*basis* of a model with as many columns and rows, moved to where their coordinates went, or ``None`` where none did.

    One that only *tables* has keeps the status of the one it replaces: where
    every label is another, as in the next day of a daily pattern, the places
    say more than the labels.
    """
    places = [np.arange(had.size) for had in (earlier.columns, earlier.rows)]
    at = [np.where(had < 0, place, had) for had, place in zip((earlier.columns, earlier.rows), places, strict=True)]
    return None if all(map(np.array_equal, at, places)) else carried(basis, EarlierIndices(*at), tables)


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
