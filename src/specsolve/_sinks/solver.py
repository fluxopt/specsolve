"""What every solver sink is: a loaded model that takes an update's numbers and re-solves warm.

This module imports no solver.
"""

from __future__ import annotations

import importlib.util
import math
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, ClassVar, Literal, Self

import polars as pl

from specsolve._names import COEFF, COL, VALUE
from specsolve._sinks.tables import SENSE_CODES
from specsolve.errors import SpecsolveError

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence, Sized

    import numpy as np

    from specsolve._answer.status import SolveStatus
    from specsolve._sinks.tables import Capabilities, Ints, SinkTables


#: A basis status in the one vocabulary every solver's is read into, each at
#: the index that is its code. A row's bound is its constant, so a
#: binding ``<=`` row is ``at_upper``, a binding ``>=`` row ``at_lower``, and
#: a nonbasic ``==`` row, like a nonbasic variable whose bounds are equal,
#: ``fixed``. ``superbasic`` is nonbasic between its bounds.
BASIS_STATUSES = ('basic', 'at_lower', 'at_upper', 'fixed', 'superbasic')
BASIC, AT_LOWER, AT_UPPER, FIXED, SUPERBASIC = range(len(BASIS_STATUSES))

#: [`BASIS_STATUSES`][] as the dtype a basis is read back in.
BASIS = pl.Enum(BASIS_STATUSES)


@dataclass(frozen=True)
class Basis:
    """Where the solve ended: a [`BASIS_STATUSES`][] code per column and per row, in index order."""

    columns: np.ndarray[tuple[int], np.dtype[np.int8]]
    rows: np.ndarray[tuple[int], np.dtype[np.int8]]


@dataclass(frozen=True)
class SolveAnswer:
    """What a solve concluded, and the vectors it left.

    [`Solver.run`][] builds every solve's answer, and asks a member only for
    what these rules let one hold, so they hold for every solver:

    - A solve that left no primal (``status.is_readable`` false) has a ``nan``
      objective and no primal, dual, activity or basis.
    - A discrete model, one with an integer column or a set
      ([`is_discrete`][specsolve._sinks.tables.SinkTables.is_discrete]), has no
      dual and no basis. Gurobi hands back an empty dual vector for one with no
      rows, and Xpress a trivial basis after branching on a set.
    - A ``dual_ray`` comes only after an infeasible solve.
    - A ``dual_bound`` comes only from a search that proved one, after an
      ``ok`` solve, and only a finite one. After an infeasible or unbounded
      stop HiGHS reports ``0.0`` and Xpress ``-1e40``, which bound nothing.
      Whether a search ran is the library's fact: Gurobi searches a
      continuous model that is not convex.

    Each member holds the rest, which depend on its library:
    ``tests/test_solve_status.py`` pins the termination conditions to linopy's
    table, and ``tests/test_dual_ray.py`` the sign of a ray. The objective
    constant is in ``objective`` and ``dual_bound``, and a dual has the sign
    [`Result.dual`][specsolve._answer.result.Result.dual] states.
    """

    status: SolveStatus
    objective: float
    primal: pl.Series | None
    #: Each row's shadow price: the rate at which the objective rises as the
    #: row's constant rises.
    dual: pl.Series | None
    #: The value of each row's terms at the solution.
    activity: pl.Series | None
    #: A weight per row certifying that the constraints cannot all hold, in
    #: the sign convention of [`Solver._dual_ray`][].
    dual_ray: pl.Series | None = None
    #: The basis the solve ended on.
    basis: Basis | None = None
    #: The bound the solver proved on the optimum, with the objective constant
    #: in it as in ``objective``.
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
    """One solver, holding one model. Subclassed once per member of ``SOLVERS``.

    A driver gets one from [`loaded`][specsolve._sinks.loaded],
    then runs and closes it::

        solver = loaded(current, name, tables, options)
        solver.run(tables)  # …repeatedly
        solver.close()

    A member implements the underscored methods below; each is called only
    where its docstring says, so it never tests the status or the model.
    """

    #: What a caller names this member by, and its key in ``SOLVERS``.
    name: ClassVar[str]

    #: The packages this member imports lazily, all needed for it to run.
    requires: ClassVar[tuple[str, ...]]

    #: What this member can ingest
    #: ([`refusal`][specsolve._sinks.refusal] acts on it).
    capabilities: ClassVar[Capabilities]

    #: What to tell a caller when [`is_available`][] says no.
    unavailable_message: ClassVar[str]

    #: What a start of values does for an LP on this member, when it gives
    #: every column a value and when it leaves some out: ``used``,
    #: ``no_gain`` where the member takes them and no gain from them is known,
    #: so the solve warns, or ``refused`` where it cannot take them.
    lp_values: ClassVar[Mapping[Literal['complete', 'partial'], Literal['used', 'no_gain', 'refused']]]

    #: What makes this member leave a [`_dual_ray`][] on an infeasible solve
    #: that left none, as the clause a refusal ends on. ``None`` where no
    #: option does.
    dual_ray_advice: ClassVar[str | None] = None

    #: Option names, casefolded, whose value an answer records: the ones that
    #: change what a solve returns. Any other option is recorded by name
    #: alone, so a credential passed as an option never reaches an archive.
    recorded_options: ClassVar[frozenset[str]]

    handle: Any
    """The native object the load handed back, or ``None`` once closed.

    This holder keeps it: [`close`][] releases it, not the caller.
    """

    def __init__(self, tables: SinkTables, solver_options: Mapping[str, Any] | None = None) -> None:
        self._options = dict(solver_options or {})
        self.handle, release = self._load(tables)
        self._release: Callable[[], object] | None = release
        #: The loaded tables, until [`structure`][] replaces them with their digest.
        self._tables: SinkTables | None = tables
        self._structure: bytes | None = None
        #: The matrix's coefficients the loaded model holds, in matrix order, for [`keeps`][] and [`push`][].
        self._coefficients = tables.matrix[COEFF].to_numpy()
        self._column_count = tables.column_count
        self._row_count = tables.row_count
        #: Whether the loaded model is discrete: every rule that depends on it
        #: reads this, never the solver's own attribute.
        self._is_discrete = tables.is_discrete

    def structure(self) -> bytes:
        """The loaded model's digest, read off its tables once, after which the tables are let go."""
        if self._structure is None:
            assert self._tables is not None, 'a solver holds the tables it loaded until its digest replaces it'
            self._structure = self._tables.structure
            self._tables = None
        return self._structure

    def keeps(self, tables: SinkTables, solver_options: Mapping[str, Any] | None) -> bool:
        """Whether this loaded solver may keep its load and take *tables* by value.

        The same options and [`structure`][], and every coefficient of a
        quadratic constraint's linear part as loaded: a sink loads that row
        whole, so only a linear row takes a coefficient in place ([`push`][]).
        """
        if self._options != dict(solver_options or {}) or self.structure() != tables.structure:
            return False
        tail = int(tables.row_starts[tables.linear_row_count])
        return bool(_unchanged(tables.matrix[COEFF].to_numpy()[tail:], self._coefficients[tail:]).all())

    def push(self, tables: SinkTables) -> None:
        """*tables*' bounds, costs, constants and changed coefficients onto the loaded model.

        Called only after [`keeps`][] said yes. A coefficient within 1e-12
        relative of the one loaded stays: a coefficient summed over rows in
        another order moves in its last bits.
        """
        import numpy as np

        new = tables.matrix[COEFF].to_numpy()
        unchanged = _unchanged(new, self._coefficients)
        changed = np.flatnonzero(~unchanged)
        rows = np.searchsorted(tables.row_starts, changed, side='right') - 1
        self._push(tables, rows, tables.matrix[COL].to_numpy()[changed], new[changed])
        if changed.size:
            self._coefficients = np.where(unchanged, self._coefficients, new)

    @classmethod
    def imported(cls) -> Any:
        """Every package in [`requires`][], imported. Returns the first, the member's own library.

        Raises:
            ModuleNotFoundError: With [`unavailable_message`][], if any is missing.
        """
        try:
            modules = [__import__(package) for package in cls.requires]
        except ModuleNotFoundError as exc:
            raise ModuleNotFoundError(cls.unavailable_message) from exc
        return modules[0]

    @classmethod
    def is_available(cls) -> bool:
        """Whether this environment can run this solver, probed without importing it or raising.

        Probed at the top-level name: ``find_spec`` on a dotted one imports the parent.
        """
        return all(importlib.util.find_spec(package.partition('.')[0]) is not None for package in cls.requires)

    def start_from_basis(self, basis: Basis) -> None:
        """Start the next [`run`][] of this LP from *basis* instead of from scratch.

        Raises:
            SpecsolveError: A basis that does not span the loaded model.
        """
        self._spans('column basis', basis.columns, self._column_count)
        self._spans('row basis', basis.rows, self._row_count)
        self._start_from_basis(basis)

    def start_from_values(self, values: np.ndarray[tuple[int], np.dtype[np.float64]]) -> None:
        """Start the next [`run`][] from *values*, one per column and NaN where none is given.

        A mixed-integer model takes them as a starting incumbent, completing
        what is missing and repairing what is infeasible as far as it can; an
        LP as [`lp_values`][] says.

        Raises:
            SpecsolveError: Values that do not span the loaded model.
        """
        self._spans('start', values, self._column_count)
        self._start_from_values(values)

    def run(self, tables: SinkTables, *, basis: bool = False) -> SolveAnswer:
        """Solve what is loaded and read it back, with the [`Basis`][] it ended on where *basis* asks.

        Asks the member only for what the answer may carry, so every rule
        [`SolveAnswer`][] states holds whatever the library returns.

        Raises:
            SpecsolveError: A solver vector that does not span the model.
        """
        status = self._solve(tables)
        readable, continuous = status.is_readable, not self._is_discrete
        objective, primal, activity = self._solution(tables) if readable else (float('nan'), None, None)
        dual = self._dual() if readable and continuous else None
        ray = self._dual_ray() if status.termination_condition == 'infeasible' else None
        read = self._basis() if basis and readable and continuous else None
        bound = self._dual_bound(tables) if status.is_ok else None
        columns, rows = read or (None, None)
        for what, values, expected in (
            ('primal', primal, tables.column_count),
            ('dual', dual, tables.row_count),
            ('activity', activity, tables.row_count),
            ('dual ray', ray, tables.row_count),
            ('column basis', columns, tables.column_count),
            ('row basis', rows, tables.row_count),
        ):
            self._spans(what, values, expected)
        return SolveAnswer(
            status,
            objective,
            primal=_series(primal),
            dual=_series(dual),
            activity=_series(activity),
            dual_ray=_series(ray),
            basis=None if read is None else seated(tables, *read),
            dual_bound=bound if bound is not None and math.isfinite(bound) else None,
        )

    def _spans(self, what: str, values: Sized | None, expected: int) -> None:
        """Refuse *values* that do not span the model. ``None`` passes."""
        if values is not None and len(values) != expected:
            raise SpecsolveError(
                f'{self.name} has {len(values)} {what} values for a model with {expected}. A solver vector is '
                f'positional, so one that does not span the model describes a different one. This is an engine '
                f'bug rather than a problem with the model — please report it.'
            )

    def close(self) -> None:
        """Release the loaded model, and anything outside this process with it.

        Idempotent. Afterwards [`handle`][] is ``None``. A holder dropped
        without closing releases the same: the native object is collected with
        it, or [`_load`][] hands back a finalizer.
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
    def _load(self, tables: SinkTables) -> tuple[Any, Callable[[], object]]:
        """Hand *tables* to the solver: the native handle, and what [`close`][] calls to release it.

        A member whose library does not release on collection hands back a
        ``weakref.finalize`` on this holder over the native objects, innermost
        first, rather than over the holder itself.
        """

    @abstractmethod
    def _push(
        self, tables: SinkTables, rows: Ints, cols: Ints, values: np.ndarray[tuple[int], np.dtype[np.float64]]
    ) -> None:
        """*tables*'s bounds, costs and constants onto the loaded model, and each ``(rows[i], cols[i])`` coefficient, one that exists, set to ``values[i]``."""

    @abstractmethod
    def _start_from_basis(self, basis: Basis) -> None:
        """Set *basis* on the loaded model in the solver's own statuses. [`start_from_basis`][] has checked its spans."""

    @abstractmethod
    def _start_from_values(self, values: np.ndarray[tuple[int], np.dtype[np.float64]]) -> None:
        """Hand the values *values* gives to the solver to start from. [`start_from_values`][] has checked their span."""

    @abstractmethod
    def _solve(self, tables: SinkTables) -> SolveStatus:
        """Solve what is loaded and say how it ended, reading nothing back."""

    @abstractmethod
    def _solution(self, tables: SinkTables) -> tuple[float, Any, Any]:
        """The objective with the model's constant in it, then each column's value and each row's terms' value.

        Called only after a solve that left a primal.
        """

    @abstractmethod
    def _dual(self) -> Any:
        """Each row's shadow price in row order, signed as [`Result.dual`][specsolve._answer.result.Result.dual] states.

        Called only after a solve that left a primal, on a model that is not
        discrete. ``None`` where the solve left none, as a run stopped short
        of a simplex basis does.
        """

    @abstractmethod
    def _basis(self) -> tuple[Any, Any] | None:
        """The basis the last [`run`][] ended on as [`BASIS_STATUSES`][] codes, columns then rows.

        Called only where a basis is asked for, the run left a primal and the
        model is not discrete. ``None`` where it ended at no vertex: an
        interior-point run without crossover. A nonbasic row may carry any
        nonbasic code, and a column at equal bounds either bound's:
        [`seated`][] reads both off the model.
        """

    @abstractmethod
    def _dual_bound(self, tables: SinkTables) -> float | None:
        """The bound the solver proved on the optimum, with the objective constant in it as in the objective.

        Called after an ``ok`` solve, with a solution or stopped at a limit
        before one. ``None`` where no search ran, which the member reads off
        its library; [`run`][] drops an infinite or ``nan`` one.
        """

    @abstractmethod
    def _dual_ray(self) -> Any:
        """A weight per row certifying that this infeasible model has no solution, or ``None`` where the solver has none.

        Called only after an infeasible solve. A row's weight carries the sign
        the row is written with, HiGHS's and Xpress's convention. A member whose
        solver signs the other way negates what it reads.
        """

    @abstractmethod
    def infeasible_subsystem(self) -> InfeasibleSubsystemIndices | None:
        """The rows and bounds that cannot hold together, read only after an infeasible solve.

        Integrality, and any constraint that is neither a row nor a bound, is
        left out.

        Returns:
            The subsystem, or ``None`` where the solver did not prove one.
        """

    @abstractmethod
    def forget(self) -> None:
        """Make the next run begin as if the loaded model had never been solved."""


def seated(tables: SinkTables, columns: np.ndarray, rows: np.ndarray) -> Basis:
    """*columns* and *rows*, [`BASIS_STATUSES`][] codes, with each nonbasic one at a bound *tables* has.

    A member reads only basic or not, and which bound a column sits at, and a
    basis carried from another model may name a bound this one lacks. So a
    column keeps its side where that bound is finite, else takes the other,
    else is ``superbasic`` (free, at zero), and is ``fixed`` where its bounds
    are equal. A row's bound follows from its sense, since each row has one.
    """
    import numpy as np

    lb, ub, _, _ = tables.dense_columns(np.inf)
    lower, upper = np.isfinite(lb), np.isfinite(ub)
    side = np.where(upper & ((columns == AT_UPPER) | ~lower), AT_UPPER, np.where(lower, AT_LOWER, SUPERBASIC))
    side = np.where(lb == ub, FIXED, side)
    columns = np.where(np.isin(columns, (AT_LOWER, AT_UPPER, FIXED)), side, columns)
    bound = np.asarray([{'<=': AT_UPPER, '>=': AT_LOWER, '==': FIXED}[sense] for sense in SENSE_CODES])
    sense, _ = tables.dense_rows(np.inf)
    rows = np.where(np.isin(rows, (BASIC, SUPERBASIC)), rows, bound[sense])
    return Basis(columns.astype(np.int8), rows.astype(np.int8))


def recoded(values: Any, table: Sequence[int] | Mapping[int, int]) -> np.ndarray[tuple[int], np.dtype[np.int64]]:  # pyrefly: ignore[explicit-any] — a solver hands back its own array type
    """``table[value]`` for each of *values*: a solver's basis statuses as [`BASIS_STATUSES`][] codes, or back.

    *table* is indexed by every value from 0 up, so a mapping that leaves one
    out raises ``KeyError``.
    """
    import numpy as np

    return np.asarray([table[value] for value in range(len(table))], dtype=np.int64)[np.asarray(values, dtype=np.int64)]


def _series(values: Any) -> pl.Series | None:  # pyrefly: ignore[explicit-any] — a solver hands back its own array type
    """One quantity a solver produced, in its own index, as the series the read-back slices an entry's share from."""
    return None if values is None else pl.Series(VALUE, values, dtype=pl.Float64)


def _unchanged(
    new: np.ndarray[tuple[int], np.dtype[np.float64]], previous: np.ndarray[tuple[int], np.dtype[np.float64]]
) -> np.ndarray[tuple[int], np.dtype[np.bool_]]:
    """Which of *new* is within 1e-12 relative of the coefficient *previous* in its place."""
    import numpy as np

    return np.isclose(new, previous, rtol=1e-12, atol=0.0)
