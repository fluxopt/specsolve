"""What every solver sink is: a loaded model that takes new numbers and re-solves warm. Imports no solver."""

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

    from specsolve._answer import SolveStatus
    from specsolve._sinks.tables import Capabilities, Ints, SinkTables


#: A basis status in the one vocabulary every solver's is read into, each at
#: the index that is its code. A row's bound is its constant, so a binding
#: ``<=`` row is ``at_upper``, a binding ``>=`` row ``at_lower``, and a
#: nonbasic ``==`` row, like a column whose bounds are equal, ``fixed``.
#: ``superbasic`` is nonbasic between its bounds.
BASIS_STATUSES = ('basic', 'at_lower', 'at_upper', 'fixed', 'superbasic')
BASIC, AT_LOWER, AT_UPPER, FIXED, SUPERBASIC = range(len(BASIS_STATUSES))

#: [`BASIS_STATUSES`][] as the dtype a basis is read back in.
BASIS = pl.Enum(BASIS_STATUSES)


@dataclass(frozen=True)
class Basis:
    """A [`BASIS_STATUSES`][] code per column and per row, in index order."""

    columns: np.ndarray[tuple[int], np.dtype[np.int8]]
    rows: np.ndarray[tuple[int], np.dtype[np.int8]]


@dataclass(frozen=True)
class SolveAnswer:
    """What a solve concluded, and the vectors it left, under rules [`Solver.run`][] holds for every member.

    - A solve that left no primal (``status.is_readable`` false) has a ``nan``
      objective and no vector and no basis.
    - A discrete model
      ([`is_discrete`][specsolve._sinks.tables.SinkTables.is_discrete]) has
      no dual and no basis: Gurobi hands back an empty dual vector for one
      with no rows, and Xpress a trivial basis after branching on a set.
    - A ``dual_ray`` comes only after an infeasible solve.
    - A ``dual_bound`` comes only from a search that proved one, after an
      ``ok`` solve, and only a finite one: after an infeasible or unbounded
      stop HiGHS reports ``0.0`` and Xpress ``-1e40``.

    ``objective`` and ``dual_bound`` hold the objective constant. A dual has
    the sign [`Result.dual`][specsolve._answer.result.Result.dual] states,
    and a ray the sign of [`Solver._dual_ray`][].
    """

    status: SolveStatus
    objective: float
    primal: pl.Series | None
    dual: pl.Series | None
    activity: pl.Series | None
    dual_ray: pl.Series | None = None
    basis: Basis | None = None
    dual_bound: float | None = None


class Solver(ABC):
    """One solver holding one model, subclassed once per member of ``SOLVERS``.

    A driver gets one from [`loaded`][specsolve._sinks.loaded], runs it and
    closes it. The base calls each abstract method only where its docstring
    says, so a member never tests the status or the model.
    """

    #: What a caller names this member by, and its key in ``SOLVERS``.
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
        self.handle, release = self._load(tables)
        self._release: Callable[[], object] | None = release
        self._tables: SinkTables | None = tables
        self._structure: bytes | None = None
        self._coefficients = tables.matrix[COEFF].to_numpy()
        self._column_count = tables.column_count
        self._row_count = tables.row_count
        #: Every rule that depends on it reads this, never the solver's own attribute.
        self._is_discrete = tables.is_discrete

    def structure(self) -> bytes:
        """The loaded model's digest, read off its tables once, after which the tables are let go."""
        if self._structure is None:
            assert self._tables is not None, 'a solver holds the tables it loaded until its digest replaces it'
            self._structure = self._tables.structure
            self._tables = None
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
        return bool(_unchanged(tables.matrix[COEFF].to_numpy()[tail:], self._coefficients[tail:]).all())

    def push(self, tables: SinkTables) -> None:
        """*tables*' bounds, costs, constants and changed coefficients onto the loaded model, once [`keeps`][] said yes."""
        import numpy as np

        new = tables.matrix[COEFF].to_numpy()
        unchanged = _unchanged(new, self._coefficients)
        changed = np.flatnonzero(~unchanged)
        rows = np.searchsorted(tables.row_starts, changed, side='right') - 1
        self._push(tables, rows, tables.matrix[COL].to_numpy()[changed], new[changed])
        if changed.size:
            self._coefficients = np.where(unchanged, self._coefficients, new)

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

        A mixed-integer model takes them as a starting incumbent, which the
        solver completes and repairs as far as it can; an LP as
        [`lp_values`][] says.

        Raises:
            SpecsolveError: Values that do not span the loaded model.
        """
        self._spans('start', values, self._column_count)
        self._start_from_values(values)

    def run(self, tables: SinkTables, *, basis: bool = False) -> SolveAnswer:
        """Solve what is loaded and read it back, with the [`Basis`][] it ended on where *basis* asks.

        Asks the member only for what [`SolveAnswer`][]'s rules let the answer carry.

        Raises:
            SpecsolveError: A solver vector that does not span the model.
        """
        status = self._solve(tables)
        continuous = not self._is_discrete
        if status.is_readable:
            objective, primal, activity, dual, read = self._solution(
                tables, dual=continuous, basis=basis and continuous
            )
        else:
            objective, primal, activity, dual, read = float('nan'), None, None, None, None
        ray = self._dual_ray() if status.termination_condition == 'infeasible' else None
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
        primal, dual, activity, ray = (
            None if values is None else pl.Series(VALUE, values, dtype=pl.Float64)
            for values in (primal, dual, activity, ray)
        )
        return SolveAnswer(
            status,
            objective,
            primal,
            dual,
            activity,
            dual_ray=ray,
            basis=None if read is None else seated(tables, *read),
            dual_bound=bound if bound is not None and math.isfinite(bound) else None,
        )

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
    def _load(self, tables: SinkTables) -> tuple[Any, Callable[[], object]]:
        """Hand *tables* to the solver: the native handle, and what [`close`][] calls to release it.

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
    def _start_from_basis(self, basis: Basis) -> None:
        """Set *basis*, whose spans are checked, on the loaded model in the solver's own statuses."""

    @abstractmethod
    def _start_from_values(self, values: np.ndarray[tuple[int], np.dtype[np.float64]]) -> None:
        """Hand the values *values* gives, whose span is checked, to the solver to start from."""

    @abstractmethod
    def _solve(self, tables: SinkTables) -> SolveStatus:
        """Solve what is loaded and say how it ended, reading nothing back."""

    @abstractmethod
    def _solution(self, tables: SinkTables, *, dual: bool, basis: bool) -> tuple[float, Any, Any, Any, Any]:
        """The objective with the model's constant in it, each column's value, each row's terms' value, the dual and the basis.

        Called only after a solve that left a primal. The dual is read only
        where *dual* asks, each row's shadow price signed as
        [`Result.dual`][specsolve._answer.result.Result.dual] states, and
        ``None`` where the solve left none. The basis is read only where
        *basis* asks, as [`BASIS_STATUSES`][] codes ``(columns, rows)``, and
        ``None`` where the run ended at no vertex. A nonbasic row may carry any
        nonbasic code, and a column at equal bounds either bound's:
        [`seated`][] reads both off the model. Neither is asked of a discrete
        model.
        """

    @abstractmethod
    def _dual_bound(self, tables: SinkTables) -> float | None:
        """The bound the solver's search proved on the optimum, with the objective constant in it.

        Called after an ``ok`` solve, with a solution or stopped at a limit
        before one. ``None`` where no search ran, which is the library's to
        say.
        """

    @abstractmethod
    def _dual_ray(self) -> Any:
        """A weight per row certifying that this infeasible model has no solution, or ``None``.

        Called only after an infeasible solve. A row's weight carries the sign
        the row is written with, HiGHS's and Xpress's convention.
        """

    @abstractmethod
    def infeasible_subsystem(self) -> tuple[Ints, Ints, Ints] | None:
        """The rows and bounds that cannot hold together, after an infeasible solve, or ``None`` where none was proved.

        Solver indices: the rows, the columns whose lower bound is in it, and
        those whose upper bound is. Integrality, and any constraint that is
        neither a row nor a bound, is left out.
        """

    @abstractmethod
    def forget(self) -> None:
        """Make the next run begin as if the loaded model had never been solved."""


def seated(tables: SinkTables, columns: np.ndarray, rows: np.ndarray) -> Basis:
    """*columns* and *rows*, [`BASIS_STATUSES`][] codes, with each nonbasic one at a bound *tables* has.

    A member reads only basic or not and which bound a column sits at, and a
    basis carried from another model may name a bound this one lacks. So a
    column keeps its side where that bound is finite, else takes the other,
    else is ``superbasic`` (free, at zero), and is ``fixed`` where its bounds
    are equal. A row's bound follows from its sense.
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
    """``table[value]`` for each of *values*; a mapping that leaves out a value from 0 up raises ``KeyError``."""
    import numpy as np

    return np.asarray([table[value] for value in range(len(table))], dtype=np.int64)[np.asarray(values, dtype=np.int64)]


def _unchanged(
    new: np.ndarray[tuple[int], np.dtype[np.float64]], previous: np.ndarray[tuple[int], np.dtype[np.float64]]
) -> np.ndarray[tuple[int], np.dtype[np.bool_]]:
    """Which of *new* is within 1e-12 relative of *previous*: a coefficient summed over rows in another order moves in its last bits."""
    import numpy as np

    return np.isclose(new, previous, rtol=1e-12, atol=0.0)
