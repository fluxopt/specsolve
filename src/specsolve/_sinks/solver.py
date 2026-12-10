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

from specsolve._names import InternalColumn, PublicColumn
from specsolve._sinks.tables import SENSE_CODES
from specsolve.errors import SpecsolveError

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence, Sized

    import numpy as np

    from specsolve._answer.status import SolveStatus
    from specsolve._sinks.capabilities import Capabilities
    from specsolve._sinks.tables import Ints, SinkTables


#: A basis status in the one vocabulary every solver's is read into, each at
#: the index that is its code. A row's bound is its constant, so a
#: binding ``<=`` row is ``at_upper``, a binding ``>=`` row ``at_lower``, and
#: a nonbasic ``==`` row, like a nonbasic variable whose bounds are equal,
#: ``fixed``. ``superbasic`` is nonbasic between its bounds.
BASIS_STATUSES = ('basic', 'at_lower', 'at_upper', 'fixed', 'superbasic')
BASIC, AT_LOWER, AT_UPPER, FIXED, SUPERBASIC = range(len(BASIS_STATUSES))

#: [`BASIS_STATUSES`][] as the dtype a basis is read back in.
BASIS = pl.Enum(BASIS_STATUSES)

#: The status of a nonbasic row, by its sense.
_ROW_BOUND = {'<=': AT_UPPER, '>=': AT_LOWER, '==': FIXED}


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


def _finite(bound: float | None) -> float | None:
    """*bound* unless it is infinite or ``nan``: what a search reports before it has proved anything."""
    return bound if bound is not None and math.isfinite(bound) else None


@dataclass(frozen=True)
class InfeasibleSubsystemIndices:
    """An irreducible infeasible subsystem, in the solver's own row and column indices."""

    rows: Ints
    #: The columns whose lower bound is in it.
    lower: Ints
    #: The columns whose upper bound is in it.
    upper: Ints


class RefusedCoefficientError(SpecsolveError):
    """Coefficients a solver cannot take, with the rows they stand in, so the handoff can name them.

    A sink knows rows by number alone; the handoff holds the built model that
    names them. A refusal in the objective carries no rows.
    """

    def __init__(self, message: str, rows: Ints, values: Any) -> None:
        super().__init__(message)
        #: The solver row of each refused coefficient.
        self.rows = rows
        #: The model's own value of each, beside its row.
        self.values = values


class Solver(ABC):
    """One solver, holding one model. Subclassed once per member of ``SOLVERS``.

    A driver gets one from [`loaded`][specsolve._sinks.loaded],
    then runs and closes it::

        solver = loaded(current, name, tables, options)
        solver.run(tables)  # …repeatedly
        solver.close()
    """

    def __init__(
        self,
        tables: SinkTables,
        solver_options: Mapping[str, Any] | None = None,
    ) -> None:
        #: The options the model was loaded with.
        self._options = dict(solver_options or {})
        self._load(tables)
        #: The loaded tables, until [`structure`][] replaces them with their digest.
        self._tables: SinkTables | None = tables
        #: The digest, or ``None`` until [`structure`][] is first asked. Read through it.
        self._structure: bytes | None = None
        #: The matrix's coefficients the loaded model holds, in matrix order, for [`keeps`][] and [`push`][].
        self._coefficients = tables.matrix[InternalColumn.COEFFICIENT].to_numpy()
        #: The loaded model's spans, read by [`_spans`][].
        self._column_count = tables.column_count
        self._row_count = tables.row_count
        #: Whether the loaded model is discrete ([`is_discrete`][specsolve._sinks.tables.SinkTables.is_discrete]):
        #: every rule that depends on it reads this, never the solver's own attribute.
        self._is_discrete = tables.is_discrete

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
        return bool(
            _unchanged(tables.matrix[InternalColumn.COEFFICIENT].to_numpy()[tail:], self._coefficients[tail:]).all()
        )

    def push(self, tables: SinkTables) -> None:
        """*tables*' bounds, costs, constants and changed coefficients onto the loaded model.

        Called only after [`keeps`][] said yes. A coefficient within 1e-12
        relative of the one loaded stays: a coefficient summed over rows in
        another order moves in its last bits.
        """
        import numpy as np

        new = tables.matrix[InternalColumn.COEFFICIENT].to_numpy()
        unchanged = _unchanged(new, self._coefficients)
        if not unchanged.all():
            changed = np.flatnonzero(~unchanged)
            self._change_coefficients(
                tables.rows_of(changed), tables.matrix[InternalColumn.COL].to_numpy()[changed], new[changed]
            )
            self._coefficients = np.where(unchanged, self._coefficients, new)
        self._push(tables)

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

    @abstractmethod
    def _load(self, tables: SinkTables) -> None:
        """Hand *tables* to the solver and hold whatever reads it back. Called by ``__init__``."""

    @abstractmethod
    def _push(self, tables: SinkTables) -> None:
        """*tables*'s bounds, costs and constants onto the loaded model. Called by [`push`][], after the coefficients."""

    @abstractmethod
    def _change_coefficients(
        self, rows: Ints, cols: Ints, values: np.ndarray[tuple[int], np.dtype[np.float64]]
    ) -> None:
        """Set the loaded coefficient at each ``(rows[i], cols[i])``, one that exists, to ``values[i]``."""

    def start_from_basis(self, basis: Basis) -> None:
        """Start the next [`run`][] of this LP from *basis* instead of from scratch.

        Raises:
            SpecsolveError: A basis that does not span the loaded model.
        """
        self._spans('basis', basis.columns, self._column_count, 'columns')
        self._spans('basis', basis.rows, self._row_count, 'rows')
        self._start_from_basis(basis)

    @abstractmethod
    def _start_from_basis(self, basis: Basis) -> None:
        """Set *basis* on the loaded model in the solver's own statuses. [`start_from_basis`][] has checked its spans."""

    def start_from_values(self, values: np.ndarray[tuple[int], np.dtype[np.float64]]) -> None:
        """Start the next [`run`][] from *values*, one per column and NaN where none is given.

        A mixed-integer model takes them as a starting incumbent, completing
        what is missing and repairing what is infeasible as far as it can; an
        LP as [`lp_values`][] says.

        Raises:
            SpecsolveError: Values that do not span the loaded model.
        """
        self._spans('start', values, self._column_count, 'columns')
        self._start_from_values(values)

    @abstractmethod
    def _start_from_values(self, values: np.ndarray[tuple[int], np.dtype[np.float64]]) -> None:
        """Hand the values *values* gives to the solver to start from. [`start_from_values`][] has checked their span."""

    def _spans(self, what: str, values: Sized, expected: int, axis: str) -> None:
        """Refuse a *what* whose *values* do not span the loaded model's *expected* *axis*."""
        if len(values) != expected:
            raise SpecsolveError(
                f'this {what} carries {len(values)} elements for a model with {expected} {axis}. It is '
                f'positional, so one built for a differently shaped model would start the solve from a '
                f'state about a different one. This is an engine bug rather than a problem with the model '
                f'— please report it.'
            )

    def run(self, tables: SinkTables, *, basis: bool = False) -> SolveAnswer:
        """Solve what is loaded and read it back, with the [`Basis`][] it ended on where *basis* asks.

        Asks the member only for what the answer may carry, so every rule
        [`SolveAnswer`][] states holds whatever the library returns.

        Raises:
            SpecsolveError: A solver vector that does not span the model.
        """
        status = self._solve(tables)
        readable, discrete = status.is_readable, self._is_discrete
        answer = SolveAnswer(
            status,
            objective=self._objective(tables) if readable else float('nan'),
            primal=self._primal() if readable else None,
            dual=self._dual() if readable and not discrete else None,
            activity=self._activity() if readable else None,
            dual_ray=self._dual_ray() if status.termination_condition == 'infeasible' else None,
            basis=self._seated(tables) if basis and readable and not discrete else None,
            dual_bound=_finite(self._dual_bound(tables)) if status.is_ok else None,
        )
        self._refuse_another_length('primal', answer.primal, tables.column_count)
        self._refuse_another_length('dual', answer.dual, tables.row_count)
        self._refuse_another_length('activity', answer.activity, tables.row_count)
        self._refuse_another_length('dual ray', answer.dual_ray, tables.row_count)
        return answer

    def _seated(self, tables: SinkTables) -> Basis | None:
        """[`_basis`][], [`seated`][] against the model it was read from, after its spans are checked."""
        read = self._basis()
        if read is None:
            return None
        columns, rows = read
        self._refuse_another_length('column basis', columns, tables.column_count)
        self._refuse_another_length('row basis', rows, tables.row_count)
        return seated(tables, columns, rows)

    @abstractmethod
    def _basis(self) -> tuple[np.ndarray, np.ndarray] | None:
        """The basis the last [`run`][] ended on as [`BASIS_STATUSES`][] codes, columns then rows.

        Called only where a basis is asked for, the run left a primal and the
        model is not discrete. ``None`` where it ended at no vertex: an
        interior-point run without crossover. A nonbasic row may carry any
        nonbasic code, and a column at equal bounds either bound's:
        [`_seated`][] reads both off the model.
        """

    def _refuse_another_length(self, quantity: str, values: Sized | None, expected: int) -> None:
        """Refuse a solver vector that does not span the model. ``None`` passes."""
        if values is not None and len(values) != expected:
            raise SpecsolveError(
                f'{self.name} returned {len(values)} {quantity} values for a model with '
                f'{expected}. Reading a solution back is positional, so a vector that does not span '
                f'the model describes a different one. This is an engine bug rather than a problem '
                f'with the model — please report it.'
            )

    @abstractmethod
    def _solve(self, tables: SinkTables) -> SolveStatus:
        """Solve what is loaded and say how it ended, reading nothing back.

        [`run`][] then calls each reader below only where the answer may
        carry what it reads, so a reader never tests the status or the model.
        """

    @abstractmethod
    def _objective(self, tables: SinkTables) -> float:
        """The objective the last solve reached, with the model's constant in it.

        Called only after a solve that left a primal, as [`_primal`][] and
        [`_activity`][] are.
        """

    @abstractmethod
    def _primal(self) -> pl.Series:
        """Each column's value at the solution, in column order."""

    @abstractmethod
    def _dual(self) -> pl.Series | None:
        """Each row's shadow price in row order, signed as [`Result.dual`][specsolve._answer.result.Result.dual] states.

        Called only after a solve that left a primal, on a model that is not
        discrete. ``None`` where the solve left none, as a run stopped short
        of a simplex basis does.
        """

    @abstractmethod
    def _activity(self) -> pl.Series:
        """The value of each row's terms at the solution, in row order."""

    @abstractmethod
    def _dual_bound(self, tables: SinkTables) -> float | None:
        """The bound the solver proved on the optimum, with the objective constant in it as in the objective.

        Called by [`run`][] after an ``ok`` solve, with a solution or stopped
        at a limit before one. ``None`` where no search ran, which the member
        reads off its library; [`run`][] drops an infinite or ``nan`` one.
        """

    @abstractmethod
    def _dual_ray(self) -> pl.Series | None:
        """A weight per row certifying that this infeasible model has no solution.

        Called only after an infeasible solve. A row's weight carries the sign
        the row is written with, HiGHS's and Xpress's convention. A member whose
        solver signs the other way negates what it reads.

        Returns:
            The weights in row order, or ``None`` where this solver produced
            none.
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
        """Make the next run begin as if the loaded model had never been solved.

        A member with nothing to discard implements this as a no-op.
        """

    @property
    @abstractmethod
    def handle(self) -> Any:
        """The native object the load handed back, or ``None`` once closed.

        This holder keeps it: [`close`][] releases it, not the caller.
        """

    @abstractmethod
    def close(self) -> None:
        """Release the loaded model, and anything outside this process with it.

        Idempotent. Afterwards [`handle`][] is ``None``. A holder dropped
        without closing releases the same: a member whose library does not do
        that on collection registers a finalizer over the objects, innermost
        first, rather than over itself.
        """

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc: object) -> Literal[False]:
        self.close()
        return False


def spelled_senses(spelling: Mapping[str, str]) -> np.ndarray[tuple[int, ...], np.dtype[np.str_]]:
    """[`SENSE_CODES`][] as one solver's spellings, indexed by code.

    A sense added to [`SENSE_CODES`][] and not to *spelling* raises instead.
    """
    import numpy as np

    out = np.empty(len(SENSE_CODES), dtype='<U1')
    for sense, code in SENSE_CODES.items():
        out[code] = spelling[sense]
    return out


def seated(tables: SinkTables, columns: np.ndarray, rows: np.ndarray) -> Basis:
    """*columns* and *rows*, [`BASIS_STATUSES`][] codes, with each nonbasic one at a bound *tables* has.

    A member reads only basic or not, and which bound a column sits at, and a
    basis carried from another model may name a bound this one lacks. So a
    column keeps its side where that bound is finite, else takes the other,
    else is ``superbasic`` (free, at zero), and is ``fixed`` where its bounds
    are equal. A row's bound follows from its sense, since each row has one.
    """
    import numpy as np

    cols = tables.dense_columns(np.inf)
    lower, upper = np.isfinite(cols.lb), np.isfinite(cols.ub)
    side = np.where(upper & ((columns == AT_UPPER) | ~lower), AT_UPPER, np.where(lower, AT_LOWER, SUPERBASIC))
    side = np.where(cols.lb == cols.ub, FIXED, side)
    columns = np.where(np.isin(columns, (AT_LOWER, AT_UPPER, FIXED)), side, columns)
    bound = np.asarray([_ROW_BOUND[sense] for sense in SENSE_CODES], dtype=np.int8)
    rows = np.where(np.isin(rows, (BASIC, SUPERBASIC)), rows, bound[tables.dense_rows(np.inf).sense])
    return Basis(columns.astype(np.int8), rows.astype(np.int8))


def basis_codes(native: Any, codes: Sequence[int]) -> np.ndarray[tuple[int], np.dtype[np.int8]]:  # pyrefly: ignore[explicit-any] — a solver hands back its own array type
    """A solver's own basis statuses as [`BASIS_STATUSES`][] codes: *codes* indexed by each status."""
    import numpy as np

    return np.asarray(codes, dtype=np.int8)[np.asarray(native, dtype=np.int64)]


def solver_codes(codes: np.ndarray, native: Mapping[int, int]) -> np.ndarray[tuple[int], np.dtype[np.int64]]:
    """[`BASIS_STATUSES`][] *codes* as a solver's own statuses: *native* maps every code to the solver's status.

    Raises:
        KeyError: A *native* that leaves a code out.
    """
    import numpy as np

    return np.asarray([native[code] for code in range(len(BASIS_STATUSES))], dtype=np.int64)[codes]


def solver_vector(values: Any) -> pl.Series:  # pyrefly: ignore[explicit-any] — a solver hands back its own array type
    """One quantity a solver produced, in its own index — every sink's read-back.

    A series rather than an ``(index, value)`` table: the read-back takes an
    entry's share by slicing.
    """
    return pl.Series(PublicColumn.VALUE, values, dtype=pl.Float64)


def _unchanged(
    new: np.ndarray[tuple[int], np.dtype[np.float64]], previous: np.ndarray[tuple[int], np.dtype[np.float64]]
) -> np.ndarray[tuple[int], np.dtype[np.bool_]]:
    """Which of *new* is within 1e-12 relative of the coefficient *previous* in its place."""
    import numpy as np

    return np.isclose(new, previous, rtol=1e-12, atol=0.0)
