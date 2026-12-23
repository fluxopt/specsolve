"""The ``highs`` solver, the default: the whole model into HiGHS as numpy buffers, in one call."""

from __future__ import annotations

import warnings
from dataclasses import replace
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING, Any

import numpy as np
import polars as pl

from specsolve._answer import SolveStatus
from specsolve._collect import collected
from specsolve._names import InternalColumn
from specsolve._sinks.capabilities import Capabilities
from specsolve._sinks.solver import (
    AT_LOWER,
    AT_UPPER,
    BASIC,
    FIXED,
    SUPERBASIC,
    Basis,
    InfeasibleSubsystemIndices,
    Loaded,
    SolutionVectors,
    Solver,
    Taken,
    recoded,
)
from specsolve._sinks.tables import SENSE_CODES, Renumbered, RowVectors
from specsolve.errors import SpecsolveError, SpecsolveWarning

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from specsolve._sinks.tables import ColumnVectors, Floats, Ints, Place, SinkTables, Vector


#: HiGHS model status -> termination condition, copied from linopy's
#: ``Highs.CONDITION_MAP``; ``tests/internals/answer/test_solve_status.py`` asserts it still matches.
_CONDITION_OF_HIGHS_STATUS = {
    'kNotset': 'unknown',
    'kLoadError': 'internal_solver_error',
    'kModelError': 'internal_solver_error',
    'kPresolveError': 'internal_solver_error',
    'kSolveError': 'internal_solver_error',
    'kPostsolveError': 'internal_solver_error',
    'kModelEmpty': 'unknown',
    'kMemoryLimit': 'resource_interrupt',
    'kOptimal': 'optimal',
    'kInfeasible': 'infeasible',
    'kUnboundedOrInfeasible': 'infeasible_or_unbounded',
    'kUnbounded': 'unbounded',
    'kObjectiveBound': 'terminated_by_limit',
    'kObjectiveTarget': 'terminated_by_limit',
    'kTimeLimit': 'time_limit',
    'kIterationLimit': 'iteration_limit',
    'kSolutionLimit': 'terminated_by_limit',
    'kInterrupt': 'user_interrupt',
    'kUnknown': 'unknown',
}

#: The lowest ``small_matrix_value`` HiGHS accepts; its default is 1e-9.
_SMALLEST_MATRIX_VALUE = 1e-12


class Highs(Solver):
    """HiGHS, holding one model at ``.handle``, a `highspy.Highs`."""

    #: The column and row vectors the loaded model holds now, so [`_push`][] and [`_write`][] send only what moved.
    _columns: ColumnVectors
    _rows: RowVectors
    #: The two sides of every row in ``_rows``, as ``passModel`` takes them; ``None`` once a constant moved.
    _sides: tuple[Floats, Floats] | None = None

    name = 'highs'
    requires = ('highspy',)
    recorded_options = frozenset(
        {
            'time_limit',
            'mip_rel_gap',
            'mip_abs_gap',
            'random_seed',
            'threads',
            'solver',
            'presolve',
            'primal_feasibility_tolerance',
            'dual_feasibility_tolerance',
            'mip_feasibility_tolerance',
        }
    )
    unavailable_message = 'highspy ships with specsolve, so a build without it is broken rather than missing an extra'

    #: No SOS concept, and a Hessian beside integrality is refused, as
    #: ``test_sink_capability_probes.py`` probes.
    lp_values = MappingProxyType({'complete': 'used', 'partial': 'no_gain'})
    capabilities = Capabilities(
        supports=frozenset({'integrality', 'quadratic_objective'}),
        excludes=(frozenset({'quadratic_objective', 'integrality'}),),
    )

    def _load(self, tables: SinkTables) -> Loaded:
        """A new ``Highs`` with the options, then [`_pass`][], keeping the vectors loaded so [`_push`][] sends only what moved."""
        import highspy

        _refuse_quadratic_rows(tables)
        inf = highspy.kHighsInf
        h = _configured(self.timed(self.timed(highspy).Highs()), self._options)
        _warn_dropped(
            h, tables.matrix[InternalColumn.COEFFICIENT], tables.matrix[InternalColumn.COEFFICIENT], 'constraint'
        )

        self._columns, self._rows = tables.dense_columns(inf), tables.dense_rows(inf)
        self._pass(h, tables, tables.matrix[InternalColumn.COEFFICIENT].to_numpy())
        return Loaded(h, h.clear)

    def _pass(self, h: Any, tables: SinkTables, coefficients: Floats) -> None:
        """``passModel`` with *coefficients* and the vectors in ``_columns`` and ``_rows``, then ``passHessian``.

        The integrality vector spans every column even where none is integer:
        HiGHS reads an empty one as whatever the memory contained (1.15.1).
        """
        import highspy

        inf = highspy.kHighsInf
        if self._sides is None:
            self._sides = _row_bounds(self._rows, inf)
        sense = highspy.ObjSense.kMaximize if tables.objective_sense == 'maximize' else highspy.ObjSense.kMinimize
        empty_i, empty_f = np.empty(0, dtype=np.int32), np.empty(0, dtype=np.float64)
        _accepted(
            h,
            h.passModel(
                tables.column_count,
                tables.row_count,
                coefficients.size,
                0,
                int(highspy.MatrixFormat.kRowwise),
                int(highspy.HessianFormat.kTriangular),
                int(sense),
                0.0,
                self._columns.cost,
                self._columns.lb,
                self._columns.ub,
                *self._sides,
                tables.row_starts.astype(np.int32),
                tables.matrix_columns,
                coefficients,
                empty_i,
                empty_i,
                empty_f,
                self._columns.integral.astype(np.int32),
            ),
            'the model',
        )
        _pass_hessian(h, tables)

    def push(self, tables: SinkTables) -> None:
        """As every solver's, but tables that [`renumbers`][specsolve._sinks.tables.Renumbered.renumbers] the ones taken last go through [`_write`][], which reads none of them."""
        last = self._last
        if isinstance(last, bytes) or not isinstance(tables, Renumbered) or not tables.renumbers(last):
            super().push(tables)
            return
        self._write(tables, tables.moved_since(last))
        self._taken, self._last = Taken(tables, 'quad'), tables

    def _push(self, tables: SinkTables, changed: Ints) -> None:
        """Each vector whose table is new, compared with the one loaded."""
        import highspy

        inf = highspy.kHighsInf
        costs: list[tuple[np.ndarray, Floats]] = []
        bounds: list[np.ndarray] = []
        constants: list[tuple[np.ndarray, Floats]] = []
        if not self._taken.holds(tables, 'obj'):
            cost = tables.dense_cost()
            at = np.flatnonzero(cost != self._columns.cost).astype(np.int32)
            costs = [(at, cost[at])]
            self._columns = replace(self._columns, cost=cost)
        if not self._taken.holds(tables, 'cols'):
            lb, ub = tables.dense_bounds(inf)
            bounds = [np.flatnonzero((lb != self._columns.lb) | (ub != self._columns.ub)).astype(np.int32)]
            self._columns = replace(self._columns, lb=lb, ub=ub)
        if not self._taken.holds(tables, 'rows'):
            rows, had = tables.dense_rows(inf), self._rows
            at = np.flatnonzero((rows.sense != had.sense) | (rows.constant != had.constant)).astype(np.int32)
            constants = [(at, rows.constant[at])]
            self._rows, self._sides = rows, None
        coefficients = tables.matrix[InternalColumn.COEFFICIENT].to_numpy()
        self._send(tables, coefficients, changed, costs, bounds, constants)

    def _write(self, tables: Renumbered, numbers: Mapping[Place, Floats]) -> None:
        """Each of *numbers* that differs from the one loaded, written into the solver's own vector in place."""
        if not self._coefficients.flags.writeable:
            self._coefficients = self._coefficients.copy()
        vectors: dict[Vector, Floats] = {
            'coefficient': self._coefficients,
            'cost': self._columns.cost,
            'lb': self._columns.lb,
            'ub': self._columns.ub,
            'constant': self._rows.constant,
        }
        sent: dict[Vector, list[tuple[np.ndarray, Floats]]] = {vector: [] for vector in vectors}
        for place, values in numbers.items():
            if place.vector not in vectors:
                continue
            new = np.flatnonzero(values != vectors[place.vector][place.at])
            if new.size == values.size:
                vectors[place.vector][place.at] = values
                sent[place.vector].append((place.indices, values))
            elif new.size:
                at = place.indices[new]
                vectors[place.vector][at] = values[new]
                sent[place.vector].append((at, values[new]))
        changed = np.concatenate([np.empty(0, dtype=np.int32), *(at for at, _ in sent['coefficient'])])
        if sent['constant']:
            self._sides = None
        bounds = [at for side in ('lb', 'ub') for at, _ in sent[side]]
        self._send(tables, self._coefficients, changed, sent['cost'], bounds, sent['constant'])

    def _send(
        self,
        tables: SinkTables,
        coefficients: Floats,
        changed: np.ndarray,
        costs: Sequence[tuple[np.ndarray, Floats]],
        bounds: Sequence[np.ndarray],
        constants: Sequence[tuple[np.ndarray, Floats]],
    ) -> None:
        """The *coefficients* at *changed*, and each cost, each column's bounds and each constant at the indices beside it.

        ``_columns`` and ``_rows`` have every one of them already. HiGHS spends
        its time per element sent, moved or not, and finds each coefficient
        ``changeCoeff`` sets by scanning its column, so where more than a
        sixteenth of the matrix moved the whole model goes in one [`_pass`][],
        and the basis HiGHS had is set back, as a load drops it. Both drop a
        value at or below ``small_matrix_value`` silently, so the same warning
        goes first.
        """
        import highspy

        h = self.handle
        values = coefficients[changed]
        if values.size and np.abs(values).min() <= h.getOptionValue('small_matrix_value')[1]:
            _warn_dropped(h, pl.Series(values), pl.Series(values), 'constraint')
        if changed.size * 16 > coefficients.size:
            basis = h.getBasis()
            self._pass(h, tables, coefficients)
            if basis.valid:
                _accepted(h, h.setBasis(basis), 'the basis')
            return
        if changed.size:
            for row, col, value in zip(*(x.tolist() for x in (*tables.indices_at(changed), values)), strict=True):
                _accepted(h, h.changeCoeff(row, col, value), 'a new coefficient')
        for at, cost in costs:
            _accepted(h, h.changeColsCost(at.size, at, cost), 'new costs')
        for at in bounds:
            _accepted(h, h.changeColsBounds(at.size, at, self._columns.lb[at], self._columns.ub[at]), 'new bounds')
        for at, constant in constants:
            sides = _row_bounds(RowVectors(self._rows.sense[at], constant), highspy.kHighsInf)
            _accepted(h, h.changeRowsBounds(at.size, at, *sides), 'new constants')
        if not self._taken.holds(tables, 'quad'):
            _pass_hessian(h, tables)

    def _start(self, given: Any) -> None:
        """``clearSolver``, which keeps the model; ``setBasis``, ``fixed`` at ``kLower`` and ``superbasic`` at ``kZero``; or ``setSolution`` in its sparse form, which completes the columns it is not given.

        highspy takes a basis only as a list of ``HighsBasisStatus`` members.
        """
        import highspy

        h = self.handle
        if given is None:
            h.clearSolver()
            return
        if not isinstance(given, Basis):
            at = np.flatnonzero(~np.isnan(given)).astype(np.int32)
            _accepted(h, h.setSolution(len(at), at, given[at]), 'the starting values')
            return
        native = {BASIC: 1, AT_LOWER: 0, AT_UPPER: 2, FIXED: 0, SUPERBASIC: 3}
        members = np.array([highspy.HighsBasisStatus(native[code]) for code in range(len(native))], dtype=object)
        hint = highspy.HighsBasis()
        filled = self.timed(hint, 'setBasis')
        filled.col_status = members[given.columns].tolist()
        filled.row_status = members[given.rows].tolist()
        filled.valid = True
        _accepted(h, h.setBasis(hint), 'the basis')

    def _solve(self, tables: SinkTables) -> SolveStatus:
        """``run()``; a ``kError`` leaves the status unset, so on a quadratic model it is refused here.

        HiGHS fixes the thread count of its one scheduler per process at the
        first ``run()``, and a later ``run()`` that asks for another count
        returns ``kError`` with no status (#2424). A model given ``threads``
        resets the scheduler first, which starts it again at that count; a
        model given none runs on whatever scheduler stands.
        """
        import highspy

        h = self.handle
        if h.getOptionValue('threads')[1]:
            highspy.Highs.resetGlobalScheduler(True)
        if h.run() == highspy.HighsStatus.kError and tables.quad.height:
            raise SpecsolveError(
                'the highs sink refused to run this quadratic objective, and a Hessian that is not '
                'positive semidefinite is why it refuses one: it solves convex QPs only. Convexity is a '
                "property of the coefficients' signs, which no capability table records, so it is "
                "found at the run — the sink's other quadratic refusal, a Hessian standing beside "
                'integrality, is read off the built model and caught before the load.\n'
                'Solve with a sink whose capabilities list a nonconvex quadratic objective as native, '
                'or write the model to an .lp file for a solver that '
                'takes one. A convex reformulation — the curve as a piecewise: block with '
                'method: convex — keeps the LP, and with it the duals and the warm start a quadratic '
                'objective gives up.'
            )
        status = h.getModelStatus()
        return SolveStatus(
            termination_condition=_CONDITION_OF_HIGHS_STATUS.get(str(status).rsplit('.', 1)[-1], 'unknown'),
            solver_wording=h.modelStatusToString(status),
            has_primal=h.getInfo().primal_solution_status == int(highspy.SolutionStatus.kSolutionStatusFeasible),
        )

    def _solution(self, tables: SinkTables, *, dual: bool, basis: bool) -> SolutionVectors:
        """``getSolution``, its objective plus the constant HiGHS never stores, and ``getBasis``, each part where HiGHS says it is valid.

        A basis status is ``kLower``, ``kBasic``, ``kUpper``, ``kZero`` or ``kNonbasic``.
        """
        h = self.handle
        solution = self.timed(h.getSolution(), 'getSolution')
        read = self.timed(h.getBasis(), 'getBasis') if basis else None
        objective = h.getInfo().objective_function_value + tables.objective_constant
        prices = solution.row_dual if dual and solution.dual_valid else None
        read_back = SolutionVectors(objective, solution.col_value, solution.row_value, prices)
        if read is None or not read.valid:
            return read_back
        codes = (AT_LOWER, BASIC, AT_UPPER, SUPERBASIC, SUPERBASIC)
        return replace(
            read_back,
            column_basis=recoded([s.value for s in read.col_status], codes),
            row_basis=recoded([s.value for s in read.row_status], codes),
        )

    def _dual_bound(self, tables: SinkTables) -> float | None:
        """``mip_dual_bound`` plus the constant, where a MIP search ran: ``solve_relaxation`` leaves the field at 0."""
        info = self.handle.getInfo()
        return info.mip_dual_bound + tables.objective_constant if info.mip_node_count >= 0 else None

    def _dual_ray(self) -> Any:
        """``getDualRay``, whether or not presolve found the infeasibility."""
        _, has_ray, values = self.handle.getDualRay()
        return values if has_ray else None

    def infeasible_subsystem(self) -> InfeasibleSubsystemIndices | None:
        """``getIis``, kept only where HiGHS proved it irreducible; 1.15.1 searches without integrality."""
        import highspy

        _, found = self.handle.getIis()
        if not found.valid_ or found.status_ != 3:  # kIisModelStatusIrreducible: highspy does not bind the enum
            return None
        bound = highspy.IisBoundStatus
        columns = np.asarray(found.col_index_, dtype=np.int64)
        sides = np.asarray(found.col_bound_, dtype=np.int64)
        return InfeasibleSubsystemIndices(
            rows=np.asarray(found.row_index_, dtype=np.int64),
            lower=columns[np.isin(sides, [int(bound.kIisBoundStatusLower), int(bound.kIisBoundStatusBoxed)])],
            upper=columns[np.isin(sides, [int(bound.kIisBoundStatusUpper), int(bound.kIisBoundStatusBoxed)])],
        )


def _refuse_quadratic_rows(tables: SinkTables) -> None:
    """Refuse a model with a quadratic row, which no method of the HiGHS API takes, when Highs is constructed directly."""
    if tables.qmatrix.height:
        raise SpecsolveError(
            'HiGHS has no quadratic-constraint concept at all — no method of its API takes one — and '
            f'this model has {tables.row_count - tables.linear_row_count} such rows. Solving through '
            'sps.solve() refuses this earlier and names the sinks that do take it; constructing Highs '
            'directly skips that, and loading the rows without their quadratic part would be a '
            'different model that solves.'
        )


def _configured(h: Any, options: Mapping[str, Any]) -> Any:
    """*h*, a new ``Highs``, with the options that lead the caller's set, then the caller's *options*.

    ``iis_strategy`` leads: the default checks bounds alone, and returns an
    empty subsystem on a conflict between rows. ``small_matrix_value`` leads
    too, at the lowest value HiGHS accepts: HiGHS drops a matrix or Hessian
    entry at or below it, which ``sps.write`` keeps.
    """
    import highspy

    strategy = int(highspy.IisStrategy.kIisStrategyFromLp) | int(highspy.IisStrategy.kIisStrategyIrreducible)
    leading = {'output_flag': False, 'iis_strategy': strategy, 'small_matrix_value': _SMALLEST_MATRIX_VALUE}
    for option, value in {**leading, **options}.items():
        h.setOptionValue(option, value)
    return h


def _pass_hessian(h: Any, tables: SinkTables) -> None:
    r"""The objective's quadratic part as ``passHessian`` reads it: :math:`Q` in :math:`\frac12 x^\top Q x`, lower triangle, CSC.

    A diagonal pair :math:`q\,x_i^2` needs :math:`Q_{ii} = 2q`; an
    off-diagonal pair is stored as :math:`q`, the symmetric matrix holding it
    twice.
    """
    import highspy

    if not tables.quad.height:
        return
    lower = tables.quad[InternalColumn.LARGER_COL].to_numpy().astype(np.int32, copy=False)
    upper = tables.quad[InternalColumn.SMALLER_COL].to_numpy().astype(np.int32, copy=False)
    values = np.where(
        lower == upper,
        tables.quad[InternalColumn.COEFFICIENT].to_numpy() * 2.0,
        tables.quad[InternalColumn.COEFFICIENT].to_numpy(),
    )
    _warn_dropped(h, pl.Series(values), tables.quad[InternalColumn.COEFFICIENT], 'quadratic objective')

    order = np.lexsort((lower, upper))
    starts = np.concatenate(([0], np.cumsum(np.bincount(upper, minlength=tables.column_count)))).astype(np.int32)
    _accepted(
        h,
        h.passHessian(
            tables.column_count, len(order), int(highspy.HessianFormat.kTriangular), starts, lower[order], values[order]
        ),
        'the quadratic objective',
    )


def _warn_dropped(h: Any, compared: pl.Series, coefficients: pl.Series, what: str) -> None:
    """Warn of the nonzero *compared* values at or below *h*'s ``small_matrix_value``, which HiGHS drops on loading.

    The message shows *coefficients*, the model's own: a Hessian holds a
    diagonal twice. One lazy query, so a matrix of tens of millions of entries
    is read in parallel and without a copy.
    """
    _, cut = h.getOptionValue('small_matrix_value')
    shown = pl.col(InternalColumn.COEFFICIENT).abs()
    count, low, high = (
        pl.LazyFrame({InternalColumn.SOLVER_COEFFICIENT: compared, InternalColumn.COEFFICIENT: coefficients})
        .filter(pl.col(InternalColumn.SOLVER_COEFFICIENT).abs().is_between(0.0, cut, closed='right'))
        .select(pl.len(), shown.min().alias(InternalColumn.LOW), shown.max().alias(InternalColumn.HIGH))
        .pipe(collected)
        .row(0)
    )
    if not count:
        return
    warnings.warn(
        f'HiGHS drops {count} {what} coefficient(s) with an absolute value in '
        f'[{low:.3g}, {high:.3g}], at or below its small_matrix_value of {cut:g}, '
        'and solves the model without them; sps.write keeps them. Rescale the model so its '
        f'coefficients sit above {_SMALLEST_MATRIX_VALUE:g}, the lowest value HiGHS accepts, or solve with another solver.',
        SpecsolveWarning,
        skip_file_prefixes=(str(Path(__file__).parents[1]),),
    )


def _row_bounds(rows: RowVectors, inf: float) -> tuple[Any, Any]:
    """HiGHS's ``(lower, upper)`` for a sense code and constant."""
    return (
        np.where(rows.sense == SENSE_CODES['<='], -inf, rows.constant),
        np.where(rows.sense == SENSE_CODES['>='], inf, rows.constant),
    )


def _accepted(h: Any, status: Any, what: str) -> None:
    """Raise unless HiGHS accepted *what*: it reports a refusal by return value alone."""
    import highspy

    if status == highspy.HighsStatus.kError:
        raise SpecsolveError(
            f'the solver refused {what}: {h.modelStatusToString(h.getModelStatus())!r}. '
            f'What it holds is not what was handed over, so any answer would describe a '
            f'different model or start it cold. This is an engine bug rather than a problem with the model — '
            f'please report it.'
        )
