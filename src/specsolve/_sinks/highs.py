"""The ``highs`` solver, the default: the whole model into HiGHS as numpy buffers, in one call."""

from __future__ import annotations

import warnings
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
    recoded,
)
from specsolve._sinks.tables import SENSE_CODES, RowVectors
from specsolve.errors import SpecsolveError, SpecsolveWarning

if TYPE_CHECKING:
    from collections.abc import Mapping

    from specsolve._sinks.tables import ChangedNumbers, SinkTables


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

    #: The caller's ``time_limit``, infinite where they gave none, which [`_limit_the_next_run`][] sets anew for each run.
    _time_limit: float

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
        """``passModel``, then ``passHessian``."""
        _refuse_quadratic_rows(tables)
        h = _configured(self._options)
        self._time_limit = h.getOptionValue('time_limit')[1]
        self._pass_model(h, tables)
        return Loaded(h, h.clear)

    def _pass_model(self, h: Any, tables: SinkTables) -> None:
        """*tables* as the model of *h*, in place of the one it holds.

        The integrality vector spans every column even where none is integer:
        HiGHS reads an empty one as whatever the memory contained (1.15.1).
        """
        import highspy

        coefficients = tables.matrix[InternalColumn.COEFFICIENT]
        _warn_dropped(h, coefficients, coefficients, 'constraint')
        columns = tables.dense_columns(highspy.kHighsInf)
        lower, upper = _row_bounds(tables.dense_rows(highspy.kHighsInf), highspy.kHighsInf)
        sense = highspy.ObjSense.kMaximize if tables.objective_sense == 'maximize' else highspy.ObjSense.kMinimize
        empty_i, empty_f = np.empty(0, dtype=np.int32), np.empty(0, dtype=np.float64)
        _accepted(
            h,
            h.passModel(
                tables.column_count,
                tables.row_count,
                tables.matrix.height,
                0,
                int(highspy.MatrixFormat.kRowwise),
                int(highspy.HessianFormat.kTriangular),
                int(sense),
                0.0,
                columns.cost,
                columns.lb,
                columns.ub,
                lower,
                upper,
                tables.row_starts.astype(np.int32),
                tables.matrix[InternalColumn.COL].to_numpy(),
                coefficients.to_numpy(),
                empty_i,
                empty_i,
                empty_f,
                columns.integral.astype(np.int32),
            ),
            'the model',
        )
        _pass_hessian(h, tables)

    def _push(self, tables: SinkTables, changed: ChangedNumbers) -> None:
        """Only the elements that changed, or the whole model with the basis put back where more than one coefficient in 16 did.

        ``changeCoeff`` takes one coefficient a call, and on 1.2 million
        coefficients 55,000 calls took as long as a load (#2493). It drops a
        value at or below ``small_matrix_value`` as a load does, silently, so
        the same warning goes first.
        """
        import highspy

        h, inf = self.handle, highspy.kHighsInf
        if changed.coefficients.size * 16 > tables.matrix.height:
            basis = h.getBasis()
            self._pass_model(h, tables)
            if basis.valid:
                _accepted(h, h.setBasis(basis), 'the basis it had')
            return
        if changed.coefficients.size:
            new = tables.coefficients(changed.coefficients)
            values = pl.Series(new.values)
            _warn_dropped(h, values, values, 'constraint')
            for row, col, value in zip(new.rows.tolist(), new.columns.tolist(), new.values.tolist(), strict=True):
                _accepted(h, h.changeCoeff(row, col, value), 'a new coefficient')
        if (at := changed.costs.astype(np.int32)).size:
            _accepted(h, h.changeColsCost(at.size, at, tables.costs[at]), 'new costs')
        if (at := changed.bounds.astype(np.int32)).size:
            columns = tables.dense_columns(inf)
            _accepted(h, h.changeColsBounds(at.size, at, columns.lb[at], columns.ub[at]), 'new bounds')
        if (at := changed.constants.astype(np.int32)).size:
            rows = tables.dense_rows(inf)
            lower, upper = _row_bounds(RowVectors(rows.sense[at], rows.constant[at]), inf)
            _accepted(h, h.changeRowsBounds(at.size, at, lower, upper), 'new constants')
        if changed.quadratic:
            _pass_hessian(h, tables)

    @classmethod
    def _infinity(cls) -> float:
        """``kHighsInf``."""
        import highspy

        return highspy.kHighsInf

    def _start(self, given: Any) -> None:
        """``clearSolver``, which keeps the model; ``setBasis``, ``fixed`` at ``kLower`` and ``superbasic`` at ``kZero``; or ``setSolution`` in its sparse form, which completes the columns it is not given.

        highspy takes a basis only as a list of ``HighsBasisStatus`` members. A
        basis marked ``alien``, as one is by default, is factorized to check it
        and again by ``run``. Unmarked, only ``run`` factorizes it, and repairs a
        singular one (#2504). HiGHS 1.13 can end a quadratic model on a wrong
        optimum where a basis comes on top of the last solve, so that solve is
        cleared first (#2507).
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
        hint.col_status = members[given.columns].tolist()
        hint.row_status = members[given.rows].tolist()
        hint.valid, hint.alien = True, False
        h.clearSolver()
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
        self._limit_the_next_run()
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

    def _limit_the_next_run(self) -> None:
        """Set ``time_limit`` so the next run gets all of the caller's, whatever earlier runs took (#2486).

        HiGHS compares the option with a clock that runs over the life of the
        object, and highspy has no call that sets it back alone. A search for
        integers is the exception: it has a clock of its own, from zero at
        each run, so there the clock's reading would only lengthen the limit.
        """
        h = self.handle
        searches = self._is_discrete and not h.getOptionValue('solve_relaxation')[1]
        h.setOptionValue('time_limit', self._time_limit + (0.0 if searches else h.getRunTime()))

    def _solution(self, tables: SinkTables, *, dual: bool) -> SolutionVectors:
        """``getSolution``, the duals where HiGHS says they are valid, and its objective plus the constant HiGHS never stores."""
        h = self.handle
        solution = h.getSolution()
        objective = h.getInfo().objective_function_value + tables.objective_constant
        prices = solution.row_dual if dual and solution.dual_valid else None
        return SolutionVectors(objective, solution.col_value, solution.row_value, prices)

    def _basis(self, tables: SinkTables) -> tuple[np.ndarray, np.ndarray] | None:
        """``getBasicVariables``, a row as ``-1 - index``, and each other column at the bound its value is nearer.

        ``getBasis`` makes a Python object per status, 35 ms on 200,000 columns
        against 5 ms (#2497). A basis still ``alien``, as crossover leaves one and
        a model without a coefficient ends on one, is given back first, which has
        HiGHS check it: up to 1.16.1, ``getBasicVariables`` crashes the process on
        it (ERGO-Code/HiGHS#4043). A quadratic optimum may leave a column or a
        row between its bounds, which ``getBasis`` alone says (#2507).
        """
        h, cols = self.handle, tables.dense_columns(self._infinity())
        reported = h.getBasis()
        if not reported.valid:
            return None
        if tables.quad.height:
            codes = (AT_LOWER, BASIC, AT_UPPER, SUPERBASIC, SUPERBASIC)
            columns, rows = ([s.value for s in side] for side in (reported.col_status, reported.row_status))
            return recoded(columns, codes), recoded(rows, codes)
        if reported.alien:
            h.setBasis(reported)
        _, basic = h.getBasicVariables()
        values = np.asarray(h.getSolution().col_value)
        columns = np.where(np.abs(values - cols.ub) < np.abs(values - cols.lb), AT_UPPER, AT_LOWER)
        rows = np.full(tables.row_count, AT_LOWER)
        columns[basic[basic >= 0]] = BASIC
        rows[-1 - basic[basic < 0]] = BASIC
        return columns, rows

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


def _configured(options: Mapping[str, Any]) -> Any:
    """A new ``Highs`` with the options that lead the caller's set, then the caller's *options*.

    ``iis_strategy`` leads: the default checks bounds alone, and returns an
    empty subsystem on a conflict between rows. ``small_matrix_value`` leads
    too, at the lowest value HiGHS accepts: HiGHS drops a matrix or Hessian
    entry at or below it, which ``sps.write`` keeps.
    """
    import highspy

    h = highspy.Highs()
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
    is read in parallel and without a copy; but a few entries are looked at
    first, as a query takes longer than HiGHS does to take them (#2513).
    """
    _, cut = h.getOptionValue('small_matrix_value')
    if compared.len() < 1 << 16:
        sizes = np.abs(compared.to_numpy())
        if not ((sizes > 0) & (sizes <= cut)).any():
            return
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
