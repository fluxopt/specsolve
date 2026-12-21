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
    recoded,
)
from specsolve._sinks.tables import SENSE_CODES, RowVectors
from specsolve.errors import SpecsolveError, SpecsolveWarning

if TYPE_CHECKING:
    from collections.abc import Mapping

    from specsolve._sinks.tables import ColumnVectors, Ints, SinkTables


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

    #: The column and row vectors the loaded model holds now, so [`_push`][] sends only what moved.
    _columns: ColumnVectors
    _rows: RowVectors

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
        """``passModel``, then ``passHessian``, keeping the vectors loaded so [`_push`][] sends only what moved.

        The integrality vector spans every column even where none is integer:
        HiGHS reads an empty one as whatever the memory contained (1.15.1).
        """
        import highspy

        _refuse_quadratic_rows(tables)
        inf = highspy.kHighsInf
        h = _configured(self._options)
        _warn_dropped(
            h, tables.matrix[InternalColumn.COEFFICIENT], tables.matrix[InternalColumn.COEFFICIENT], 'constraint'
        )

        self._columns, self._rows = tables.dense_columns(inf), tables.dense_rows(inf)
        lower, upper = _row_bounds(self._rows, inf)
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
                self._columns.cost,
                self._columns.lb,
                self._columns.ub,
                lower,
                upper,
                tables.row_starts.astype(np.int32),
                tables.matrix[InternalColumn.COL].to_numpy(),
                tables.matrix[InternalColumn.COEFFICIENT].to_numpy(),
                empty_i,
                empty_i,
                empty_f,
                self._columns.integral.astype(np.int32),
            ),
            'the model',
        )
        _pass_hessian(h, tables)
        return Loaded(h, h.clear)

    def _push(
        self, tables: SinkTables, rows: Ints, cols: Ints, values: np.ndarray[tuple[int], np.dtype[np.float64]]
    ) -> None:
        """Only the elements that moved: HiGHS spends its time per element sent, moved or not.

        ``changeCoeff`` drops a value at or below ``small_matrix_value`` as a
        load does, silently, so the same warning goes first.
        """
        import highspy

        h = self.handle
        if len(values):
            _warn_dropped(h, pl.Series(values), pl.Series(values), 'constraint')
        for row, col, value in zip(rows.tolist(), cols.tolist(), values.tolist(), strict=True):
            _accepted(h, h.changeCoeff(row, col, value), 'a new coefficient')

        inf = highspy.kHighsInf
        columns, was = tables.dense_columns(inf), self._columns
        row_vectors, had = tables.dense_rows(inf), self._rows
        at = np.flatnonzero(columns.cost != was.cost).astype(np.int32)
        _accepted(h, h.changeColsCost(len(at), at, columns.cost[at]), 'new costs')
        at = np.flatnonzero((columns.lb != was.lb) | (columns.ub != was.ub)).astype(np.int32)
        _accepted(h, h.changeColsBounds(len(at), at, columns.lb[at], columns.ub[at]), 'new bounds')
        at = np.flatnonzero((row_vectors.sense != had.sense) | (row_vectors.constant != had.constant)).astype(np.int32)
        lower, upper = _row_bounds(row_vectors, inf)
        _accepted(h, h.changeRowsBounds(len(at), at, lower[at], upper[at]), 'new constants')
        self._columns, self._rows = columns, row_vectors
        _pass_hessian(h, tables)

    def extends(self, tables: SinkTables, solver_options: Mapping[str, Any] | None) -> bool:
        """``addRows`` takes rows after the last and keeps the basis, so a model with linear rows added extends this one."""
        return (
            self._options == dict(solver_options or {})
            and tables.row_count > self._row_count
            and not tables.qmatrix.height
            and np.array_equal(tables.row_starts[: self._row_count + 1], self._row_starts)
            and tables.structure_through(self._row_count) == self.structure()
        )

    def append(self, tables: SinkTables) -> None:
        """``addRows`` for the rows after the last loaded, then [`push`][specsolve._sinks.solver.Solver.push] for every number that moved."""
        import highspy

        h, inf = self.handle, highspy.kHighsInf
        first = self._row_count
        coefficients, starts = tables.row_chunk(first, tables.row_count)
        values = coefficients[InternalColumn.COEFFICIENT]
        _warn_dropped(h, values, values, 'constraint')
        every = tables.dense_rows(inf)
        added = RowVectors(sense=every.sense[first:], constant=every.constant[first:])
        lower, upper = _row_bounds(added, inf)
        _accepted(
            h,
            h.addRows(
                tables.row_count - first,
                lower,
                upper,
                coefficients.height,
                starts.astype(np.int32),
                coefficients[InternalColumn.COL].to_numpy().astype(np.int32),
                values.to_numpy(),
            ),
            'the new rows',
        )
        self._rows = RowVectors(
            sense=np.concatenate([self._rows.sense, added.sense]),
            constant=np.concatenate([self._rows.constant, added.constant]),
        )
        self._coefficients = np.concatenate([self._coefficients, values.to_numpy()])
        self._row_count = tables.row_count
        self._row_starts = tables.row_starts
        self._structure = tables
        self.push(tables)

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
        hint.col_status = members[given.columns].tolist()
        hint.row_status = members[given.rows].tolist()
        hint.valid = True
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
        solution, read = h.getSolution(), h.getBasis() if basis else None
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
