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
from specsolve._sinks.tables import SENSE_CODES, RowVectors, _spans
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
    #: Each row of the last tables taken, its row in HiGHS, or ``None`` where every row is its own.
    _solver_rows: Ints | None = None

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
        """A new ``Highs`` with the options, then [`_pass`][]."""
        _refuse_quadratic_rows(tables)
        h = _configured(self._options)
        _warn_dropped(
            h, tables.matrix[InternalColumn.COEFFICIENT], tables.matrix[InternalColumn.COEFFICIENT], 'constraint'
        )
        self._pass(h, tables)
        return Loaded(h, h.clear)

    def _pass(self, h: Any, tables: SinkTables) -> None:
        """``passModel``, then ``passHessian``, keeping the vectors loaded so [`_push`][] sends only what moved.

        HiGHS then holds every row at its own index in *tables*. The
        integrality vector spans every column even where none is integer:
        HiGHS reads an empty one as whatever the memory contained (1.15.1).
        """
        import highspy

        inf = highspy.kHighsInf
        self._columns, self._rows = tables.dense_columns(inf), tables.dense_rows(inf)
        self._solver_rows = None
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

    def _push(
        self, tables: SinkTables, rows: Ints, cols: Ints, values: np.ndarray[tuple[int], np.dtype[np.float64]]
    ) -> None:
        """Only the elements that moved: HiGHS spends its time per element sent, moved or not.

        HiGHS finds each coefficient ``changeCoeff`` sets by scanning its
        column, so where more than a sixteenth of the matrix moved, the model
        goes again whole through [`_pass`][] and the basis HiGHS had is set
        back, in the order of *tables*. ``changeCoeff`` and a load drop a value
        at or below ``small_matrix_value`` silently, so the same warning goes
        first.
        """
        import highspy

        h = self.handle
        if len(values):
            _warn_dropped(h, pl.Series(values), pl.Series(values), 'constraint')
        if len(values) * 16 > tables.matrix.height:
            basis = h.getBasis()
            if self._solver_rows is not None:
                basis.row_status = list(self._from_solver(basis.row_status))
            self._pass(h, tables)
            if basis.valid:
                _accepted(h, h.setBasis(basis), 'the basis')
            return
        for row, col, value in zip(self._in_solver(rows).tolist(), cols.tolist(), values.tolist(), strict=True):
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
        _accepted(
            h,
            h.changeRowsBounds(len(at), self._in_solver(at.astype(np.int64)).astype(np.int32), lower[at], upper[at]),
            'new constants',
        )
        self._columns, self._rows = columns, row_vectors
        _pass_hessian(h, tables)

    def extends(self, tables: SinkTables, solver_options: Mapping[str, Any] | None, previous: Ints | None) -> bool:
        """``addRows`` takes rows after HiGHS's last and keeps the basis, so a model with linear rows added among the loaded ones extends this one."""
        if self._options != dict(solver_options or {}):
            return False
        order = self._loaded_rows(tables, previous)
        return order is not None and tables.structure_of(order) == self.structure()

    def _loaded_rows(self, tables: SinkTables, previous: Ints | None) -> Ints | None:
        """Each loaded row's row in *tables*, in the order the loaded model holds them, or ``None`` where *tables* lacks one.

        *previous* comes from the build before *tables*, which is the loaded
        model only where a solve came between them, so it is a guess: each
        loaded row must be named, at its loaded length, and the digest in
        [`extends`][] is what makes the answer right. A row the guess leaves
        unnamed would read as the last row of *tables*, whose pattern the
        digest may not tell apart.
        """
        if previous is None:
            previous = np.where(np.arange(tables.row_count) < self._row_count, np.arange(tables.row_count), -1)
        found = np.flatnonzero(previous >= 0)
        order = np.full(self._row_count, -1, dtype=np.int64)
        order[previous[found]] = found
        if (order < 0).any() or not np.array_equal(np.diff(tables.row_starts)[order], np.diff(self._row_starts)):
            return None
        return order

    def append(self, tables: SinkTables, previous: Ints | None) -> None:
        """``addRows`` for the rows HiGHS does not hold, then [`push`][specsolve._sinks.solver.Solver.push] for every number that moved.

        HiGHS adds rows only after its last, so a row of *tables* finds its
        HiGHS row through [`_solver_rows`][]. The loaded vectors are put in the
        order of *tables*, so the push compares like with like.
        """
        import highspy

        order = self._loaded_rows(tables, previous)
        assert order is not None, 'append follows an extends that found every loaded row'
        h, inf, count = self.handle, highspy.kHighsInf, tables.row_count
        new = np.ones(count, dtype=bool)
        new[order] = False
        added = np.flatnonzero(new)
        coefficients, starts = tables.rows_of(added)
        values = coefficients[InternalColumn.COEFFICIENT]
        _warn_dropped(h, values, values, 'constraint')
        every = tables.dense_rows(inf)
        lower, upper = _row_bounds(RowVectors(sense=every.sense[added], constant=every.constant[added]), inf)
        if len(added):
            _accepted(
                h,
                h.addRows(
                    len(added),
                    lower,
                    upper,
                    coefficients.height,
                    starts.astype(np.int32),
                    coefficients[InternalColumn.COL].to_numpy().astype(np.int32),
                    values.to_numpy(),
                ),
                'the new rows',
            )
        solver_rows = np.empty(count, dtype=np.int64)
        solver_rows[order] = np.arange(self._row_count) if self._solver_rows is None else self._solver_rows
        solver_rows[added] = self._row_count + np.arange(len(added))
        self._solver_rows = None if np.array_equal(solver_rows, np.arange(count)) else solver_rows
        loaded = RowVectors(sense=every.sense.copy(), constant=every.constant.copy())
        loaded.sense[order], loaded.constant[order] = self._rows.sense, self._rows.constant
        coefficients = tables.matrix[InternalColumn.COEFFICIENT].to_numpy().copy()
        coefficients[_spans(tables.row_starts[order], np.diff(tables.row_starts)[order])] = self._coefficients
        self._rows, self._coefficients = loaded, coefficients
        self._row_count, self._row_starts, self._structure = count, tables.row_starts, tables
        self.push(tables)

    def _in_solver(self, rows: Ints) -> Ints:
        """HiGHS's row for each of *rows*, rows of the last tables taken."""
        return rows if self._solver_rows is None else self._solver_rows[rows]

    def _of_solver_rows(self, rows: Ints) -> Ints:
        """The row of the last tables taken that each HiGHS row of *rows* holds."""
        if self._solver_rows is None:
            return rows
        of = np.empty(len(self._solver_rows), dtype=np.int64)
        of[self._solver_rows] = np.arange(len(self._solver_rows))
        return of[rows]

    def _from_solver(self, values: Any) -> Any:  # pyrefly: ignore[explicit-any] — highspy hands back lists or arrays
        """A value per HiGHS row, in the order of the rows of the last tables taken."""
        return values if self._solver_rows is None else np.asarray(values)[self._solver_rows]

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
        rows = np.asarray(given.rows)
        if self._solver_rows is not None:
            rows = np.empty_like(rows)
            rows[self._solver_rows] = given.rows
        hint.row_status = members[rows].tolist()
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

    def _solution(self, tables: SinkTables, *, dual: bool) -> SolutionVectors:
        """``getSolution`` and its objective plus the constant HiGHS never stores, the dual where HiGHS says it is valid."""
        h = self.handle
        solution = h.getSolution()
        objective = h.getInfo().objective_function_value + tables.objective_constant
        prices = solution.row_dual if dual and solution.dual_valid else None
        return SolutionVectors(
            objective, solution.col_value, self._from_solver(solution.row_value), self._from_solver(prices)
        )

    def _basis(self) -> Basis | None:
        """``getBasis``, where HiGHS says it is valid; a status is ``kLower``, ``kBasic``, ``kUpper``, ``kZero`` or ``kNonbasic``."""
        read = self.handle.getBasis()
        if not read.valid:
            return None
        codes = (AT_LOWER, BASIC, AT_UPPER, SUPERBASIC, SUPERBASIC)
        return Basis(
            recoded([s.value for s in read.col_status], codes),
            self._from_solver(recoded([s.value for s in read.row_status], codes)),
        )

    def _dual_bound(self, tables: SinkTables) -> float | None:
        """``mip_dual_bound`` plus the constant, where a MIP search ran: ``solve_relaxation`` leaves the field at 0."""
        info = self.handle.getInfo()
        return info.mip_dual_bound + tables.objective_constant if info.mip_node_count >= 0 else None

    def _dual_ray(self) -> Any:
        """``getDualRay``, whether or not presolve found the infeasibility."""
        _, has_ray, values = self.handle.getDualRay()
        return self._from_solver(values) if has_ray else None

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
            rows=self._of_solver_rows(np.asarray(found.row_index_, dtype=np.int64)),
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
