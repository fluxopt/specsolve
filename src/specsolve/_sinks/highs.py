"""The ``highs`` solver: the whole model straight into HiGHS, in one call.

The default, and the only one whose dependency ships with the package. Every
vector crosses as a numpy buffer. ``highspy`` is imported inside the functions,
so importing this module stays free for callers that only write LP files.
"""

from __future__ import annotations

import warnings
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING, Any

import polars as pl

from specsolve._answer.status import SolveStatus
from specsolve._collect import collected
from specsolve._names import InternalColumn
from specsolve._sinks.capabilities import Capabilities
from specsolve._sinks.solver import (
    AT_LOWER,
    AT_UPPER,
    BASIC,
    BASIS_STATUSES,
    FIXED,
    SUPERBASIC,
    Basis,
    InfeasibleSubsystemIndices,
    RefusedCoefficientError,
    Solver,
    basis_codes,
    solver_vector,
)
from specsolve._sinks.tables import SENSE_CODES
from specsolve.errors import SpecsolveError, SpecsolveWarning

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

    import numpy as np

    from specsolve._sinks.tables import ColumnVectors, Ints, RowVectors, SinkTables


#: HiGHS model status -> termination condition, copied from linopy's
#: ``Highs.CONDITION_MAP``; ``tests/test_solve_status.py`` asserts it still matches.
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


#: ``kIisModelStatusIrreducible``, by value: highspy does not bind the enum.
_IIS_IRREDUCIBLE = 3

#: The lowest ``small_matrix_value`` HiGHS accepts; its default is 1e-9.
_SMALLEST_MATRIX_VALUE = 1e-12


def _built(tables: SinkTables, solver_options: Mapping[str, Any] | None) -> tuple[Any, ColumnVectors, RowVectors]:
    """The populated `highspy.Highs`, and the column and row vectors it was loaded with.

    ``iis_strategy`` leads the caller's options: the default checks bounds
    alone, and on a conflict between rows it returns an empty subsystem with
    no error. ``small_matrix_value`` leads them too, at the lowest value HiGHS
    accepts: HiGHS drops a matrix or Hessian entry at or below it, which
    ``sps.write`` keeps.

    The integrality vector spans every column even where none is integer: HiGHS
    reads an empty one as whatever the memory contained (1.15.1).
    """
    import highspy
    import numpy as np

    if tables.qmatrix.height:
        raise SpecsolveError(
            'HiGHS has no quadratic-constraint concept at all — no method of its API takes one — and '
            f'this model has {tables.row_count - tables.linear_row_count} such rows. Solving through '
            'sps.solve() '
            'refuses this earlier and names the sinks that do take it; constructing Highs '
            'directly skips that, and loading the rows without their quadratic part would be a '
            'different model that solves.'
        )

    inf = highspy.kHighsInf
    h = highspy.Highs()
    h.setOptionValue('output_flag', False)
    strategy = highspy.IisStrategy
    h.setOptionValue('iis_strategy', int(strategy.kIisStrategyFromLp) | int(strategy.kIisStrategyIrreducible))
    h.setOptionValue('small_matrix_value', _SMALLEST_MATRIX_VALUE)
    for option, value in (solver_options or {}).items():
        h.setOptionValue(option, value)
    _assess_coefficients(
        h,
        tables.matrix[InternalColumn.COEFFICIENT],
        tables.matrix[InternalColumn.COEFFICIENT],
        'constraint',
        rows_of=tables.rows_of,
    )

    cols = tables.dense_columns(inf)
    rows = tables.dense_rows(inf)
    rlb, rub = _row_bounds(rows, inf)
    sense = highspy.ObjSense.kMaximize if tables.objective_sense == 'maximize' else highspy.ObjSense.kMinimize
    empty_i = np.empty(0, dtype=np.int32)
    empty_f = np.empty(0, dtype=np.float64)
    _loaded(
        h.passModel(
            tables.column_count,
            tables.row_count,
            tables.matrix.height,
            0,
            int(highspy.MatrixFormat.kRowwise),
            int(highspy.HessianFormat.kTriangular),
            int(sense),
            0.0,
            cols.cost,
            cols.lb,
            cols.ub,
            rlb,
            rub,
            tables.row_starts.astype(np.int32),
            tables.matrix[InternalColumn.COL].to_numpy(),
            tables.matrix[InternalColumn.COEFFICIENT].to_numpy(),
            empty_i,
            empty_i,
            empty_f,
            _integrality(cols),
        ),
        'the model',
    )
    _pass_hessian(h, tables)
    return h, cols, rows


def _integrality(cols: Any) -> Any:
    """The per-column integrality vector HiGHS reads: 0 continuous, 1 integer."""
    import numpy as np

    return cols.integral.astype(np.int32)


def _pass_hessian(h: Any, tables: SinkTables) -> None:
    r"""The objective's quadratic part, as the Hessian HiGHS reads.

    ``passHessian`` takes :math:`Q` in :math:`\frac12 x^\top Q x`, lower
    triangle only, in CSC order. A diagonal pair :math:`q\,x_i^2` needs
    :math:`Q_{ii} = 2q`; an off-diagonal pair :math:`q\,x_i x_j` is stored as
    :math:`q`, since the symmetric matrix holds it twice. It goes onto the
    loaded model, so [`Highs.push`][] replaces it without a reload.
    """
    import highspy
    import numpy as np

    if not tables.quad.height:
        return
    lower = tables.quad[InternalColumn.LARGER_COL].to_numpy().astype(np.int32, copy=False)
    upper = tables.quad[InternalColumn.SMALLER_COL].to_numpy().astype(np.int32, copy=False)
    diagonal = lower == upper
    values = np.where(
        diagonal,
        tables.quad[InternalColumn.COEFFICIENT].to_numpy() * 2.0,
        tables.quad[InternalColumn.COEFFICIENT].to_numpy(),
    )
    _assess_coefficients(h, pl.Series(values), tables.quad[InternalColumn.COEFFICIENT], 'quadratic objective')

    order = np.lexsort((lower, upper))
    starts = np.zeros(tables.column_count + 1, dtype=np.int32)
    np.add.at(starts, upper + 1, 1)
    _loaded(
        h.passHessian(
            tables.column_count,
            len(order),
            int(highspy.HessianFormat.kTriangular),
            np.cumsum(starts, out=starts),
            lower[order],
            values[order],
        ),
        'the quadratic objective',
    )


def _assess_coefficients(
    h: Any,
    compared: pl.Series,
    coefficients: pl.Series,
    what: str,
    *,
    rows_of: Callable[[Ints], Ints] | None = None,
) -> None:
    """Refuse the *compared* values at or above the ``large_matrix_value`` *h* holds, and warn of the nonzero ones at or below its ``small_matrix_value``.

    HiGHS refuses a matrix or Hessian holding the first, and drops the second
    on loading. Its refusal goes to its log alone, and ``changeCoeff`` in
    1.15.1 takes such a value without one, so the check comes before the
    handoff. *compared* are what HiGHS compares, and *coefficients* the model's
    own, which the messages show: a Hessian holds a diagonal twice. The scan is
    one lazy query that keeps the values past either cut before it counts them,
    so a matrix of tens of millions of entries is read once, in parallel and
    without a copy. *rows_of* gives the row of the values at the positions it
    is passed, for the handoff to name; the objective has none.

    Raises:
        RefusedCoefficientError: Where a value is at or above ``large_matrix_value``.
    """
    _, small = h.getOptionValue('small_matrix_value')
    _, large = h.getOptionValue('large_matrix_value')
    magnitude = pl.col(InternalColumn.SOLVER_COEFFICIENT).abs()
    shown = pl.col(InternalColumn.COEFFICIENT).abs()
    sides = {'dropped': magnitude.is_between(0.0, small, closed='right'), 'refused': magnitude >= large}
    dropped, low, high, refused, lowest, highest = (
        pl.LazyFrame({InternalColumn.SOLVER_COEFFICIENT: compared, InternalColumn.COEFFICIENT: coefficients})
        .filter(pl.any_horizontal(sides.values()))
        .select(
            expression
            for side, past in sides.items()
            for expression in (
                past.sum().alias(InternalColumn.ROW_COUNT.of(side)),
                shown.filter(past).min().alias(InternalColumn.LOW.of(side)),
                shown.filter(past).max().alias(InternalColumn.HIGH.of(side)),
            )
        )
        .pipe(collected)
        .row(0)
    )
    if refused:
        import numpy as np

        at = np.flatnonzero((compared.abs() >= large).to_numpy()) if rows_of else np.empty(0, dtype=np.int64)
        raise RefusedCoefficientError(
            f'HiGHS refuses {refused} {what} coefficient(s) with an absolute value in '
            f'[{lowest:.3g}, {highest:.3g}], at or above its large_matrix_value of {large:g}, and '
            'loads no model in their place. Check the data behind them, rescale the model so its '
            f'coefficients sit below {large:g}, raise large_matrix_value in solver_options, or '
            'solve with another solver.',
            rows=rows_of(at) if rows_of else at,
            values=coefficients.to_numpy()[at],
        )
    if not dropped:
        return
    warnings.warn(
        f'HiGHS drops {dropped} {what} coefficient(s) with an absolute value in '
        f'[{low:.3g}, {high:.3g}], at or below its small_matrix_value of {small:g}, '
        'and solves the model without them; sps.write keeps them. Rescale the model so its '
        f'coefficients sit above {_SMALLEST_MATRIX_VALUE:g}, the lowest value HiGHS accepts, or solve with another solver.',
        SpecsolveWarning,
        skip_file_prefixes=(str(Path(__file__).parents[1]),),
    )


class Highs(Solver):
    """HiGHS, holding one model at ``.handle``, a `highspy.Highs`.

    A re-solve pushes bounds, costs, constants and changed coefficients
    onto the loaded model and starts from the basis the last solve ended on.
    """

    #: The loaded model. ``close`` drops it.
    _handle: Any
    #: The column and row vectors the loaded model holds now, so [`_push`][] sends only what moved.
    _column_vectors: ColumnVectors
    _row_vectors: RowVectors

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

    #: No SOS concept, and a Hessian beside integrality is refused; the pair is
    #: probed in ``test_sink_capability_probes.py``.
    lp_values = MappingProxyType({'complete': 'used', 'partial': 'no_gain'})
    capabilities = Capabilities(
        supports=frozenset({'integrality', 'quadratic_objective'}),
        excludes=(frozenset({'quadratic_objective', 'integrality'}),),
    )

    def _load(self, tables: SinkTables) -> None:
        self._handle, self._column_vectors, self._row_vectors = _built(tables, self._options)

    @property
    def handle(self) -> Any:
        return self._handle

    def _change_coefficients(
        self, rows: Ints, cols: Ints, values: np.ndarray[tuple[int], np.dtype[np.float64]]
    ) -> None:
        """``changeCoeff``, one call per coefficient: HiGHS has no call that takes several.

        It drops a value at or below ``small_matrix_value`` here as at a load,
        and says nothing, so the same check goes first.
        """
        h = self._handle
        pushed = pl.Series(values)
        _assess_coefficients(h, pushed, pushed, 'constraint', rows_of=lambda at: rows[at])
        for row, col, value in zip(rows.tolist(), cols.tolist(), values.tolist(), strict=True):
            _loaded(h.changeCoeff(row, col, value), 'a new coefficient')

    def _push(self, tables: SinkTables) -> None:
        """Send only the elements that differ from what the model holds: HiGHS spends its time per element sent, moved or not."""
        import highspy
        import numpy as np

        inf = highspy.kHighsInf
        h = self._handle
        cols, was = tables.dense_columns(inf), self._column_vectors
        rows, had = tables.dense_rows(inf), self._row_vectors

        cost = np.flatnonzero(cols.cost != was.cost).astype(np.int32)
        _loaded(h.changeColsCost(len(cost), cost, cols.cost[cost]), 'new costs')
        bounds = np.flatnonzero((cols.lb != was.lb) | (cols.ub != was.ub)).astype(np.int32)
        _loaded(h.changeColsBounds(len(bounds), bounds, cols.lb[bounds], cols.ub[bounds]), 'new bounds')
        moved = np.flatnonzero((rows.sense != had.sense) | (rows.constant != had.constant)).astype(np.int32)
        lower, upper = _row_bounds(rows, inf)
        _loaded(h.changeRowsBounds(len(moved), moved, lower[moved], upper[moved]), 'new constants')
        self._column_vectors, self._row_vectors = cols, rows
        _pass_hessian(h, tables)

    def _basis(self) -> tuple[Any, Any] | None:
        """``getBasis``, where it is valid; its statuses are ``kLower``, ``kBasic``, ``kUpper``, ``kZero``, ``kNonbasic``."""
        basis = self._handle.getBasis()
        if not basis.valid:
            return None
        codes = (AT_LOWER, BASIC, AT_UPPER, SUPERBASIC, SUPERBASIC)
        return (
            basis_codes(_values(basis.col_status), codes),
            basis_codes(_values(basis.row_status), codes),
        )

    def _start_from_basis(self, basis: Basis) -> None:
        """``setBasis``, a nonbasic ``fixed`` at ``kLower`` and ``superbasic`` at ``kZero``.

        highspy takes a basis only as a list of ``HighsBasisStatus`` members, so
        each status is picked from the five members by numpy rather than
        constructed one call at a time.
        """
        import highspy
        import numpy as np

        native = {BASIC: 1, AT_LOWER: 0, AT_UPPER: 2, FIXED: 0, SUPERBASIC: 3}
        members = np.array(
            [highspy.HighsBasisStatus(native[code]) for code in range(len(BASIS_STATUSES))], dtype=object
        )
        hint = highspy.HighsBasis()
        hint.col_status = members[basis.columns].tolist()
        hint.row_status = members[basis.rows].tolist()
        hint.valid = True
        _took(self._handle.setBasis(hint), 'the basis')

    def _start_from_values(self, values: Any) -> None:
        """``setSolution`` in its sparse form, which completes the columns it is not given, for an LP as for a mixed-integer model."""
        import numpy as np

        given = np.flatnonzero(~np.isnan(values)).astype(np.int32)
        _took(self._handle.setSolution(len(given), given, values[given]), 'the starting values')

    def _solve(self, tables: SinkTables) -> SolveStatus:
        """A ``kError`` from ``run()`` leaves the status unset, so on a quadratic model it is refused explicitly."""
        import highspy

        if self._handle.run() == highspy.HighsStatus.kError and tables.quad.height:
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
        return _status_of(self._handle)

    def _objective(self, tables: SinkTables) -> float:
        """``objective_function_value``, with the constant HiGHS never stores added."""
        return self._handle.getInfo().objective_function_value + tables.objective_constant

    def _primal(self) -> pl.Series:
        return solver_vector(self._handle.getSolution().col_value)

    def _dual(self) -> pl.Series | None:
        """``row_dual``, where HiGHS says it is valid."""
        solution = self._handle.getSolution()
        return solver_vector(solution.row_dual) if solution.dual_valid else None

    def _activity(self) -> pl.Series:
        return solver_vector(self._handle.getSolution().row_value)

    def _dual_bound(self, tables: SinkTables) -> float | None:
        """``mip_dual_bound``, with the constant HiGHS never stores added as the objective has it.

        Read only where a MIP search ran, ``mip_node_count`` at least 0:
        ``solve_relaxation`` skips the search and leaves the field at 0, which
        bounds nothing.
        """
        info = self._handle.getInfo()
        return info.mip_dual_bound + tables.objective_constant if info.mip_node_count >= 0 else None

    def _dual_ray(self) -> pl.Series | None:
        """``getDualRay``, signed the way the contract wants, whether or not presolve found the infeasibility."""
        _, has_ray, values = self._handle.getDualRay()
        return solver_vector(values) if has_ray else None

    def infeasible_subsystem(self) -> InfeasibleSubsystemIndices | None:
        """``getIis``, kept only where HiGHS proved it irreducible.

        A model that integrality alone makes infeasible gets one on 1.13 and
        none on 1.15.1, which searches without integrality.
        """
        import highspy
        import numpy as np

        _, found = self._handle.getIis()
        if not found.valid_ or found.status_ != _IIS_IRREDUCIBLE:
            return None
        bound = highspy.IisBoundStatus
        columns = np.asarray(found.col_index_, dtype=np.int64)
        sides = np.asarray(found.col_bound_, dtype=np.int64)
        return InfeasibleSubsystemIndices(
            np.asarray(found.row_index_, dtype=np.int64),
            columns[np.isin(sides, [int(bound.kIisBoundStatusLower), int(bound.kIisBoundStatusBoxed)])],
            columns[np.isin(sides, [int(bound.kIisBoundStatusUpper), int(bound.kIisBoundStatusBoxed)])],
        )

    def forget(self) -> None:
        """``clearSolver``: the basis and the solution go, the model stays."""
        self._handle.clearSolver()

    def close(self) -> None:
        if self._handle is not None:
            self._handle.clear()
        self._handle = None


def _row_bounds(rows: RowVectors, inf: float) -> tuple[Any, Any]:
    """HiGHS's ``(lower, upper)`` spelling of a sense code and constant."""
    import numpy as np

    return (
        np.where(rows.sense == SENSE_CODES['<='], -inf, rows.constant),
        np.where(rows.sense == SENSE_CODES['>='], inf, rows.constant),
    )


def _loaded(status: Any, what: str) -> None:
    """Raise unless HiGHS accepted the handoff; it reports a refusal by return value alone."""
    import highspy

    if status == highspy.HighsStatus.kError:
        raise SpecsolveError(
            f'HiGHS refused {what}, so the model it holds is not the one handed over and any '
            'answer would describe a different one. HiGHS writes its reason to its log alone: '
            "solve again with solver_options={'output_flag': True} to read it. The coefficients "
            'it refuses are checked before the handoff, so this is an engine bug rather than a '
            'problem with the model — please report it.'
        )


def _took(status: Any, what: str) -> None:
    """Raise unless HiGHS accepted a warm-start hint; it reports a refusal by return value alone."""
    import highspy

    if status == highspy.HighsStatus.kError:
        raise SpecsolveError(
            f'HiGHS refused {what} even though it spans the loaded model, so the solve would '
            f'silently start cold instead of warm. This is an engine bug rather than a problem '
            f'with the model — please report it.'
        )


def _status_of(h: Any) -> SolveStatus:
    """What the solve concluded, on both axes.

    ``has_primal`` is asked separately: a run stopped at a limit may or may not
    hold an incumbent.
    """
    model_status = h.getModelStatus()
    return SolveStatus(
        termination_condition=_CONDITION_OF_HIGHS_STATUS.get(str(model_status).rsplit('.', 1)[-1], 'unknown'),
        solver_wording=h.modelStatusToString(model_status),
        has_primal=_has_primal(h),
    )


def _has_primal(h: Any) -> bool:
    """Whether HiGHS holds a feasible primal."""
    import highspy

    return h.getInfo().primal_solution_status == int(highspy.SolutionStatus.kSolutionStatusFeasible)


def _values(statuses: list[Any]) -> np.ndarray[tuple[int], np.dtype[np.int64]]:
    """The integer behind each ``HighsBasisStatus``: highspy hands a basis back only as a list of members."""
    import numpy as np

    return np.fromiter((status.value for status in statuses), dtype=np.int64, count=len(statuses))
