"""The ``xpress`` solver: the model in two calls, straight into the Optimizer.

The objective's constant is the negated objective coefficient of column
``-1``. ``xpress`` is imported inside the functions, so importing this module
stays free for a caller who never solves with it.
"""

from __future__ import annotations

from types import MappingProxyType
from typing import TYPE_CHECKING, Any

from specsolve._answer.status import SolveStatus
from specsolve._names import COEFF, COL
from specsolve._sinks.solver import (
    AT_LOWER,
    AT_UPPER,
    BASIC,
    FIXED,
    SUPERBASIC,
    Basis,
    InfeasibleSubsystemIndices,
    Solver,
    recoded,
)
from specsolve._sinks.tables import SENSE_CODES, Capabilities

if TYPE_CHECKING:
    import numpy as np

    from specsolve._sinks.tables import Ints, SinkTables


#: Xpress solution status -> termination condition, copied from linopy's
#: ``Xpress.CONDITION_MAP``; ``tests/test_solve_status.py`` asserts the copy.
#: Keyed by value, since the enum is an optional import.
_CONDITION_OF_SOL_STATUS = {
    0: 'unknown',
    1: 'optimal',
    2: 'terminated_by_limit',
    3: 'infeasible',
    4: 'unbounded',
}

#: Each comparison as an Optimizer row type.
_XPRESS_SENSE = {'<=': 'L', '>=': 'G', '==': 'E'}


class Xpress(Solver):
    """FICO Xpress, holding one model at ``.handle``, an `xpress.problem`.

    The problem owns its licence and releases it when it is collected or reset. Duals
    are ``None`` rather than zero-filled on a model that has none.
    """

    name = 'xpress'
    requires = ('xpress',)
    recorded_options = frozenset(
        {
            'timelimit',
            'miprelstop',
            'mipabsstop',
            'randomseed',
            'threads',
            'defaultalg',
            'presolve',
            'feastol',
            'optimalitytol',
            'miptol',
        }
    )
    unavailable_message = 'The xpress sink requires the [xpress] extra: pip install "specsolve[xpress]"'

    dual_ray_advice = (
        "re-solve with solver_options={'presolve': 0}: xpress has a ray only where the simplex found the "
        'infeasibility, and none where presolve found it first'
    )

    #: Xpress branches on a set natively. The Optimizer takes a Hessian; this
    #: sink does not hand it one.
    lp_values = MappingProxyType({'complete': 'no_gain', 'partial': 'refused'})
    capabilities = Capabilities(supports=frozenset({'integrality', 'sos'}))

    def _load(self, tables: SinkTables) -> tuple[Any, Any]:
        """Columns with no coefficients, every linear row in one ``addRows`` call, then each set: ``addSOS`` has no bulk form.

        ``outputlog`` leads the controls so a caller's options can put the log back.
        """
        xpress = self.imported()
        import numpy as np

        p = xpress.problem()
        p.setControl({'outputlog': 0, **self._options})
        lb, ub, cost, integral = tables.dense_columns(xpress.infinity)
        p.addCols(
            objcoef=cost,
            start=np.zeros(tables.column_count + 1, dtype=np.int64),
            rowind=np.empty(0, dtype=np.int64),
            rowcoef=np.empty(0, dtype=np.float64),
            lb=lb,
            ub=ub,
        )
        if integral.any():
            at = np.flatnonzero(integral)
            p.chgColType(at, ['I'] * at.size)

        sense, constant = tables.dense_rows(xpress.infinity)
        linear = tables.linear_row_count
        starts = tables.row_starts[: linear + 1]
        coefficients = tables.matrix.slice(0, int(starts[-1]))
        p.addRows(
            rowtype=np.array([_XPRESS_SENSE[s] for s in SENSE_CODES])[sense[:linear]].tolist(),
            rhs=constant[:linear],
            start=starts,
            colind=coefficients[COL].to_numpy(),
            rowcoef=coefficients[COEFF].to_numpy(),
        )
        for members in tables.sos.partition_by('set', maintain_order=True):
            p.addSOS(members[COL].to_list(), members['weight'].cast(float).to_list(), type=members.item(0, 'type'))
        if tables.objective_sense == 'maximize':
            p.chgObjSense(xpress.ObjSense.MAXIMIZE)
        if tables.objective_constant:
            p.chgObj([-1], [-tables.objective_constant])
        return p, p.reset

    def _push(
        self, tables: SinkTables, rows: Ints, cols: Ints, values: np.ndarray[tuple[int], np.dtype[np.float64]]
    ) -> None:
        """``chgMCoef`` for every coefficient in one call, then whole vectors by index; ``chgBounds`` takes both bounds, a letter per element."""
        import numpy as np
        import xpress

        p = self.handle
        if len(rows):
            p.chgMCoef(rows, cols, values)
        lb, ub, cost, _ = tables.dense_columns(xpress.infinity)
        every = np.arange(tables.column_count, dtype=np.int64)
        p.chgBounds(
            np.concatenate([every, every]),
            ['L'] * tables.column_count + ['U'] * tables.column_count,
            np.concatenate([lb, ub]),
        )
        p.chgObj(np.append(every, -1), np.append(cost, -tables.objective_constant))
        p.chgRHS(np.arange(tables.row_count, dtype=np.int64), tables.dense_rows(xpress.infinity)[1])

    def _basis(self) -> tuple[Any, Any] | None:
        """``getBasis``, which returns rows first; each status is ``0`` at lower, ``1`` basic, ``2`` at upper, ``3`` superbasic.

        After a barrier run without crossover it refuses.
        """
        import xpress

        try:
            rows, columns = self.handle.getBasis()
        except xpress.SolverError:
            return None
        codes = (AT_LOWER, BASIC, AT_UPPER, SUPERBASIC)
        return recoded(columns, codes), recoded(rows, codes)

    def _start_from_basis(self, basis: Basis) -> None:
        """``loadBasis``, which takes rows first, with ``keepbasis`` back on.

        A row's status is its slack's, and a binding ``<=`` row holds its
        slack at ``0`` and a binding ``>=`` row at ``2``.
        """
        self.handle.controls.keepbasis = 1
        self.handle.loadBasis(
            recoded(basis.rows, {BASIC: 1, AT_LOWER: 2, AT_UPPER: 0, FIXED: 0, SUPERBASIC: 3}),
            recoded(basis.columns, {BASIC: 1, AT_LOWER: 0, AT_UPPER: 2, FIXED: 0, SUPERBASIC: 3}),
        )

    def _start_from_values(self, values: Any) -> None:
        """``addMipSol`` over the columns given a value, or for an LP ``loadLPSol``, which takes only a value for every column."""
        import numpy as np

        if not self._is_discrete:
            self.handle.loadLPSol(values, None, None, None)
            return
        given = np.flatnonzero(~np.isnan(values))
        self.handle.addMipSol(values[given], given)

    def _solve(self, tables: SinkTables) -> SolveStatus:
        """``optimize``, read on both axes.

        ``solvestatus`` separates a solve that errored, reported as
        ``internal_solver_error``, from one that found nothing; ``solstatus``
        alone cannot. The wording is the ``SolStatus`` member's name, so an
        unknown one still arrives.
        """
        import xpress

        self.handle.optimize()
        attributes = self.handle.attributes
        solution = int(attributes.solstatus)
        names = {int(member): member.name for member in xpress.SolStatus}
        if int(attributes.solvestatus) == xpress.SolveStatus.FAILED:
            return SolveStatus('internal_solver_error', names.get(solution, str(solution)), has_primal=False)
        return SolveStatus(
            termination_condition=_CONDITION_OF_SOL_STATUS.get(solution, 'unknown'),
            solver_wording=names.get(solution, str(solution)),
            has_primal=solution in (xpress.SolStatus.OPTIMAL, xpress.SolStatus.FEASIBLE),
        )

    def _solution(self, tables: SinkTables) -> tuple[float, Any, Any]:
        """``objval``, which holds the constant the objective's fixed column carries, the solution, and ``constant - slack``.

        Xpress exposes only a row's slack, and ``getSlacks`` raises on a
        problem with no rows rather than returning an empty array.
        """
        import numpy as np

        p = self.handle
        activity = np.subtract(p.getRHS(), p.getSlacks()) if int(p.attributes.rows) else np.empty(0)
        return float(p.attributes.objval), p.getSolution(), activity

    def _dual(self) -> Any:
        """``getDuals``, or ``None`` where Xpress refuses it; it raises on a problem with no rows, which has an empty vector of them."""
        import numpy as np
        import xpress

        if not int(self.handle.attributes.rows):
            return np.empty(0)
        try:
            return self.handle.getDuals()
        except (xpress.SolverError, xpress.ModelError):
            return None

    def _dual_bound(self, tables: SinkTables) -> float | None:
        """``bestbound``, which holds the constant the objective's fixed column carries, where Xpress searched.

        ``mipstatus`` from ``NO_SOL_FOUND`` up says it did, on a discrete
        model; below it the solve stopped at the relaxation, and an LP's
        ``bestbound`` is its objective, which no search proved.
        """
        import xpress

        if int(self.handle.attributes.mipstatus) < xpress.MIPStatus.NO_SOL_FOUND:
            return None
        return float(self.handle.attributes.bestbound)

    def _dual_ray(self) -> Any:
        """``getDualRay``, signed the way the contract wants.

        ``None`` where presolve found the infeasibility, which is the default;
        ``solver_options={'presolve': 0}`` gets a ray.
        """
        return self.handle.getDualRay()

    def infeasible_subsystem(self) -> InfeasibleSubsystemIndices | None:
        """``firstIIS``, emphasising a small subsystem over a quick one.

        A fixed column is both of its bounds; an integrality restriction or a set
        is neither a row nor a bound, and is dropped.
        """
        import numpy as np

        if self.handle.firstIIS(1) != 0:
            return None
        rows, columns, senses, sides, *_ = self.handle.getIISData(1)
        rows, columns = np.asarray(rows, dtype=np.int64), np.asarray(columns, dtype=np.int64)
        sides = np.asarray(sides, dtype=str)
        return InfeasibleSubsystemIndices(
            rows[np.isin(np.asarray(senses, dtype=str), list(_XPRESS_SENSE.values()))],
            columns[np.isin(sides, ['L', 'F'])],
            columns[np.isin(sides, ['U', 'F'])],
        )

    def forget(self) -> None:
        """``keepbasis = 0``: the next solve ignores the basis this one left.

        ``problem.reset()`` would clear the model too. The control is durable;
        [`_start_from_basis`][] turns it back on.
        """
        self.handle.controls.keepbasis = 0
