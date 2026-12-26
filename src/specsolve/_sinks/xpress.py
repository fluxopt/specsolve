"""The ``xpress`` solver: the model in two calls, straight into the Optimizer.

The objective's constant is the negated objective coefficient of column ``-1``.
"""

from __future__ import annotations

import contextlib
from dataclasses import replace
from types import MappingProxyType
from typing import TYPE_CHECKING, Any

import numpy as np

from specsolve._answer import SolveStatus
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
from specsolve._sinks.tables import SENSE_CODES, SENSE_LETTERS

if TYPE_CHECKING:
    from specsolve._sinks.tables import Appended, ChangedNumbers, RowVectors, SinkTables


#: Xpress solution status -> termination condition, copied from linopy's
#: ``Xpress.CONDITION_MAP``; ``tests/internals/answer/test_solve_status.py`` asserts the copy.
_CONDITION_OF_SOL_STATUS = {
    0: 'unknown',
    1: 'optimal',
    2: 'terminated_by_limit',
    3: 'infeasible',
    4: 'unbounded',
}


class Xpress(Solver):
    """FICO Xpress, holding one model at ``.handle``, an `xpress.problem`, which releases its licence when collected or reset."""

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

    def _load(self, tables: SinkTables) -> Loaded:
        """Columns with no coefficients, every linear row in one ``addRows`` call, then each set: ``addSOS`` has no bulk form.

        ``outputlog`` leads the controls so a caller's options can put the log back.
        """
        import xpress

        p = xpress.problem()
        p.setControl({'outputlog': 0, **self._options})
        cols = tables.dense_columns(xpress.infinity)
        p.addCols(
            objcoef=cols.cost,
            start=np.zeros(tables.column_count + 1, dtype=np.int64),
            rowind=np.empty(0, dtype=np.int64),
            rowcoef=np.empty(0, dtype=np.float64),
            lb=cols.lb,
            ub=cols.ub,
        )
        if cols.integral.any():
            at = np.flatnonzero(cols.integral)
            p.chgColType(at, ['I'] * at.size)

        rows = tables.dense_rows(xpress.infinity)
        linear = tables.linear_row_count
        coefficients, starts = tables.row_chunk(0, linear)
        p.addRows(
            rowtype=_row_types(rows)[:linear],
            rhs=rows.constant[:linear],
            start=starts,
            colind=coefficients[InternalColumn.COL].to_numpy(),
            rowcoef=coefficients[InternalColumn.COEFFICIENT].to_numpy(),
        )
        for members in tables.sos.partition_by(InternalColumn.SOS_SET, maintain_order=True):
            p.addSOS(
                members[InternalColumn.COL].to_list(),
                members[InternalColumn.SOS_WEIGHT].cast(float).to_list(),
                type=members.item(0, InternalColumn.SOS_TYPE),
            )
        if tables.objective_sense == 'maximize':
            p.chgObjSense(xpress.ObjSense.MAXIMIZE)
        if tables.objective_constant:
            p.chgObj([-1], [-tables.objective_constant])
        return Loaded(p, p.reset)

    def _push(self, tables: SinkTables, changed: ChangedNumbers) -> None:
        """One call per vector, by index; column ``-1`` of the objective is minus its constant."""
        p, columns = self.handle, changed.columns
        if (new := changed.coefficients).values.size:
            p.chgMCoef(new.rows, new.columns, new.values)
        if (at := changed.bounds).size:
            p.chgBounds(
                np.concatenate([at, at]),
                ['L'] * at.size + ['U'] * at.size,
                np.concatenate([columns.lb[at], columns.ub[at]]),
            )
        p.chgObj(np.append(changed.costs, -1), np.append(columns.cost[changed.costs], -tables.objective_constant))
        if (at := changed.constants).size:
            p.chgRHS(at, changed.rows.constant[at])

    def _append(self, added: Appended) -> None:
        """``addCols``, ``chgColType`` for the integral ones, and ``addRows``."""
        p, columns = self.handle, added.columns
        if columns.cost.size:
            had, of = int(p.attributes.cols), added.in_columns
            p.addCols(columns.cost, of.starts, of.index, of.values, columns.lb, columns.ub)
            if (at := np.flatnonzero(columns.integral)).size:
                p.chgColType(had + at, ['I'] * at.size)
        if added.rows.constant.size:
            of = added.in_rows
            p.addRows(_row_types(added.rows), added.rows.constant, start=of.starts, colind=of.index, rowcoef=of.values)

    @classmethod
    def _infinity(cls) -> float:
        """``xpress.infinity``."""
        import xpress

        return xpress.infinity

    def _start(self, given: Any) -> None:
        """``keepbasis = 0``; ``loadBasis`` with ``keepbasis`` back on; ``addMipSol`` over the columns given a value; or for an LP ``loadLPSol``, which needs every column's.

        ``problem.reset()`` would discard the model with the solve.
        ``loadBasis`` takes rows first, a row's status its slack's: a binding
        ``<=`` row holds its slack at ``0`` and a binding ``>=`` row at ``2``.
        """
        p = self.handle
        if given is None:
            p.controls.keepbasis = 0
        elif isinstance(given, Basis):
            p.controls.keepbasis = 1
            p.loadBasis(
                recoded(given.rows, {BASIC: 1, AT_LOWER: 2, AT_UPPER: 0, FIXED: 0, SUPERBASIC: 3}),
                recoded(given.columns, {BASIC: 1, AT_LOWER: 0, AT_UPPER: 2, FIXED: 0, SUPERBASIC: 3}),
            )
        elif self._is_discrete:
            at = np.flatnonzero(~np.isnan(given))
            p.addMipSol(given[at], at)
        else:
            p.loadLPSol(given, None, None, None)

    def _solve(self, tables: SinkTables) -> SolveStatus:
        """``optimize``, with ``solvestatus`` separating a solve that errored from one that found nothing, as ``solstatus`` cannot."""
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

    def _solution(self, tables: SinkTables, *, dual: bool, basis: bool) -> SolutionVectors:
        """``objval``, the solution, ``constant - slack`` per row, ``getDuals`` and ``getBasis``.

        ``getSlacks`` and ``getDuals`` raise on a problem with no rows rather
        than return an empty array. ``getDuals`` raises where Xpress has none,
        and ``getBasis`` after a barrier run without crossover, which read as
        ``None``. ``getBasis`` returns rows first, each status ``0`` at lower,
        ``1`` basic, ``2`` at upper, ``3`` superbasic.
        """
        import xpress

        p = self.handle
        some = int(p.attributes.rows) > 0
        activity = np.subtract(p.getRHS(), p.getSlacks()) if some else np.empty(0)
        read = SolutionVectors(float(p.attributes.objval), p.getSolution(), activity)
        if dual:
            with contextlib.suppress(xpress.SolverError, xpress.ModelError):
                read = replace(read, dual=p.getDuals() if some else np.empty(0))
        if basis:
            with contextlib.suppress(xpress.SolverError):
                rows, columns = p.getBasis()
                codes = (AT_LOWER, BASIC, AT_UPPER, SUPERBASIC)
                read = replace(read, column_basis=recoded(columns, codes), row_basis=recoded(rows, codes))
        return read

    def _dual_bound(self, tables: SinkTables) -> float | None:
        """``bestbound``, where ``mipstatus`` from ``NO_SOL_FOUND`` up says a search ran; an LP's is its objective."""
        import xpress

        if int(self.handle.attributes.mipstatus) < xpress.MIPStatus.NO_SOL_FOUND:
            return None
        return float(self.handle.attributes.bestbound)

    def _dual_ray(self) -> Any:
        """``getDualRay``, which is ``None`` where presolve found the infeasibility."""
        return self.handle.getDualRay()

    def _infeasible_subsystem(self) -> InfeasibleSubsystemIndices | None:
        """``firstIIS``, emphasising a small subsystem over a quick one; a fixed column is both of its bounds."""
        if self.handle.firstIIS(1) != 0:
            return None
        rows, columns, senses, sides, *_ = self.handle.getIISData(1)
        rows, columns = np.asarray(rows, dtype=np.int64), np.asarray(columns, dtype=np.int64)
        sides = np.asarray(sides, dtype=str)
        return InfeasibleSubsystemIndices(
            rows=rows[np.isin(np.asarray(senses, dtype=str), list(SENSE_LETTERS.values()))],
            lower=columns[np.isin(sides, ['L', 'F'])],
            upper=columns[np.isin(sides, ['U', 'F'])],
        )


def _row_types(rows: RowVectors) -> list[str]:
    """The letter Xpress spells each row's comparison with."""
    return np.array([SENSE_LETTERS[s] for s in SENSE_CODES])[rows.sense].tolist()
