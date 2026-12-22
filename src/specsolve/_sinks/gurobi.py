"""The ``gurobi`` solver, loading the model straight into gurobipy."""

from __future__ import annotations

import contextlib
import weakref
from dataclasses import replace
from types import MappingProxyType
from typing import TYPE_CHECKING, Any

import numpy as np

from specsolve._answer import SolveStatus
from specsolve._names import InternalColumn
from specsolve._sinks.capabilities import CAPABILITIES, Capabilities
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
    solver_index,
    solver_order,
    tables_index,
    tables_order,
)
from specsolve._sinks.tables import SENSE_CODES
from specsolve.errors import SpecsolveError

if TYPE_CHECKING:
    from specsolve._sinks.solver import Reshape
    from specsolve._sinks.tables import Ints, SinkTables


#: Gurobi status -> termination condition: linopy's ``Gurobi.CONDITION_MAP``
#: except where ``tests/internals/answer/test_solve_status.py`` names a divergence and why.
_CONDITION_OF_GUROBI_STATUS = {
    1: 'unknown',
    2: 'optimal',
    3: 'infeasible',
    4: 'infeasible_or_unbounded',
    5: 'unbounded',
    6: 'other',
    7: 'iteration_limit',
    8: 'terminated_by_limit',
    9: 'time_limit',
    10: 'terminated_by_limit',
    11: 'user_interrupt',
    12: 'other',
    13: 'suboptimal',
    14: 'unknown',
    15: 'terminated_by_limit',
    16: 'terminated_by_limit',
    17: 'resource_interrupt',
}


class Gurobi(Solver):
    """Gurobi, holding one model at ``.handle``, a `gurobipy.Model`, and its environment."""

    name = 'gurobi'
    requires = ('gurobipy', 'scipy.sparse')
    recorded_options = frozenset(
        {
            'timelimit',
            'mipgap',
            'mipgapabs',
            'seed',
            'threads',
            'method',
            'presolve',
            'feasibilitytol',
            'optimalitytol',
            'intfeastol',
            'numericfocus',
        }
    )
    unavailable_message = (
        'The gurobi sink requires the [gurobi] extra (gurobipy, scipy): pip install "specsolve[gurobi]"'
    )

    dual_ray_advice = (
        "re-solve with solver_options={'InfUnbdInfo': 1}, which gurobi needs set before the solve to compute "
        'the certificate at all'
    )

    #: No quadratic exclusion, as ``tests/test_sink_capability_probes.py`` measures.
    lp_values = MappingProxyType({'complete': 'no_gain', 'partial': 'no_gain'})
    capabilities = Capabilities(supports=frozenset(CAPABILITIES))
    #: A deletion leaves Gurobi with no ``VBasis``, and a basis one basic
    #: status too many is dropped whole, so it is laid back counted.
    reshapes = True
    keeps_basis = False

    def _load(self, tables: SinkTables) -> Loaded:
        """Columns, linear rows and the objective in one ``loadModel`` call, then [`_completed`][].

        Options go on the environment, since a licence parameter such as
        ``WLSAccessID`` can only be set before one starts; ``OutputFlag`` leads
        so a caller can put the log back. A load that raises disposes what it
        started. ``loadModel`` reads the matrix by column, and takes the senses
        as bytes, which it would otherwise convert one character at a time.
        """
        import gurobipy
        import scipy.sparse

        grb = gurobipy.GRB
        with contextlib.ExitStack() as started:
            environment = gurobipy.Env(params={'OutputFlag': 0, **self._options})
            started.callback(environment.dispose)
            cols, rows = tables.dense_columns(grb.INFINITY), tables.dense_rows(grb.INFINITY)
            spelling = _spelling(grb)
            linear = tables.linear_row_count
            coefficients, starts = tables.row_chunk(0, linear)
            matrix = scipy.sparse.csr_matrix(
                (
                    coefficients[InternalColumn.COEFFICIENT].to_numpy(),
                    coefficients[InternalColumn.COL].to_numpy(),
                    starts,
                ),
                shape=(linear, tables.column_count),
            ).tocsc()
            quad = tables.quad
            m = gurobipy.loadModel(
                env=environment,
                numvars=tables.column_count,
                numconstrs=linear,
                modelsense=grb.MAXIMIZE if tables.objective_sense == 'maximize' else grb.MINIMIZE,
                objcon=tables.objective_constant,
                obj=cols.cost,
                lb=cols.lb,
                ub=cols.ub,
                vtype=np.where(cols.integral, 'I', 'C') if cols.integral.any() else None,
                constr_csc=(matrix.data, matrix.indices, matrix.indptr),
                sense=spelling.astype('S1')[rows.sense[:linear]],
                rhs=rows.constant[:linear],
                qobj_coo=(
                    quad[InternalColumn.COEFFICIENT].to_numpy(),
                    (quad[InternalColumn.SMALLER_COL].to_numpy(), quad[InternalColumn.LARGER_COL].to_numpy()),
                ),
            )
            started.callback(m.dispose)
            m.update()
            if tables.sos.height or tables.qmatrix.height:
                _completed(m, tables, spelling[rows.sense], rows.constant, grb)
            release = started.pop_all()
        return Loaded(m, weakref.finalize(self, release.close))

    def _push(
        self, tables: SinkTables, rows: Ints, cols: Ints, values: np.ndarray[tuple[int], np.dtype[np.float64]]
    ) -> None:
        """Whole vectors, one call each, and ``chgCoeff`` per coefficient, applied by one ``update``.

        A row here is linear, so its index is its ``Constr``'s. A quadratic
        objective goes through ``setMObjective``, which sets the whole
        objective, so the costs go again.
        """
        import gurobipy
        import scipy.sparse

        m, infinity = self.handle, gurobipy.GRB.INFINITY
        if len(rows):
            constraints, variables = m.getConstrs(), m.getVars()
            for row, col, value in zip(
                solver_index(rows, self._solver_rows).tolist(),
                solver_index(cols, self._solver_columns).tolist(),
                values.tolist(),
                strict=True,
            ):
                m.chgCoeff(constraints[row], variables[col], value)
        vectors = tables.dense_columns(infinity)
        for attribute, vector in (('LB', vectors.lb), ('UB', vectors.ub), ('Obj', vectors.cost)):
            m.setAttr(attribute, solver_order(vector, self._solver_columns))
        m.setAttr('RHS', solver_order(tables.dense_rows(infinity).constant, self._solver_rows)[: m.NumConstrs])
        m.ObjCon = tables.objective_constant
        if (quad := tables.quad).height:
            pairs = scipy.sparse.csr_matrix(
                (
                    quad[InternalColumn.COEFFICIENT].to_numpy(),
                    (quad[InternalColumn.SMALLER_COL].to_numpy(), quad[InternalColumn.LARGER_COL].to_numpy()),
                ),
                shape=(tables.column_count, tables.column_count),
            )
            m.setMObjective(pairs, vectors.cost, tables.objective_constant)
        m.update()

    def _reshape(self, tables: SinkTables, plan: Reshape) -> None:
        """``remove`` the rows and columns that go, ``addMVar`` the new columns with their type, ``chgCoeff`` their coefficients in the rows kept, ``addMConstr`` the new rows, and one ``update`` after each step that renumbers."""
        import gurobipy
        import scipy.sparse

        m, grb = self.handle, gurobipy.GRB
        if plan.gone_rows.size:
            constraints = m.getConstrs()
            m.remove([constraints[row] for row in plan.gone_rows.tolist()])
        if plan.gone_columns.size:
            variables = m.getVars()
            m.remove([variables[col] for col in plan.gone_columns.tolist()])
        m.update()
        if (at := plan.added_columns).size:
            columns = tables.dense_columns(grb.INFINITY)
            first = m.NumVars
            m.addMVar(
                len(at),
                lb=columns.lb[at],
                ub=columns.ub[at],
                obj=columns.cost[at],
                vtype=np.where(columns.integral[at], grb.INTEGER, grb.CONTINUOUS),
            )
            m.update()
            constraints, variables, entries = m.getConstrs(), m.getVars(), plan.column_entries
            owner = np.repeat(np.arange(first, first + len(at)), np.diff(entries.starts))
            for row, col, value in zip(entries.indices.tolist(), owner.tolist(), entries.values.tolist(), strict=True):
                m.chgCoeff(constraints[row], variables[col], value)
        if (at := plan.added_rows).size:
            rows, entries = tables.dense_rows(grb.INFINITY), plan.row_entries
            matrix = scipy.sparse.csr_matrix(
                (entries.values, entries.indices, entries.starts), shape=(len(at), m.NumVars)
            )
            m.addMConstr(matrix, gurobipy.MVar.fromlist(m.getVars()), _spelling(grb)[rows.sense[at]], rows.constant[at])
        m.update()

    def _start(self, given: Any) -> None:
        """``Model.reset``, which keeps the model and its parameters; ``VBasis`` and ``CBasis``, a row ``0`` basic or ``-1`` not; or ``Start`` for a mixed-integer model and ``PStart`` for an LP, ``GRB.UNDEFINED`` where no value is given."""
        import gurobipy

        m = self.handle
        if given is None:
            m.reset()
        elif isinstance(given, Basis):
            columns = recoded(given.columns, {BASIC: 0, AT_LOWER: -1, AT_UPPER: -2, FIXED: -1, SUPERBASIC: -3})
            rows = recoded(given.rows, {BASIC: 0, AT_LOWER: -1, AT_UPPER: -1, FIXED: -1, SUPERBASIC: -1})
            m.setAttr('VBasis', solver_order(columns, self._solver_columns))
            m.setAttr('CBasis', solver_order(rows, self._solver_rows))
        else:
            values = np.where(np.isnan(given), gurobipy.GRB.UNDEFINED, given)
            m.setAttr('Start' if self._is_discrete else 'PStart', solver_order(values, self._solver_columns))
        m.update()

    def _solve(self, tables: SinkTables) -> SolveStatus:
        """``optimize``, translating one ``GurobiError``: a caller's ``QCPDual`` on a nonconvex quadratic constraint.

        That error is known by its code, ``Q_NOT_PSD``: Gurobi words it more than
        one way, and one of them has no ``not PSD`` in it (#2425). The wording is
        read off ``GRB.Status``, so an unlisted status is named too.
        """
        import gurobipy

        m = self.handle
        try:
            m.optimize()
        except gurobipy.GurobiError as exc:
            if exc.errno != gurobipy.GRB.Error.Q_NOT_PSD:
                raise
            raise SpecsolveError(
                f'this model has a quadratic constraint that is not convex, and the solve was asked for '
                f'quadratic duals (QCPDual), which only a convex model has. Gurobi reported: {exc}\n'
                f'Drop QCPDual from solver_options to solve it — the answer comes back without prices '
                f'for the quadratic rows, which is the default for exactly this reason.'
            ) from None
        code = int(m.Status)
        names = {
            getattr(gurobipy.GRB.Status, name): name for name in dir(gurobipy.GRB.Status) if not name.startswith('_')
        }
        return SolveStatus(
            termination_condition=_CONDITION_OF_GUROBI_STATUS.get(code, 'unknown'),
            solver_wording=names.get(code, str(code)),
            has_primal=m.SolCount > 0,
        )

    def _solution(self, tables: SinkTables, *, dual: bool) -> SolutionVectors:
        r"""``ObjVal``, holding the constant through ``ObjCon``, ``X``, ``constant - Slack`` per row, ``Pi`` and ``QCPi``.

        ``QCSlack`` covers all of a quadratic row's terms,
        :math:`x^\top Q x + a^\top x`. Gurobi refuses ``QCPi`` unless
        ``solver_options={'QCPDual': 1}``, which reads as no dual.
        """
        import gurobipy

        m, refused = self.handle, (AttributeError, gurobipy.GurobiError)
        linear = np.subtract(m.getAttr('RHS'), m.getAttr('Slack'))
        quadratic = np.subtract(m.getAttr('QCRHS'), m.getAttr('QCSlack'))
        read = SolutionVectors(
            m.ObjVal,
            tables_order(m.getAttr('X'), self._solver_columns),
            tables_order(np.concatenate([linear, quadratic]), self._solver_rows),
        )
        if dual:
            with contextlib.suppress(*refused):
                read = replace(read, dual=tables_order(m.getAttr('Pi') + m.getAttr('QCPi'), self._solver_rows))
        return read

    def _basis(self) -> Basis | None:
        """``VBasis`` and ``CBasis``, which Gurobi refuses where it holds none; a status is ``0`` or below, so negated it indexes."""
        import gurobipy

        m = self.handle
        try:
            columns = -np.asarray(m.getAttr('VBasis'), dtype=np.int64)
            rows = -np.asarray(m.getAttr('CBasis'), dtype=np.int64)
        except (AttributeError, gurobipy.GurobiError):
            return None
        return Basis(
            tables_order(recoded(columns, (BASIC, AT_LOWER, AT_UPPER, SUPERBASIC)), self._solver_columns),
            tables_order(recoded(rows, (BASIC, AT_LOWER)), self._solver_rows),
        )

    def _dual_bound(self, tables: SinkTables) -> float | None:
        """``ObjBound``, holding the constant through ``ObjCon``, where branch-and-bound ran.

        It ran exactly where ``MIPGap`` can be read: on a discrete model, and on
        a continuous one that is not convex. Not ``IsMIP``: gurobipy 13.0.3 sets
        it on a continuous model that is not convex, and 14.0.0 does not.
        """
        try:
            self.handle.getAttr('MIPGap')
        except AttributeError:
            return None
        return self.handle.ObjBound

    def _dual_ray(self) -> Any:
        """``FarkasDual``, negated; Gurobi computes it only under ``InfUnbdInfo``, and never with a quadratic row."""
        import gurobipy

        if self.handle.NumQConstrs:
            return None
        try:
            ray = -np.asarray(self.handle.getAttr('FarkasDual'), dtype=np.float64)
            return tables_order(ray, self._solver_rows)
        except (AttributeError, gurobipy.GurobiError):
            return None

    def infeasible_subsystem(self) -> InfeasibleSubsystemIndices | None:
        """``computeIIS``, kept only where Gurobi reports it minimal, which a search a limit stops is not."""
        import gurobipy

        m = self.handle
        m.computeIIS()
        try:
            if not m.IISMinimal:
                return None
        except (AttributeError, gurobipy.GurobiError):
            return None
        return InfeasibleSubsystemIndices(
            rows=tables_index(np.flatnonzero(m.getAttr('IISConstr') + m.getAttr('IISQConstr')), self._solver_rows),
            lower=tables_index(np.flatnonzero(m.getAttr('IISLB')), self._solver_columns),
            upper=tables_index(np.flatnonzero(m.getAttr('IISUB')), self._solver_columns),
        )


def _spelling(grb: Any) -> Any:
    """Gurobi's sense character at each [`SENSE_CODES`][] code."""
    return np.array([{'<=': grb.LESS_EQUAL, '>=': grb.GREATER_EQUAL, '==': grb.EQUAL}[s] for s in SENSE_CODES])


def _completed(m: Any, tables: SinkTables, senses: Any, constant: Any, grb: Any) -> None:
    """Each set and each quadratic constraint, over the ``Var`` list, which costs a large linear model more than its load.

    A quadratic constraint goes over only the columns it holds: a matrix as
    wide as the model would cost each row time in the column count.
    """
    import scipy.sparse

    columns = m.getVars()
    order = {1: grb.SOS_TYPE1, 2: grb.SOS_TYPE2}
    for members in tables.sos.partition_by(InternalColumn.SOS_SET, maintain_order=True):
        m.addSOS(
            order[members.item(0, InternalColumn.SOS_TYPE)],
            [columns[at] for at in members[InternalColumn.COL]],
            members[InternalColumn.SOS_WEIGHT].to_list(),
        )

    owned = tables.qmatrix.partition_by(InternalColumn.ROW, as_dict=True)
    for row in range(tables.linear_row_count, tables.row_count):
        pairs = owned.get((row,), tables.qmatrix.clear())
        used, at = np.unique(
            np.concatenate([pairs[InternalColumn.SMALLER_COL].to_numpy(), pairs[InternalColumn.LARGER_COL].to_numpy()]),
            return_inverse=True,
        )
        quadratic = scipy.sparse.csr_matrix(
            (pairs[InternalColumn.COEFFICIENT].to_numpy(), (at[: pairs.height], at[pairs.height :])),
            shape=(used.size, used.size),
        )
        on = [columns[col] for col in used]
        coefficients = tables.matrix_chunk(row, row + 1)
        linear = [columns[col] for col in coefficients[InternalColumn.COL]]
        m.addMQConstr(
            quadratic,
            coefficients[InternalColumn.COEFFICIENT].to_numpy() if linear else None,
            senses[row],
            float(constant[row]),
            on,
            on,
            linear or None,
        )
    m.update()
