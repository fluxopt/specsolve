"""The ``gurobi`` solver, loading the model straight into gurobipy."""

from __future__ import annotations

import contextlib
import weakref
from types import MappingProxyType
from typing import TYPE_CHECKING, Any

from specsolve._answer import SolveStatus
from specsolve._names import COEFF, COL, COL_L, COL_R, ROW
from specsolve._sinks.solver import (
    AT_LOWER,
    AT_UPPER,
    BASIC,
    FIXED,
    SUPERBASIC,
    Basis,
    Solver,
    recoded,
)
from specsolve._sinks.tables import ALL_CAPABILITIES, SENSE_CODES, Capabilities
from specsolve.errors import SpecsolveError

if TYPE_CHECKING:
    import numpy as np

    from specsolve._sinks.tables import Ints, SinkTables


#: Gurobi status -> termination condition: linopy's ``Gurobi.CONDITION_MAP``
#: except where ``tests/test_solve_status.py`` names a divergence and why.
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

    #: No quadratic exclusion, as ``tests/test_gurobi_capability_probes.py`` measures.
    lp_values = MappingProxyType({'complete': 'no_gain', 'partial': 'no_gain'})
    capabilities = Capabilities(supports=frozenset(ALL_CAPABILITIES))

    def _load(self, tables: SinkTables) -> tuple[Any, Any]:
        """Columns, linear rows and the objective in one ``loadModel`` call, then [`_completed`][].

        Options go on the environment, since a licence parameter such as
        ``WLSAccessID`` can only be set before one starts; ``OutputFlag`` leads
        so a caller can put the log back. A load that raises disposes what it
        started. ``loadModel`` reads the matrix by column, and takes the senses
        as bytes, which it would otherwise convert one character at a time.
        """
        import gurobipy
        import numpy as np
        import scipy.sparse

        environment = gurobipy.Env(params={'OutputFlag': 0, **self._options})
        m = None
        try:
            lb, ub, cost, integral = tables.dense_columns(gurobipy.GRB.INFINITY)
            sense, constant = tables.dense_rows(gurobipy.GRB.INFINITY)
            linear = tables.linear_row_count
            starts = tables.row_starts[: linear + 1]
            coefficients = tables.matrix.slice(0, int(starts[-1]))
            matrix = scipy.sparse.csr_matrix(
                (coefficients[COEFF].to_numpy(), coefficients[COL].to_numpy(), starts),
                shape=(linear, tables.column_count),
            ).tocsc()
            quad = tables.quad
            m = gurobipy.loadModel(
                env=environment,
                numvars=tables.column_count,
                numconstrs=linear,
                modelsense=gurobipy.GRB.MAXIMIZE if tables.objective_sense == 'maximize' else gurobipy.GRB.MINIMIZE,
                objcon=tables.objective_constant,
                obj=cost,
                lb=lb,
                ub=ub,
                vtype=np.where(integral, 'I', 'C') if integral.any() else None,
                constr_csc=(matrix.data, matrix.indices, matrix.indptr),
                sense=_spelling(gurobipy).astype('S1')[sense[:linear]],
                rhs=constant[:linear],
                qobj_coo=(quad[COEFF].to_numpy(), (quad[COL_L].to_numpy(), quad[COL_R].to_numpy())),
            )
            m.update()
            if tables.sos.height or tables.qmatrix.height:
                _completed(m, tables, gurobipy)
        except BaseException:
            if m is not None:
                m.dispose()
            environment.dispose()
            raise
        return m, weakref.finalize(self, _released, m, environment)

    def _push(
        self, tables: SinkTables, rows: Ints, cols: Ints, values: np.ndarray[tuple[int], np.dtype[np.float64]]
    ) -> None:
        """Whole vectors, one call each, and ``chgCoeff`` per coefficient, applied by one ``update``.

        A row here is linear, so its index is its ``Constr``'s.
        """
        import gurobipy

        m, infinity = self.handle, gurobipy.GRB.INFINITY
        if len(rows):
            constraints, variables = m.getConstrs(), m.getVars()
            for row, col, value in zip(rows.tolist(), cols.tolist(), values.tolist(), strict=True):
                m.chgCoeff(constraints[row], variables[col], value)
        lb, ub, cost, _ = tables.dense_columns(infinity)
        for attribute, vector in (('LB', lb), ('UB', ub), ('Obj', cost)):
            m.setAttr(attribute, vector)
        m.setAttr('RHS', tables.dense_rows(infinity)[1][: m.NumConstrs])
        m.ObjCon = tables.objective_constant
        if tables.quad.height:
            _set_quadratic(m, tables, cost)
        m.update()

    def _start_from_basis(self, basis: Basis) -> None:
        """``VBasis`` and ``CBasis``; a row is ``0`` basic or ``-1`` not, whichever bound it is at."""
        m = self.handle
        m.setAttr('VBasis', recoded(basis.columns, {BASIC: 0, AT_LOWER: -1, AT_UPPER: -2, FIXED: -1, SUPERBASIC: -3}))
        m.setAttr('CBasis', recoded(basis.rows, {BASIC: 0, AT_LOWER: -1, AT_UPPER: -1, FIXED: -1, SUPERBASIC: -1}))
        m.update()

    def _start_from_values(self, values: Any) -> None:
        """``Start`` for a mixed-integer model and ``PStart`` for an LP, ``GRB.UNDEFINED`` where no value is given."""
        import gurobipy
        import numpy as np

        given = np.where(np.isnan(values), gurobipy.GRB.UNDEFINED, values)
        self.handle.setAttr('Start' if self._is_discrete else 'PStart', given)
        self.handle.update()

    def _solve(self, tables: SinkTables) -> SolveStatus:
        """``optimize``, translating one ``GurobiError``: a caller's ``QCPDual`` on a nonconvex quadratic constraint.

        The wording is read off ``GRB.Status``, so an unlisted status is named too.
        """
        import gurobipy

        m = self.handle
        try:
            m.optimize()
        except gurobipy.GurobiError as exc:
            if 'not PSD' not in str(exc):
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

    def _solution(self, tables: SinkTables, *, dual: bool, basis: bool) -> tuple[float, Any, Any, Any, Any]:
        r"""``ObjVal``, holding the constant through ``ObjCon``, ``X``, ``constant - Slack`` per row, ``Pi`` and ``QCPi``, ``VBasis`` and ``CBasis``.

        ``QCSlack`` covers all of a quadratic row's terms,
        :math:`x^\top Q x + a^\top x`. Gurobi refuses ``QCPi`` unless
        ``solver_options={'QCPDual': 1}``, and a basis where it holds none,
        which reads as ``None``. A basis status is ``0`` or below, so negated
        it indexes.
        """
        import gurobipy
        import numpy as np

        m, refused = self.handle, (AttributeError, gurobipy.GurobiError)
        linear = np.subtract(m.getAttr('RHS'), m.getAttr('Slack'))
        quadratic = np.subtract(m.getAttr('QCRHS'), m.getAttr('QCSlack'))
        prices = statuses = None
        if dual:
            with contextlib.suppress(*refused):
                prices = m.getAttr('Pi') + m.getAttr('QCPi')
        if basis:
            with contextlib.suppress(*refused):
                columns = -np.asarray(m.getAttr('VBasis'), dtype=np.int64)
                rows = -np.asarray(m.getAttr('CBasis'), dtype=np.int64)
                statuses = recoded(columns, (BASIC, AT_LOWER, AT_UPPER, SUPERBASIC)), recoded(rows, (BASIC, AT_LOWER))
        return m.ObjVal, m.getAttr('X'), np.concatenate([linear, quadratic]), prices, statuses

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
        import numpy as np

        if self.handle.NumQConstrs:
            return None
        try:
            return -np.asarray(self.handle.getAttr('FarkasDual'), dtype=np.float64)
        except (AttributeError, gurobipy.GurobiError):
            return None

    def infeasible_subsystem(self) -> tuple[Ints, Ints, Ints] | None:
        """``computeIIS``, kept only where Gurobi reports it minimal, which a search a limit stops is not."""
        import gurobipy
        import numpy as np

        m = self.handle
        m.computeIIS()
        try:
            if not m.IISMinimal:
                return None
        except (AttributeError, gurobipy.GurobiError):
            return None
        return (
            np.flatnonzero(m.getAttr('IISConstr') + m.getAttr('IISQConstr')),
            np.flatnonzero(m.getAttr('IISLB')),
            np.flatnonzero(m.getAttr('IISUB')),
        )

    def forget(self) -> None:
        """``Model.reset``: the solution and the basis go; the model and its parameters stay."""
        self.handle.reset()


def _released(m: Any, environment: Any) -> None:
    """Dispose the model, then the environment Gurobi keeps alive while a model on it lives."""
    m.dispose()
    environment.dispose()


def _completed(m: Any, tables: SinkTables, gurobipy: Any) -> None:
    """Each set and each quadratic constraint, over the ``Var`` list, which costs a large linear model more than its load.

    A quadratic constraint goes over only the columns it holds: a matrix as
    wide as the model would cost each row time in the column count.
    """
    import numpy as np
    import scipy.sparse

    columns = m.getVars()
    order = {1: gurobipy.GRB.SOS_TYPE1, 2: gurobipy.GRB.SOS_TYPE2}
    for members in tables.sos.partition_by('set', maintain_order=True):
        m.addSOS(order[members.item(0, 'type')], [columns[at] for at in members[COL]], members['weight'].to_list())

    sense, constant = tables.dense_rows(gurobipy.GRB.INFINITY)
    spelling = _spelling(gurobipy)
    owned = tables.qmatrix.partition_by(ROW, as_dict=True)
    for row in range(tables.linear_row_count, tables.row_count):
        pairs = owned.get((row,), tables.qmatrix.clear())
        used, at = np.unique(np.concatenate([pairs[COL_L].to_numpy(), pairs[COL_R].to_numpy()]), return_inverse=True)
        quadratic = scipy.sparse.csr_matrix(
            (pairs[COEFF].to_numpy(), (at[: pairs.height], at[pairs.height :])), shape=(used.size, used.size)
        )
        on = [columns[col] for col in used]
        coefficients = tables.matrix_chunk(row, row + 1)
        linear = [columns[col] for col in coefficients[COL]]
        m.addMQConstr(
            quadratic,
            coefficients[COEFF].to_numpy() if linear else None,
            spelling[sense[row]],
            float(constant[row]),
            on,
            on,
            linear or None,
        )
    m.update()


def _set_quadratic(m: Any, tables: SinkTables, cost: Any) -> None:
    """The objective's quadratic part through ``setMObjective``, which sets the whole objective, so *cost* goes again."""
    import scipy.sparse

    quad = tables.quad
    pairs = scipy.sparse.csr_matrix(
        (quad[COEFF].to_numpy(), (quad[COL_L].to_numpy(), quad[COL_R].to_numpy())),
        shape=(tables.column_count, tables.column_count),
    )
    m.setMObjective(pairs, cost, tables.objective_constant)


def _spelling(gurobipy: Any) -> Any:
    """The ``GRB`` character of each [`SENSE_CODES`][] code, indexed by code."""
    import numpy as np

    names = {'<=': 'LESS_EQUAL', '>=': 'GREATER_EQUAL', '==': 'EQUAL'}
    return np.array([getattr(gurobipy.GRB, names[sense]) for sense in SENSE_CODES])
