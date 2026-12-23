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
)
from specsolve._sinks.tables import SENSE_CODES
from specsolve.errors import SpecsolveError

if TYPE_CHECKING:
    from collections.abc import Sequence

    from specsolve._sinks.tables import Changes, Floats, SinkTables, VectorChange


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

    _environment: Any
    #: The loaded model, in a list so that what releases it finds the one [`_load_again`][] put there.
    _models: list[Any]
    #: Gurobi's own objects by the method that lists them, read once: a copy of either list costs more than an update of a few numbers.
    _objects: dict[str, list[Any]]

    def _load(self, tables: SinkTables) -> Loaded:
        """A new environment, then [`_model`][].

        Options go on the environment, since a licence parameter such as
        ``WLSAccessID`` can only be set before one starts; ``OutputFlag`` leads
        so a caller can put the log back. A load that raises disposes what it
        started.
        """
        import gurobipy

        with contextlib.ExitStack() as started:
            self._environment = self.timed(gurobipy).Env(params={'OutputFlag': 0, **self._options})
            started.callback(self._environment.dispose)
            m = self._model(tables)
            self._models = models = [m]
            started.callback(lambda: models[0].dispose())
            release = started.pop_all()
        return Loaded(m, weakref.finalize(self, release.close))

    def _model(self, tables: SinkTables) -> Any:
        """Columns, linear rows and the objective in one ``loadModel`` call, then [`_completed`][].

        ``loadModel`` reads the matrix by column, and takes the senses as
        bytes, which it would otherwise convert one character at a time.
        """
        import gurobipy
        import scipy.sparse

        grb = gurobipy.GRB
        cols, rows = tables.dense_columns(grb.INFINITY), tables.dense_rows(grb.INFINITY)
        spelling = np.array([{'<=': grb.LESS_EQUAL, '>=': grb.GREATER_EQUAL, '==': grb.EQUAL}[s] for s in SENSE_CODES])
        linear = tables.linear_row_count
        coefficients, starts = tables.row_chunk(0, linear)
        matrix = scipy.sparse.csr_matrix(
            (coefficients[InternalColumn.COEFFICIENT].to_numpy(), coefficients[InternalColumn.COL].to_numpy(), starts),
            shape=(linear, tables.column_count),
        ).tocsc()
        quad = tables.quad
        m = self.timed(
            self.timed(gurobipy).loadModel(
                env=self._environment,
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
        )
        with contextlib.ExitStack() as started:
            started.callback(m.dispose)
            m.update()
            if tables.sos.height or tables.qmatrix.height:
                _completed(m, tables, spelling[rows.sense], rows.constant, grb)
            started.pop_all()
        self._objects = {}
        return m

    def _send(self, tables: SinkTables, changes: Changes) -> None:
        """Only what moved, applied by one ``update``, or the whole model in one [`_load_again`][] where many coefficients did.

        Until gurobipy 14, ``update`` reads much of the matrix for each
        coefficient ``chgCoeff`` set, so a large model goes again at a fixed
        count and a smaller one at a share. ``setMObjective`` sets the whole
        objective, so the costs go again with a quadratic one.
        """
        import scipy.sparse

        m, coefficient = self.handle, changes['coefficient']
        if coefficient.at.size > max(500, min(tables.parts.nonzeros // 8, 20_000)):
            self._load_again(tables)
            return
        if coefficient.at.size:
            constraints, variables = self._listed('getConstrs'), self._listed('getVars')
            rows, cols = tables.coordinates_of(coefficient.at)
            for row, col, value in zip(rows.tolist(), cols.tolist(), coefficient.values.tolist(), strict=True):
                m.chgCoeff(constraints[row], variables[col], value)
        for vector, attribute, objects, count in (
            ('cost', 'Obj', 'getVars', tables.column_count),
            ('lb', 'LB', 'getVars', tables.column_count),
            ('ub', 'UB', 'getVars', tables.column_count),
            ('constant', 'RHS', 'getConstrs', tables.linear_row_count),
        ):
            if changes[vector].at.size:
                self._set(attribute, objects, tables.parts.vectors[vector], count, changes[vector])
        if changes['objective_constant'].at.size:
            m.ObjCon = tables.objective_constant
        if changes['quadratic'].at.size:
            quad = tables.quad
            pairs = scipy.sparse.csr_matrix(
                (
                    quad[InternalColumn.COEFFICIENT].to_numpy(),
                    (quad[InternalColumn.SMALLER_COL].to_numpy(), quad[InternalColumn.LARGER_COL].to_numpy()),
                ),
                shape=(tables.column_count, tables.column_count),
            )
            m.setMObjective(pairs, tables.parts.objective.cost, tables.objective_constant)
        m.update()

    def _set(self, attribute: str, objects: str, vector: Sequence[Floats], count: int, change: VectorChange) -> None:
        """*attribute* of the first *count* that the method *objects* lists: whole from *vector* where more than a quarter of it moved, as an element set by its object costs about four times one set by position.

        A list goes over faster than an array, which gurobipy reads one numpy scalar at a time.
        """
        import gurobipy

        infinity = gurobipy.GRB.INFINITY
        if change.at.size * 4 > count:
            whole = np.concatenate(vector)[:count]
            self.handle.setAttr(attribute, np.clip(whole, -infinity, infinity).tolist())
            return
        listed = self._listed(objects)
        self.handle.setAttr(
            attribute, [listed[at] for at in change.at.tolist()], np.clip(change.values, -infinity, infinity).tolist()
        )

    def _listed(self, objects: str) -> list[Any]:
        """What the model's method *objects* returns, asked once per load."""
        if objects not in self._objects:
            self._objects[objects] = getattr(self.handle, objects)()
        return self._objects[objects]

    def _load_again(self, tables: SinkTables) -> None:
        """A new [`_model`][] in the same environment, started where the old one ended: from its basis, or a discrete one from its solution."""
        import gurobipy

        old = self.handle
        ended: dict[str, list[float]] = {}
        with contextlib.suppress(AttributeError, gurobipy.GurobiError):
            ended = (
                {'Start': old.getAttr('X')}
                if self._is_discrete
                else {name: old.getAttr(name) for name in ('VBasis', 'CBasis')}
            )
        self.handle = self._models[0] = self._model(tables)
        old.dispose()
        for name, values in ended.items():
            self.handle.setAttr(name, values)
        self.handle.update()

    def _start(self, given: Any) -> None:
        """``Model.reset(1)``, which keeps the model and its parameters, and discards a ``Start`` as well as the last solve; ``VBasis`` and ``CBasis``, a row ``0`` basic or ``-1`` not; or ``Start`` for a mixed-integer model and ``PStart`` for an LP, ``GRB.UNDEFINED`` where no value is given."""
        import gurobipy

        m = self.handle
        if given is None:
            m.reset(1)
        elif isinstance(given, Basis):
            m.setAttr(
                'VBasis', recoded(given.columns, {BASIC: 0, AT_LOWER: -1, AT_UPPER: -2, FIXED: -1, SUPERBASIC: -3})
            )
            m.setAttr('CBasis', recoded(given.rows, {BASIC: 0, AT_LOWER: -1, AT_UPPER: -1, FIXED: -1, SUPERBASIC: -1}))
        else:
            values = np.where(np.isnan(given), gurobipy.GRB.UNDEFINED, given)
            m.setAttr('Start' if self._is_discrete else 'PStart', values)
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

    def _solution(self, tables: SinkTables, *, dual: bool, basis: bool) -> SolutionVectors:
        r"""``ObjVal``, holding the constant through ``ObjCon``, ``X``, ``constant - Slack`` per row, ``Pi`` and ``QCPi``, ``VBasis`` and ``CBasis``.

        ``QCSlack`` covers all of a quadratic row's terms,
        :math:`x^\top Q x + a^\top x`. Gurobi refuses ``QCPi`` unless
        ``solver_options={'QCPDual': 1}``, and a basis where it holds none,
        which reads as ``None``. A basis status is ``0`` or below, so negated
        it indexes.
        """
        import gurobipy

        m, refused = self.handle, (AttributeError, gurobipy.GurobiError)
        linear = np.subtract(m.getAttr('RHS'), m.getAttr('Slack'))
        quadratic = np.subtract(m.getAttr('QCRHS'), m.getAttr('QCSlack'))
        read = SolutionVectors(m.ObjVal, m.getAttr('X'), np.concatenate([linear, quadratic]))
        if dual:
            with contextlib.suppress(*refused):
                read = replace(read, dual=m.getAttr('Pi') + m.getAttr('QCPi'))
        if basis:
            with contextlib.suppress(*refused):
                columns = -np.asarray(m.getAttr('VBasis'), dtype=np.int64)
                rows = -np.asarray(m.getAttr('CBasis'), dtype=np.int64)
                read = replace(
                    read,
                    column_basis=recoded(columns, (BASIC, AT_LOWER, AT_UPPER, SUPERBASIC)),
                    row_basis=recoded(rows, (BASIC, AT_LOWER)),
                )
        return read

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
            return -np.asarray(self.handle.getAttr('FarkasDual'), dtype=np.float64)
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
            rows=np.flatnonzero(m.getAttr('IISConstr') + m.getAttr('IISQConstr')),
            lower=np.flatnonzero(m.getAttr('IISLB')),
            upper=np.flatnonzero(m.getAttr('IISUB')),
        )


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
