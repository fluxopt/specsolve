"""The ``gurobi`` solver, loading the model straight into gurobipy.

``gurobipy`` and ``scipy`` are imported inside the functions, so importing
this module needs neither.
"""

from __future__ import annotations

import weakref
from types import MappingProxyType
from typing import TYPE_CHECKING, Any

from specsolve._answer.status import SolveStatus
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
    Solver,
    basis_codes,
    solver_codes,
    solver_vector,
    spelled_senses,
)
from specsolve.errors import SpecsolveError

if TYPE_CHECKING:
    from collections.abc import Mapping

    import numpy as np
    import polars as pl

    from specsolve._sinks.tables import Ints, RowVectors, SinkTables


#: Gurobi status -> termination condition: linopy's ``Gurobi.CONDITION_MAP``
#: except [`_LINOPY_DIVERGENCES`][].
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

#: Where the table above departs from linopy's, and why.
_LINOPY_DIVERGENCES = {
    10: 'SOLUTION_LIMIT stopped early after n incumbents; linopy calls it optimal',
    16: 'WORK_LIMIT is a limit, not a solver failure; linopy calls it internal_solver_error',
    17: 'MEM_LIMIT is the resource_interrupt linopy itself maps kMemoryLimit to on HiGHS',
}


class Gurobi(Solver):
    """Gurobi, holding one model at ``.handle``, a `gurobipy.Model`.

    ``close``, or leaving a ``with``, releases the model and its environment.
    """

    #: The loaded model and its environment. ``close`` drops them.
    _m: Any
    _env: Any
    #: [`_released`][] over the model and its environment, bound to this
    #: holder's lifetime.
    _release: weakref.finalize[[Any, Any], Gurobi]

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

    #: The only sink with no quadratic exclusion, as
    #: ``tests/test_gurobi_capability_probes.py`` measures.
    lp_values = MappingProxyType({'complete': 'no_gain', 'partial': 'no_gain'})
    capabilities = Capabilities(
        supports=frozenset(
            {'integrality', 'sos', 'quadratic_objective', 'nonconvex_quadratic_objective', 'quadratic_constraint'}
        )
    )

    def _load(self, tables: SinkTables) -> None:
        self._m, self._env = _built(tables, self._options)
        self._release = weakref.finalize(self, _released, self._m, self._env)

    def _dual_ray(self) -> pl.Series | None:
        """``FarkasDual``, negated to the contract's sign, or ``None``.

        Gurobi computes it only under ``solver_options={'InfUnbdInfo': 1}``,
        and never for a model with a quadratic row.
        """
        import numpy as np

        gurobipy = _gurobipy()
        if self._m.NumQConstrs:
            return None
        try:
            values = np.asarray(self._m.getAttr('FarkasDual'), dtype=np.float64)
        except (AttributeError, gurobipy.GurobiError):
            return None
        return solver_vector(-values)

    @property
    def handle(self) -> Any:
        return self._m

    def _change_coefficients(
        self, rows: Ints, cols: Ints, values: np.ndarray[tuple[int], np.dtype[np.float64]]
    ) -> None:
        """``chgCoeff``, one call per coefficient, which the ``update`` that [`_push`][] ends with applies.

        A row here is a linear constraint, so its index is its ``Constr``'s:
        [`keeps`][specsolve._sinks.solver.Solver.keeps] reloads a model whose
        quadratic constraint changed.
        """
        constraints, variables = self._m.getConstrs(), self._m.getVars()
        for row, col, value in zip(rows.tolist(), cols.tolist(), values.tolist(), strict=True):
            self._m.chgCoeff(constraints[row], variables[col], value)

    def _push(self, tables: SinkTables) -> None:
        """Whole vectors, one call each."""
        gurobipy = _gurobipy()
        cols = tables.dense_columns(gurobipy.GRB.INFINITY)
        for attribute, values in (('LB', cols.lb), ('UB', cols.ub), ('Obj', cols.cost)):
            self._m.setAttr(attribute, values)
        self._m.setAttr('RHS', tables.dense_rows(gurobipy.GRB.INFINITY).constant[: self._m.NumConstrs])
        self._m.ObjCon = tables.objective_constant
        if tables.quad.height:
            _set_quadratic(self._m, tables, cols.cost)
        self._m.update()

    def _basis(self) -> tuple[Any, Any] | None:
        """``VBasis`` and ``CBasis``, which Gurobi refuses where it holds no basis; each status is ``0`` or below, so negated it indexes."""
        import numpy as np

        gurobipy = _gurobipy()
        try:
            columns = np.asarray(self._m.getAttr('VBasis'), dtype=np.int64)
            rows = np.asarray(self._m.getAttr('CBasis'), dtype=np.int64)
        except (AttributeError, gurobipy.GurobiError):
            return None
        return basis_codes(-columns, (BASIC, AT_LOWER, AT_UPPER, SUPERBASIC)), basis_codes(-rows, (BASIC, AT_LOWER))

    def _start_from_basis(self, basis: Basis) -> None:
        """``VBasis`` and ``CBasis``; a row is ``0`` basic or ``-1`` not, whichever bound it is at."""
        self._m.setAttr(
            'VBasis', solver_codes(basis.columns, {BASIC: 0, AT_LOWER: -1, AT_UPPER: -2, FIXED: -1, SUPERBASIC: -3})
        )
        rows = solver_codes(basis.rows, {BASIC: 0, AT_LOWER: -1, AT_UPPER: -1, FIXED: -1, SUPERBASIC: -1})
        self._m.setAttr('CBasis', rows)
        self._m.update()

    def _start_from_values(self, values: Any) -> None:
        """``Start`` for a mixed-integer model and ``PStart`` for an LP, ``GRB.UNDEFINED`` where no value is given."""
        import numpy as np

        given = np.where(np.isnan(values), _gurobipy().GRB.UNDEFINED, values)
        self._m.setAttr('Start' if self._is_discrete else 'PStart', given)
        self._m.update()

    def _solve(self, tables: SinkTables) -> SolveStatus:
        """The one ``GurobiError`` translated is a caller's ``QCPDual`` on a nonconvex quadratic constraint."""
        gurobipy = _gurobipy()
        try:
            self._m.optimize()
        except gurobipy.GurobiError as exc:
            if 'not PSD' not in str(exc):
                raise
            raise SpecsolveError(
                f'this model has a quadratic constraint that is not convex, and the solve was asked for '
                f'quadratic duals (QCPDual), which only a convex model has. Gurobi reported: {exc}\n'
                f'Drop QCPDual from solver_options to solve it — the answer comes back without prices '
                f'for the quadratic rows, which is the default for exactly this reason.'
            ) from None
        return _status_of(self._m)

    def _objective(self, tables: SinkTables) -> float:
        """``ObjVal``, which holds the constant through ``ObjCon``."""
        return self._m.ObjVal

    def _primal(self) -> pl.Series:
        return solver_vector(_floats(self._m, 'X'))

    def _dual(self) -> pl.Series | None:
        """``Pi`` and ``QCPi``, or ``None`` where Gurobi refuses one, as it does ``QCPi`` unless ``solver_options={'QCPDual': 1}``."""
        import numpy as np

        try:
            values = [_floats(self._m, attribute) for attribute in ('Pi', 'QCPi')]
        except (AttributeError, _gurobipy().GurobiError):
            return None
        return solver_vector(np.concatenate(values))

    def _activity(self) -> pl.Series:
        r"""``constant - Slack`` for every sense, since Gurobi exposes only the slack.

        ``QCSlack`` covers all of a quadratic row's terms,
        :math:`x^\top Q x + a^\top x`.
        """
        import numpy as np

        linear = _floats(self._m, 'RHS') - _floats(self._m, 'Slack')
        quadratic = _floats(self._m, 'QCRHS') - _floats(self._m, 'QCSlack')
        return solver_vector(np.concatenate([linear, quadratic]))

    def _dual_bound(self, tables: SinkTables) -> float | None:
        """``ObjBound``, which holds the constant through ``ObjCon``, where Gurobi searched.

        [`_searched`][] says it did: on a discrete model, and on a continuous
        one that is not convex. An LP's ``ObjBound`` is its objective, which no
        search proved.
        """
        if not _searched(self._m):
            return None
        return self._m.ObjBound

    def infeasible_subsystem(self) -> InfeasibleSubsystemIndices | None:
        """``computeIIS``, kept only where Gurobi reports it minimal.

        A search a limit stops leaves a set that is not, or nothing readable.
        The quadratic rows follow the linear ones.
        """
        import numpy as np

        gurobipy = _gurobipy()
        self._m.computeIIS()
        try:
            if not self._m.IISMinimal:
                return None
        except (AttributeError, gurobipy.GurobiError):
            return None
        rows = np.concatenate([_flags(self._m, 'IISConstr'), _flags(self._m, 'IISQConstr')])
        return InfeasibleSubsystemIndices(
            np.flatnonzero(rows),
            np.flatnonzero(_flags(self._m, 'IISLB')),
            np.flatnonzero(_flags(self._m, 'IISUB')),
        )

    def forget(self) -> None:
        """``Model.reset``: the solution and the basis go; the model and its parameters stay."""
        self._m.reset()

    def close(self) -> None:
        """Release the model and the licence its environment holds."""
        self._release()
        self._m = self._env = None


def _released(m: Any, environment: Any) -> None:
    """Dispose the model, then its environment, which Gurobi keeps alive while a model on it lives."""
    m.dispose()
    environment.dispose()


def _built(tables: SinkTables, solver_options: Mapping[str, Any] | None) -> tuple[Any, Any]:
    """The model and the environment to release.

    Options go on the environment, since a licence parameter such as
    ``WLSAccessID`` can only be set before an environment starts. ``OutputFlag``
    leads so a caller can put the log back.
    """
    gurobipy = _gurobipy()
    environment = gurobipy.Env(params={'OutputFlag': 0, **dict(solver_options or {})})
    m = None
    try:
        m = _loaded(tables, environment, gurobipy)
        _completed(m, tables, gurobipy)
        return m, environment
    except BaseException:
        if m is not None:
            m.dispose()
        environment.dispose()
        raise


def _loaded(tables: SinkTables, environment: Any, gurobipy: Any) -> Any:
    """Columns, linear rows and the objective in one ``loadModel`` call.

    ``loadModel`` reads the matrix by column, so the linear rows' CSR is
    transposed here. Its ``qobj_coo`` takes each pair's coefficient whole, as
    [`quad`][specsolve._sinks.tables.SinkTables.quad] holds it. The
    senses go in as bytes, which ``loadModel`` would otherwise convert one
    character at a time.
    """
    import numpy as np
    import scipy.sparse

    cols = tables.dense_columns(gurobipy.GRB.INFINITY)
    rows = tables.dense_rows(gurobipy.GRB.INFINITY)
    (linear,) = tables.row_chunks(None)
    coefficients = linear.coefficients
    matrix = scipy.sparse.csr_matrix(
        (
            coefficients[InternalColumn.COEFFICIENT].to_numpy(),
            coefficients[InternalColumn.COL].to_numpy(),
            np.append(linear.starts, coefficients.height),
        ),
        shape=(linear.height, tables.column_count),
    ).tocsc()
    quad = tables.quad
    m = gurobipy.loadModel(
        env=environment,
        numvars=tables.column_count,
        numconstrs=linear.height,
        modelsense=gurobipy.GRB.MAXIMIZE if tables.objective_sense == 'maximize' else gurobipy.GRB.MINIMIZE,
        objcon=tables.objective_constant,
        obj=cols.cost,
        lb=cols.lb,
        ub=cols.ub,
        vtype=np.where(cols.integral, 'I', 'C') if cols.integral.any() else None,
        constr_csc=(matrix.data, matrix.indices, matrix.indptr),
        sense=_spelled(gurobipy).astype('S1')[rows.sense[: linear.height]],
        rhs=rows.constant[: linear.height],
        qobj_coo=(
            quad[InternalColumn.COEFFICIENT].to_numpy(),
            (quad[InternalColumn.SMALLER_COL].to_numpy(), quad[InternalColumn.LARGER_COL].to_numpy()),
        ),
    )
    m.update()
    return m


def _completed(m: Any, tables: SinkTables, gurobipy: Any) -> None:
    """What ``loadModel`` cannot take: the SOS and the quadratic rows, over the model's own ``Var`` list."""
    if not tables.sos.height and not tables.qmatrix.height:
        return
    columns = m.getVars()
    _add_sets(m, columns, tables, gurobipy)
    _add_quadratic_rows(m, columns, tables, tables.dense_rows(gurobipy.GRB.INFINITY), _spelled(gurobipy))
    m.update()


def _add_quadratic_rows(m: Any, columns: list[Any], tables: SinkTables, rows: RowVectors, spelling: Any) -> None:
    """Every quadratic constraint, one ``addMQConstr`` call each, over only the columns it holds.

    A row takes its quadratic coefficients unhalved, as [`_set_quadratic`][] does,
    and its linear coefficients from the matrix at the same row index. A matrix or
    vector as wide as the model would cost each row time in the column count.
    """
    import numpy as np
    import scipy.sparse

    for row, pairs in tables.quadratic_rows():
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
            spelling[rows.sense[row]],
            float(rows.constant[row]),
            on,
            on,
            linear or None,
        )


def _set_quadratic(m: Any, tables: SinkTables, cost: Any) -> None:
    r"""The objective's quadratic part, as the matrix Gurobi reads.

    ``setMObjective`` takes :math:`Q` in :math:`x^\top Q x` unhalved, so
    [`quad`][specsolve._sinks.tables.SinkTables.quad] goes in as it
    stands. It sets the whole objective, so *cost* is passed again.
    """
    import scipy.sparse

    pairs = scipy.sparse.csr_matrix(
        (
            tables.quad[InternalColumn.COEFFICIENT].to_numpy(),
            (tables.quad[InternalColumn.SMALLER_COL].to_numpy(), tables.quad[InternalColumn.LARGER_COL].to_numpy()),
        ),
        shape=(tables.column_count, tables.column_count),
    )
    m.setMObjective(pairs, cost, tables.objective_constant)


def _add_sets(m: Any, columns: list[Any], tables: SinkTables, gurobipy: Any) -> None:
    """Every special-ordered set, one ``addSOS`` call each."""
    order = {1: gurobipy.GRB.SOS_TYPE1, 2: gurobipy.GRB.SOS_TYPE2}
    for set_type, cols, weights in tables.sets():
        m.addSOS(order[set_type], [columns[at] for at in cols], weights.to_list())


#: Each comparison's ``GRB`` attribute name, since ``gurobipy`` is imported lazily.
_GUROBI_SENSE = {'<=': 'LESS_EQUAL', '>=': 'GREATER_EQUAL', '==': 'EQUAL'}


def _spelled(gurobipy: Any) -> Any:
    """The sense codes as the characters ``addMConstr`` wants, by code."""
    return spelled_senses({sense: getattr(gurobipy.GRB, name) for sense, name in _GUROBI_SENSE.items()})


def _gurobipy() -> Any:
    """The optional dependency — scipy guarded with it — or [`Gurobi.unavailable_message`][]."""
    return Gurobi.imported()


def _status_of(m: Any) -> SolveStatus:
    """What the solve concluded, with ``SolCount`` deciding whether a primal exists."""
    code = int(m.Status)
    return SolveStatus(
        termination_condition=_CONDITION_OF_GUROBI_STATUS.get(code, 'unknown'),
        solver_wording=_wording(code),
        has_primal=m.SolCount > 0,
    )


def _wording(code: int) -> str:
    """Gurobi's own name for a status code, read off ``GRB.Status`` so an unlisted one is named too."""
    gurobipy = _gurobipy()
    names = {getattr(gurobipy.GRB.Status, name): name for name in dir(gurobipy.GRB.Status) if not name.startswith('_')}
    return names.get(code, str(code))


def _flags(m: Any, attribute: str) -> Any:
    """One per-element attribute over every element of its kind, as booleans."""
    import numpy as np

    return np.asarray(m.getAttr(attribute), dtype=bool)


def _searched(m: Any) -> bool:
    """Whether the last solve ran Gurobi's branch-and-bound, which only then leaves ``MIPGap`` to read.

    Not ``IsMIP``: gurobipy 13.0.3 sets it on a continuous model that is not
    convex, and 14.0.0 leaves it at 0 there.
    """
    try:
        m.getAttr('MIPGap')
    except AttributeError:
        return False
    return True


def _floats(m: Any, attribute: str) -> Any:
    """One per-element attribute over every element of its kind, as floats."""
    import numpy as np

    return np.asarray(m.getAttr(attribute), dtype=np.float64)
