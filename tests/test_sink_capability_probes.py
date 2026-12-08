"""The sink-capability table in `docs/reference/api.md`, executed against HiGHS and Gurobi at their own API.

A failure here is a capability that moved in another library; the descriptors it backs are checked in
`tests/internals/sinks/test_sinks.py`.
"""

from __future__ import annotations

from typing import Any

import highspy
import numpy as np
import pytest

TABLE = 'the sink-capability table in docs/reference/api.md'


def _read(tmp_path: Any, objective: str, row: str = 'c0: +1 x0 +1 x1 >= 2', extra: str = '') -> tuple[Any, Any]:
    """A silent HiGHS and the status of its read of an LP file over ``0 <= x0, x1 <= 10``."""
    path = tmp_path / 'model.lp'
    path.write_text(f'min\nobj: {objective}\ns.t.\n{row}\nbounds\n0 <= x0 <= 10\n0 <= x1 <= 10\n{extra}end\n')
    h = highspy.Highs()
    h.setOptionValue('output_flag', False)
    return h, h.readModel(str(path))


class TestWhatTheLibrariesTake:
    @pytest.mark.parametrize(
        ('curvatures', 'integral', 'status', 'objective'),
        [
            pytest.param([2.0], False, 'kOk', 2.0, id='a-convex-hessian'),
            pytest.param([-2.0], False, 'kError', None, id='a-nonconvex-hessian-is-refused'),
            pytest.param([2.0], True, 'kError', None, id='a-hessian-beside-integrality-is-refused'),
            pytest.param([2.0, 8.0], False, 'kOk', 8.0, id='a-second-hessian-replaces-the-first'),
        ],
    )
    def test_highs_runs_or_refuses_a_hessian(self, curvatures, integral, status, objective, tmp_path):
        """Minimise ``x·Q·x / 2`` over ``x0 + x1 >= 2``; HiGHS has no quadratic-constraint concept at all."""
        h, read = _read(tmp_path, '+0 x0 +0 x1', extra='general\nx0 x1\n' if integral else '')
        assert read == highspy.HighsStatus.kOk
        for curvature in curvatures:
            triangular = int(highspy.HessianFormat.kTriangular)
            passed = h.passHessian(2, 2, triangular, np.array([0, 1, 2]), np.array([0, 1]), np.array([curvature] * 2))
            assert passed == highspy.HighsStatus.kOk, 'passHessian accepts what it is handed; a refusal comes at run()'
            ran = h.run()
        assert ran == getattr(highspy.HighsStatus, status), f'{TABLE} says HiGHS gives {status} here'
        assert (h.getNumCol(), h.getNumRow()) == (2, 1), 'a passHessian must not disturb the loaded LP'
        if objective is not None:
            assert h.getObjectiveValue() == pytest.approx(objective), 'a second Hessian replaces the first'
        named = [name for name in dir(highspy.Highs) if 'quad' in name.lower() or 'qconstr' in name.lower()]
        assert named == [], f'{TABLE} says HiGHS has no quadratic-constraint concept, and {named} contradicts it'

    @pytest.mark.parametrize(
        ('objective', 'row', 'sos', 'status'),
        [
            pytest.param('+ [ 2 x0 ^ 2 + 2 x1 ^ 2 ] / 2', 'c0: +1 x0 +1 x1 >= 2', '', 'kOk', id='quadratic-objective'),
            pytest.param('+1 x0 +1 x1', 'c0: +1 x0 +1 x1 >= 1', 'sos\ns0: S1 :: x0:1 x1:2\n', 'kError', id='sos'),
            pytest.param('+1 x0 +1 x1', 'qc0: [ +1 x0 * x1 ] >= 4', '', 'kError', id='quadratic-constraint'),
        ],
    )
    def test_the_highs_lp_reader_takes_back_only_a_quadratic_objective(self, objective, row, sos, status, tmp_path):
        """The differential oracle re-solves a written LP, so a section HiGHS cannot parse is one nothing checks."""
        h, read = _read(tmp_path, objective, row, sos)
        assert read == getattr(highspy.HighsStatus, status), f'{TABLE} says the reader gives {status}'
        if status == 'kOk':
            assert h.run() == highspy.HighsStatus.kOk
            assert h.getObjectiveValue() == pytest.approx(2.0), 'read back, it is the model passHessian loads'

    @pytest.mark.parametrize(
        ('square', 'integral', 'product', 'rhs', 'objective'),
        [
            pytest.param(1.0, False, False, 2.0, 2.0, id='a-convex-quadratic-objective'),
            pytest.param(-1.0, False, False, 2.0, -200.0, id='a-nonconvex-one-at-default-parameters'),
            pytest.param(1.0, True, False, 3.0, 5.0, id='one-beside-integrality'),
            pytest.param(0.0, False, True, 4.0, 4.0, id='a-quadratic-constraint'),
            pytest.param(1.0, False, True, 4.0, 8.0, id='a-quadratic-constraint-beside-a-quadratic-objective'),
        ],
    )
    def test_gurobi_solves_each_through_its_bulk_methods(self, square, integral, product, rhs, objective):
        """Through `setMObjective` and `addMQConstr`, the bulk methods this package calls, at default parameters."""
        gurobipy = pytest.importorskip('gurobipy', reason='the gurobi sink needs the [gurobi] extra')
        with gurobipy.Env(params={'OutputFlag': 0}) as env, gurobipy.Model(env=env) as m:
            x = m.addMVar(2, lb=0, ub=10, vtype=gurobipy.GRB.INTEGER if integral else gurobipy.GRB.CONTINUOUS)
            if product:
                m.addMQConstr(np.array([[0.0, 1.0], [0.0, 0.0]]), None, gurobipy.GRB.GREATER_EQUAL, rhs, x, x)
            else:
                m.addMConstr(np.array([[1.0, 1.0]]), x, gurobipy.GRB.GREATER_EQUAL, np.array([rhs]))
            m.setMObjective(
                square * np.eye(2), np.ones(2) if square == 0 else None, 0.0, x, x, sense=gurobipy.GRB.MINIMIZE
            )
            m.optimize()
            assert m.Status == gurobipy.GRB.OPTIMAL, f'{TABLE} says Gurobi solves this natively, got status {m.Status}'
            assert m.ObjVal == pytest.approx(objective, rel=1e-3), 'a spatial or MIP solve stops on MIPGap, so 1e-3'
