"""The sink-capability table in `docs/reference/api.md`, executed against HiGHS and Gurobi at their own API.

A failure here is a capability that moved in another library; the descriptors it backs are checked in
`tests/internals/sinks/test_sinks.py`.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import highspy
import numpy as np
import pytest

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

TABLE = 'the sink-capability table in docs/reference/api.md'

#: Minimise ``x0² + x1²`` subject to ``x0 + x1 >= 2``: ``x = (1, 1)``, objective 2.
CONVEX_OPTIMUM = 2.0


def _read(tmp_path: Any, objective: str, row: str = 'c0: +1 x0 +1 x1 >= 2', extra: str = '') -> tuple[Any, Any]:
    """A silent HiGHS and the status of its read of an LP file over ``0 <= x0, x1 <= 10``."""
    path = tmp_path / 'model.lp'
    path.write_text(f'min\nobj: {objective}\ns.t.\n{row}\nbounds\n0 <= x0 <= 10\n0 <= x1 <= 10\n{extra}end\n')
    h = highspy.Highs()
    h.setOptionValue('output_flag', False)
    return h, h.readModel(str(path))


def _highs_qp() -> Any:
    """A two-column QP: an LP, plus ``Q = 2 · I`` through the sink's own method."""
    h = highspy.Highs()
    h.setOptionValue('output_flag', False)
    lp = highspy.HighsLp()
    lp.num_col_ = 2
    lp.num_row_ = 1
    lp.col_cost_ = np.array([0.0, 0.0])
    lp.col_lower_ = np.array([0.0, 0.0])
    lp.col_upper_ = np.array([10.0, 10.0])
    lp.row_lower_ = np.array([2.0])
    lp.row_upper_ = np.array([h.getInfinity()])
    lp.a_matrix_.format_ = highspy.MatrixFormat.kRowwise
    lp.a_matrix_.start_ = np.array([0, 2])
    lp.a_matrix_.index_ = np.array([0, 1])
    lp.a_matrix_.value_ = np.array([1.0, 1.0])
    assert h.passModel(lp) == highspy.HighsStatus.kOk
    triangular = int(highspy.HessianFormat.kTriangular)
    assert h.passHessian(2, 2, triangular, np.array([0, 1, 2]), np.array([0, 1]), np.array([2.0, 2.0])) == (
        highspy.HighsStatus.kOk
    ), 'passHessian accepts what it is handed; a refusal comes at run(), not here'
    return h


@pytest.fixture
def model() -> Iterator[Callable[[], Any]]:
    """A silent, disposable Gurobi model — one environment per test, since each holds a licence."""
    gurobipy = pytest.importorskip('gurobipy', reason='the gurobi sink needs the [gurobi] extra')
    with gurobipy.Env(params={'OutputFlag': 0}) as env:
        made: list[Any] = []

        def build() -> Any:
            m = gurobipy.Model(env=env)
            made.append(m)
            return m

        yield build
        for m in made:
            m.dispose()


def _solved(m: Any) -> float:
    import gurobipy

    m.optimize()
    assert m.Status == gurobipy.GRB.OPTIMAL, f'expected an optimal solve, got status {m.Status}'
    return float(m.ObjVal)


class TestContract:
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
                passed = h.passHessian(
                    2, 2, triangular, np.array([0, 1, 2]), np.array([0, 1]), np.array([curvature] * 2)
                )
                assert passed == highspy.HighsStatus.kOk, (
                    'passHessian accepts what it is handed; a refusal comes at run()'
                )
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
                pytest.param(
                    '+ [ 2 x0 ^ 2 + 2 x1 ^ 2 ] / 2', 'c0: +1 x0 +1 x1 >= 2', '', 'kOk', id='quadratic-objective'
                ),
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
                assert m.Status == gurobipy.GRB.OPTIMAL, (
                    f'{TABLE} says Gurobi solves this natively, got status {m.Status}'
                )
                assert m.ObjVal == pytest.approx(objective, rel=1e-3), 'a spatial or MIP solve stops on MIPGap, so 1e-3'

    class TestTheSolver:
        def test_highs_solves_a_convex_quadratic_objective(self):
            h = _highs_qp()
            assert h.run() == highspy.HighsStatus.kOk, f'{TABLE} says HiGHS takes a convex Hessian through passHessian'
            assert h.getModelStatus() == highspy.HighsModelStatus.kOptimal
            assert h.getObjectiveValue() == pytest.approx(CONVEX_OPTIMUM), 'x = (1, 1) is the optimum'

    class TestWhatGurobiTakes:
        def test_gurobi_takes_a_convex_quadratic_objective(self, model):
            gurobipy = pytest.importorskip('gurobipy', reason='the gurobi sink needs the [gurobi] extra')
            m = model()
            x = m.addVars(2, lb=0, ub=10)
            m.addConstr(x[0] + x[1] >= 2)
            m.setObjective(x[0] * x[0] + x[1] * x[1], gurobipy.GRB.MINIMIZE)
            assert _solved(m) == pytest.approx(2.0), f'{TABLE} says a quadratic objective is native on Gurobi'
