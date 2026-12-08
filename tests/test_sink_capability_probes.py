"""The sink-capability table in `docs/about/benchmarks.md`, executed against HiGHS and Gurobi at their own API.

Every probe is a claim about another library, so a failure here is a capability that moved, not a regression.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import highspy
import numpy as np
import pytest

from specsolve._sinks import SOLVERS, WRITERS
from specsolve._sinks.capabilities import ALL_CAPABILITIES

if TYPE_CHECKING:
    from collections.abc import Iterator

TABLE = 'docs/about/benchmarks.md, "Sink capabilities"'

#: Minimise ``x0² + x1²`` subject to ``x0 + x1 >= 2``: ``x = (1, 1)``, objective 2.
CONVEX_OPTIMUM = 2.0


def _highs_qp(curvature: float, *, integral: bool) -> Any:
    """A two-column QP: an LP, plus ``Q = curvature · I`` through the sink's own method."""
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
    if integral:
        lp.integrality_ = [highspy.HighsVarType.kInteger, highspy.HighsVarType.kInteger]
    assert h.passModel(lp) == highspy.HighsStatus.kOk
    return h


def _pass_hessian(h: Any, curvature: float) -> None:
    passed = h.passHessian(
        2, 2, int(highspy.HessianFormat.kTriangular), np.array([0, 1, 2]), np.array([0, 1]), np.array([curvature] * 2)
    )
    assert passed == highspy.HighsStatus.kOk, 'passHessian accepts what it is handed; a refusal comes at run()'


@pytest.fixture
def gurobi_env() -> Iterator[Any]:
    """A silent environment per test, since each holds a licence; skips without gurobipy."""
    gurobipy = pytest.importorskip('gurobipy', reason='the gurobi sink needs the [gurobi] extra')
    with gurobipy.Env(params={'OutputFlag': 0}) as env:
        yield env


class TestWhatTheLibrariesTake:
    @pytest.mark.parametrize(
        ('curvatures', 'integral', 'status', 'objective'),
        [
            pytest.param([2.0], False, 'kOk', CONVEX_OPTIMUM, id='a-convex-hessian'),
            pytest.param([-2.0], False, 'kError', None, id='a-nonconvex-hessian-is-refused'),
            pytest.param([2.0], True, 'kError', None, id='a-hessian-beside-integrality-is-refused'),
            pytest.param([2.0, 8.0], False, 'kOk', 4.0 * CONVEX_OPTIMUM, id='a-second-hessian-replaces-the-first'),
        ],
    )
    def test_highs_runs_or_refuses_a_hessian(self, curvatures, integral, status, objective):
        """A refused pair is what a flat feature set cannot express, a second Hessian replaces, and no row is quadratic."""
        h = _highs_qp(curvatures[0], integral=integral)
        for curvature in curvatures:
            _pass_hessian(h, curvature)
            ran = h.run()
        assert ran == getattr(highspy.HighsStatus, status), f'{TABLE} says HiGHS gives {status} here'
        assert (h.getNumCol(), h.getNumRow()) == (2, 1), 'a passHessian must not disturb the loaded LP'
        if objective is not None:
            assert h.getModelStatus() == highspy.HighsModelStatus.kOptimal
            assert h.getObjectiveValue() == pytest.approx(objective), 'replaced, so 4x the curvature at the optimum'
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
        path = tmp_path / 'model.lp'
        path.write_text(f'min\nobj: {objective}\ns.t.\n{row}\nbounds\n0 <= x0 <= 10\n0 <= x1 <= 10\n{sos}end\n')
        h = highspy.Highs()
        h.setOptionValue('output_flag', False)
        assert h.readModel(str(path)) == getattr(highspy.HighsStatus, status), f'{TABLE} says the reader gives {status}'
        if status == 'kOk':
            assert h.run() == highspy.HighsStatus.kOk
            assert h.getObjectiveValue() == pytest.approx(CONVEX_OPTIMUM), (
                'read back, it is the model passHessian loads'
            )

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
    def test_gurobi_solves_each_through_its_bulk_methods(self, gurobi_env, square, integral, product, rhs, objective):
        """Through `setMObjective` and `addMQConstr`, the bulk methods this package calls, at default parameters."""
        import gurobipy

        m = gurobipy.Model(env=gurobi_env)
        x = m.addMVar(2, lb=0, ub=10, vtype=gurobipy.GRB.INTEGER if integral else gurobipy.GRB.CONTINUOUS)
        if product:
            m.addMQConstr(np.array([[0.0, 1.0], [0.0, 0.0]]), None, gurobipy.GRB.GREATER_EQUAL, rhs, x, x)
        else:
            m.addMConstr(np.array([[1.0, 1.0]]), x, gurobipy.GRB.GREATER_EQUAL, np.array([rhs]))
        linear = np.ones(2) if square == 0 else None
        m.setMObjective(square * np.eye(2), linear, 0.0, x, x, sense=gurobipy.GRB.MINIMIZE)
        m.optimize()
        assert m.Status == gurobipy.GRB.OPTIMAL, f'{TABLE} says Gurobi solves this natively, got status {m.Status}'
        assert m.ObjVal == pytest.approx(objective, rel=1e-3), 'a spatial or MIP solve stops on MIPGap, so 1e-3'
        m.dispose()


class TestWhatEachSinkDeclares:
    @pytest.mark.parametrize(
        ('sink', 'supports', 'excludes'),
        [
            pytest.param(
                'highs',
                {'integrality', 'quadratic_objective'},
                (frozenset({'quadratic_objective', 'integrality'}),),
                id='highs-as-probed',
            ),
            pytest.param('gurobi', set(ALL_CAPABILITIES), (), id='gurobi-as-probed'),
            pytest.param('.lp', set(ALL_CAPABILITIES), (), id='the-lp-writer-writes-every-section'),
        ],
    )
    def test_the_shipped_descriptor_says_what_the_probes_measured(self, sink, supports, excludes):
        """What each sink can ingest as shipped; the LP writer's is the writer's, not what HiGHS reads back."""
        capabilities = {**SOLVERS, **WRITERS}[sink].capabilities
        assert capabilities.supports == supports, f'{sink} takes exactly {sorted(supports)}'
        assert capabilities.excludes == excludes, f'{sink} refuses exactly the combinations {excludes}'
