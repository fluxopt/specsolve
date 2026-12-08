"""What an objective hands a sink: nothing at all, or a quadratic form, written, pushed or reloaded.

What an objective sums, a feasibility problem that cannot be met, the optima both lanes and the LP file reach for a
quadratic, and its refusals are in ``frozen/objective.yaml`` and ``frozen/quadratic_objective.yaml``.
"""

from __future__ import annotations

from pathlib import Path

import polars as pl
import pytest

import specsolve as sps
from tests.models import QUADRATIC_COST, quadratic_objective_spec
from tests.oracle import specsolve_linopy

FEASIBILITY = Path(__file__).parent / 'frozen' / 'models' / 'objective_feasibility.yaml'


class TestAModelWithNoObjective:
    def test_a_model_with_no_objective_is_a_feasibility_problem(self, tmp_path):
        """Both lanes build it, and the answer is a point, not an optimum, at the zero the sink was handed (#845)."""
        sources = {'g': ['wind', 'gas'], 'cap': {'wind': 40.0, 'gas': 100.0}, 'need': 90.0}
        linopy_lane = specsolve_linopy.build(FEASIBILITY, sources)
        assert 'meet' in linopy_lane.constraints, 'the linopy lane built the same file'
        with sps.solve(FEASIBILITY, sources) as result:
            assert result.is_ok, 'the constraints can be met, so this is not a failed solve'
            assert result.objective == 0.0, 'nothing was optimised, so the objective is the zero it was given'
            served = result.primal('x')['value'].sum()
            assert served == pytest.approx(90.0), 'the constraint is the whole model, so it binds'
        lp = sps.write(FEASIBILITY, sources, tmp_path / 'feasibility.lp')
        assert 'obj:\n\ns.t.' in lp.read_text(), 'the objective section is written, and is empty'


class TestTheQuadraticFormTheEngineHandsOver:
    """One coefficient per unordered pair, summed, sorted, and never a zero."""

    @pytest.mark.parametrize(
        ('objective', 'terms'),
        [
            pytest.param('sum(p * p + p * q * weight, over=g)', ['+2.0 x0 ^ 2', '+2.0 x0 * x2'], id='convex'),
            pytest.param('-sum(p * p, over=g)', ['-2.0 x0 ^ 2'], id='nonconvex-the-writer-has-no-opinion'),
        ],
    )
    def test_the_lp_section_doubles_every_coefficient(self, tmp_path, objective, terms):
        """The format divides the section by two, so a square and a cross term double alike, spelled ^ 2 not x0 * x0."""
        path = tmp_path / 'model.lp'
        sps.write(quadratic_objective_spec(objective), QUADRATIC_COST.sources, path)
        section = path.read_text().split('+ [')[1].split('] / 2')[0]
        assert [term for term in terms if term not in section] == [], 'every term doubles, unlike its Hessian'

    @pytest.mark.parametrize(
        ('weights', 'objective', 'instances'),
        [
            pytest.param([0.0, 3.0], 0.0, 2, id='a-pair-that-vanished-reloads-the-solver'),
            pytest.param([4.0, 12.0], 48.0, 1, id='a-moved-coefficient-is-pushed-at-four-times-the-curvature'),
        ],
    )
    def test_the_hessian_pattern_is_structure_and_its_values_are_not(self, weights, objective, instances):
        """Zeroing a weight drops its pair, a model to load again; a weight that moved is pushed to the loaded one."""
        tight = {**QUADRATIC_COST.sources, 'need': pl.DataFrame({'value': [24.0]})}
        moved = {**tight, 'weight': pl.DataFrame({'g': ['a', 'b'], 'value': weights})}
        with sps.build(quadratic_objective_spec('sum(p * p * weight, over=g)'), tight) as model:
            assert model.solve().objective == pytest.approx(12.0), 'p is 3 at a and 1 at b, so 9 + 3'
            model.update(moved)
            assert model.solve().objective == pytest.approx(objective), 'the answer moves with the weights'
            assert model.metrics().solver_instances == instances, 'only a pattern that moved loads the solver again'
            assert model.metrics().solves == 2
