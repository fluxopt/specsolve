"""A quadratic objective: the optimum both lanes and the LP file reach, and what the engine hands a sink."""

from __future__ import annotations

import polars as pl
import pytest

import specsolve as sps
from specsolve.errors import SpecsolveError
from tests.helpers import in_coordinate_order, spec_mapping
from tests.models import QUADRATIC_COST, quadratic_objective_spec

#: A product through a shift: each p times its neighbour along a wrapped `t`, beside its square.
SHAPED = spec_mapping("""
dimensions:
  g: {dtype: str}
  t: {dtype: int, ordered: true}
parameters:
  need: {dims: []}
variables:
  p: {dims: [g, t], bounds: {lower: 0, upper: 10}}
  q: {dims: [g, t], bounds: {lower: 0, upper: 10}}
constraints:
  meet: {dims: [], expression: 'sum(sum(p, over=g), over=t) >= need'}
objective:
  sense: minimize
  expression: >-
    sum(sum(p * shift(p, along=t, offset=1, edge='wrap'), over=g), over=t)
    + sum(sum(p * p, over=g), over=t)
""")


class TestContract:
    class TestTheOptimumBothLanesAndTheLpFileReach:
        @pytest.mark.parametrize(
            ('expression', 'objective'),
            [
                pytest.param('sum(p * p, over=g)', 0.0, id='a-square'),
                pytest.param('sum(p * p + p * q + q * q, over=g)', 6.0, id='a-cross-term'),
                pytest.param('sum(p * p * weight, over=g)', 0.0, id='a-square-with-a-parameter-coefficient'),
                pytest.param('sum(p * p + q * q - p * q, over=g)', 2.0, id='a-form-with-both'),
                pytest.param('sum(p * p, over=g) + sum(q * weight, over=g)', 3.5, id='quadratic-plus-affine'),
                pytest.param('sum(p * (p + weight), over=g)', 0.0, id='a-factor-carrying-a-constant-part'),
                pytest.param('sum((p + weight) * p, over=g)', 0.0, id='the-same-factors-the-other-way-round'),
            ],
        )
        def test_both_lanes_and_the_lp_file_reach_one_optimum(self, expression, objective):
            """A Hessian coefficient that doubled, an LP one that did not, a pair counted twice; each solves and moves the optimum."""
            from tests.differential import differential

            with differential(quadratic_objective_spec(expression), QUADRATIC_COST.sources, lp=True) as run:
                assert run.result.objective == pytest.approx(objective, rel=1e-6, abs=1e-9), (
                    'the optimum both lanes and the written file agree on'
                )

        def test_a_square_spreads_where_a_linear_cost_would_fill_the_cheapest_first(self):
            """Past what the free q carries (0, the a-square case above) a square splits the remaining 4 evenly; a linear cost fills one column."""
            sources = QUADRATIC_COST.sources | {'need': pl.DataFrame({'value': [24.0]})}
            with sps.solve(QUADRATIC_COST.spec, sources) as result:
                assert result.objective == pytest.approx(8.0, rel=1e-6, abs=1e-9), 'two squares of 2'
                assert in_coordinate_order(result.primal('p')) == pytest.approx([2.0, 2.0], rel=1e-6, abs=1e-9), (
                    'the 4 past what q carries, split evenly'
                )

    class TestWhatTheSinksDoWithIt:
        """What a solver refuses, and what it is pushed."""

        def test_a_quadratic_objective_beside_integrality_is_refused_before_the_load(self):
            """Both halves are read off the built model, so this is a refusal before the load rather than a surprise at the run."""
            integral = {
                **QUADRATIC_COST.spec['variables'],
                'p': {'dims': ['g'], 'bounds': {'lower': 0, 'upper': 10}, 'domain': 'integer'},
            }
            with pytest.raises(SpecsolveError, match='separately and refuses them together'):
                sps.solve({**QUADRATIC_COST.spec, 'variables': integral}, QUADRATIC_COST.sources).close()

        def test_a_nonconvex_objective_is_refused_at_the_solve(self):
            """HiGHS finds the curvature at the run, and its error code must not reach the caller."""
            with pytest.raises(SpecsolveError, match='not positive semidefinite'):
                sps.solve(quadratic_objective_spec('-sum(p * p, over=g)'), QUADRATIC_COST.sources).close()

        def test_a_nonconvex_objective_is_refused_at_the_solve_and_still_writes(self, tmp_path):
            """HiGHS finds the curvature at the run; its error code must not reach the caller, and the file still writes."""
            concave = quadratic_objective_spec('-sum(p * p, over=g)')

            with (
                pytest.raises(SpecsolveError, match='not positive semidefinite'),
                sps.build(concave, QUADRATIC_COST.sources) as model,
            ):
                model.solve()

            path = tmp_path / 'nonconvex.lp'
            sps.write(concave, QUADRATIC_COST.sources, path)
            assert '-2.0 x0 ^ 2' in path.read_text(), 'the writer has no opinion about curvature'


class TestEdgeCases:
    class TestTheFormTheEngineHandsOver:
        """One coefficient per unordered pair, summed, sorted, and never a zero."""

        def test_the_lp_section_doubles_every_coefficient(self, tmp_path):
            """The format divides the section by two and a consistent doubling survives a round trip, so the text is read."""
            path = tmp_path / 'model.lp'
            sps.write(quadratic_objective_spec('sum(p * p + p * q * weight, over=g)'), QUADRATIC_COST.sources, path)
            section = path.read_text().split('+ [')[1].split('] / 2')[0]
            assert '+2.0 x0 ^ 2' in section, 'a squared column doubles, and is spelled ^ 2 rather than x0 * x0'
            assert '+2.0 x0 * x2' in section, 'so does a cross term — uniformly, unlike the Hessian it is written from'

        @pytest.mark.parametrize(
            ('expression', 'objective'),
            [
                pytest.param('sum(p * (p + weight), over=g)', 6.0, id='a-constant-part-on-the-right'),
                pytest.param('sum((p + weight) * (q + weight), over=g)', 20.0, id='a-constant-part-on-both-sides'),
                pytest.param('sum((p + weight) * p, over=g)', 6.0, id='a-constant-part-on-the-left'),
            ],
        )
        def test_a_product_keeps_both_of_its_linear_cross_terms(self, expression, objective):
            """At the floor p = q = 1 with weight (1, 3), p(p + weight) sums to 2 + 4 and (p + weight)(q + weight) to 4 + 16, which needs both mixed products; a build that drops one still solves."""
            floored = {
                'p': {'dims': ['g'], 'bounds': {'lower': 1, 'upper': 10}},
                'q': {'dims': ['g'], 'bounds': {'lower': 1, 'upper': 10}},
            }
            with sps.solve(quadratic_objective_spec(expression, variables=floored), QUADRATIC_COST.sources) as result:
                assert result.objective == pytest.approx(objective, rel=1e-6, abs=1e-9), (
                    'every term the product multiplies out to, at the floor'
                )

    class TestAbsenceShapeOperatorsAndTheDegreeCeiling:
        """A quadratic term is absent, moved and reloaded by the rules every other term follows."""

        def test_a_shape_operator_moves_a_quadratic_term_like_any_other(self):
            """A `shift` over a product puts two labels through the remap a linear term goes through, and the lanes still agree."""
            from tests.differential import differential

            sources = {'g': ['a', 'b'], 't': [0, 1, 2], 'need': pl.DataFrame({'value': [4.0]})}
            with differential(SHAPED, sources, lp=True) as run:
                assert run.result.objective == pytest.approx(5.333333333333333, rel=1e-6, abs=1e-9), (
                    'the optimum both lanes and the written file agree on'
                )

        def test_a_pattern_that_moves_reloads_the_solver_rather_than_pushing(self):
            """Zeroing a weight drops its pair, which is a different Hessian pattern and so a model to load again."""
            tight = {**QUADRATIC_COST.sources, 'need': pl.DataFrame({'value': [24.0]})}
            zeroed = {**tight, 'weight': pl.DataFrame({'g': ['a', 'b'], 'value': [0.0, 3.0]})}
            with sps.build(quadratic_objective_spec('sum(p * p * weight, over=g)'), tight) as model:
                model.solve()
                model.update(zeroed)
                model.solve()
                assert model.metrics().solver_instances == 2, 'a pair that vanished is a model to load again'

    class TestWhatTheSinksDoWithIt:
        """What a solver refuses, and what it is pushed."""

        def test_a_moved_quadratic_coefficient_is_pushed_rather_than_reloaded(self):
            """The pattern is structure and the values are not: the answer moves and the solver is loaded once."""
            heavier = {**QUADRATIC_COST.sources, 'weight': pl.DataFrame({'g': ['a', 'b'], 'value': [4.0, 12.0]})}
            tight = {**QUADRATIC_COST.sources, 'need': pl.DataFrame({'value': [24.0]})}
            tighter = {**heavier, 'need': pl.DataFrame({'value': [24.0]})}

            with sps.build(quadratic_objective_spec('sum(p * p * weight, over=g)'), tight) as model:
                first = model.solve().objective
                model.update(tighter)
                second = model.solve().objective
                assert second == pytest.approx(4 * first), 'four times the curvature at the same optimum'
                assert model.metrics().solver_instances == 1, (
                    'a coefficient that moved must not reload the solver — only the Hessian pattern is '
                    'structure, and this one did not move'
                )
                assert model.metrics().solves == 2
