"""A quadratic objective in what the engine hands a sink: one coefficient a pair, sorted, pushed or reloaded.

The optima both lanes and the LP file reach, and the refusals, are in ``frozen/quadratic_objective.yaml``.
"""

from __future__ import annotations

import polars as pl
import pytest

import specsolve as sps
from specsolve.errors import SpecsolveError
from tests.models import QUADRATIC_COST, quadratic_objective_spec


class TestContract:
    class TestWhatTheSinksDoWithIt:
        """What a solver refuses, and what it is pushed."""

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

    class TestAbsenceShapeOperatorsAndTheDegreeCeiling:
        """A quadratic term is absent, moved and reloaded by the rules every other term follows."""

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
