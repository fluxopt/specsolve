"""The two quadratic models HiGHS refuses, which the gurobi sink takes."""

from __future__ import annotations

import pytest
from mathspec import override

import specsolve as sps
from specsolve._sinks import SOLVERS
from tests.models import QP

CONCAVE = {'objective': {'sense': 'minimize', 'expression': '-sum(p * p, over=g)'}}
INTEGRAL = {'variables': {'p': {'domain': 'integer'}}}


def _gurobi() -> None:
    if not SOLVERS['gurobi'].is_available():
        pytest.skip('gurobi is not installed')


class TestContract:
    class TestTheQuadraticModelsHighsRefuses:
        @pytest.mark.parametrize(
            ('patch', 'says'),
            [
                pytest.param(CONCAVE, 'not positive semidefinite', id='highs-refuses-a-concave-objective'),
                pytest.param(
                    INTEGRAL, 'separately and refuses them together', id='highs-refuses-a-square-beside-integrality'
                ),
            ],
        )
        def test_highs_refuses_the_two_quadratic_models_gurobi_takes(self, patch: dict, says: str) -> None:
            """HiGHS solves convex QPs only and takes a quadratic objective and integrality apart, so it refuses both."""
            with pytest.raises(sps.errors.SpecsolveError, match=says):
                sps.solve(override(QP.spec, [patch]), QP.sources)

        @pytest.mark.parametrize(
            ('patch', 'objective'),
            [
                pytest.param(CONCAVE, -200.0, id='gurobi-solves-a-concave-objective'),
                pytest.param(INTEGRAL, 250.0, id='gurobi-solves-a-square-beside-integrality'),
            ],
        )
        def test_gurobi_takes_the_two_quadratic_models_highs_refuses(self, patch: dict, objective: float) -> None:
            """The concave objective is driven to the bound on both columns, and the integral pair reaches the relaxation's optimum."""
            _gurobi()
            with sps.solve(override(QP.spec, [patch]), QP.sources, solver_name='gurobi') as result:
                assert result.status == 'ok'
                assert result.objective == pytest.approx(objective, rel=1e-6, abs=1e-9), (
                    'to the 1e-6 a spatial branch-and-bound or a MIQP closes its gap to'
                )


class TestEdgeCases:
    class TestTheQuadraticModelsHighsRefuses:
        def test_the_relaxation_on_gurobi_reaches_the_integral_optimum(self) -> None:
            """The relaxation of the integral pair reaches the same 250, so the integral optimum is integral here."""
            _gurobi()
            with sps.solve(QP.spec, QP.sources, solver_name='gurobi') as result:
                assert result.objective == pytest.approx(250.0, rel=1e-9, abs=1e-9), 'the optimum of the integral pair'
