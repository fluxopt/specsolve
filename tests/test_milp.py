"""A unit-commitment MILP through both lanes, the integrality a sink is handed for it, and an integer's bounds."""

from __future__ import annotations

import numpy as np
import pytest

from tests.differential import differential
from tests.helpers import named_spec
from tests.models import COMMITMENT_YAML, commitment_inputs

#: An integer `x` bounded by two scalar parameters under a fractional cap, patched onto `over_g`.
ONE_INTEGER = {
    'parameters': {'lo': {'dims': []}, 'hi': {'dims': []}},
    'variables': {'x': {'dims': ['g'], 'bounds': {'lower': 'lo', 'upper': 'hi'}, 'domain': 'integer'}},
    'constraints': {'c': {'dims': ['g'], 'expression': 'x <= 1.5'}},
}


class TestContract:
    class TestAUnitCommitmentOnBothLanes:
        def test_commitment_milp_agrees_and_stays_integral(self):
            """Both lanes agree, the binaries are integral, and the LP file says so."""
            data = commitment_inputs()

            with differential(COMMITMENT_YAML, data, lp=True) as run:
                assert float(run.model.solution['u'].sum()) < run.model.solution['u'].size, (
                    'u is not all-1 at the optimum, so commitment actually binds'
                )

                u = run.result.to_pandas('u')['value'].to_numpy()
                assert np.allclose(u, np.round(u), atol=1e-6), 'a binary variable takes an integral value'
                assert set(np.round(u)) <= {0.0, 1.0}, 'and that value is 0 or 1'

                assert 'binary' in run.lp.read_text(), 'the LP file carries integrality, not just bounds'


class TestEdgeCases:
    class TestAUnitCommitmentOnBothLanes:
        def test_highs_numbers_a_continuous_column_zero_and_an_integer_one(self):
            """The boolean integrality vector widens to HiGHS's variable types only while these two members keep 0 and 1."""
            highspy = pytest.importorskip('highspy')
            assert int(highspy.HighsVarType.kContinuous) == 0, 'a continuous column is what a False widens to'
            assert int(highspy.HighsVarType.kInteger) == 1, 'an integer column is what a True widens to'

    class TestTheBoundsOfAnIntegerVariable:
        @pytest.mark.parametrize('written', ['in-the-data', 'in-the-spec'])
        @pytest.mark.parametrize(
            ('sense', 'lo', 'hi', 'objective'),
            [
                pytest.param('minimize', -0.5, 10.0, 0.0, id='a-fractional-lower-bound-rounds-up'),
                pytest.param('maximize', -10.0, 0.5, 0.0, id='a-fractional-upper-bound-rounds-down'),
                pytest.param(
                    'minimize', 1.0000000001, 10.0, 1.0, id='a-lower-bound-a-hair-above-a-whole-number-keeps-it'
                ),
            ],
        )
        def test_an_integer_variable_reads_its_bounds_as_whole_numbers(
            self, sense: str, lo: float, hi: float, objective: float, written: str
        ) -> None:
            """HiGHS answered a lower bound of -0.5 as optimal with no feasible values, and the linopy lane as -0.5 (#2048)."""
            bounds = {'lower': lo, 'upper': hi} if written == 'in-the-spec' else {}
            spec = named_spec(
                'over_g', ONE_INTEGER, {'objective': {'sense': sense}, 'variables': {'x': {'bounds': bounds}}}
            )
            with differential(spec, {'g': ['g3'], 'lo': lo, 'hi': hi}, lp=True) as run:
                assert run.result.objective == pytest.approx(objective, rel=1e-9, abs=1e-9), (
                    'the bounds of x are the whole numbers inside them'
                )
                fractional = {repr(bound) for bound in (lo, hi) if bound % 1}
                assert fractional.isdisjoint(run.lp.read_text().split()), 'a solver is given them as whole numbers'
