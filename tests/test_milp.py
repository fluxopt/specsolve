"""A unit-commitment MILP through both lanes, and the integrality a sink is handed for it.

The bounds of an integer variable are in ``frozen/milp.yaml``.
"""

from __future__ import annotations

import numpy as np
import pytest

from tests.differential import differential
from tests.models import COMMITMENT_YAML, commitment_inputs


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
