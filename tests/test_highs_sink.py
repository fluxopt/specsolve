"""The ``highs`` sink holds a coefficient under HiGHS's default ``small_matrix_value`` of 1e-9 in the model it loads.

What a solve answers with one, and what it warns of under 1e-12, is in ``frozen/highs_sink.yaml``.
"""

from __future__ import annotations

import polars as pl
import pytest

import specsolve as sps
from specsolve._sinks.highs import Highs

ROW = {
    'parameters': {'a': {'dims': []}},
    'variables': {'x': {'dims': [], 'bounds': {'lower': 0}}},
    'constraints': {'c': {'dims': [], 'expression': 'a * x >= 0.001'}},
    'objective': {'sense': 'minimize', 'expression': 'x'},
}

SQUARE = {
    'parameters': {'a': {'dims': []}},
    'variables': {'x': {'dims': [], 'bounds': {'lower': 0, 'upper': 10}}},
    'objective': {'sense': 'minimize', 'expression': 'a * x * x - x'},
}


class TestTheCoefficientsHighsKeeps:
    @pytest.mark.parametrize(
        ('spec', 'held'),
        [
            pytest.param(ROW, lambda model: model.lp_.a_matrix_.value_, id='constraint'),
            pytest.param(SQUARE, lambda model: model.hessian_.value_, id='quadratic-objective'),
        ],
    )
    def test_highs_holds_a_coefficient_below_its_default(self, spec, held):
        """A square term is loaded as ``2a``, 1e-9, which the default cut drops too."""
        sources = {'a': pl.DataFrame({'value': [5e-10]})}
        with sps.build(spec, sources) as model, Highs(model._built.tables) as solver:
            assert len(held(solver.handle.getModel())) == 1, 'the 5e-10 coefficient is in the loaded model'
