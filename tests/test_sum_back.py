"""sum_back: the constants a window owes, read off the linopy lane's own rows.

A window's width, its edge, its partition and what an absent coordinate is under it are in ``frozen/sum_back.yaml``.
"""

from __future__ import annotations

import polars as pl
import pytest

from tests.differential import differential
from tests.oracle import pd


class TestEdgeCases:
    class TestAbsenceUnderAWindow:
        """An absent coordinate a window reaches is a zero, and the row stands."""

        def test_an_operand_carrying_a_constant_owes_the_window_of_constants(self):
            """`x - p` puts a constant beside the variable in every lag, and each row owes the sum of its window's."""
            spec = {
                'dimensions': {'t': {'dtype': 'int', 'ordered': True}},
                'parameters': {'p': {'dims': ['t']}},
                'variables': {'x': {'dims': ['t'], 'bounds': {'lower': 0, 'upper': 10}}},
                'constraints': {'w': {'dims': ['t'], 'expression': 'sum_back(x - p, along=t, window=2) >= 0'}},
                'objective': {'sense': 'minimize', 'expression': 'sum(x, over=t)'},
            }
            data = {'t': [0, 1, 2, 3], 'p': pd.DataFrame({'t': [0, 1, 2, 3], 'value': [1.0, 2.0, 3.0, 4.0]})}
            with differential(spec, data) as run:
                assert run.oracle == pytest.approx(10.0), 'the optimum pays exactly the constants the windows owe'
                rows = run.model.constraints['w'].to_polars()
                rhs = sorted(rows.group_by('labels').agg(pl.col('rhs').first())['rhs'].to_list())
                assert rhs == [1.0, 3.0, 5.0, 7.0], 'each row owes its own window of constants, moved to the right'
