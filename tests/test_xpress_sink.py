"""What only the ``xpress`` sink does: a slack for an activity, a control to forget a solve, a second status axis.

Every test skips without ``xpress``, whose Community licence refuses a model of more than 5000 rows plus columns.
"""

from __future__ import annotations

import polars as pl
import pytest

import specsolve as sps

xpress = pytest.importorskip('xpress', reason='the xpress sink needs the [xpress] extra')


#: A model whose optimum leaves a row slack; every model in ``tests.models`` binds every constraint, so
#: ``rhs - slack`` and ``rhs`` agree there.
SLACK = {
    'dimensions': {'t': {'dtype': 'int', 'ordered': True}},
    'parameters': {'cap': {'dims': ['t']}, 'price': {'dims': ['t']}},
    'variables': {'p': {'dims': ['t'], 'bounds': {'lower': 0, 'upper': 100}}},
    'constraints': {'lim': {'dims': ['t'], 'expression': 'p <= cap'}},
    'objective': {'sense': 'minimize', 'expression': 'sum(p * price, over=t) + 0'},
}

SLACK_DATA = {
    't': [0, 1],
    'cap': pl.DataFrame({'t': [0, 1], 'value': [10.0, 20.0]}),
    'price': pl.DataFrame({'t': [0, 1], 'value': [1.0, 2.0]}),
}


class TestWhatXpressTakesAndAnswers:
    def test_activity_is_the_row_value_and_not_its_right_hand_side(self) -> None:
        """Xpress reports a slack, which the sink takes off the right-hand side; both rows here are slack by a cap."""
        with sps.solve(SLACK, SLACK_DATA, solver_name='xpress', outputs={'activity'}) as result:
            assert result.activity('lim')['value'].to_list() == pytest.approx([0.0, 0.0]), (
                'activity is the row value at the solution, not the bound it was compared against'
            )
