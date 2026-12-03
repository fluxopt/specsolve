"""A variable times a sum of parameters is the model the distributed product writes, built once.

The query builder adds the parameters up first where that sum is one coefficient, so a row costs a term a variable.
"""

from __future__ import annotations

import pytest

import specsolve as sps
from tests.models import COEFFICIENT_FOLD_SOURCES, COEFFICIENT_FOLD_SPEC


class TestAVariableTimesASumOfParameters:
    def test_a_divisor_over_a_missing_row_under_a_folded_coefficient_reads_the_declared_zero(self) -> None:
        """`e` is `missing: 0` with no row at 1, so `b / (1 + e)` is 4 / 1 there and the row is `x * (4 + 4) <= 10`."""
        spec = {
            **COEFFICIENT_FOLD_SPEC,
            'constraints': {'row': {'dims': ['i'], 'expression': 'x * (a + b / (1 + e)) <= 10'}},
        }
        with sps.solve(spec, COEFFICIENT_FOLD_SOURCES) as solution:
            x = dict(solution.primal('x').select('i', 'value').iter_rows())
        assert x[1] == pytest.approx(10 / 8), 'the folded coefficient at 1 is a + b / 1, not a alone'
