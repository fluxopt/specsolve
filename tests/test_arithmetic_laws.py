"""Two spellings ordinary algebra equates build one model, exactly where they carry the same absence.

The non-laws with their numbers, and what a zero, a missing row or an infinite value does under a divisor or a power,
are in ``frozen/arithmetic_laws.yaml``; a reduction distributing over addition is in the expression sweep's rewrites.
"""

from __future__ import annotations

import pytest

import specsolve as sps
from tests.conftest import law_data, law_spec
from tests.differential import RTOL


def _objective_of(expression: str) -> float:
    with sps.solve(law_spec(expression, dims=['t']), law_data()) as result:
        return float(result.objective)


class TestTwoSpellingsBuildOneModelExactlyWhereAbsenceAgrees:
    @pytest.mark.parametrize(
        ('left', 'right', 'same'),
        [
            pytest.param('sum(x + w * x, over=f) <= 120', 'sum(w * x + x, over=f) <= 120', True, id='commutative-add'),
            pytest.param(
                'sum((x + w * x) + x, over=f) <= 120', 'sum(x + (w * x + x), over=f) <= 120', True, id='associative'
            ),
            pytest.param(
                'sum(x - w * x, over=f) <= 120', 'sum(x + (-1) * w * x, over=f) <= 120', True, id='subtraction'
            ),
            pytest.param(
                'sum(w * (x + x), over=f) <= 120', 'sum(w * x + w * x, over=f) <= 120', True, id='distributive'
            ),
            pytest.param(
                'sum((x + x) / w, over=f) <= 120', 'sum(x / w + x / w, over=f) <= 120', True, id='over-a-divisor'
            ),
            pytest.param(
                "sum(shift(shift(x, along=t, offset=1, edge='wrap'), along=t, offset=-1, edge='wrap'), over=f) <= 120",
                'sum(x, over=f) <= 120',
                True,
                id='cyclic-shift-is-invertible',
            ),
            pytest.param(
                'sum(y + w * y, over=f) <= 120', 'sum(w * y + y, over=f) <= 120', True, id='commutative-under-absence'
            ),
            pytest.param(
                'sum(x - shift(x, along=t, offset=1), over=f) <= 10',
                'sum(x - shift(x, along=t, offset=1, edge=0), over=f) <= 10',
                False,
                id='a-bare-shift-drops-the-first-row-a-filled-one-keeps-it-#289',
            ),
        ],
    )
    def test_the_two_spellings_agree_exactly_when_they_are_one_model(self, left, right, same):
        """A law builds the same model; a non-law, equal in ordinary algebra, deliberately does not."""
        agree = _objective_of(left) == pytest.approx(_objective_of(right), rel=RTOL)
        assert agree is same, 'a law agrees, and a non-law cannot, since its spellings carry different absences'
