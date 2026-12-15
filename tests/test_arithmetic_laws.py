"""Two spellings ordinary algebra equates build one model, and the non-laws that only compare two solves.

The non-laws with their numbers, and what a zero or a missing row does under a divisor or a power, are in
``frozen/arithmetic_laws.yaml``.
"""

from __future__ import annotations

import pytest

from tests.conftest import law_data, law_spec
from tests.differential import RTOL, differential

#: `x` total, `y` absent at f=b, `w` a dense coefficient.
DATA = law_data()


def _spec(expression: str, objective: str = 'sum(x)') -> dict:
    """The shared model, with *expression* its one row over ``t``."""
    return law_spec(expression, dims=['t'], objective=objective)


def _objective_of(expression: str, objective: str = 'sum(x)') -> float:
    """Solve *expression* on both lanes and the LP file; return the agreed value."""
    with differential(_spec(expression, objective), DATA, lp=True) as run:
        return float(run.result.objective)


#: Rewrites that must build the same model. ``reduction-is-linear`` holds only
#: while nothing is absent; ``commutative-add-under-absence`` holds because both
#: spellings carry the same absence.
LAWS = [
    pytest.param(
        'sum(x + w * x, over=f) <= 120',
        'sum(w * x + x, over=f) <= 120',
        id='commutative-add',
    ),
    pytest.param(
        'sum((x + w * x) + x, over=f) <= 120',
        'sum(x + (w * x + x), over=f) <= 120',
        id='associative-add',
    ),
    pytest.param(
        'sum(x - w * x, over=f) <= 120',
        'sum(x + (-1) * w * x, over=f) <= 120',
        id='subtraction-is-negated-addition',
    ),
    pytest.param(
        'sum(w * (x + x), over=f) <= 120',
        'sum(w * x + w * x, over=f) <= 120',
        id='distributive-over-a-variable-free-factor',
    ),
    pytest.param(
        'sum((x + x) / w, over=f) <= 120',
        'sum(x / w + x / w, over=f) <= 120',
        id='distributive-over-a-divisor',
    ),
    pytest.param(
        'sum(x + w * x, over=f) <= 120',
        'sum(x, over=f) + sum(w * x, over=f) <= 120',
        id='reduction-is-linear-when-every-operand-is-total',
    ),
    pytest.param(
        "sum(shift(shift(x, along=t, offset=1, edge='wrap'), along=t, offset=-1, edge='wrap'), over=f) <= 120",
        'sum(x, over=f) <= 120',
        id='cyclic-shift-is-invertible',
    ),
    pytest.param(
        'sum(y + w * y, over=f) <= 120',
        'sum(w * y + y, over=f) <= 120',
        id='commutative-add-under-absence',
    ),
]


class TestLaws:
    """Two spellings ordinary algebra equates build one model."""

    @pytest.mark.parametrize(('left', 'right'), LAWS)
    def test_the_two_spellings_build_the_same_model(self, left, right):
        assert _objective_of(left) == pytest.approx(_objective_of(right), rel=RTOL)


class TestNonLaws:
    """Equal in ordinary algebra, and deliberately unequal here."""

    def test_absence_zero_does_not_disturb_a_reduction(self):
        """A reduction sums the y's that exist, so ``missing: 0`` changes nothing there."""
        total = 'sum(y, over=f) <= 40'
        undefined = _objective_of(total, objective='sum(y)')

        spec = _spec(total, objective='sum(y)')
        spec['variables']['y']['missing'] = 0
        with differential(spec, DATA, lp=True) as run:
            zero = float(run.result.objective)

        assert zero == pytest.approx(undefined, rel=RTOL), (
            'a reduction sums what exists under either reading — missing: 0 adds zeros to it'
        )

    def test_shift_and_a_filled_shift_are_different_operators(self):
        """Bare, the vacated coordinate is absent and the row goes with it (#289); filled, the row survives."""
        bare = _objective_of('sum(x - shift(x, along=t, offset=1), over=f) <= 10')
        filled = _objective_of('sum(x - shift(x, along=t, offset=1, edge=0), over=f) <= 10')

        assert bare != pytest.approx(filled, rel=RTOL), (
            'a bare shift drops the first row; a filled one keeps it, so these cannot agree'
        )
