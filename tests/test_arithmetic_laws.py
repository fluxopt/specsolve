"""Two spellings ordinary algebra equates build one model, and the non-laws that only compare two solves.

The non-laws with their numbers, and what a zero or a missing row does under a divisor or a power, are in
``frozen/arithmetic_laws.yaml``.
"""

from __future__ import annotations

import pytest

import specsolve as sps
from tests.conftest import law_data, law_spec, schema_of
from tests.differential import RTOL, differential
from tests.oracle import pd, specsolve_linopy

#: `x` total, `y` absent at f=b, `w` a dense coefficient.
DATA = law_data()


def _spec(expression: str, objective: str = 'sum(x)') -> dict:
    """The shared model, with *expression* its one row over ``t``."""
    return law_spec(expression, dims=['t'], objective=objective)


def _objective_of(expression: str, objective: str = 'sum(x)') -> float:
    """Solve *expression* on both lanes and the LP file; return the agreed value."""
    with differential(_spec(expression, objective), DATA, lp=True) as run:
        return float(run.result.objective)


#: Rewrites that must build the same model, and the non-laws that must not. ``reduction-is-linear`` holds only
#: while nothing is absent; ``commutative-add-under-absence`` holds because both spellings carry the same absence.
SPELLINGS = [
    pytest.param('sum(x + w * x, over=f) <= 120', 'sum(w * x + x, over=f) <= 120', True, id='commutative-add'),
    pytest.param(
        'sum((x + w * x) + x, over=f) <= 120', 'sum(x + (w * x + x), over=f) <= 120', True, id='associative-add'
    ),
    pytest.param(
        'sum(x - w * x, over=f) <= 120',
        'sum(x + (-1) * w * x, over=f) <= 120',
        True,
        id='subtraction-is-negated-addition',
    ),
    pytest.param(
        'sum(w * (x + x), over=f) <= 120',
        'sum(w * x + w * x, over=f) <= 120',
        True,
        id='distributive-over-a-variable-free-factor',
    ),
    pytest.param(
        'sum((x + x) / w, over=f) <= 120', 'sum(x / w + x / w, over=f) <= 120', True, id='distributive-over-a-divisor'
    ),
    pytest.param(
        'sum(x + w * x, over=f) <= 120',
        'sum(x, over=f) + sum(w * x, over=f) <= 120',
        True,
        id='reduction-is-linear-when-every-operand-is-total',
    ),
    pytest.param(
        "sum(shift(shift(x, along=t, offset=1, edge='wrap'), along=t, offset=-1, edge='wrap'), over=f) <= 120",
        'sum(x, over=f) <= 120',
        True,
        id='cyclic-shift-is-invertible',
    ),
    pytest.param(
        'sum(y + w * y, over=f) <= 120', 'sum(w * y + y, over=f) <= 120', True, id='commutative-add-under-absence'
    ),
    pytest.param(
        'sum(x - shift(x, along=t, offset=1), over=f) <= 10',
        'sum(x - shift(x, along=t, offset=1, edge=0), over=f) <= 10',
        False,
        id='a-bare-shift-drops-the-first-row-a-filled-one-keeps-it-#289',
    ),
]


class TestTwoSpellingsBuildOneModelExactlyWhereAbsenceAgrees:
    @pytest.mark.parametrize(('left', 'right', 'same'), SPELLINGS)
    def test_the_two_spellings_agree_exactly_when_they_are_one_model(self, left, right, same):
        """A law builds the same model; a non-law, equal in ordinary algebra, deliberately does not."""
        agree = _objective_of(left) == pytest.approx(_objective_of(right), rel=RTOL)
        assert agree is same, 'a law agrees, and a non-law cannot, since its spellings carry different absences'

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


class TestADivisorAnExponentAndInfinity:
    """What a zero, a missing row or an infinite value does under a division or a power."""

    def test_an_infinite_value_on_a_constant_side_is_a_limit_that_never_binds(self):
        """`x <= inf` holds for every `x`, and each lane is solved alone because only the linopy lane drops the row."""
        spec = {
            'dimensions': {'f': {'dtype': 'str'}},
            'parameters': {'d': {'dims': ['f']}, 'h': {'dims': ['f']}},
            'variables': {'x': {'dims': ['f'], 'bounds': {'lower': 0, 'upper': 100}}},
            'constraints': {'c': {'dims': ['f'], 'expression': 'x <= h'}},
            'objective': {'sense': 'maximize', 'expression': 'sum(x)'},
        }
        over_f = pd.Index(['a', 'b'], name='f')
        data = {
            'f': ['a', 'b'],
            'd': pd.Series([2.0, 0.0], index=over_f),
            'h': pd.Series([5.0, float('inf')], index=over_f),
        }
        with sps.solve(spec, data) as result:
            assert result.objective == pytest.approx(105.0, rel=RTOL), (
                'the infinite row never binds on the relational lane'
            )
        linopy_model = specsolve_linopy.build(schema_of(spec).expand(), data)
        linopy_model.solve(solver_name='highs', output_flag=False)
        assert float(linopy_model.objective.value) == pytest.approx(105.0, rel=RTOL), 'nor on the linopy lane'
