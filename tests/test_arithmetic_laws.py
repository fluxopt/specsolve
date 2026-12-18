"""Two spellings ordinary algebra equates build one model, exactly where they carry the same absence.

The non-laws with their numbers, and what a zero, a missing row or an infinite value does under a divisor or a power,
are in ``frozen/arithmetic_laws.yaml``; a reduction distributing over addition is in the expression sweep's rewrites.
"""

from __future__ import annotations

import pytest

import specsolve as sps
from tests.differential import RTOL, differential
from tests.helpers import schema_of
from tests.models import law_data, law_spec
from tests.oracle import pd, specsolve_linopy

#: `x` total, `y` absent at f=b, `w` a dense coefficient.
DATA = law_data()


def _objective_of(expression: str) -> float:
    with sps.solve(law_spec(expression, dims=['t']), law_data()) as result:
        return float(result.objective)


def _spec(expression: str, objective: str = 'sum(x)') -> dict:
    """The shared model, with *expression* its one row over ``t``."""
    return law_spec(expression, dims=['t'], objective=objective)


def _objective_on_both_lanes(expression: str, objective: str = 'sum(x)') -> float:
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


class TestContract:
    class TestSpellingsAlgebraEquatesThatDeliberatelyDiffer:
        """Equal in ordinary algebra, and deliberately unequal here."""

        def test_absence_zero_does_not_disturb_a_reduction(self):
            """A reduction sums the y's that exist, so ``missing: 0`` changes nothing there."""
            total = 'sum(y, over=f) <= 40'
            undefined = _objective_on_both_lanes(total, objective='sum(y)')

            spec = _spec(total, objective='sum(y)')
            spec['variables']['y']['missing'] = 0
            with differential(spec, DATA, lp=True) as run:
                zero = float(run.result.objective)

            assert zero == pytest.approx(undefined, rel=RTOL), (
                'a reduction sums what exists under either reading — missing: 0 adds zeros to it'
            )

        def test_shift_and_a_filled_shift_are_different_operators(self):
            """Bare, the vacated coordinate is absent and the row goes with it (#289); filled, the row survives."""
            bare = _objective_on_both_lanes('sum(x - shift(x, along=t, offset=1), over=f) <= 10')
            filled = _objective_on_both_lanes('sum(x - shift(x, along=t, offset=1, edge=0), over=f) <= 10')

            assert bare != pytest.approx(filled, rel=RTOL), (
                'a bare shift drops the first row; a filled one keeps it, so these cannot agree'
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


class TestEdgeCases:
    class TestTwoSpellingsBuildOneModelExactlyWhereAbsenceAgrees:
        @pytest.mark.parametrize(
            ('left', 'right', 'same'),
            [
                pytest.param(
                    'sum(x + w * x, over=f) <= 120', 'sum(w * x + x, over=f) <= 120', True, id='commutative-add'
                ),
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
                    'sum(y + w * y, over=f) <= 120',
                    'sum(w * y + y, over=f) <= 120',
                    True,
                    id='commutative-under-absence',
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

    class TestTwoSpellingsAlgebraEquatesBuildOneModelOnBothLanesAndInTheFile:
        """Two spellings ordinary algebra equates build one model."""

        @pytest.mark.parametrize(('left', 'right'), LAWS)
        def test_the_two_spellings_build_the_same_model(self, left, right):
            assert _objective_on_both_lanes(left) == pytest.approx(_objective_on_both_lanes(right), rel=RTOL), (
                'the two spellings reach one objective on both lanes and in the LP file'
            )
