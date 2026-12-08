"""``model.row``: what a named row at a named coordinate says, read off the **built** row and not the declared one."""

from __future__ import annotations

import datetime
from typing import TYPE_CHECKING, Any

import polars as pl
import pytest

import specsolve as sps
from specsolve.errors import SpecsolveError
from tests.conftest import DISPATCH_SPEC, override
from tests.models import ROW_READER_COMMITMENT, ROW_READER_COMMITMENT_DATA

if TYPE_CHECKING:
    from specsolve.types import ConstraintRow

DATA = {
    'generator': pl.DataFrame({'generator': ['wind', 'gas']}),
    'p_max': pl.DataFrame({'generator': ['wind', 'gas'], 'value': [40.0, 200.0]}),
    'cost': pl.DataFrame({'generator': ['wind', 'gas'], 'value': [1.0, 50.0]}),
    'snapshot': pl.DataFrame({'snapshot': [0, 1, 2, 3]}),
    'load': pl.DataFrame({'snapshot': [0, 1, 2, 3], 'value': [80.0, 60.0, 100.0, 45.0]}),
}

_HOUR = datetime.datetime(2026, 1, 1, 1)

#: A coefficient and a constant that ``%g``'s six significant digits cannot tell apart from their neighbours.
PRECISE: dict[str, Any] = {
    'dimensions': {'t': {'dtype': 'int', 'ordered': True}, 'g': {'dtype': 'str'}},
    'parameters': {'cost': {'dims': ['g']}, 'load': {'dims': ['t']}},
    'variables': {'p': {'dims': ['t', 'g'], 'bounds': {'lower': 0}}},
    'constraints': {'balance': {'dims': ['t'], 'expression': 'sum(p * cost, over=g) >= load'}},
    'objective': {'sense': 'minimize', 'expression': 'sum(p)'},
}

PRECISE_DATA = {
    't': [0],
    'g': ['a', 'b'],
    'cost': pl.DataFrame({'g': ['a', 'b'], 'value': [1.0000001, 12345678.0]}),
    'load': pl.DataFrame({'t': [0], 'value': [12345678.9]}),
}

COMMIT_GAS = 'commit[g=gas, t=1]: +1 p[g=gas, t=1] -200 u[g=gas, t=1] <= 0'


def _terms(row: ConstraintRow) -> list[tuple[str, str, float]]:
    return list(row.terms.iter_rows())


class TestWhatARowSays:
    def test_a_row_is_its_terms_its_comparison_and_its_constant_on_the_current_build(self) -> None:
        """A model too wrong to solve is the one whose rows need reading, so no solve is required, and none survives a close."""
        with sps.build(DISPATCH_SPEC, DATA) as model:
            assert model.metrics().solves == 0, 'nothing has been solved, and the row still reads'
            row = model.row('balance', snapshot=2)
            assert model.row('balance', snapshot=0).constant == 80.0
            moved = {**DATA, 'load': pl.DataFrame({'snapshot': [0, 1, 2, 3], 'value': [7.0, 7.0, 7.0, 7.0]})}
            assert model.update(moved).row('balance', snapshot=0).constant == 7.0, 'read off the current build'
        assert _terms(row) == [('p', 'generator=wind, snapshot=2', 1.0), ('p', 'generator=gas, snapshot=2', 1.0)], (
            'one term per generator at the coordinate'
        )
        assert (row.sense, row.constant) == ('==', 100.0), 'the constant is the bound value, not the parameter name'
        with pytest.raises(SpecsolveError, match="no built model to read 'balance' out of"):
            model.row('balance', snapshot=0)

    def test_a_row_spanning_two_entries_names_both_with_the_coefficient_the_data_produced(self) -> None:
        """``p <= p_max * u``: the file says ``p_max``, the row says 40 for wind and -200 for gas, which `typeset` cannot."""
        with sps.build(ROW_READER_COMMITMENT, ROW_READER_COMMITMENT_DATA) as model:
            by_name = model.row('commit', g='gas', t=1)
            row = model.row('commit', t=1, g='gas')
            wind = model.row('commit', t=0, g='wind').terms
        assert _terms(row) == [('p', 'g=gas, t=1', 1.0), ('u', 'g=gas, t=1', -200.0)], 'p - p_max*u <= 0'
        assert (row.sense, row.constant) == ('<=', 0.0)
        assert dict(zip(wind['variable'], wind['coefficient'], strict=True))['u'] == -40.0, "wind's own bound"
        assert repr(row) == str(row) == COMMIT_GAS, 'a row prints, and echoes at a prompt, as one line'
        assert str(by_name) == str(row), 'one row, one spelling, whatever order its coordinate was given in'
        assert list(row.coordinate) == ['g', 't'], "the dimensions sorted by name, not the call's order"

    def test_a_term_whose_variable_is_absent_is_absent_from_the_row(self) -> None:
        """A variable left absent leaves a *shorter* row: the file sums over both generators, the row has one."""
        spec = override(ROW_READER_COMMITMENT, **{'variables.p.where': 'p_max > 100'})
        with sps.build(spec, ROW_READER_COMMITMENT_DATA) as model:
            row = model.row('balance', t=0)
        assert _terms(row) == [('p', 'g=gas, t=0', 1.0)], 'wind is absent from p, so the balance row lost its term'


class TestHowARowPrints:
    @pytest.mark.parametrize(
        ('dim', 'dtype', 'labels', 'at', 'printed'),
        [
            pytest.param('t', 'int', [0, 1], 1, 'demand[t=1]: +1 p[t=1] >= 20', id='int'),
            pytest.param('t', 'str', ['a', 'b'], 'b', 'demand[t=b]: +1 p[t=b] >= 20', id='str'),
            pytest.param(
                't',
                'datetime',
                [_HOUR - datetime.timedelta(hours=1), _HOUR],
                _HOUR,
                'demand[t=2026-01-01 01:00:00]: +1 p[t=2026-01-01 01:00:00] >= 20',
                id='datetime',
            ),
            pytest.param('t', 'float', [0.5, 1e-07], 1e-07, 'demand[t=1e-7]: +1 p[t=1e-7] >= 20', id='float'),
            pytest.param(
                'name', 'str', ['wind', 'gas'], 'gas', 'demand[name=gas]: +1 p[name=gas] >= 20', id='a-dim-called-name'
            ),
        ],
    )
    def test_a_term_prints_its_coordinate_as_the_row_prints_its_own(
        self, dim: str, dtype: str, labels: list[object], at: object, printed: str
    ) -> None:
        """One way of writing a coordinate; ``name`` is a legal dimension, so the constraint's name is positional."""
        spec = {
            'dimensions': {dim: {'dtype': dtype, 'ordered': True}},
            'parameters': {'need': {'dims': [dim]}},
            'variables': {'p': {'dims': [dim], 'bounds': {'lower': 0, 'upper': 10}}},
            'constraints': {'demand': {'dims': [dim], 'expression': 'p >= need'}},
            'objective': {'sense': 'minimize', 'expression': 'sum(p)'},
        }
        sources = {dim: pl.DataFrame({dim: labels}), 'need': pl.DataFrame({dim: labels, 'value': [5.0, 20.0]})}
        with sps.build(spec, sources) as model:
            assert str(model.row('demand', **{dim: at})) == printed

    def test_a_row_too_wide_to_spell_out_summarises_instead_of_truncating(self) -> None:
        """Twelve terms of three hundred are arbitrary, so a wide row prints each entry's count and coefficient span."""
        generators = [f'g{i}' for i in range(300)]
        spec = {
            'dimensions': {'t': {'dtype': 'int', 'ordered': True}, 'g': {'dtype': 'str'}},
            'parameters': {'cost': {'dims': ['g']}, 'load': {'dims': ['t']}},
            'variables': {
                'p': {'dims': ['t', 'g'], 'bounds': {'lower': 0, 'upper': 100}},
                'slack': {'dims': ['t'], 'bounds': {'lower': 0, 'upper': 9}},
            },
            'constraints': {'balance': {'dims': ['t'], 'expression': 'sum(p * cost, over=g) + slack * 1000 >= load'}},
            'objective': {'sense': 'minimize', 'expression': 'sum(p)'},
        }
        data = {
            't': [0],
            'g': generators,
            'cost': pl.DataFrame({'g': generators, 'value': [0.001 * (i + 1) for i in range(300)]}),
            'load': pl.DataFrame({'t': [0], 'value': [5.0]}),
        }
        with sps.build(spec, data) as model:
            row = model.row('balance', t=0)
        assert row.terms.height == 301, 'the table keeps every term whatever the line does'
        assert str(row) == 'balance[t=0]: 301 terms — p: 300 (|coef| 0.001…0.3), slack: 1 (|coef| 1000) >= 5'

        ones = [f'g{i}' for i in range(30)]
        data = {
            'generator': ones,
            'p_max': pl.DataFrame({'generator': ones, 'value': [10.0] * 30}),
            'cost': pl.DataFrame({'generator': ones, 'value': [1.0] * 30}),
            'snapshot': pl.DataFrame({'snapshot': [0]}),
            'load': pl.DataFrame({'snapshot': [0], 'value': [5.0]}),
        }
        with sps.build(DISPATCH_SPEC, data) as model:
            assert str(model.row('balance', snapshot=0)) == 'balance[snapshot=0]: 30 terms — p: 30 (|coef| 1) == 5', (
                'a single magnitude prints as itself, not as a range against itself'
            )

    def test_a_row_prints_every_digit_no_zero_term_and_no_empty_bracket(self) -> None:
        """``%g`` rounds at six digits; a zero coefficient is pruned, not ``+0``; a scalar is ``z``, not ``z[]``."""
        with sps.build(PRECISE, PRECISE_DATA) as model:
            assert str(model.row('balance', t=0)) == (
                'balance[t=0]: +1.0000001 p[g=a, t=0] +12345678 p[g=b, t=0] >= 12345678.9'
            ), 'every digit the data carried survives, and a whole coefficient still reads as linopy prints it'
        zeroed = {**PRECISE_DATA, 'cost': pl.DataFrame({'g': ['a', 'b'], 'value': [0.0, 2.0]})}
        with sps.build(PRECISE, zeroed) as model:
            assert _terms(model.row('balance', t=0)) == [('p', 'g=b, t=0', 2.0)], 'a zero coefficient is not a term'

        spec = {
            'dimensions': {'g': {'dtype': 'str'}},
            'variables': {
                'p': {'dims': ['g'], 'bounds': {'lower': 0}},
                'z': {'dims': [], 'bounds': {'lower': 0}},
            },
            'constraints': {'total': {'dims': [], 'expression': 'sum(p, over=g) + z <= 10'}},
            'objective': {'sense': 'minimize', 'expression': 'sum(p) + z'},
        }
        with sps.build(spec, {'g': ['wind', 'gas']}) as model:
            assert str(model.row('total')) == 'total: +1 p[g=wind] +1 p[g=gas] +1 z <= 10'


class TestWhatARowReadRefuses:
    @pytest.mark.parametrize(
        ('name', 'coordinate', 'refused', 'says'),
        [
            pytest.param('commit', {'t': 0, 'g': 'wind'}, SpecsolveError, 'built no row', id='a-row-a-where-removed'),
            pytest.param('commit', {'t': 0}, SpecsolveError, 'declared over', id='a-partial-coordinate'),
            pytest.param('nope', {'t': 0, 'g': 'wind'}, KeyError, 'balance', id='an-unknown-constraint'),
            pytest.param(
                'commit', {'t': '0', 'g': 'wind'}, SpecsolveError, 'Int64, and .* not one of its labels', id='a-string'
            ),
            pytest.param('commit', {'t': 0, 'g': 1}, SpecsolveError, 'Enum.* not one of its labels', id='an-integer'),
            pytest.param(
                'commit', {'t': 0, 'g': 'nope'}, SpecsolveError, 'Enum.* not one of its labels', id='a-stranger'
            ),
        ],
    )
    def test_a_row_that_is_not_one_row_is_refused_in_our_own_words(
        self, name: str, coordinate: dict[str, Any], refused: type[Exception], says: str
    ) -> None:
        """A legal coordinate with no row, a partial one, and a label the dimension cannot hold, told in our words."""
        spec = override(ROW_READER_COMMITMENT, **{'constraints.commit.where': 'p_max > 100'})
        with sps.build(spec, ROW_READER_COMMITMENT_DATA) as model, pytest.raises(refused, match=says):
            model.row(name, **coordinate)
