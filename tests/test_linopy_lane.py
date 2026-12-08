"""The linopy lane meets the relational one on a source shape and a constraint spelling only it can mis-read."""

from __future__ import annotations

import pytest

import specsolve as sps
from specsolve.errors import DataError
from tests.differential import differential
from tests.oracle import xr

SCALAR_GATE = {
    'dimensions': {'i': {'dtype': 'int'}},
    'parameters': {'on': {'dims': [], 'dtype': 'bool'}},
    'variables': {
        'x': {'dims': ['i'], 'bounds': {'lower': 1, 'upper': 5}, 'where': 'on'},
        'y': {'dims': ['i'], 'bounds': {'lower': 2, 'upper': 5}},
    },
    'objective': {'sense': 'minimize', 'expression': 'sum(x) + sum(y)'},
}

TERMS_ON_THE_RIGHT = {
    'dimensions': {'g': {'dtype': 'str'}},
    'parameters': {'cap': {'dims': ['g']}},
    'variables': {'p': {'dims': ['g'], 'bounds': {'lower': 0, 'upper': 100}}},
    'constraints': {'limit': {'dims': ['g'], 'expression': 'cap >= p'}},
    'objective': {'sense': 'maximize', 'expression': 'sum(p, over=g)'},
}


class TestBothLanesReadTheSameModel:
    @pytest.mark.parametrize(
        ('spec', 'sources', 'objective'),
        [
            pytest.param(SCALAR_GATE, {'i': [1, 2], 'on': True}, 6.0, id='a-scalar-bool-condition-that-holds'),
            pytest.param(SCALAR_GATE, {'i': [1, 2], 'on': False}, 4.0, id='a-scalar-bool-condition-that-is-false'),
            pytest.param(
                TERMS_ON_THE_RIGHT,
                {'g': ['a', 'b'], 'cap': {'a': 10.0, 'b': 20.0}},
                30.0,
                id='a-constraint-carrying-its-terms-on-the-right-1534',
            ),
        ],
    )
    def test_both_lanes_reach_the_objective(self, spec, sources, objective):
        """A Python `False` with no dimensions is a false condition, and `cap >= p` builds with its sense flipped (#1534)."""
        with differential(spec, sources) as agreed:
            assert agreed.oracle == pytest.approx(objective), f'both lanes reach {objective}'

    def test_a_dense_array_is_no_source(self):
        spec = {**TERMS_ON_THE_RIGHT, 'constraints': {}}
        with pytest.raises(DataError, match=r'an xarray\.DataArray is not a source'):
            sps.build(spec, {'g': ['a'], 'cap': xr.DataArray([1.0], dims=['g'], coords={'g': ['a']})})
