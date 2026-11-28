"""A product beside a sparse parameter: the other factor is built only where that parameter has rows.

A ``missing: absent`` parameter with few rows keeps only those rows of a product
with it, so the engine builds the other factor held to them. Each case here is
an operator under that factor that moves, sums or relabels along a dimension the
parameter has holes along, so the rows it reads are not the rows it writes; each
is read at a point on both lanes, which compares every coordinate of every term.
"""

from __future__ import annotations

from typing import Any

import polars as pl
import pytest

from tests.conftest import relation
from tests.differential import RTOL, at_a_point, differential

NAMES, HOURS = ['a', 'b', 'c'], [0, 1, 2, 3]


def _spec() -> dict[str, Any]:
    """`w` over `n` and `wt` over `(n, t)`, both with few rows; `up` maps each `n` to its parent, also an `n`."""
    return {
        'dimensions': {'n': {'dtype': 'str'}, 't': {'dtype': 'int', 'ordered': True}},
        'relations': {'up': {'key': 'n', 'values': {'parent': 'n'}}},
        'parameters': {
            'w': {'dims': ['n'], 'missing': 'absent'},
            'wt': {'dims': ['n', 't'], 'missing': 'absent'},
            'on': {'dims': ['n'], 'dtype': 'bool'},
            'e0': {'dims': ['n'], 'missing': 'absent'},
        },
        'variables': {
            'x': {'dims': ['n', 't'], 'bounds': {'lower': 0, 'upper': 10}},
            'y': {'dims': ['n', 't'], 'where': 'on', 'bounds': {'lower': 0, 'upper': 10}},
        },
        'expressions': {
            'counted': {
                'dims': ['n', 't'],
                'cases': {
                    'opening': {
                        'when': 'on AND position(t) == 0',
                        'expression': "e0 - shift(y, along=t, offset=1, edge='wrap')",
                    },
                },
                'otherwise': '3 * x',
            },
        },
        'constraints': {},
        'objective': {'sense': 'maximize', 'expression': 'sum(x) + sum(y)'},
    }


def _data() -> dict[str, Any]:
    """`w` has a row at `b` alone, whose parent is `a` and whose child is `c`; `wt` has two rows, at different hours."""
    return {
        'n': NAMES,
        't': HOURS,
        'up': relation('n', 'parent', NAMES, ['a', 'a', 'b']),
        'w': pl.DataFrame({'n': ['b'], 'value': [2.0]}),
        'wt': pl.DataFrame({'n': ['a', 'b'], 't': [1, 2], 'value': [2.0, 5.0]}),
        'on': pl.DataFrame({'n': NAMES, 'value': [True, True, False]}),
        'e0': pl.DataFrame({'n': ['a', 'b'], 'value': [4.0, 6.0]}),
    }


@pytest.mark.parametrize(
    'expression',
    [
        pytest.param('(sum(x, over=n) + x) * w', id='a sum along the dimension the factor keeps'),
        pytest.param('sum(x, over=n, by=up[parent]) * w', id='a sum through a relation onto it'),
        pytest.param('at(x, by=up[parent]) * w', id='a lookup through a relation onto it'),
        pytest.param('shift(x, along=t, offset=1) * wt', id='a shift along a dimension the rows are sparse along'),
        pytest.param('sum_back(x, along=t, window=2) * wt', id='a window along it'),
        pytest.param('counted * w + counted * wt', id='a named cases expression beside two sparse factors'),
        pytest.param('w * (3 * x + y)', id='the sparse factor on the left'),
    ],
)
def test_a_factor_beside_a_sparse_parameter_reads_what_it_reads_unheld(expression: str) -> None:
    """Held to `w`'s one name, a row the operator moves onto `b` comes from another name, so it is read in full."""
    with at_a_point(_spec(), _data()) as read:
        assert read(expression).height > 0, 'the product has a coordinate to compare, so agreement is not vacuous'


def test_a_named_expression_held_beside_a_sparse_parameter_is_not_what_another_entry_reads() -> None:
    """`scaled` is built at `w`'s one name for `budget`, and in full for `cap`, which a build that shared the first would leave eight rows short.

    The entries build in name order, so `budget` reads `scaled` first.
    """
    spec = _spec()
    spec['expressions']['scaled'] = {'dims': ['n', 't'], 'expression': '2 * x'}
    spec['constraints'] = {
        'budget': {'dims': [], 'expression': 'sum(scaled * w) <= 30'},
        'cap': {'dims': ['n', 't'], 'expression': 'scaled <= 4'},
    }
    with differential(spec, _data()) as run:
        assert run.relational.metrics().rows == 1 + len(NAMES) * len(HOURS), (
            'one budget row, and a cap at every coordinate'
        )
        assert run.result.objective == pytest.approx(2.0 * 8 + 7.5 + 10.0 * 8, rel=RTOL), (
            'every `x` at its cap of 2 but `b`, whose four hours share 7.5, and `y` at 10 wherever it exists'
        )
