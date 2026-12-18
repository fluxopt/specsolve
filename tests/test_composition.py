"""A spec merged from the three fragments of mathspec's composition how-to solves once it is whole.

What a fragment on its own is refused for is in ``frozen/composition.yaml``, which reads the same fragment files.
"""

from __future__ import annotations

from pathlib import Path

import mathspec
import polars as pl
import pytest

import specsolve as sps

FRAGMENTS = [
    Path(__file__).parent / 'frozen' / 'models' / f'composition_{name}.yaml'
    for name in ('network', 'generator', 'load')
]

SOURCES = {
    'snapshot': [0, 1],
    'bus': ['n'],
    'generator': ['cheap', 'dear'],
    'load': ['town'],
    'Generator_bus': pl.DataFrame({'generator': ['cheap', 'dear'], 'bus': ['n', 'n']}),
    'Load_bus': pl.DataFrame({'load': ['town'], 'bus': ['n']}),
    'Generator_p_nom': {'cheap': 10.0, 'dear': 10.0},
    'Generator_marginal_cost': {'cheap': 1.0, 'dear': 2.0},
    'Load_p_set': pl.DataFrame({'snapshot': [0, 1], 'load': ['town', 'town'], 'value': [15.0, 15.0]}),
}


class TestContract:
    class TestASpecComposedFromFragments:
        def test_a_merged_spec_solves_to_the_cost_a_hand_computes(self):
            """Each snapshot takes all 10 of `cheap` at 1 and 5 of `dear` at 2: 20 a snapshot, over two."""
            result = sps.solve(mathspec.merge(FRAGMENTS), SOURCES)
            assert result.objective == pytest.approx(40.0), 'the terms each file adds reach the balance and the cost'
