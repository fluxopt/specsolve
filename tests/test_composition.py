"""A spec merged from the three fragments of mathspec's composition how-to solves once it is whole, and a fragment on its own is refused."""

from __future__ import annotations

import re
from pathlib import Path

import mathspec
import polars as pl
import pytest

import specsolve as sps
from tests.helpers import spec_mapping

SPECS = Path(__file__).parent / 'specs'

FRAGMENTS = [SPECS / f'composition_{name}.yaml' for name in ('network', 'generator', 'load')]

SOURCES = {
    'snapshot': [0, 1],
    'bus': ['n'],
    'generator': ['cheap', 'dear'],
    'load': ['town'],
    'generator.bus': pl.DataFrame({'generator': ['cheap', 'dear'], 'bus': ['n', 'n']}),
    'load.bus': pl.DataFrame({'load': ['town'], 'bus': ['n']}),
    'Generator_p_nom': {'cheap': 10.0, 'dear': 10.0},
    'Generator_marginal_cost': {'cheap': 1.0, 'dear': 2.0},
    'Load_p_set': pl.DataFrame({'snapshot': [0, 1], 'load': ['town', 'town'], 'value': [15.0, 15.0]}),
}

#: A balance that reads its supply variable from a file it was not merged with.
GIVEN_SUPPLY = spec_mapping("""
dimensions:
  snapshot: {dtype: int, ordered: true}
parameters:
  load: {dims: [snapshot]}
given:
  variables:
    supply: {dims: [snapshot]}
constraints:
  meet: {dims: [snapshot], expression: supply >= load}
""")

#: A variable whose condition is declared by a file it was not merged with.
GIVEN_CONDITION = spec_mapping("""
dimensions:
  f: {dtype: str}
given:
  conditions:
    'on': {dims: [f]}
variables:
  x: {dims: [f], where: 'on', bounds: {lower: 0, upper: 1}}
objective: {sense: maximize, expression: sum(x)}
""")


class TestContract:
    class TestASpecComposedFromFragments:
        def test_a_merged_spec_solves_to_the_cost_a_hand_computes(self):
            """Each snapshot takes all 10 of `cheap` at 1 and 5 of `dear` at 2: 20 a snapshot, over two."""
            result = sps.solve(mathspec.merge(FRAGMENTS), SOURCES)
            assert result.objective == pytest.approx(40.0), 'the terms each file adds reach the balance and the cost'

        @pytest.mark.parametrize(
            ('spec', 'says'),
            [
                pytest.param(
                    SPECS / 'composition_network.yaml',
                    "reads 'Bus_injection', 'total_cost' under given:",
                    id='a-network-that-reads-its-sums',
                ),
                pytest.param(
                    SPECS / 'composition_load.yaml',
                    "reads 'Bus_injection' under given:",
                    id='a-component-that-adds-a-term',
                ),
                pytest.param(GIVEN_SUPPLY, "reads 'supply' under given:", id='a-variable-another-file-declares'),
                pytest.param(GIVEN_CONDITION, "reads 'on' under given:", id='a-condition-another-file-declares'),
            ],
        )
        def test_a_fragment_on_its_own_is_refused_naming_what_it_reads(self, spec, says):
            """A name under `given:` is declared by a file this spec was not merged with, so there is nothing to build it from."""
            with pytest.raises(sps.errors.LanguageError, match=re.escape(says)):
                sps.check(spec)
