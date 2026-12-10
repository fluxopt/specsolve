"""``at()`` over ``examples/multi_period.yaml``, and a lookup into a dimension with no labels.

A pullback through a reduction, through a partial relation and where it cannot be written are in
``frozen/at.yaml``.
"""

from __future__ import annotations

from pathlib import Path

import polars as pl
import pytest

import specsolve as sps
from tests.conftest import EXAMPLES_DIR
from tests.differential import differential

SNAPSHOTS = [0, 1, 2, 3, 4, 5]
GENERATORS = ['wind', 'gas']


class TestTheModelsAPullbackMakesSayable:
    def test_the_multi_period_page_number(self):
        """2030 splits its build, and 2050, every snapshot weighing four hours, builds wind alone, as the page says."""
        sources = {
            'snapshot': pl.DataFrame({'snapshot': SNAPSHOTS}),
            'period_of': pl.DataFrame({'snapshot': SNAPSHOTS, 'period': [2030] * 4 + [2050] * 2}),
            'period': pl.DataFrame({'period': [2030, 2050]}),
            'generator': pl.DataFrame({'generator': GENERATORS}),
            'load': pl.DataFrame({'snapshot': SNAPSHOTS, 'value': [10.0, 20.0, 30.0, 20.0, 40.0, 60.0]}),
            'weight': pl.DataFrame({'snapshot': SNAPSHOTS, 'value': [1.0, 1.0, 1.0, 1.0, 4.0, 4.0]}),
            'opex': pl.DataFrame({'generator': GENERATORS, 'value': [0.0, 5.0]}),
            'capex': pl.DataFrame(
                {'generator': GENERATORS * 2, 'period': [2030, 2030, 2050, 2050], 'value': [10.0, 2.0, 8.0, 2.0]}
            ),
        }
        with sps.solve(EXAMPLES_DIR / 'multi_period.yaml', sources) as result:
            assert result.objective == pytest.approx(750.0), 'the optimum the page quotes'
            built = result.primal('p_nom').sort('period', 'generator')['value'].to_list()
        assert built == pytest.approx([10.0, 20.0, 0.0, 60.0]), 'gas then wind, 2030 then 2050'
        assert '750.0' in Path('docs/examples/multi_period.md').read_text(), 'the page quotes another optimum'


class TestWhereAPullbackHasNothingToRead:
    def test_a_lookup_into_a_dimension_with_no_labels_reads_nothing_on_both_lanes(self):
        """A dimension with no labels gives the lookup nothing to read, so every row reading it is absent."""
        spec = {
            'dimensions': {'g': {'dtype': 'str'}, 'k': {'dtype': 'str'}},
            'relations': {'on': {'key': 'g', 'values': 'k', 'missing': 'absent'}},
            'parameters': {'cap': {'dims': ['k']}},
            'variables': {'y': {'dims': ['g'], 'bounds': {'lower': 0, 'upper': 5}}},
            'constraints': {'c': {'dims': ['g'], 'expression': 'y <= at(cap, by=on[k])'}},
            'objective': {'sense': 'maximize', 'expression': 'sum(y)'},
        }
        sources = {
            'g': ['a', 'b'],
            'k': pl.DataFrame(schema={'k': pl.String}),
            'on': pl.DataFrame(schema={'g': pl.String, 'k': pl.String}),
            'cap': pl.DataFrame(schema={'k': pl.String, 'value': pl.Float64}),
        }
        with differential(spec, sources) as run:
            assert run.oracle == pytest.approx(10.0), 'no row reads a cap, so each y runs to its bound of 5'
