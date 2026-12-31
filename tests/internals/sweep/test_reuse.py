"""What `EarlierSlices` keeps between slices; which slices a sweep reads back is in ``tests/test_solve_over_reuse.py``."""

from __future__ import annotations

import polars as pl
import pytest

import specsolve as sps
from specsolve._sweep.reuse import EarlierSlices
from specsolve._sweep.solve_over import slice_sources
from specsolve._sweep.sweep import SliceFiles
from tests.models import SCENARIO_DISPATCH, scenario_sources


class TestContract:
    @pytest.mark.parametrize('changed', ['now', 'before'])
    def test_a_comparison_is_taken_again_where_either_table_is_another(self, changed, tmp_path):
        """Every slice shares a source the axis does not cut, so a comparison is kept, for that pair of tables alone."""
        slicing = slice_sources(SCENARIO_DISPATCH, scenario_sources(), sps.EachLabel('scenario'))
        earlier = EarlierSlices(
            SliceFiles(tmp_path, slicing.keys, slicing.program),
            slicing,
            slicing,
            {'solver_name': 'highs', 'solver_options': {}},
        )
        table = pl.DataFrame({'generator': ['wind'], 'value': [1.0]})
        pair = {'now': table, 'before': table.clone()}
        assert earlier._same('cost', **pair), 'two tables with the same rows are the same data'
        pair[changed] = pl.DataFrame({'generator': ['wind'], 'value': [2.0]})
        assert not earlier._same('cost', **pair), f'the {changed!r} table is another, so the kept comparison is not its'
