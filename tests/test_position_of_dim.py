"""``position(dim)`` over ``examples/seasons.yaml``: the optimum its page quotes.

A boundary by position, along the axis and inside each group, each edge and its refusals are in
``frozen/position_of_dim.yaml`` and ``frozen/shift.yaml``.
"""

from __future__ import annotations

from pathlib import Path

import polars as pl
import pytest

import specsolve as sps
from tests.conftest import EXAMPLES_DIR, primal_by_coordinate, relation


class TestTheTeachingModel:
    def test_the_seasons_page_number(self):
        """Winter closes where it opened, and summer sells 6 a snapshot before its own inflow arrives."""
        snapshots = [1, 2, 3, 4, 5, 6, 7]
        sources = {
            'snapshot': pl.DataFrame({'snapshot': snapshots}),
            'season_of': relation('snapshot', 'season', snapshots, ['winter'] * 4 + ['summer'] * 3),
            'season': pl.DataFrame({'season': ['winter', 'summer']}),
            'inflow': pl.DataFrame({'snapshot': snapshots, 'value': [0.0, 10.0, 0.0, 0.0, 0.0, 6.0, 0.0]}),
            'price': pl.DataFrame({'snapshot': snapshots, 'value': [1.0, 2.0, 5.0, 3.0, 4.0, 1.0, 2.0]}),
        }
        with sps.solve(EXAMPLES_DIR / 'seasons.yaml', sources) as result:
            assert result.objective == pytest.approx(74.0), 'winter 50 and summer 24'
            released = primal_by_coordinate(result, 'release', 'snapshot')
            held = primal_by_coordinate(result, 'soc', 'snapshot')
        assert (released[3], held[4], released[5], held[7]) == pytest.approx((10.0, 0.0, 6.0, 6.0)), (
            'winter sells at its best price and hands summer nothing; summer sells 6 early and closes on 6'
        )
        assert '74.0' in Path('docs/examples/seasons.md').read_text(), 'the page quotes another optimum'
