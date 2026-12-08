"""``position(dim)`` over ``examples/seasons.yaml`` and a balance partitioned by season, and the rows each edge omits.

A boundary by position, along the axis and inside each group, and its refusals are in ``frozen/position_of_dim.yaml``.
"""

from __future__ import annotations

from pathlib import Path

import polars as pl
import pytest
import yaml as pyyaml

import specsolve as sps
from specsolve.errors import DataError
from tests.conftest import EXAMPLES_DIR, primal_by_coordinate, relation
from tests.differential import RTOL, differential
from tests.oracle import specsolve_linopy

#: Irregular on purpose: two snapshots in the first period, three in the second,
#: and one belonging to no period at all. A rectangular grid would let a wrong
#: implementation pass by counting along the whole axis.
GROUPED_SNAPSHOTS = [10, 11, 20, 21, 22, 99]
GROUPED_PERIODS = [0, 0, 1, 1, 1, None]

NARROWED_SPEC = (Path(__file__).parent / 'frozen' / 'models' / 'position_of_dim_pinned.yaml').read_text()


def _grouped_sources():
    """One mapping both lanes take, in polars: pandas reads a partial relation as ``float64`` beside ``i64``."""
    return {
        'snapshot': pl.DataFrame({'snapshot': GROUPED_SNAPSHOTS}),
        'period_of': relation('snapshot', 'period', GROUPED_SNAPSHOTS, GROUPED_PERIODS),
        'period': pl.DataFrame({'period': [0, 1]}),
        'price': pl.DataFrame({'snapshot': GROUPED_SNAPSHOTS, 'value': [1.0] * len(GROUPED_SNAPSHOTS)}),
    }


class TestTheBoundaryOfEachGroup:
    """`by=` a relation: a position counts inside each group."""

    def test_a_group_shorter_than_the_position_is_an_error_at_bind(self, tmp_path):
        """Position 2 exists in the three-snapshot period and not in the two-snapshot one, which would go unseeded."""
        spec = NARROWED_SPEC.replace('WHERE', 'position(snapshot, within=period_of[period]) == 2')
        path = tmp_path / 'spec.yaml'
        path.write_text(spec)
        sources = _grouped_sources()
        with pytest.raises(DataError, match=r'1 of them are shorter than that'):
            sps.solve(pyyaml.safe_load(spec), sources)
        with pytest.raises(DataError, match=r'1 of them are shorter than that'):
            specsolve_linopy.build(path, sources)


SEASONS = EXAMPLES_DIR / 'seasons.yaml'
SEASONS_PAGE = Path('docs/examples/seasons.md')


def _seasons_sources():
    """Snapshots numbered from 1 and seasons of four and three, so no label and no one position bounds both."""
    snapshots = [1, 2, 3, 4, 5, 6, 7]
    return {
        'snapshot': pl.DataFrame({'snapshot': snapshots}),
        'season_of': relation('snapshot', 'season', snapshots, ['winter'] * 4 + ['summer'] * 3),
        'season': pl.DataFrame({'season': ['winter', 'summer']}),
        'inflow': pl.DataFrame({'snapshot': snapshots, 'value': [0.0, 10.0, 0.0, 0.0, 0.0, 6.0, 0.0]}),
        'price': pl.DataFrame({'snapshot': snapshots, 'value': [1.0, 2.0, 5.0, 3.0, 4.0, 1.0, 2.0]}),
    }


#: One balance row whose edge the case under test swaps in. `release` carries an
#: upper bound because a dropped row leaves that snapshot's release in no
#: constraint at all, and an unbounded lane has no optimum to agree on.
PARTITIONED = """
dimensions:
  snapshot: {dtype: int, ordered: true}
  season: {dtype: str}

relations:
  season_of: {key: snapshot, values: season, missing: absent}

parameters:
  inflow: {dims: [snapshot]}
  price: {dims: [snapshot]}

variables:
  soc: {dims: [snapshot], bounds: {lower: 0, upper: 60}}
  release: {dims: [snapshot], bounds: {lower: 0, upper: 100}}

constraints:
  season_balance:
    dims: [snapshot]
    expression: soc == shift(soc, along=snapshot, offset=1, EDGE) + inflow - release

objective:
  sense: maximize
  expression: sum(release * price, over=snapshot)
"""


GROUPED = 'within=season_of[season]'


def _with_strays(sources: dict) -> dict:
    """The seasons sources with snapshots 98 and 99, which the relation sends to no season."""
    snapshots = [1, 2, 3, 4, 5, 6, 7, 98, 99]
    strays = pl.DataFrame({'snapshot': [98, 99], 'value': [1.0, 1.0]})
    return {
        **sources,
        'snapshot': pl.DataFrame({'snapshot': snapshots}),
        'season_of': relation('snapshot', 'season', snapshots, ['winter'] * 4 + ['summer'] * 3 + [None, None]),
        'inflow': pl.concat([sources['inflow'], strays]),
        'price': pl.concat([sources['price'], strays]),
    }


class TestTheTeachingModel:
    def test_the_seasons_page_number(self):
        """The optimum `docs/examples/seasons.md` quotes, where summer sells 6 before its own inflow arrives."""
        with differential(SEASONS, _seasons_sources()) as run:
            assert run.oracle == pytest.approx(74.0, rel=RTOL), 'winter 50 and summer 24, agreed by both lanes'
            released = primal_by_coordinate(run.result, 'release', 'snapshot')
            held = primal_by_coordinate(run.result, 'soc', 'snapshot')
        assert released[3] == pytest.approx(10.0), "winter's inflow leaves at winter's own best price"
        assert held[4] == pytest.approx(0.0), 'and winter closes where it opened, handing summer nothing'
        assert released[5] == pytest.approx(6.0), 'summer sells a snapshot before its inflow arrives'
        assert held[7] == pytest.approx(6.0), 'and closes holding what it opened with, three snapshots later'
        assert '74.0' in SEASONS_PAGE.read_text(), 'the page quotes an optimum this test does not hold'

    @pytest.mark.parametrize(
        ('edge', 'strays', 'objective', 'omissions', 'held'),
        [
            pytest.param(GROUPED, False, 946.0, 2, {}, id='bare-vacates-each-season-s-first'),
            pytest.param(f'edge=0, {GROUPED}', False, 62.0, 0, {5: 0.0}, id='a-filled-edge-builds-every-row'),
            pytest.param("edge='wrap'", False, 80.0, 0, {1: 6.0}, id='the-axis-wrap-opens-winter-on-summer'),
            pytest.param(f"edge='wrap', {GROUPED}", False, 74.0, 0, {}, id='a-grouped-wrap-closes-each-season'),
            pytest.param(f"edge='wrap', {GROUPED}", True, 274.0, 2, {98: 0.0, 99: 0.0}, id='strays-under-wrap-#1061'),
            pytest.param(f'edge=0, {GROUPED}', True, 262.0, 2, {98: 0.0, 99: 0.0}, id='strays-under-zero-#1061'),
            pytest.param(GROUPED, True, 1146.0, 4, {98: 0.0, 99: 0.0}, id='strays-bare-#1061'),
        ],
    )
    def test_an_edge_drops_the_rows_it_vacates_and_reads_no_group_from_another(
        self, edge, strays, objective, omissions, held
    ):
        """A partitioned edge vacates each season's first, and a snapshot in no season reaches nothing (#1061)."""
        sources = _with_strays(_seasons_sources()) if strays else _seasons_sources()
        spec = PARTITIONED.replace('EDGE', edge)
        with differential(spec, sources) as run:
            assert run.oracle == pytest.approx(objective, rel=RTOL), 'the optimum each edge makes, on both lanes'
            levels = primal_by_coordinate(run.result, 'soc', 'snapshot')
        with sps.build(pyyaml.safe_load(spec), sources) as built:
            omitted = {r['constraint']: r['rows_not_built'] for r in built.diagnostics().omissions.to_dicts()}
        assert omitted.get('season_balance', 0) == omissions, 'one dropped row per vacated position, not per axis'
        assert {snapshot: levels[snapshot] for snapshot in held} == pytest.approx(held), (
            'the levels the edge decides: a fill, a wrap, or a stray left in no balance'
        )
