"""``position(dim)`` over ``examples/seasons.yaml``: the optimum its page quotes, and a snapshot in no season.

A boundary by position, along the axis and inside each group, each edge and its refusals are in
``frozen/position_of_dim.yaml`` and ``frozen/shift.yaml``.
"""

from __future__ import annotations

from pathlib import Path

import polars as pl
import pytest
import yaml as pyyaml

import specsolve as sps
from specsolve.errors import DataError
from tests.conftest import EXAMPLES_DIR, override, primal_by_coordinate, raw_of, relation
from tests.differential import RTOL, differential
from tests.oracle import specsolve_linopy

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


SEASONS = EXAMPLES_DIR / 'seasons.yaml'
SEASONS_PAGE = Path('docs/examples/seasons.md')


def _partitioned(edge: str) -> str:
    return PARTITIONED.replace('EDGE', edge)


def _seasons_sources() -> dict[str, pl.DataFrame]:
    """Snapshots numbered from 1 and seasons of four and three, so no label and no one position bounds both."""
    snapshots = [1, 2, 3, 4, 5, 6, 7]
    return {
        'snapshot': pl.DataFrame({'snapshot': snapshots}),
        'season_of': relation('snapshot', 'season', snapshots, ['winter'] * 4 + ['summer'] * 3),
        'season': pl.DataFrame({'season': ['winter', 'summer']}),
        'inflow': pl.DataFrame({'snapshot': snapshots, 'value': [0.0, 10.0, 0.0, 0.0, 0.0, 6.0, 0.0]}),
        'price': pl.DataFrame({'snapshot': snapshots, 'value': [1.0, 2.0, 5.0, 3.0, 4.0, 1.0, 2.0]}),
    }


class TestContract:
    class TestTheTeachingModel:
        def test_the_seasons_page_number(self):
            """Winter closes where it opened, and summer sells 6 a snapshot before its own inflow arrives."""
            with sps.solve(EXAMPLES_DIR / 'seasons.yaml', _seasons_sources()) as result:
                assert result.objective == pytest.approx(74.0), 'winter 50 and summer 24'
                released = primal_by_coordinate(result, 'release', 'snapshot')
                held = primal_by_coordinate(result, 'soc', 'snapshot')
            assert (released[3], held[4], released[5], held[7]) == pytest.approx((10.0, 0.0, 6.0, 6.0)), (
                'winter sells at its best price and hands summer nothing; summer sells 6 early and closes on 6'
            )
            assert '74.0' in Path('docs/examples/seasons.md').read_text(), 'the page quotes another optimum'

        def test_both_lanes_agree_on_the_seasons_page_number(self):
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

        def test_a_bare_partitioned_shift_vacates_each_group_s_first(self):
            """Bare, the vacated position is each season's first and takes its row with it, so two rows drop."""
            spec = _partitioned('within=season_of[season]')
            with differential(spec, _seasons_sources()) as run:
                assert run.result.is_ok, 'both lanes reach the same answer with two rows missing from it'
            with sps.build(pyyaml.safe_load(spec), _seasons_sources()) as built:
                omitted = {r['constraint']: r['rows_not_built'] for r in built.diagnostics().omissions.to_dicts()}
            assert omitted['season_balance'] == 2, 'one row per season, not one for the whole axis'

        def test_a_filled_partitioned_edge_builds_every_row(self):
            """`edge=0` per group: the row survives and its first snapshot starts empty."""
            spec = _partitioned('edge=0, within=season_of[season]')
            with differential(spec, _seasons_sources()) as run:
                held = primal_by_coordinate(run.result, 'soc', 'snapshot')
            with sps.build(pyyaml.safe_load(spec), _seasons_sources()) as built:
                assert built.diagnostics().omissions.is_empty(), 'a filled edge builds every row'
            assert held[5] == pytest.approx(0.0), (
                "summer's first snapshot starts from the 0 its own edge was filled with"
            )

        def test_the_axis_wrap_is_a_different_model(self):
            """Wrapped over the whole axis, winter opens on summer's closing level, which is feasible, higher and wrong."""
            with differential(_partitioned("edge='wrap'"), _seasons_sources()) as run:
                assert run.oracle == pytest.approx(80.0, rel=RTOL), (
                    'the whole axis as one cycle, worth 6 more to winter'
                )
                held = primal_by_coordinate(run.result, 'soc', 'snapshot')
            assert held[1] == pytest.approx(6.0), "winter's first snapshot opens on what summer left"

            with differential(_partitioned("edge='wrap', within=season_of[season]"), _seasons_sources()) as run:
                assert run.oracle == pytest.approx(74.0, rel=RTOL), 'each season closed on itself, and 6 poorer for it'

    class TestTheBoundaryOfEachGroup:
        @pytest.mark.parametrize(
            ('edge', 'omissions'),
            [
                pytest.param("edge='wrap', within=season_of[season]", 2, id='wrap'),
                pytest.param('edge=0, within=season_of[season]', 2, id='zero'),
                pytest.param('within=season_of[season]', 4, id='bare'),
            ],
        )
        def test_coordinates_in_no_group_translate_from_nothing(self, edge, omissions):
            """Two snapshots the relation sends nowhere are in no group and reach nothing under any edge (#1061)."""
            sources = _seasons_sources()
            snapshots = [1, 2, 3, 4, 5, 6, 7, 98, 99]
            sources['snapshot'] = pl.DataFrame({'snapshot': snapshots})
            sources['season_of'] = relation(
                'snapshot', 'season', snapshots, ['winter'] * 4 + ['summer'] * 3 + [None, None]
            )
            for name in ('inflow', 'price'):
                sources[name] = pl.concat([sources[name], pl.DataFrame({'snapshot': [98, 99], 'value': [1.0, 1.0]})])

            spec = PARTITIONED.replace('EDGE', edge)
            with differential(spec, sources) as run:
                held = primal_by_coordinate(run.result, 'soc', 'snapshot')
            with sps.build(spec, sources) as built:
                omitted = {r['constraint']: r['rows_not_built'] for r in built.diagnostics().omissions.to_dicts()}

            assert omitted['season_balance'] == omissions, f'{edge}: the two group-less snapshots build no row'
            assert (held[98], held[99]) == pytest.approx((0.0, 0.0)), (
                f'{edge}: and their levels sit in no balance at all'
            )


class TestRefusals:
    class TestTheBoundaryOfEachGroup:
        def test_a_group_shorter_than_the_position_is_refused_on_both_lanes(self):
            """Position 2 exists in the three-snapshot period and not in the two-snapshot one, which would go unseeded."""
            spec = override(
                raw_of(Path('tests/frozen/models/position_of_dim_pinned.yaml')),
                **{'constraints.pin.where': 'position(snapshot, within=period_of[period]) == 2'},
            )
            snapshots = [10, 11, 20, 21, 22, 99]
            sources = {
                'snapshot': pl.DataFrame({'snapshot': snapshots}),
                'period_of': relation('snapshot', 'period', snapshots[:5], [0, 0, 1, 1, 1]),
                'period': pl.DataFrame({'period': [0, 1]}),
                'price': pl.DataFrame({'snapshot': snapshots, 'value': [1.0] * 6}),
            }
            for build in (sps.build, specsolve_linopy.build):
                with pytest.raises(DataError, match='1 of them are shorter than that'):
                    build(spec, sources)
