"""``position(dim)``: a boundary named by where a row sits, along the axis or inside each group of a relation.

The optimum the page of ``examples/seasons.yaml`` quotes, and a snapshot in no season, are here too; each edge of a
shift and its refusals are in ``test_shift.py``.
"""

from __future__ import annotations

import re
from pathlib import Path

import polars as pl
import pytest
import yaml as pyyaml

import specsolve as sps
from specsolve.errors import DataError
from tests.helpers import EXAMPLES_DIR, RTOL, override, primal_by_coordinate, relation, spec_mapping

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


#: A store seeded at its first snapshot and carried along the rest, selling at a price that rises.
SEEDED = spec_mapping("""
dimensions:
  snapshot: {dtype: int, ordered: true}
parameters:
  soc_initial: {dims: []}
  inflow: {dims: [snapshot]}
  price: {dims: [snapshot]}
variables:
  soc: {dims: [snapshot], bounds: {lower: 0, upper: 100}}
  out: {dims: [snapshot], bounds: {lower: 0, upper: 100}}
constraints:
  soc_start:
    dims: [snapshot]
    where: position(snapshot) == 0
    expression: soc == soc_initial + inflow - out
  soc_carry:
    dims: [snapshot]
    where: position(snapshot) != 0
    expression: soc == shift(soc, along=snapshot, offset=1) + inflow - out
objective: {sense: maximize, expression: 'sum(out * price, over=snapshot)'}
""")

#: `soc` pinned to 5 where the condition a test writes in place of ``WHERE`` holds, and kept at 0 elsewhere.
PINNED = Path(__file__).parent / 'specs' / 'position_of_dim_pinned.yaml'

SEASONS = EXAMPLES_DIR / 'seasons.yaml'
SEASONS_PAGE = Path('docs/examples/seasons.md')


def _partitioned(edge: str) -> str:
    return PARTITIONED.replace('EDGE', edge)


def _seeded_sources(*snapshots: int) -> dict:
    """Twenty units to start, five flowing in at each of *snapshots*, sold at 1, 2 and 3."""
    return {
        'snapshot': list(snapshots),
        'soc_initial': 20.0,
        'inflow': pl.DataFrame({'snapshot': list(snapshots), 'value': [5.0, 5.0, 5.0]}),
        'price': pl.DataFrame({'snapshot': list(snapshots), 'value': [1.0, 2.0, 3.0]}),
    }


def _pinned(where: str, **patch) -> dict:
    """[`PINNED`][] with `pin` placed where *where* holds."""
    return override(spec_mapping(PINNED), **{'constraints.pin.where': where}, **patch)


def _pinned_sources() -> dict[str, pl.DataFrame]:
    """Two periods of two and three snapshots, and snapshot 99 in neither."""
    snapshots = [10, 11, 20, 21, 22, 99]
    return {
        'snapshot': pl.DataFrame({'snapshot': snapshots}),
        'period_of': relation('snapshot', 'period', snapshots[:5], [0, 0, 1, 1, 1]),
        'period': pl.DataFrame({'period': [0, 1]}),
        'price': pl.DataFrame({'snapshot': snapshots, 'value': [1.0] * 6}),
    }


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
    class TestABoundaryAlongTheAxis:
        def test_a_boundary_survives_the_snapshots_being_relabelled(self):
            """On snapshots that start at 4 the seeded row ties the first level to soc_initial, so 35 units exist and all leave last."""
            from tests.differential import differential

            with differential(SEEDED, _seeded_sources(4, 5, 6), lp=True) as run:
                assert run.result.objective == pytest.approx(105.0, rel=1e-9, abs=1e-9), '35 units sold at 3'
                assert primal_by_coordinate(run.result, 'soc', 'snapshot') == pytest.approx(
                    {4: 25.0, 5: 30.0, 6: 0.0}, rel=1e-9, abs=1e-9
                ), 'the store fills until the last snapshot and empties there'

        def test_a_negative_position_counts_from_the_end(self):
            """-1 is the last coordinate, and ten left in storage at the end is ten not sold at the top price."""
            from tests.differential import differential

            final = {'dims': ['snapshot'], 'where': 'position(snapshot) == -1', 'expression': 'soc >= 10'}
            with differential(
                override(SEEDED, **{'constraints.soc_final': final}), _seeded_sources(4, 5, 6), lp=True
            ) as run:
                assert run.result.objective == pytest.approx(75.0, rel=1e-9, abs=1e-9), '25 units sold at 3'

        @pytest.mark.parametrize(
            'where',
            [
                pytest.param('position(snapshot) == 3', id='past-the-end'),
                pytest.param('position(snapshot) == -4', id='past-the-start'),
            ],
        )
        def test_a_position_no_coordinate_occupies_is_an_error_at_bind(self, where):
            """Three snapshots hold positions 0..2 and -1..-3, and a position outside them is refused by both lanes, not matched nowhere."""
            from tests.differential import both_lanes_refuse

            spec = override(SEEDED, **{'constraints.soc_start.where': where})
            both_lanes_refuse(spec, _seeded_sources(4, 5, 6), re.escape('which has 3 coordinate(s)'))

        def test_the_label_that_happens_to_be_first_is_not_the_rule(self):
            """The clause names the position, so the same model with the snapshots at 0..2 gives the same answer."""
            from tests.differential import differential

            with differential(SEEDED, _seeded_sources(0, 1, 2), lp=True) as run:
                assert run.result.objective == pytest.approx(105.0, rel=1e-9, abs=1e-9), 'the answer on 4, 5 and 6'

        def test_the_hardcoded_label_is_what_this_replaces(self):
            """A clause naming the label seeds no row on the relabelled snapshots, and solves to 420 against the true 105 (#707)."""
            spec = override(SEEDED, **{'constraints.soc_start.where': 'snapshot == 0'})
            sources = _seeded_sources(4, 5, 6) | {
                'snapshot': pl.DataFrame({'snapshot': [4, 5, 6]}),
                'soc_initial': pl.DataFrame({'value': [20.0]}),
            }
            with sps.solve(spec, sources) as result:
                assert result.status == 'ok'
                assert result.objective == pytest.approx(420.0, rel=1e-9, abs=1e-9), 'an unseeded first level'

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
            from tests.differential import differential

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
            from tests.differential import differential

            spec = _partitioned('within=season_of[season]')
            with differential(spec, _seasons_sources()) as run:
                assert run.result.is_ok, 'both lanes reach the same answer with two rows missing from it'
            with sps.build(pyyaml.safe_load(spec), _seasons_sources()) as built:
                omitted = {r['constraint']: r['rows_not_built'] for r in built.diagnostics().omissions.to_dicts()}
            assert omitted['season_balance'] == 2, 'one row per season, not one for the whole axis'

        def test_a_filled_partitioned_edge_builds_every_row(self):
            """`edge=0` per group: the row survives and its first snapshot starts empty."""
            from tests.differential import differential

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
            from tests.differential import differential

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
            from tests.differential import differential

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

        @pytest.mark.parametrize(
            ('where', 'soc'),
            [
                pytest.param(
                    'position(snapshot, within=period_of[period]) == 0',
                    {10: 5.0, 11: 0.0, 20: 5.0, 21: 0.0, 22: 0.0, 99: 0.0},
                    id='grouped',
                ),
                pytest.param(
                    'position(snapshot) == 0',
                    {10: 5.0, 11: 0.0, 20: 0.0, 21: 0.0, 22: 0.0, 99: 0.0},
                    id='ungrouped',
                ),
            ],
        )
        def test_each_group_is_seeded_at_its_own_first_position(self, where, soc):
            """A position counts inside each group, so the boundary is each period's first snapshot and not the first of all, while the ungrouped spelling still names one boundary for the axis."""
            from tests.differential import differential

            with differential(_pinned(where), _pinned_sources()) as run:
                assert primal_by_coordinate(run.result, 'soc', 'snapshot') == pytest.approx(soc, rel=1e-9, abs=1e-9), (
                    'soc is pinned to 5 at each boundary and nowhere else'
                )

        @pytest.mark.parametrize(
            ('where', 'soc'),
            [
                pytest.param(
                    'position(snapshot, within=period_of[period]) < 1',
                    {10: 5.0, 11: 0.0, 20: 5.0, 21: 0.0, 22: 0.0, 99: 0.0},
                    id='before',
                ),
                pytest.param(
                    'position(snapshot, within=period_of[period]) >= 1',
                    {10: 0.0, 11: 5.0, 20: 0.0, 21: 5.0, 22: 5.0, 99: 0.0},
                    id='at-or-after',
                ),
            ],
        )
        def test_a_comparator_reads_the_same_grouped_as_ungrouped(self, where, soc):
            """The offsets a row is compared through are signed, so >= reads at or after that position in each group, and < its complement, which an unsigned rank wrapped past zero would read backwards."""
            from tests.differential import differential

            with differential(_pinned(where), _pinned_sources()) as run:
                assert primal_by_coordinate(run.result, 'soc', 'snapshot') == pytest.approx(soc, rel=1e-9, abs=1e-9), (
                    'soc is pinned to 5 where the comparison holds in its group'
                )

        @pytest.mark.parametrize(
            ('within', 'says'),
            [
                pytest.param('price', 'position(within=price[...]) does not name a relation', id='by-a-parameter'),
                pytest.param('period', "'period' is a dimension, not a relation", id='by-a-dimension'),
                pytest.param('nowhere', 'position(within=nowhere[...]) does not name a relation', id='by-nothing'),
            ],
        )
        def test_by_takes_a_relation(self, within, says):
            """within= names a relation and its columns, as by= does in sum and at, or it is nothing."""
            with pytest.raises(sps.errors.LanguageError, match=re.escape(says)):
                sps.check(_pinned(f'position(snapshot, within={within}[period]) == 0'))

        def test_a_negative_position_is_each_group_s_last(self):
            """With periods of different lengths no single position is the last of both, and -1 per group is."""
            from tests.differential import differential

            with differential(_pinned('position(snapshot, within=period_of[period]) == -1'), _pinned_sources()) as run:
                assert primal_by_coordinate(run.result, 'soc', 'snapshot') == pytest.approx(
                    {10: 0.0, 11: 5.0, 20: 0.0, 21: 0.0, 22: 5.0, 99: 0.0}, rel=1e-9, abs=1e-9
                ), 'soc is pinned to 5 at the last snapshot of each period'

        @pytest.mark.parametrize(
            'where', [pytest.param('position(snapshot, within=period_of[period]) >= 0', id='everything')]
        )
        def test_a_coordinate_in_no_group_has_no_boundary(self, where):
            """Snapshot 99 maps nowhere, so a condition every grouped position meets still places no row on it."""
            from tests.differential import differential

            with differential(_pinned(where), _pinned_sources()) as run:
                assert primal_by_coordinate(run.result, 'soc', 'snapshot') == pytest.approx(
                    {10: 5.0, 11: 5.0, 20: 5.0, 21: 5.0, 22: 5.0, 99: 0.0}, rel=1e-9, abs=1e-9
                ), 'soc is pinned to 5 at every snapshot in a period, and 99 is in none'


class TestRefusals:
    class TestABoundaryAlongTheAxis:
        def test_a_position_along_a_dimension_the_entry_lacks_is_refused(self):
            """`position(dim)` yields an integer, so the dimension rule every where-comparison meets is the one that speaks."""
            spec = override(
                SEEDED,
                **{
                    'dimensions.other': {'dtype': 'int', 'ordered': True},
                    'constraints.soc_start.where': 'position(other) == 0',
                },
            )
            with pytest.raises(
                sps.errors.SpecsolveError,
                match=re.escape("where-dimension 'other' reads dims ['other'] outside the declared dims ['snapshot']"),
            ):
                sps.check(spec)

    class TestTheBoundaryOfEachGroup:
        def test_a_group_shorter_than_the_position_is_refused_on_both_lanes(self):
            """Position 2 exists in the three-snapshot period and not in the two-snapshot one, which would go unseeded."""
            from tests.oracle import specsolve_linopy

            spec = _pinned('position(snapshot, within=period_of[period]) == 2')
            for build in (sps.build, specsolve_linopy.build):
                with pytest.raises(DataError, match='1 of them are shorter than that'):
                    build(spec, _pinned_sources())

        def test_a_group_shorter_than_the_position_is_an_error_at_bind(self):
            """Position 2 exists in the three-snapshot period and not in the two-snapshot one, which would go unseeded."""
            with pytest.raises(DataError, match='1 of them are shorter than that'):
                sps.solve(_pinned('position(snapshot, within=period_of[period]) == 2'), _pinned_sources()).close()

        def test_a_relation_over_another_dimension_carries_no_position(self):
            """A relation over another dimension names groups no row of this one is in, so there is no position within one."""
            spec = _pinned(
                'position(snapshot, within=plant_period[period]) == 0',
                **{
                    'dimensions.plant': {'dtype': 'str'},
                    'relations.plant_period': {'key': 'plant', 'values': 'period'},
                },
            )
            with pytest.raises(sps.errors.LanguageError, match="'plant_period' has no key column over 'snapshot'"):
                sps.check(spec)

        def test_a_relation_over_another_dimension_cannot_partition_a_translation(self):
            """within= groups the axis being stepped along, or no coordinate has a neighbour in a group."""
            spec = override(
                spec_mapping(_partitioned("edge='wrap', within=plant_season[season]")),
                **{
                    'dimensions.plant': {'dtype': 'str'},
                    'relations.plant_season': {'key': 'plant', 'values': 'season'},
                },
            )
            with pytest.raises(sps.errors.SpecsolveError, match="'plant_season' has no key column over 'snapshot'"):
                sps.check(spec)


class TestEdgeCases:
    class TestTheBoundaryOfEachGroup:
        @pytest.mark.parametrize(
            ('where', 'patch', 'sources', 'soc'),
            [
                pytest.param(
                    'position(snapshot, within=period_of[period]) > 0'
                    ' AND position(snapshot, within=period_of[period]) != -1',
                    {},
                    {},
                    {10: 0.0, 11: 0.0, 20: 0.0, 21: 5.0, 22: 0.0, 99: 0.0},
                    id='by-one-column',
                ),
                pytest.param(
                    'position(snapshot, within=calendar[period]) == 0 OR position(snapshot, within=calendar[season]) == 0',
                    {
                        'dimensions.season': {'dtype': 'str'},
                        'relations.calendar': {'key': 'snapshot', 'values': ['period', 'season'], 'missing': 'absent'},
                    },
                    {
                        'calendar': pl.DataFrame(
                            {
                                'snapshot': [10, 11, 20, 21, 22],
                                'period': [0, 0, 1, 1, 1],
                                'season': ['w', 'w', 'w', 's', 's'],
                            }
                        ),
                        'season': pl.DataFrame({'season': ['w', 's']}),
                    },
                    {10: 5.0, 11: 0.0, 20: 5.0, 21: 5.0, 22: 0.0, 99: 0.0},
                    id='by-two-columns-of-one-relation',
                ),
            ],
        )
        def test_two_positions_in_one_condition_are_two_boundaries(self, where, patch, sources, soc):
            """Each comparison reads its own position and groups by its own column, so a group's interior is the one snapshot after its first and before its last, and 21 starts season s while it sits inside period 1 (#2368)."""
            from tests.differential import differential

            with differential(_pinned(where, **patch), _pinned_sources() | sources) as run:
                assert primal_by_coordinate(run.result, 'soc', 'snapshot') == pytest.approx(soc, rel=1e-9, abs=1e-9), (
                    'soc is pinned to 5 where either boundary holds'
                )
