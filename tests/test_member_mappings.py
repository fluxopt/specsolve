"""A mapping of a dimension with two members: read under a condition its row carries, on both lanes, and what its data must hold."""

from __future__ import annotations

import re

import polars as pl
import pytest

import specsolve as sps
from tests.helpers import by_coordinate, override, spec_mapping

#: Generators capped per zone, the zone a generator sits in depending on the period.
ZONAL = spec_mapping("""
dimensions:
  generator: {dtype: str}
  period: {dtype: int, ordered: true}
  zone: {dtype: str}
  zone_of: {over: [generator, period], missing: absent}
mappings:
  zone_of: {zone: {dim: zone}}
parameters:
  cost: {dims: [generator]}
  zone_cap: {dims: [period, zone]}
  demand: {dims: [period]}
variables:
  p: {dims: [generator, period], bounds: {lower: 0}}
constraints:
  zonal: {dims: [period, zone], expression: 'sum(p, over=generator, by=zone_of[zone]) <= zone_cap'}
  meet_demand: {dims: [period], expression: 'sum(p, over=generator) >= demand'}
objective: {sense: minimize, expression: sum(p * cost)}
""")

#: A ramp from the period before, inside the season a generator is in at that period.
SEASONAL = spec_mapping("""
dimensions:
  generator: {dtype: str}
  period: {dtype: int, ordered: true}
  season: {dtype: str}
  gen_period: {over: [generator, period], missing: absent}
mappings:
  gen_period: {season: {dim: season, missing: absent}}
variables:
  p: {dims: [generator, period], bounds: {lower: 0, upper: 5}}
constraints:
  rule:
    dims: [generator, period]
    expression: p <= shift(p, along=period, offset=1, edge=0, within=gen_period[season]) + 1
objective: {sense: maximize, expression: sum(p)}
""")


def _zone_of(generator: list[str], period: list[int], zone: list[str]) -> pl.DataFrame:
    return pl.DataFrame({'generator': generator, 'period': period, 'zone': zone})


def _zonal_sources(zone_of: pl.DataFrame | None = None, **replaced) -> dict:
    """``ZONAL``'s data: g1 in zone n in period 1 and both in zone s otherwise, with *replaced* in its place.

    *zone_of* is both the pairs of ``zone_of`` and the table of its mapping ``zone``.
    """
    if zone_of is None:
        zone_of = _zone_of(['g1', 'g1', 'g2', 'g2'], [1, 2, 1, 2], ['n', 's', 's', 's'])
    return {
        'generator': ['g1', 'g2'],
        'period': [1, 2],
        'zone': ['n', 's'],
        'zone_of': zone_of,
        'zone_of.zone': zone_of,
        'cost': pl.DataFrame({'generator': ['g1', 'g2'], 'value': [1.0, 2.0]}),
        'zone_cap': pl.DataFrame(
            {'period': [1, 1, 2, 2], 'zone': ['n', 's', 'n', 's'], 'value': [4.0, 10.0, 10.0, 6.0]}
        ),
        'demand': pl.DataFrame({'period': [1, 2], 'value': [10.0, 5.0]}),
    } | replaced


def _seasonal_sources() -> dict:
    """g1 in summer for periods 1 and 2 and winter after; g2 in summer for period 1 alone."""
    season_of = pl.DataFrame(
        {
            'generator': ['g1'] * 4 + ['g2'] * 4,
            'period': [1, 2, 3, 4] * 2,
            'season': ['summer', 'summer', 'winter', 'winter', 'summer', 'winter', 'winter', 'winter'],
        }
    )
    return {
        'generator': ['g1', 'g2'],
        'period': [1, 2, 3, 4],
        'season': ['summer', 'winter'],
        'gen_period': season_of.select('generator', 'period'),
        'gen_period.season': season_of,
    }


class TestContract:
    class TestAMapKeyedByAPairIsReadAtThePair:
        def test_a_map_keyed_by_two_columns_groups_per_condition(self):
            """Period 1 caps g1 at 4 in zone n, and period 2 puts both generators in zone s, where the cheaper g1 serves it all."""
            from tests.differential import differential

            with differential(ZONAL, _zonal_sources(), lp=True) as run:
                assert run.result.objective == pytest.approx(21.0, rel=1e-9, abs=1e-9), (
                    'g1 runs to its cap of 4 in period 1 and serves period 2 alone'
                )
                assert by_coordinate(run.result.primal('p')) == pytest.approx(
                    {('g1', '1'): 4.0, ('g1', '2'): 5.0, ('g2', '1'): 6.0, ('g2', '2'): 0.0}, rel=1e-9, abs=1e-9
                ), 'g1 runs to its zone n cap in period 1 and serves period 2 alone'

        def test_a_pair_the_map_leaves_out_is_in_no_group(self):
            """An unmapped pair is not an unmapped label, so no cap reaches g1 in period 1 and period 2 is untouched."""
            from tests.differential import differential

            sources = _zonal_sources(zone_of=_zone_of(['g1', 'g2', 'g2'], [2, 1, 2], ['s', 's', 's']))
            with differential(ZONAL, sources, lp=True) as run:
                assert run.result.objective == pytest.approx(15.0, rel=1e-9, abs=1e-9), (
                    'g1 serves both periods, uncapped in period 1'
                )
                assert by_coordinate(run.result.primal('p')) == pytest.approx(
                    {('g1', '1'): 10.0, ('g1', '2'): 5.0, ('g2', '1'): 0.0, ('g2', '2'): 0.0}, rel=1e-9, abs=1e-9
                ), 'g1 serves both periods, uncapped in period 1'

        def test_a_pullback_reads_a_map_keyed_by_two_columns_at_the_row_it_stands_on(self):
            """at(by=) reads the cap of this generator's zone in this period, so (g2, 1) reads zone s."""
            from tests.differential import differential

            spec = override(
                ZONAL,
                **{
                    'constraints.zonal': {
                        'dims': ['generator', 'period'],
                        'expression': 'p <= at(zone_cap, by=zone_of[zone])',
                    }
                },
            )
            with differential(spec, _zonal_sources(), lp=True) as run:
                assert run.result.objective == pytest.approx(21.0, rel=1e-9, abs=1e-9), (
                    'g1 runs to its cap of 4 in period 1 and serves period 2 alone'
                )
                assert by_coordinate(run.result.primal('p')) == pytest.approx(
                    {('g1', '1'): 4.0, ('g1', '2'): 5.0, ('g2', '1'): 6.0, ('g2', '2'): 0.0}, rel=1e-9, abs=1e-9
                ), 'g1 runs to its zone n cap in period 1 and serves period 2 alone'

        def test_a_pair_supplied_twice_is_refused(self):
            """A pair is one label of zone_of, so a second row for one pair lists a label twice."""
            zone_of = _zone_of(['g1', 'g1', 'g2', 'g2', 'g1'], [1, 2, 1, 2, 1], ['n', 's', 's', 's', 'n'])
            with pytest.raises(
                sps.errors.DataError,
                match=re.escape("dimension 'zone_of' holds 1 key(s) more than once: generator=g1, period=1"),
            ):
                sps.solve(ZONAL, _zonal_sources(zone_of=zone_of))

        def test_a_map_keyed_by_two_columns_short_of_a_key_column_is_refused(self):
            """Every member arrives as a column, and the message names the ones it wants."""
            zone_of = pl.DataFrame({'generator': ['g1', 'g1', 'g2', 'g2'], 'zone': ['n', 's', 's', 's']})
            with pytest.raises(
                sps.errors.DataError,
                match=re.escape("dimension 'zone_of' must carry the columns ['generator', 'period']"),
            ):
                sps.solve(ZONAL, _zonal_sources(zone_of=zone_of))

    class TestAPartitionByAMappingOfADimensionWithMembers:
        @pytest.mark.parametrize(
            ('patch', 'objective', 'primal'),
            [
                pytest.param(
                    {},
                    13.0,
                    {
                        ('g1', '1'): 1.0,
                        ('g1', '2'): 2.0,
                        ('g1', '3'): 1.0,
                        ('g1', '4'): 2.0,
                        ('g2', '1'): 1.0,
                        ('g2', '2'): 1.0,
                        ('g2', '3'): 2.0,
                        ('g2', '4'): 3.0,
                    },
                    id='a-shift',
                ),
                pytest.param(
                    {
                        'constraints.rule.expression': (
                            'sum_back(p, along=period, window=2, within=gen_period[season]) <= 3'
                        )
                    },
                    15.0,
                    None,
                    id='a-window',
                ),
                pytest.param(
                    {
                        'constraints.rule': {
                            'dims': ['generator', 'period'],
                            'where': 'position(period, within=gen_period[season]) == 0',
                            'expression': 'p <= 0',
                        }
                    },
                    20.0,
                    {
                        ('g1', '1'): 0.0,
                        ('g1', '2'): 5.0,
                        ('g1', '3'): 0.0,
                        ('g1', '4'): 5.0,
                        ('g2', '1'): 0.0,
                        ('g2', '2'): 0.0,
                        ('g2', '3'): 5.0,
                        ('g2', '4'): 5.0,
                    },
                    id='a-position',
                ),
            ],
        )
        def test_a_partition_by_a_mapping_of_a_dimension_with_members_walks_inside_each_generators_own_seasons(
            self, patch, objective, primal
        ):
            """A shift ramps from the edge of this generator's own season, so g2 ramps 1, 1, 2, 3, a window stops at that edge, and a position marks the generator's own first period of each season."""
            with sps.solve(override(SEASONAL, **patch), _seasonal_sources()) as result:
                assert result.objective == pytest.approx(objective, rel=1e-9, abs=1e-9), (
                    'each generator keeps to its own seasons'
                )
                if primal is not None:
                    assert by_coordinate(result.primal('p')) == pytest.approx(primal, rel=1e-9, abs=1e-9), (
                        'each generator keeps to its own seasons'
                    )


class TestRefusals:
    class TestAMapKeyedByAPairIsReadAtThePair:
        def test_a_key_column_naming_no_label_is_refused(self):
            """Both halves of the key are checked against their own dimension's labels."""
            zone_of = _zone_of(['g1', 'g1', 'g2', 'g2'], [9, 2, 1, 2], ['n', 's', 's', 's'])
            with pytest.raises(
                sps.errors.DataError,
                match="dimension 'zone_of' has value\\(s\\) in 'period' that are not 'period' labels: 9",
            ):
                sps.solve(ZONAL, _zonal_sources(zone_of=zone_of))


class TestEdgeCases:
    class TestAMapKeyedByAPairIsReadAtThePair:
        def test_a_where_reads_a_map_keyed_by_two_columns_at_both_key_dimensions(self):
            """zone_of[zone] == 'n' selects the pairs and not the generators, and only (g1, 1) sits in zone n."""
            from tests.differential import differential

            spec = override(ZONAL, **{'variables.p.where': "zone_of[zone] == 'n'"})
            sources = _zonal_sources(demand=pl.DataFrame({'period': [1, 2], 'value': [4.0, 0.0]}))
            with differential(spec, sources, lp=True) as run:
                assert run.result.objective == pytest.approx(4.0, rel=1e-9, abs=1e-9), (
                    'only (g1, 1) sits in zone n and serves its 4'
                )
                assert by_coordinate(run.result.primal('p')) == pytest.approx({('g1', '1'): 4.0}, rel=1e-9, abs=1e-9), (
                    'p exists at (g1, 1) alone'
                )
