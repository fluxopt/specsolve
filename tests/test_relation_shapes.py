"""Table shapes: a join onto a product, a dimension with members, two mappings into one dimension, and the refusals.

Where only the relational lane is checked, each optimum is hand-derived and the LP file re-solved to it. A join onto a
pair is in ``test_group_onto_a_pair.py``, and a self-map in ``test_self_map.py``.
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING, Any

import polars as pl
import pytest

import specsolve as sps
from tests.helpers import override, primal_by_coordinate, solve_written_file, spec_mapping

if TYPE_CHECKING:
    from pathlib import Path

#: Solver precision, as the differential harness holds it.
RTOL = 1e-9


def _solved(spec: dict[str, Any], sources: dict[str, Any], tmp_path: Path) -> tuple[float, dict[str, Any]]:
    """The objective the relational lane reaches, checked against the LP file it writes, and the primals asked for."""
    with sps.build(spec, sources) as model:
        model.write(tmp_path / 'model.lp')
        result = model.solve()
        assert result.is_ok, f'the relational lane reached no solution: {result.status}'
        objective = result.objective
        primals = {
            name: primal_by_coordinate(result, name, *spec['variables'][name]['dims']) for name in spec['variables']
        }
    assert solve_written_file(tmp_path / 'model.lp') == pytest.approx(objective, rel=RTOL), (
        'the written LP file re-solves to a different objective than the lane reached'
    )
    return objective, primals


def _narrowed_sum_spec(expression: str) -> dict:
    return {
        'dimensions': {'generator': {'dtype': 'str'}, 'bus': {'dtype': 'str'}},
        'mappings': {'generator': {'bus': {'dim': 'bus'}}},
        'parameters': {'load': {'dims': ['bus']}, 'cap': {'dims': ['bus']}},
        'variables': {'p': {'dims': ['generator'], 'bounds': {'lower': 0, 'upper': 10}}},
        'constraints': {'capped': {'dims': ['bus'], 'expression': expression}},
        'objective': {'sense': 'maximize', 'expression': 'sum(p)'},
    }


NARROWED_SUM_SOURCES = {
    'generator': ['g1', 'g2'],
    'bus': ['a', 'b'],
    'generator.bus': pl.DataFrame({'generator': ['g1', 'g2'], 'bus': ['a', 'b']}),
    'load': pl.DataFrame({'bus': ['a', 'b'], 'value': [1.0, 2.0]}),
    'cap': pl.DataFrame({'bus': ['a', 'b'], 'value': [4.0, 4.0]}),
}


#: A capacity per bus over the generators a dimension with members connects to it.
BARE = spec_mapping("""
dimensions:
  generator: {dtype: str}
  bus: {dtype: str}
  connection: {over: [generator, bus], missing: absent}
parameters:
  limit: {dims: [bus]}
  w: {dims: [generator]}
variables:
  p: {dims: [generator], bounds: {lower: 0, upper: 10}}
constraints:
  capped: {dims: [bus], expression: 'sum(p, over=generator, by=connection[bus]) <= limit'}
objective: {sense: maximize, expression: sum(p)}
""")


def _bare_sources() -> dict[str, Any]:
    """g1 connected to buses a and b, g2 to b alone, and nothing to c."""
    return {
        'generator': ['g1', 'g2'],
        'bus': ['a', 'b', 'c'],
        'connection': pl.DataFrame({'generator': ['g1', 'g1', 'g2'], 'bus': ['a', 'b', 'b']}),
        'limit': pl.DataFrame({'bus': ['a', 'b', 'c'], 'value': [5.0, 5.0, 5.0]}),
        'w': pl.DataFrame({'generator': ['g1', 'g2'], 'value': [1.0, 2.0]}),
    }


#: One start among four snapshots, opening a window over the snapshots a dimension with members covers from it.
OVER_A_DIMENSION_AND_ITS_ALIAS = spec_mapping("""
dimensions:
  snapshot: {dtype: int, ordered: true}
  start: {alias: snapshot}
  cover: {over: [start, snapshot], missing: absent}
parameters:
  cost: {dims: [snapshot]}
variables:
  s: {dims: [start], bounds: {lower: 0, upper: 1}}
  m: {dims: [snapshot], bounds: {lower: 0, upper: 1}}
constraints:
  window: {dims: [snapshot], expression: 'm == sum(s, over=start, by=cover[snapshot])'}
  once: {dims: [], expression: sum(s) == 1}
objective: {sense: minimize, expression: sum(m * cost)}
""")

#: A generator per peer of a bus in zone n, capped at its zone's capacity, where ``peer`` aliases ``bus``.
PEERS_IN_A_ZONE = spec_mapping("""
dimensions:
  bus: {dtype: str}
  peer: {alias: bus}
  zone: {dtype: str}
mappings:
  bus: {zone: {dim: zone}}
parameters:
  cap: {dims: [zone]}
variables:
  g: {dims: [peer], where: "peer[zone] == 'n'", bounds: {lower: 0, upper: 10}}
constraints:
  capped: {dims: [peer], where: "peer[zone] == 'n'", expression: 'g <= at(cap, by=peer[zone])'}
objective: {sense: maximize, expression: sum(g)}
""")

PERIODS = [1, 2, 3, 4]

#: Each generator's own seasons: `g1` splits the year in half, `g2` after one period.
SEASON_OF = pl.DataFrame(
    {
        'generator': ['g1'] * 4 + ['g2'] * 4,
        'period': PERIODS * 2,
        'season': ['summer', 'summer', 'winter', 'winter', 'summer', 'winter', 'winter', 'winter'],
    }
)


def _conditioned_partition_spec(constraint: dict[str, Any]) -> dict[str, Any]:
    return {
        'dimensions': {
            'generator': {'dtype': 'str'},
            'period': {'dtype': 'int', 'ordered': True},
            'season': {'dtype': 'str'},
            'gen_period': {'over': ['generator', 'period'], 'missing': 'absent'},
        },
        'mappings': {'gen_period': {'season': {'dim': 'season', 'missing': 'absent'}}},
        'parameters': {},
        'variables': {'p': {'dims': ['generator', 'period'], 'bounds': {'lower': 0, 'upper': 5}}},
        'constraints': {'rule': constraint},
        'objective': {'sense': 'maximize', 'expression': 'sum(p)'},
    }


def _conditioned_partition_sources() -> dict[str, Any]:
    return {
        'generator': ['g1', 'g2'],
        'period': PERIODS,
        'season': ['summer', 'winter'],
        'gen_period': SEASON_OF.select('generator', 'period'),
        'gen_period.season': SEASON_OF,
    }


#: A chain a → b → c, and a self-loop at c that the where excludes.
ENDS = pl.DataFrame({'line': ['l1', 'l2', 'l3'], 'bus0': ['a', 'b', 'c'], 'bus1': ['b', 'c', 'c']})


def _ends_spec() -> dict[str, Any]:
    return {
        'dimensions': {'line': {'dtype': 'str'}, 'bus': {'dtype': 'str'}},
        'mappings': {'line': {'bus0': {'dim': 'bus'}, 'bus1': {'dim': 'bus'}}},
        'parameters': {'load': {'dims': ['bus']}, 'cost': {'dims': ['bus']}},
        'variables': {
            'f': {'dims': ['line'], 'where': 'line[bus0] != line[bus1]', 'bounds': {'lower': 0, 'upper': 10}},
            'gen': {'dims': ['bus'], 'bounds': {'lower': 0, 'upper': 10}},
        },
        'constraints': {
            'balance': {
                'dims': ['bus'],
                'expression': ('gen + sum(f, over=line, by=line[bus1]) - sum(f, over=line, by=line[bus0]) == load'),
            }
        },
        'objective': {'sense': 'minimize', 'expression': 'sum(gen * cost)'},
    }


def _ends_sources() -> dict[str, Any]:
    return {
        'line': ['l1', 'l2', 'l3'],
        'bus': ['a', 'b', 'c'],
        'line.bus0': ENDS.select('line', 'bus0'),
        'line.bus1': ENDS.select('line', 'bus1'),
        'load': pl.DataFrame({'bus': ['a', 'b', 'c'], 'value': [0.0, 0.0, 5.0]}),
        'cost': pl.DataFrame({'bus': ['a', 'b', 'c'], 'value': [1.0, 2.0, 3.0]}),
    }


class TestContract:
    class TestSeveralValueColumns:
        """One join onto a product of dimensions."""

        def test_the_factor_over_the_landed_dimension_multiplies_outside(self, tmp_path):
            """The rewrite the refusal of a join onto a carried dimension names, and the answer it reaches."""
            spec = _narrowed_sum_spec('load * sum(p, over=generator, by=generator[bus]) <= cap')
            objective, primals = _solved(spec, NARROWED_SUM_SOURCES, tmp_path)
            assert primals['p'] == pytest.approx({'g1': 4.0, 'g2': 2.0}), "each generator weighed by its own bus's load"
            assert objective == pytest.approx(6.0, rel=RTOL), '4 under a load of 1, and 2 under a load of 2'

        def test_a_walk_onto_a_dimension_the_operand_carries_is_refused_and_names_the_rewrite(self):
            """A join brings the dimension it lands on, so an operand that already carries it is refused."""
            spec = _narrowed_sum_spec('sum(load * p, over=generator, by=generator[bus]) <= cap')
            says = "sum(by=generator[bus]) groups by ['bus'], which the expression already carries"
            with pytest.raises(sps.errors.DimensionError, match=re.escape(says)):
                sps.check(spec)

    class TestADimensionWithMembers:
        """A dimension with members, whose labels are the tuples it lists."""

        def test_a_sum_through_a_dimension_with_members_counts_a_member_in_every_group_it_is_related_to(self):
            """g1 is connected to both buses, so its term is in two sums and bus b holds both generators under one limit."""
            from tests.differential import differential

            with differential(BARE, _bare_sources(), lp=True) as run:
                assert run.result.objective == pytest.approx(5.0, rel=1e-9, abs=1e-9), 'b caps g1 and g2 together at 5'

        def test_a_dimension_with_members_listing_a_tuple_twice_is_refused(self):
            """A label of a dimension with members is its whole tuple, so a tuple listed twice is one label twice."""
            twice = pl.DataFrame({'generator': ['g1', 'g1', 'g2', 'g1'], 'bus': ['a', 'b', 'b', 'a']})
            says = "dimension 'connection' holds 1 tuple(s) more than once: bus=a, generator=g1"
            with pytest.raises(sps.errors.DataError, match=re.escape(says)):
                sps.solve(BARE, _bare_sources() | {'connection': twice}).close()

    class TestAPartitionByAConditionedMap:
        """A mapping of a dimension with members, keyed on more than the dimension it joins on."""

        def test_a_shift_grouped_by_a_conditioned_map_stays_inside_each_generators_own_season(self, tmp_path):
            """The neighbour is the period before in this generator's season, so each season ramps from its own edge."""
            spec = _conditioned_partition_spec(
                {
                    'dims': ['generator', 'period'],
                    'expression': 'p <= shift(p, along=period, offset=1, edge=0, within=gen_period[season]) + 1',
                }
            )
            objective, primals = _solved(spec, _conditioned_partition_sources(), tmp_path)
            assert objective == pytest.approx(13.0, rel=RTOL), "g1's 1 + 2 twice, and g2's 1 beside 1 + 2 + 3"
            assert primals['p'][('g2', 4)] == pytest.approx(3.0), "the third period of g2's winter ramps to 3"
            assert primals['p'][('g1', 3)] == pytest.approx(1.0), "g1's winter restarts from its edge"

        def test_a_window_grouped_by_a_conditioned_map_stops_at_each_generators_own_season_edge(self, tmp_path):
            """A window of two stays inside each (generator, season) group; across the axis it reaches 6 a generator."""
            spec = _conditioned_partition_spec(
                {
                    'dims': ['generator', 'period'],
                    'expression': 'sum_back(p, along=period, window=2, within=gen_period[season]) <= 3',
                }
            )
            objective, _primals = _solved(spec, _conditioned_partition_sources(), tmp_path)
            assert objective == pytest.approx(15.0, rel=RTOL), "g1's 3 per season, and g2's 3 beside 3 + 0 + 3"

        def test_a_position_grouped_by_a_conditioned_map_marks_each_generators_own_first_period(self, tmp_path):
            """`position(period, within=gen_period[season]) == 0` is the first period of each (generator, season) group."""
            spec = _conditioned_partition_spec(
                {
                    'dims': ['generator', 'period'],
                    'where': 'position(period, within=gen_period[season]) == 0',
                    'expression': 'p <= 0',
                }
            )
            objective, primals = _solved(spec, _conditioned_partition_sources(), tmp_path)
            pinned = sorted(coordinate for coordinate, value in primals['p'].items() if value == 0.0)
            assert pinned == [('g1', 1), ('g1', 3), ('g2', 1), ('g2', 2)], 'the first period of each generator-season'
            assert objective == pytest.approx(20.0, rel=RTOL), 'the four unpinned coordinates at their bound of 5'

        def test_a_pair_the_conditioned_partition_leaves_out_reaches_nothing(self, tmp_path):
            """`g2` in period 4 is in no season, so it has no neighbour, its row is not built and it runs to its bound."""
            sources = _conditioned_partition_sources()
            sources['gen_period.season'] = SEASON_OF.filter(~((pl.col('generator') == 'g2') & (pl.col('period') == 4)))
            spec = _conditioned_partition_spec(
                {
                    'dims': ['generator', 'period'],
                    'expression': 'p <= shift(p, along=period, offset=1, edge=0, within=gen_period[season]) + 1',
                }
            )
            objective, primals = _solved(spec, sources, tmp_path)
            assert primals['p'][('g2', 4)] == pytest.approx(5.0), 'in no group, so no rule reaches it'
            assert objective == pytest.approx(6.0 + (1.0 + 3.0) + 5.0, rel=RTOL), (
                "g1 unchanged, g2's shortened winter, and the ungrouped pair at its bound"
            )

    class TestTwoColumnsOverOneDimension:
        """A line's two ends, two mappings in one table."""

        def test_one_table_walked_to_each_of_its_two_ends_is_the_nodal_balance(self, tmp_path):
            """Flow enters at `bus1` and leaves at `bus0`, so the cheap generator at `a` serves the load at `c`."""
            objective, primals = _solved(_ends_spec(), _ends_sources(), tmp_path)
            assert objective == pytest.approx(5.0, rel=RTOL), 'the load at c served from a at cost 1'
            assert primals['gen'] == pytest.approx({'a': 5.0, 'b': 0.0, 'c': 0.0}), 'the cheapest bus generates it all'
            assert primals['f'] == pytest.approx({'l1': 5.0, 'l2': 5.0}), (
                'along the chain, and the self-loop has no column'
            )

        def test_a_where_compares_two_mappings_of_one_subject_row_by_row(self):
            """line[bus0] != line[bus1] excludes the self-loop l3 and nothing else."""
            with sps.solve(_ends_spec(), _ends_sources()) as result:
                assert primal_by_coordinate(result, 'f', 'line') == pytest.approx(
                    {'l1': 5.0, 'l2': 5.0}, rel=1e-9, abs=1e-9
                ), 'l1 and l2 carry the load, and l3 has no column'

        def test_both_lanes_carry_a_member_through_a_dimension_with_members_over_a_dimension_and_its_alias(self):
            """start is an alias of snapshot, and the one start made opens the cheapest window, from 1 over 1 and 2."""
            from tests.differential import differential

            sources = {
                'snapshot': [0, 1, 2, 3],
                'cover': pl.DataFrame({'start': [0, 0, 1, 1, 2, 2, 3], 'snapshot': [0, 1, 1, 2, 2, 3, 3]}),
                'cost': pl.DataFrame({'snapshot': [0, 1, 2, 3], 'value': [5.0, 1.0, 1.0, 5.0]}),
            }
            with differential(OVER_A_DIMENSION_AND_ITS_ALIAS, sources) as run:
                assert run.result.objective == pytest.approx(2.0, rel=1e-9, abs=1e-9), 'the window over 1 and 2'

    class TestAnAlias:
        """An alias of a dimension, read through the mappings of that dimension."""

        def test_an_alias_reads_the_mappings_of_its_dimension(self):
            """peer aliases bus, so peer[zone] reads the source of bus[zone], and only a and b sit in zone n, each capped at its 3."""
            from tests.differential import differential

            sources = {
                'bus': ['a', 'b', 'c'],
                'zone': ['n', 's'],
                'bus.zone': pl.DataFrame({'bus': ['a', 'b', 'c'], 'zone': ['n', 'n', 's']}),
                'cap': pl.DataFrame({'zone': ['n', 's'], 'value': [3.0, 4.0]}),
            }
            with differential(PEERS_IN_A_ZONE, sources) as run:
                assert run.result.objective == pytest.approx(6.0, rel=1e-9, abs=1e-9), 'a and b at 3 each'
                assert primal_by_coordinate(run.result, 'g', 'peer') == pytest.approx(
                    {'a': 3.0, 'b': 3.0}, rel=1e-9, abs=1e-9
                ), 'only a and b sit in zone n, and c has no column'


class TestEdgeCases:
    class TestADimensionWithMembers:
        """A dimension with members, whose labels are the tuples it lists."""

        def test_a_constant_summed_through_a_dimension_with_members_reads_zero_where_nothing_reaches(self):
            """The weights land on every bus a label reaches, a reads g1 alone, b both, and c the empty sum."""
            from tests.differential import differential

            spec = override(
                BARE,
                **{
                    'variables.x': {'dims': ['bus'], 'bounds': {'lower': 0, 'upper': 10}},
                    'constraints.under': {
                        'dims': ['bus'],
                        'expression': 'x <= sum(w, over=generator, by=connection[bus])',
                    },
                    'objective.expression': 'sum(x)',
                },
            )
            with differential(spec, _bare_sources(), lp=True) as run:
                assert run.result.objective == pytest.approx(4.0, rel=1e-9, abs=1e-9), '1 at a and 3 at b'
                assert primal_by_coordinate(run.result, 'x', 'bus') == pytest.approx(
                    {'a': 1.0, 'b': 3.0, 'c': 0.0}, rel=1e-9, abs=1e-9
                ), 'each bus capped by the weights of the generators connected to it'

        def test_both_lanes_keep_the_tuples_a_where_on_a_dimension_with_members_lists(self):
            """The linopy lane reads a where on the members as the relational lane does, one column per listed tuple, rather than crashing (#1897)."""
            from tests.differential import differential

            spec = override(
                BARE,
                variables={
                    'x': {
                        'dims': ['generator', 'bus'],
                        'where': 'connection[bus, generator]',
                        'bounds': {'lower': 0, 'upper': 1},
                    }
                },
                constraints={},
                **{'objective.expression': 'sum(x)'},
            )
            with differential(spec, _bare_sources(), lp=True) as run:
                assert run.result.objective == pytest.approx(3.0, rel=1e-9, abs=1e-9), 'one column per related pair'
                assert primal_by_coordinate(run.result, 'x', 'bus', 'generator') == pytest.approx(
                    {('a', 'g1'): 1.0, ('b', 'g1'): 1.0, ('b', 'g2'): 1.0}, rel=1e-9, abs=1e-9
                ), 'each related pair at its bound, and no other'
