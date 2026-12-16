"""The table shapes only the relational lane is checked against: each optimum hand-derived, and the LP file re-solved to it.

A dimension with members on both lanes, a where over two columns and the two refusals are in ``frozen/dimension_tables.yaml``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import polars as pl
import pytest

import specsolve as sps
from specsolve.errors import DataError
from tests.conftest import primal_by_coordinate, solve_written_file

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


GENERATORS = ['g1', 'g2', 'g3', 'g4']

#: `g3` and `g4` share (b, wind), so a limit binds across two generators, and
#: nothing sits at (b, sun), which is the empty combination.
GEN_BT = pl.DataFrame(
    {'generator': GENERATORS, 'bus': ['a', 'a', 'b', 'b'], 'technology': ['wind', 'sun', 'wind', 'wind']}
)


def _two_value_spec(constraint: str, demand: float, headroom: bool = False) -> dict[str, Any]:
    spec: dict[str, Any] = {
        'dimensions': {'generator': {'dtype': 'str'}, 'bus': {'dtype': 'str'}, 'technology': {'dtype': 'str'}},
        'mappings': {'generator': {'bus': {'dim': 'bus'}, 'technology': {'dim': 'technology'}}},
        'parameters': {
            'cost': {'dims': ['generator']},
            'limit': {'dims': ['bus', 'technology']},
            'bonus': {'dims': ['generator']},
            'demand': {'dims': []},
        },
        'variables': {'p': {'dims': ['generator'], 'bounds': {'lower': 0, 'upper': 100}}},
        'constraints': {
            'capped': {'dims': ['bus', 'technology'], 'expression': constraint},
            'meet_demand': {'dims': [], 'expression': 'sum(p, over=generator) >= demand'},
        },
        'objective': {'sense': 'minimize', 'expression': 'sum(p * cost, over=generator)'},
    }
    if headroom:
        spec['variables']['headroom'] = {'dims': ['bus', 'technology'], 'bounds': {'lower': 0, 'upper': 100}}
        spec['objective']['expression'] += ' - sum(headroom)'
    return spec


def _two_value_sources(demand: float) -> dict[str, Any]:
    return {
        'generator': GENERATORS,
        'bus': ['a', 'b'],
        'technology': ['wind', 'sun'],
        'generator.bus': GEN_BT.select('generator', 'bus'),
        'generator.technology': GEN_BT.select('generator', 'technology'),
        'cost': pl.DataFrame({'generator': GENERATORS, 'value': [1.0, 2.0, 3.0, 4.0]}),
        'limit': pl.DataFrame(
            {'bus': ['a', 'a', 'b', 'b'], 'technology': ['wind', 'sun', 'wind', 'sun'], 'value': [10.0, 5.0, 7.0, 1.0]}
        ),
        'bonus': pl.DataFrame({'generator': GENERATORS, 'value': [1.0, 1.0, 1.0, 1.0]}),
        'demand': demand,
    }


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


class TestSeveralValueColumns:
    """One join onto a product of dimensions."""

    def test_a_sum_through_two_mappings_lands_on_a_product_of_dimensions(self, tmp_path):
        """One join lands on both value columns: (a, wind) caps `g1`, (a, sun) `g2`, and (b, wind) `g3` and `g4`."""
        spec = _two_value_spec('sum(p, over=generator, by=generator[bus, technology]) <= limit', demand=20)
        objective, primals = _solved(spec, _two_value_sources(20), tmp_path)
        assert objective == pytest.approx(35.0, rel=RTOL), (
            '10 at cost 1, 5 at cost 2, and 5 of the shared pair at cost 3'
        )
        assert primals['p'] == pytest.approx({'g1': 10.0, 'g2': 5.0, 'g3': 5.0, 'g4': 0.0}), (
            'each generator capped by the limit at the pair its row names, and the shared pair by one limit'
        )

    def test_a_pullback_reads_a_two_column_slot_at_each_generator(self, tmp_path):
        """`at()` is the adjoint, each generator's own limit, so `g3` and `g4` each take (b, wind)'s 7 and reach 24."""
        spec = _two_value_spec('p <= at(limit, by=generator[bus, technology])', demand=24)
        spec['constraints']['capped']['dims'] = ['generator']
        objective, primals = _solved(spec, _two_value_sources(24), tmp_path)
        assert objective == pytest.approx(10 * 1.0 + 5 * 2.0 + 7 * 3.0 + 2 * 4.0, rel=RTOL), (
            'each generator fills its own limit, cheapest first'
        )
        assert primals['p']['g4'] == pytest.approx(2.0), 'the dearest generator serves what the others cannot'

    def test_a_combination_no_member_lands_on_is_an_empty_sum_on_a_constant_side(self, tmp_path):
        """(b, sun) has no generator, so a constant grouped there is a zero rather than a gap that refuses the row."""
        spec = _two_value_spec(
            'headroom <= limit - sum(bonus, over=generator, by=generator[bus, technology])', demand=0, headroom=True
        )
        objective, primals = _solved(spec, _two_value_sources(0), tmp_path)
        assert primals['headroom'][('b', 'sun')] == pytest.approx(1.0), 'the empty combination is worth its whole limit'
        assert objective == pytest.approx(-(9.0 + 4.0 + 5.0 + 1.0), rel=RTOL), (
            'every other pair loses one bonus per generator sitting on it'
        )

    def test_the_factor_over_the_landed_dimension_multiplies_outside(self, tmp_path):
        """The rewrite the refusal of a join onto a carried dimension names, and the answer it reaches."""
        spec = _narrowed_sum_spec('load * sum(p, over=generator, by=generator[bus]) <= cap')
        objective, primals = _solved(spec, NARROWED_SUM_SOURCES, tmp_path)
        assert primals['p'] == pytest.approx({'g1': 4.0, 'g2': 2.0}), "each generator weighed by its own bus's load"
        assert objective == pytest.approx(6.0, rel=RTOL), '4 under a load of 1, and 2 under a load of 2'


#: `g1` reaches both buses, `g2` one, and nothing reaches `c`.
CONNECTION = pl.DataFrame({'generator': ['g1', 'g1', 'g2'], 'bus': ['a', 'b', 'b']})


def _members_spec() -> dict[str, Any]:
    return {
        'dimensions': {
            'generator': {'dtype': 'str'},
            'bus': {'dtype': 'str'},
            'connection': {'over': ['generator', 'bus']},
        },
        'parameters': {'limit': {'dims': ['bus']}, 'w': {'dims': ['generator']}},
        'variables': {'p': {'dims': ['generator'], 'bounds': {'lower': 0, 'upper': 10}}},
        'constraints': {
            'capped': {'dims': ['bus'], 'expression': 'sum(p, over=generator, by=connection[bus]) <= limit'}
        },
        'objective': {'sense': 'maximize', 'expression': 'sum(p)'},
    }


def _members_sources() -> dict[str, Any]:
    return {
        'generator': ['g1', 'g2'],
        'bus': ['a', 'b', 'c'],
        'connection': CONNECTION,
        'limit': pl.DataFrame({'bus': ['a', 'b', 'c'], 'value': [5.0, 5.0, 5.0]}),
        'w': pl.DataFrame({'generator': ['g1', 'g2'], 'value': [1.0, 2.0]}),
    }


class TestADimensionWithMembers:
    """Many-to-many."""

    def test_a_sum_through_a_dimension_with_members_counts_a_label_in_every_group_it_is_listed_with(self, tmp_path):
        """`g1` is connected to both buses, so its term is in two sums; landed once, `p2` would run alone to 10."""
        objective, primals = _solved(_members_spec(), _members_sources(), tmp_path)
        assert objective == pytest.approx(5.0, rel=RTOL), 'bus b holds both generators under one limit'
        assert primals['p']['g1'] + primals['p']['g2'] == pytest.approx(5.0), 'bus b holds both'

    def test_a_constant_summed_through_a_dimension_with_members_reads_zero_where_nothing_reaches(self, tmp_path):
        """The weights land on every bus a label reaches, and an unreached bus gets the empty sum."""
        spec = _members_spec()
        spec['variables']['x'] = {'dims': ['bus'], 'bounds': {'lower': 0, 'upper': 10}}
        spec['constraints']['under'] = {
            'dims': ['bus'],
            'expression': 'x <= sum(w, over=generator, by=connection[bus])',
        }
        spec['objective'] = {'sense': 'maximize', 'expression': 'sum(x)'}
        objective, primals = _solved(spec, _members_sources(), tmp_path)
        assert primals['x'] == pytest.approx({'a': 1.0, 'b': 3.0, 'c': 0.0}), (
            'a reads g1 alone, b reads both, and c — reached by nothing — reads the empty sum'
        )
        assert objective == pytest.approx(4.0, rel=RTOL), '1 at a, 3 at b, and the empty sum at c'

    def test_a_where_on_every_member_tests_that_a_tuple_is_listed(self, tmp_path):
        """`where: connection[bus, generator]` over `[generator, bus]` keeps the tuples the dimension lists and no other."""
        spec = _members_spec()
        spec['variables'] = {
            'x': {
                'dims': ['generator', 'bus'],
                'where': 'connection[bus, generator]',
                'bounds': {'lower': 0, 'upper': 1},
            }
        }
        spec['constraints'] = {}
        spec['objective'] = {'sense': 'maximize', 'expression': 'sum(x)'}
        objective, primals = _solved(spec, _members_sources(), tmp_path)
        assert sorted(primals['x']) == [('g1', 'a'), ('g1', 'b'), ('g2', 'b')], 'one column per listed tuple'
        assert objective == pytest.approx(3.0, rel=RTOL), 'one unit per listed tuple'


PERIODS = [1, 2, 3, 4]

#: Each generator's own seasons: `g1` splits the year in half, `g2` after one period.
SEASON_OF = pl.DataFrame(
    {
        'generator': ['g1'] * 4 + ['g2'] * 4,
        'period': PERIODS * 2,
        'season': ['summer', 'summer', 'winter', 'winter', 'summer', 'winter', 'winter', 'winter'],
    }
)


def _member_partition_spec(constraint: dict[str, Any]) -> dict[str, Any]:
    return {
        'dimensions': {
            'generator': {'dtype': 'str'},
            'period': {'dtype': 'int', 'ordered': True},
            'season': {'dtype': 'str'},
            'gen_period': {'over': ['generator', 'period']},
        },
        'mappings': {'gen_period': {'season': {'dim': 'season', 'missing': 'absent'}}},
        'parameters': {},
        'variables': {'p': {'dims': ['generator', 'period'], 'bounds': {'lower': 0, 'upper': 5}}},
        'constraints': {'rule': constraint},
        'objective': {'sense': 'maximize', 'expression': 'sum(p)'},
    }


def _member_partition_sources() -> dict[str, Any]:
    return {
        'generator': ['g1', 'g2'],
        'period': PERIODS,
        'season': ['summer', 'winter'],
        'gen_period': SEASON_OF.select('generator', 'period'),
        'gen_period.season': SEASON_OF,
    }


class TestAPartitionByAMappingOfADimensionWithMembers:
    """A mapping of a dimension with members, keyed on more than the dimension it joins on."""

    def test_a_shift_grouped_by_a_mapping_of_a_dimension_with_members_stays_inside_each_generators_own_season(
        self, tmp_path
    ):
        """The neighbour is the period before in this generator's season, so each season ramps from its own edge."""
        spec = _member_partition_spec(
            {
                'dims': ['generator', 'period'],
                'expression': 'p <= shift(p, along=period, offset=1, edge=0, within=gen_period[season]) + 1',
            }
        )
        objective, primals = _solved(spec, _member_partition_sources(), tmp_path)
        assert objective == pytest.approx(13.0, rel=RTOL), "g1's 1 + 2 twice, and g2's 1 beside 1 + 2 + 3"
        assert primals['p'][('g2', 4)] == pytest.approx(3.0), "the third period of g2's winter ramps to 3"
        assert primals['p'][('g1', 3)] == pytest.approx(1.0), "g1's winter restarts from its edge"

    def test_a_window_grouped_by_a_mapping_of_a_dimension_with_members_stops_at_each_generators_own_season_edge(
        self, tmp_path
    ):
        """A window of two stays inside each (generator, season) group; across the axis it reaches 6 a generator."""
        spec = _member_partition_spec(
            {
                'dims': ['generator', 'period'],
                'expression': 'sum_back(p, along=period, window=2, within=gen_period[season]) <= 3',
            }
        )
        objective, _primals = _solved(spec, _member_partition_sources(), tmp_path)
        assert objective == pytest.approx(15.0, rel=RTOL), "g1's 3 per season, and g2's 3 beside 3 + 0 + 3"

    def test_a_position_grouped_by_a_mapping_of_a_dimension_with_members_marks_each_generators_own_first_period(
        self, tmp_path
    ):
        """`position(period, within=gen_period[season]) == 0` is the first period of each (generator, season) group."""
        spec = _member_partition_spec(
            {
                'dims': ['generator', 'period'],
                'where': 'position(period, within=gen_period[season]) == 0',
                'expression': 'p <= 0',
            }
        )
        objective, primals = _solved(spec, _member_partition_sources(), tmp_path)
        pinned = sorted(coordinate for coordinate, value in primals['p'].items() if value == 0.0)
        assert pinned == [('g1', 1), ('g1', 3), ('g2', 1), ('g2', 2)], 'the first period of each generator-season'
        assert objective == pytest.approx(20.0, rel=RTOL), 'the four unpinned coordinates at their bound of 5'

    def test_a_tuple_the_mapping_leaves_out_reaches_nothing(self, tmp_path):
        """`g2` in period 4 is in no season, so it has no neighbour, its row is not built and it runs to its bound."""
        sources = _member_partition_sources()
        sources['gen_period.season'] = SEASON_OF.filter(~((pl.col('generator') == 'g2') & (pl.col('period') == 4)))
        spec = _member_partition_spec(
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


SNAPSHOTS = [0, 1, 2]

#: Snapshot 0 stands for itself and for 1; snapshot 2 stands for itself.
REP_OF = pl.DataFrame({'snapshot': SNAPSHOTS, 'rep': [0, 0, 2]})


def _self_map_spec(constraints: dict[str, Any]) -> dict[str, Any]:
    return {
        'dimensions': {'snapshot': {'dtype': 'int', 'ordered': True}},
        'mappings': {'snapshot': {'rep': {'dim': 'snapshot'}}},
        'parameters': {'price': {'dims': ['snapshot']}},
        'variables': {'p': {'dims': ['snapshot'], 'bounds': {'lower': 0, 'upper': 5}}},
        'constraints': constraints,
        'objective': {'sense': 'maximize', 'expression': 'sum(p * price)'},
    }


def _self_map_sources() -> dict[str, Any]:
    return {
        'snapshot': SNAPSHOTS,
        'snapshot.rep': REP_OF,
        'price': pl.DataFrame({'snapshot': SNAPSHOTS, 'value': [1.0, 2.0, 3.0]}),
    }


class TestAPartitionByASelfMap:
    def test_a_shift_partitioned_by_a_self_map_walks_inside_each_representatives_group(self, tmp_path):
        """The snapshots one representative stands for are one group, and the shift stays inside it."""
        spec = _self_map_spec(
            {
                'ramp': {
                    'dims': ['snapshot'],
                    'expression': 'p <= shift(p, along=snapshot, offset=1, edge=0, within=snapshot[rep]) + 1',
                }
            }
        )
        objective, primals = _solved(spec, _self_map_sources(), tmp_path)
        assert objective == pytest.approx(8.0, rel=RTOL), '1 + 4 + 3 under the ramp inside each group'
        assert primals['p'] == pytest.approx({0: 1.0, 1: 2.0, 2: 1.0}), (
            'the pair ramps 1 then 2, the singleton stays at 1'
        )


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


class TestTwoColumnsOverOneDimension:
    """A line's two ends, two mappings in one table."""

    def test_one_table_walked_to_each_of_its_two_ends_is_the_nodal_balance(self, tmp_path):
        """Flow enters at `bus1` and leaves at `bus0`, so the cheap generator at `a` serves the load at `c`."""
        objective, primals = _solved(_ends_spec(), _ends_sources(), tmp_path)
        assert objective == pytest.approx(5.0, rel=RTOL), 'the load at c served from a at cost 1'
        assert primals['gen'] == pytest.approx({'a': 5.0, 'b': 0.0, 'c': 0.0}), 'the cheapest bus generates it all'
        assert primals['f'] == pytest.approx({'l1': 5.0, 'l2': 5.0}), 'along the chain, and the self-loop has no column'


UNITS_SPEC = {
    'dimensions': {'period': {'dtype': 'int'}, 'plant': {}, 'unit': {'over': ['plant', 'period']}},
    'parameters': {'cap': {'dims': ['unit']}},
    'variables': {'x': {'dims': ['unit'], 'bounds': {'lower': 0, 'upper': 10}}},
    'constraints': {'capped': {'dims': ['unit'], 'expression': 'x <= cap'}},
    'objective': {'sense': 'maximize', 'expression': 'sum(x)'},
}
UNITS = {'period': [1, 2], 'plant': ['a', 'b'], 'unit': pl.DataFrame({'period': [1, 1, 2], 'plant': ['a', 'b', 'a']})}


class TestALabelOfADimensionWithMembers:
    """A label of a dimension with members is a struct of its members, its fields in the order they sort in."""

    def test_a_dict_is_keyed_by_a_tuple_of_the_members_in_field_order(self):
        cap = {(1, 'a'): 1.0, (1, 'b'): 2.0, (2, 'a'): 4.0}
        with sps.solve(UNITS_SPEC, {**UNITS, 'cap': cap}) as result:
            assert result.objective == pytest.approx(7.0, rel=RTOL), 'each tuple key caps its own unit'

    @pytest.mark.parametrize(
        'key',
        [pytest.param(('a', 1, 'x'), id='a-tuple-of-three'), pytest.param('a', id='a-bare-label')],
    )
    def test_a_dict_key_that_is_no_tuple_of_the_members_is_refused(self, key):
        with pytest.raises(DataError, match=r'Key it by a tuple of them, in that order'):
            sps.build(UNITS_SPEC, {**UNITS, 'cap': {key: 1.0}})

    def test_a_result_gives_a_tuple_per_label_in_pandas(self):
        pytest.importorskip('pandas')
        with sps.solve(UNITS_SPEC, {**UNITS, 'cap': 3.0}) as result:
            frame = result.to_pandas('x')
        assert list(frame['unit']) == [(1, 'a'), (1, 'b'), (2, 'a')], (
            'each label is one tuple of its members, period before plant, in label order'
        )

    def test_tidy_gives_a_struct_per_label(self):
        tables = sps.tidy(UNITS_SPEC, {**UNITS, 'cap': 3.0})
        assert tables['cap'].schema['unit'] == pl.Struct({'period': pl.Int64, 'plant': pl.String}), (
            'the struct holds one field per member, in the type of its labels'
        )

    def test_a_parameter_with_no_rows_over_a_dimension_with_members_takes_the_struct_type(self):
        empty = pl.DataFrame({'unit': pl.Series([], dtype=pl.String), 'value': pl.Series([], dtype=pl.Float64)})
        spec = {**UNITS_SPEC, 'parameters': {'cap': {'dims': ['unit'], 'missing': 0}}}
        with sps.solve(spec, {**UNITS, 'cap': empty}) as result:
            assert result.objective == 0.0, 'no row caps every unit at its missing value'

    def test_a_start_over_a_dimension_with_members_is_read(self):
        """A start reads each dimension's labels as they arrived, rather than a column its tuples do not have."""
        with sps.build(UNITS_SPEC, {**UNITS, 'cap': 3.0}) as model:
            first = model.solve()
            again = model.solve(start={'primal': {'x': first.primal('x')}})
            assert again.objective == pytest.approx(first.objective, rel=RTOL), (
                'a start changes how the solve begins, not where it ends'
            )
