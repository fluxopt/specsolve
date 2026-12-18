"""The relation shapes only the relational lane is checked against: each optimum hand-derived, and the LP file re-solved to it.

A bare relation, a join onto a pair, a self-map and the refusals are in ``frozen/relation_shapes.yaml``,
``frozen/group_onto_a_pair.yaml`` and ``frozen/self_map.yaml``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import polars as pl
import pytest

import specsolve as sps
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


def _narrowed_sum_spec(expression: str) -> dict:
    return {
        'dimensions': {'generator': {'dtype': 'str'}, 'bus': {'dtype': 'str'}},
        'relations': {'gen_bus': {'key': 'generator', 'values': 'bus'}},
        'parameters': {'load': {'dims': ['bus']}, 'cap': {'dims': ['bus']}},
        'variables': {'p': {'dims': ['generator'], 'bounds': {'lower': 0, 'upper': 10}}},
        'constraints': {'capped': {'dims': ['bus'], 'expression': expression}},
        'objective': {'sense': 'maximize', 'expression': 'sum(p)'},
    }


NARROWED_SUM_SOURCES = {
    'generator': ['g1', 'g2'],
    'bus': ['a', 'b'],
    'gen_bus': pl.DataFrame({'generator': ['g1', 'g2'], 'bus': ['a', 'b']}),
    'load': pl.DataFrame({'bus': ['a', 'b'], 'value': [1.0, 2.0]}),
    'cap': pl.DataFrame({'bus': ['a', 'b'], 'value': [4.0, 4.0]}),
}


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
        },
        'relations': {'season_of': {'key': ['generator', 'period'], 'values': 'season', 'missing': 'absent'}},
        'parameters': {},
        'variables': {'p': {'dims': ['generator', 'period'], 'bounds': {'lower': 0, 'upper': 5}}},
        'constraints': {'rule': constraint},
        'objective': {'sense': 'maximize', 'expression': 'sum(p)'},
    }


def _conditioned_partition_sources() -> dict[str, Any]:
    return {'generator': ['g1', 'g2'], 'period': PERIODS, 'season': ['summer', 'winter'], 'season_of': SEASON_OF}


#: A chain a → b → c, and a self-loop at c that the where excludes.
ENDS = pl.DataFrame({'line': ['l1', 'l2', 'l3'], 'bus0': ['a', 'b', 'c'], 'bus1': ['b', 'c', 'c']})


def _ends_spec() -> dict[str, Any]:
    return {
        'dimensions': {'line': {'dtype': 'str'}, 'bus': {'dtype': 'str'}},
        'relations': {'ends': {'key': 'line', 'values': {'bus0': 'bus', 'bus1': 'bus'}}},
        'parameters': {'load': {'dims': ['bus']}, 'cost': {'dims': ['bus']}},
        'variables': {
            'f': {'dims': ['line'], 'where': 'ends[bus0] != ends[bus1]', 'bounds': {'lower': 0, 'upper': 10}},
            'gen': {'dims': ['bus'], 'bounds': {'lower': 0, 'upper': 10}},
        },
        'constraints': {
            'balance': {
                'dims': ['bus'],
                'expression': ('gen + sum(f, over=line, by=ends[bus1]) - sum(f, over=line, by=ends[bus0]) == load'),
            }
        },
        'objective': {'sense': 'minimize', 'expression': 'sum(gen * cost)'},
    }


def _ends_sources() -> dict[str, Any]:
    return {
        'line': ['l1', 'l2', 'l3'],
        'bus': ['a', 'b', 'c'],
        'ends': ENDS,
        'load': pl.DataFrame({'bus': ['a', 'b', 'c'], 'value': [0.0, 0.0, 5.0]}),
        'cost': pl.DataFrame({'bus': ['a', 'b', 'c'], 'value': [1.0, 2.0, 3.0]}),
    }


class TestContract:
    class TestSeveralValueColumns:
        """One join onto a product of dimensions."""

        def test_the_factor_over_the_landed_dimension_multiplies_outside(self, tmp_path):
            """The rewrite the refusal of a join onto a carried dimension names, and the answer it reaches."""
            spec = _narrowed_sum_spec('load * sum(p, over=generator, by=gen_bus[bus]) <= cap')
            objective, primals = _solved(spec, NARROWED_SUM_SOURCES, tmp_path)
            assert primals['p'] == pytest.approx({'g1': 4.0, 'g2': 2.0}), "each generator weighed by its own bus's load"
            assert objective == pytest.approx(6.0, rel=RTOL), '4 under a load of 1, and 2 under a load of 2'

    class TestAPartitionByAConditionedMap:
        """A map keyed on more than the dimension it joins on."""

        def test_a_shift_grouped_by_a_conditioned_map_stays_inside_each_generators_own_season(self, tmp_path):
            """The neighbour is the period before in this generator's season, so each season ramps from its own edge."""
            spec = _conditioned_partition_spec(
                {
                    'dims': ['generator', 'period'],
                    'expression': 'p <= shift(p, along=period, offset=1, edge=0, within=season_of[season]) + 1',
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
                    'expression': 'sum_back(p, along=period, window=2, within=season_of[season]) <= 3',
                }
            )
            objective, _primals = _solved(spec, _conditioned_partition_sources(), tmp_path)
            assert objective == pytest.approx(15.0, rel=RTOL), "g1's 3 per season, and g2's 3 beside 3 + 0 + 3"

        def test_a_position_grouped_by_a_conditioned_map_marks_each_generators_own_first_period(self, tmp_path):
            """`position(period, within=season_of[season]) == 0` is the first period of each (generator, season) group."""
            spec = _conditioned_partition_spec(
                {
                    'dims': ['generator', 'period'],
                    'where': 'position(period, within=season_of[season]) == 0',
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
            sources['season_of'] = SEASON_OF.filter(~((pl.col('generator') == 'g2') & (pl.col('period') == 4)))
            spec = _conditioned_partition_spec(
                {
                    'dims': ['generator', 'period'],
                    'expression': 'p <= shift(p, along=period, offset=1, edge=0, within=season_of[season]) + 1',
                }
            )
            objective, primals = _solved(spec, sources, tmp_path)
            assert primals['p'][('g2', 4)] == pytest.approx(5.0), 'in no group, so no rule reaches it'
            assert objective == pytest.approx(6.0 + (1.0 + 3.0) + 5.0, rel=RTOL), (
                "g1 unchanged, g2's shortened winter, and the ungrouped pair at its bound"
            )

    class TestTwoColumnsOverOneDimension:
        """A line's two ends in one table."""

        def test_one_table_walked_to_each_of_its_two_ends_is_the_nodal_balance(self, tmp_path):
            """Flow enters at `bus1` and leaves at `bus0`, so the cheap generator at `a` serves the load at `c`."""
            objective, primals = _solved(_ends_spec(), _ends_sources(), tmp_path)
            assert objective == pytest.approx(5.0, rel=RTOL), 'the load at c served from a at cost 1'
            assert primals['gen'] == pytest.approx({'a': 5.0, 'b': 0.0, 'c': 0.0}), 'the cheapest bus generates it all'
            assert primals['f'] == pytest.approx({'l1': 5.0, 'l2': 5.0}), (
                'along the chain, and the self-loop has no column'
            )
