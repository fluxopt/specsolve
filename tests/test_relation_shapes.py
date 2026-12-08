"""Every relation shape ``check`` admits, and a partition by a map keyed on more than the dimension it walks.

The linopy lane refuses that partition, so its optima are checked here, hand-derived, with the written LP file re-solved
to each. The shapes both lanes build are in ``frozen/relation_shapes.yaml``, ``frozen/self_map.yaml``,
``frozen/group_onto_a_pair.yaml`` and ``frozen/conditioned_relations.yaml``.
"""

from __future__ import annotations

from typing import Any

import polars as pl
import pytest
from mathspec import to_spec

import specsolve as sps
from tests.conftest import primal_by_coordinate, solve_written_file

#: Each generator's own seasons: `g1` splits the year in half, `g2` after one period.
SEASON_OF = pl.DataFrame(
    {
        'generator': ['g1'] * 4 + ['g2'] * 4,
        'period': [1, 2, 3, 4] * 2,
        'season': ['summer', 'summer', 'winter', 'winter', 'summer', 'winter', 'winter', 'winter'],
    }
)
SHIFT = 'p <= shift(p, along=period, offset=1, edge=0, within=season_of[season]) + 1'


class TestAPartitionByAConditionedMap:
    @pytest.mark.parametrize(
        ('rule', 'season_of', 'objective', 'p'),
        [
            pytest.param(
                {'expression': SHIFT},
                SEASON_OF,
                13.0,
                {
                    ('g1', 1): 1,
                    ('g1', 2): 2,
                    ('g1', 3): 1,
                    ('g1', 4): 2,
                    ('g2', 1): 1,
                    ('g2', 2): 1,
                    ('g2', 3): 2,
                    ('g2', 4): 3,
                },
                id='a-shift-ramps-from-the-edge-of-each-generators-own-season',
            ),
            pytest.param(
                {'expression': 'sum_back(p, along=period, window=2, within=season_of[season]) <= 3'},
                SEASON_OF,
                15.0,
                None,
                id='a-window-stops-at-each-generators-own-season-edge',
            ),
            pytest.param(
                {'where': 'position(period, within=season_of[season]) == 0', 'expression': 'p <= 0'},
                SEASON_OF,
                20.0,
                {
                    ('g1', 1): 0,
                    ('g1', 2): 5,
                    ('g1', 3): 0,
                    ('g1', 4): 5,
                    ('g2', 1): 0,
                    ('g2', 2): 0,
                    ('g2', 3): 5,
                    ('g2', 4): 5,
                },
                id='a-position-marks-each-generators-own-first-period',
            ),
            pytest.param(
                {'expression': SHIFT},
                SEASON_OF.filter(~((pl.col('generator') == 'g2') & (pl.col('period') == 4))),
                15.0,
                {
                    ('g1', 1): 1,
                    ('g1', 2): 2,
                    ('g1', 3): 1,
                    ('g1', 4): 2,
                    ('g2', 1): 1,
                    ('g2', 2): 1,
                    ('g2', 3): 2,
                    ('g2', 4): 5,
                },
                id='a-pair-the-partition-leaves-out-is-in-no-group-and-runs-to-its-bound',
            ),
        ],
    )
    def test_each_generator_walks_inside_its_own_seasons(self, tmp_path, rule, season_of, objective, p):
        """The neighbour, the window and the first period are this generator's, in this generator's season."""
        spec = {
            'dimensions': {
                'generator': {'dtype': 'str'},
                'period': {'dtype': 'int', 'ordered': True},
                'season': {'dtype': 'str'},
            },
            'relations': {'season_of': {'key': ['generator', 'period'], 'values': 'season', 'missing': 'absent'}},
            'variables': {'p': {'dims': ['generator', 'period'], 'bounds': {'lower': 0, 'upper': 5}}},
            'constraints': {'rule': {'dims': ['generator', 'period'], **rule}},
            'objective': {'sense': 'maximize', 'expression': 'sum(p)'},
        }
        sources = {
            'generator': ['g1', 'g2'],
            'period': [1, 2, 3, 4],
            'season': ['summer', 'winter'],
            'season_of': season_of,
        }
        with sps.build(spec, sources) as model:
            model.write(tmp_path / 'model.lp')
            result = model.solve()
            assert result.objective == pytest.approx(objective, rel=1e-9), 'the hand-derived optimum'
            if p is not None:
                assert primal_by_coordinate(result, 'p', 'generator', 'period') == pytest.approx(p), 'the one optimum'
        assert solve_written_file(tmp_path / 'model.lp') == pytest.approx(objective, rel=1e-9), 'the LP file agrees'


class TestEveryShapeTheLanguageAdmits:
    @pytest.mark.parametrize(
        ('relation', 'expression', 'declared'),
        [
            pytest.param(
                {'key': 'generator', 'values': 'bus'},
                'sum(p, over=generator, by=gen_bus[bus]) >= load',
                (('generator',), ('bus',)),
                id='a-map-keyed-by-one-column',
            ),
            pytest.param(
                {'key': ['generator', 'bus'], 'missing': 'absent'},
                'sum(p, over=generator, by=gen_bus[bus]) >= load',
                (('bus', 'generator'), ()),
                id='a-bare-relation',
            ),
            pytest.param(
                {'key': ['generator', 'period'], 'values': 'bus'},
                'sum(p, over=generator, by=gen_bus[bus]) >= load',
                (('generator', 'period'), ('bus',)),
                id='a-map-keyed-by-two-columns',
            ),
        ],
    )
    def test_check_passes_any_table_walked_any_way(self, relation: dict, expression: str, declared: tuple) -> None:
        """A relation fixes which columns identify a row and which they determine, and no direction."""
        spec: dict[str, Any] = {
            'dimensions': {
                'generator': {'dtype': 'str'},
                'bus': {'dtype': 'str'},
                'period': {'dtype': 'int', 'ordered': True},
            },
            'relations': {'gen_bus': relation},
            'parameters': {'load': {'dims': ['bus']}},
            'variables': {'p': {'dims': ['generator', 'period'], 'bounds': {'lower': 0, 'upper': 10}}},
            'constraints': {'bal': {'dims': ['bus', 'period'], 'expression': expression}},
            'objective': {'sense': 'minimize', 'expression': 'sum(p)'},
        }
        assert list(sps.check(spec).relations) == ['gen_bus'], 'the relation, under its own name'
        (held,) = to_spec(spec).program.relations_of('generator').values()
        assert (held.key, held.values) == declared, 'the key and the columns it determines, as declared'
