"""The relation shape the linopy lane refuses, naming the lane that builds it.

What both lanes build of a map keyed by several columns is in ``frozen/conditioned_relations.yaml``.
"""

from __future__ import annotations

import pytest

import specsolve as sps
from tests.linopy_lane.loader import OracleCannotBuildError
from tests.oracle import specsolve_linopy


def _shaped(relations: dict, expression: str, dims: list[str]) -> dict:
    """A model whose one constraint walks *relations*, both ends named where the entry leaves a choice."""
    declared = {'generator': {'dtype': 'str'}, 'bus': {'dtype': 'str'}, 'period': {'dtype': 'int', 'ordered': True}}
    sides = [side for r in relations.values() for side in (r['key'], r.get('values', []))]
    over = [d for s in sides for d in (s.values() if isinstance(s, dict) else [s] if isinstance(s, str) else s)]
    used = {'generator', 'period', *dims, *over}
    return {
        'dimensions': {name: dtype for name, dtype in declared.items() if name in used},
        'relations': relations,
        'parameters': {'load': {'dims': dims}},
        'variables': {'p': {'dims': ['generator', 'period'], 'bounds': {'lower': 0, 'upper': 10}}},
        'constraints': {'bal': {'dims': dims, 'expression': expression}},
        'objective': {'sense': 'minimize', 'expression': 'sum(p)'},
    }


class TestWhatTheLinopyLaneRefuses:
    @pytest.mark.parametrize(
        ('relations', 'expression', 'dims', 'match'),
        [
            pytest.param(
                {'season_of': {'key': ['generator', 'period'], 'values': 'bus'}},
                'shift(p, along=period, offset=1, edge=0, within=season_of[bus]) >= load',
                ['generator', 'period'],
                r"a partition by 'season_of' groups by a map keyed by \['generator', 'period'\]",
                id='a-partition-by-a-conditioned-map',
            ),
        ],
    )
    def test_the_linopy_lane_refuses_a_shape_it_does_not_build_and_names_the_lane_that_does(
        self, relations: dict, expression: str, dims: list[str], match: str
    ) -> None:
        """An `OracleCannotBuildError` as the linopy lane starts, before any data is read, names the relational lane."""
        spec = _shaped(relations, expression, dims)
        sps.check(spec)
        with pytest.raises(OracleCannotBuildError, match=match) as caught:
            specsolve_linopy.build(spec, {})
        assert 'sps.build()/sps.solve()' in str(caught.value), 'the refusal names the route around it'
