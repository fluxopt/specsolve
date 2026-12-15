"""The table shape the linopy lane refuses, naming the lane that builds it.

What both lanes build of a map keyed by several columns is in ``frozen/member_mappings.yaml``.
"""

from __future__ import annotations

import pytest

import specsolve as sps
from tests.oracle import loader, specsolve_linopy


def _shaped(dimensions: dict, mappings: dict, expression: str, dims: list[str]) -> dict:
    """A model whose one constraint joins through *mappings*, with *dimensions* declared beside the three it reads."""
    return {
        'dimensions': {
            'generator': {'dtype': 'str'},
            'bus': {'dtype': 'str'},
            'period': {'dtype': 'int', 'ordered': True},
        }
        | dimensions,
        'mappings': mappings,
        'parameters': {'load': {'dims': dims}},
        'variables': {'p': {'dims': ['generator', 'period'], 'bounds': {'lower': 0, 'upper': 10}}},
        'constraints': {'bal': {'dims': dims, 'expression': expression}},
        'objective': {'sense': 'minimize', 'expression': 'sum(p)'},
    }


class TestWhatTheLinopyLaneRefuses:
    @pytest.mark.parametrize(
        ('dimensions', 'mappings', 'expression', 'dims', 'match'),
        [
            pytest.param(
                {'gen_period': {'over': ['generator', 'period'], 'missing': 'refused'}},
                {'gen_period': {'bus': {'dim': 'bus'}}},
                'shift(p, along=period, offset=1, edge=0, within=gen_period[bus]) >= load',
                ['generator', 'period'],
                r"a partition by 'gen_period' groups by a map keyed by \['generator', 'period'\]",
                id='a-partition-by-a-map-keyed-by-two-columns',
            ),
        ],
    )
    def test_the_linopy_lane_refuses_a_shape_it_does_not_build_and_names_the_lane_that_does(
        self, dimensions: dict, mappings: dict, expression: str, dims: list[str], match: str
    ) -> None:
        """An `OracleCannotBuildError` as the linopy lane starts, before any data is read, names the relational lane."""
        spec = _shaped(dimensions, mappings, expression, dims)
        sps.check(spec)
        with pytest.raises(loader.OracleCannotBuildError, match=match) as caught:
            specsolve_linopy.build(spec, {})
        assert 'sps.build()/sps.solve()' in str(caught.value), 'the refusal names the route around it'
