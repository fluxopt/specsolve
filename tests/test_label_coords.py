"""Relations as the program holds them: the columns one declares, and every shape ``check`` admits.

Declaring, supplying and reading a relation, as cases, are in ``frozen/label_coords.yaml``.
"""

from __future__ import annotations

import pytest
from mathspec import to_spec

import specsolve as sps


class TestDeclaringARelation:
    def test_a_relation_names_the_columns_a_row_is_keyed_by_and_the_ones_they_determine(self):
        schema = to_spec(
            {
                'dimensions': {'bus': {}, 'generator': {}},
                'relations': {'gen_bus': {'key': 'generator', 'values': 'bus'}},
            }
        )
        (declared,) = schema.program.relations_of('generator').values()
        assert (declared.key, declared.values) == (('generator',), ('bus',)), (
            'the entry fixes which columns identify a row and which they determine, and no direction'
        )


def _walked(relations: dict, expression: str) -> dict:
    """A model whose one constraint joins through *relations*, with both ends named."""
    return {
        'dimensions': {
            'generator': {'dtype': 'str'},
            'bus': {'dtype': 'str'},
            'period': {'dtype': 'int', 'ordered': True},
        },
        'relations': relations,
        'parameters': {'load': {'dims': ['bus']}},
        'variables': {'p': {'dims': ['generator', 'period'], 'bounds': {'lower': 0, 'upper': 10}}},
        'constraints': {'bal': {'dims': ['bus', 'period'], 'expression': expression}},
        'objective': {'sense': 'minimize', 'expression': 'sum(p)'},
    }


class TestTheShapesTheRelationalLaneBuilds:
    @pytest.mark.parametrize(
        ('relations', 'expression'),
        [
            pytest.param(
                {'gen_bus': {'key': 'generator', 'values': 'bus'}},
                'sum(p, over=generator, by=gen_bus[bus]) >= load',
                id='a-map-keyed-by-one-column',
            ),
            pytest.param(
                {'gen_bus': {'key': ['generator', 'bus'], 'missing': 'absent'}},
                'sum(p, over=generator, by=gen_bus[bus]) >= load',
                id='a-bare-relation',
            ),
            pytest.param(
                {'zone_of': {'key': ['generator', 'period'], 'values': 'bus'}},
                'sum(p, over=generator, by=zone_of[bus]) >= load',
                id='a-map-keyed-by-two-columns',
            ),
        ],
    )
    def test_every_relation_shape_the_language_admits_passes_check(self, relations: dict, expression: str) -> None:
        """The language's relation is any table joined any way, and `check` refuses none of them."""
        program = sps.check(_walked(relations, expression))
        assert set(program.relations) == set(relations), 'every relation the model declares, under its own name'
