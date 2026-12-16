"""Mappings and dimensions with members as the program holds them: the columns one declares, and every shape ``check`` admits.

Declaring, supplying and reading a mapping, as cases, are in ``frozen/label_coords.yaml``.
"""

from __future__ import annotations

import pytest
from mathspec import to_spec

import specsolve as sps


class TestDeclaringAMapping:
    def test_a_mapping_is_a_column_of_its_subjects_table_keyed_by_the_subject(self):
        schema = to_spec(
            {
                'dimensions': {'bus': {}, 'generator': {}},
                'mappings': {'generator': {'bus': {'dim': 'bus'}}},
            }
        )
        table = schema.program.dimension_tables['generator']
        assert (table.key, table.values) == (('generator',), ('bus',)), (
            'the subject keys its table and the mapping is a column named after it, with no direction'
        )


def _walked(extra: dict, mappings: dict, expression: str) -> dict:
    """A model whose one constraint joins through *mappings*, with both ends named and *extra* dimensions declared."""
    return {
        'dimensions': {
            'generator': {'dtype': 'str'},
            'bus': {'dtype': 'str'},
            'period': {'dtype': 'int', 'ordered': True},
        }
        | extra,
        'mappings': mappings,
        'parameters': {'load': {'dims': ['bus']}},
        'variables': {'p': {'dims': ['generator', 'period'], 'bounds': {'lower': 0, 'upper': 10}}},
        'constraints': {'bal': {'dims': ['bus', 'period'], 'expression': expression}},
        'objective': {'sense': 'minimize', 'expression': 'sum(p)'},
    }


class TestTheShapesTheRelationalLaneBuilds:
    @pytest.mark.parametrize(
        ('extra', 'mappings', 'expression', 'tables'),
        [
            pytest.param(
                {},
                {'generator': {'bus': {'dim': 'bus'}}},
                'sum(p, over=generator, by=generator[bus]) >= load',
                {'generator'},
                id='a-mapping-of-a-plain-dimension',
            ),
            pytest.param(
                {'connection': {'over': ['generator', 'bus'], 'missing': 'absent'}},
                {},
                'sum(p, over=generator, by=connection[bus]) >= load',
                {'connection'},
                id='a-dimension-with-members',
            ),
            pytest.param(
                {'gen_period': {'over': ['generator', 'period'], 'missing': 'refused'}},
                {'gen_period': {'bus': {'dim': 'bus'}}},
                'sum(p, over=generator, by=gen_period[bus]) >= load',
                {'gen_period'},
                id='a-mapping-of-a-dimension-with-two-members',
            ),
        ],
    )
    def test_every_table_shape_the_language_admits_passes_check(
        self, extra: dict, mappings: dict, expression: str, tables: set[str]
    ) -> None:
        """A table is joined any way its columns allow, and `check` refuses none of them."""
        program = sps.check(_walked(extra, mappings, expression))
        assert set(program.dimension_tables) == tables, (
            'one table per dimension with mappings or members, under its name'
        )
