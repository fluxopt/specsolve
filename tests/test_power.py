"""A power over a variable, which no file can spell, is refused where a program is planned.

What ``**`` over parameters reads and solves to is in ``frozen/power.yaml``.
"""

from __future__ import annotations

import dataclasses

import polars as pl
import pytest
from mathspec.program import Constant, Power, VariableReference

import specsolve as sps
from specsolve.errors import LanguageError
from tests.conftest import build_program


class TestAPowerOverParameters:
    def test_a_power_over_a_variable_is_refused_at_the_plan_boundary(self):
        """`check` refuses it before a program exists, so the program is built by hand."""
        spec = {
            'dimensions': {'g': {'dtype': 'str'}},
            'parameters': {'growth': {'dims': []}, 'period': {'dims': ['g']}},
            'variables': {'p': {'dims': ['g'], 'bounds': {'lower': 0, 'upper': 10}}},
            'constraints': {'meet': {'dims': [], 'expression': 'sum(p) >= 1'}},
            'objective': {'sense': 'minimize', 'expression': 'sum(p * growth)'},
        }
        sources = {
            'g': ['a'],
            'growth': pl.DataFrame({'value': [1.1]}),
            'period': pl.DataFrame({'g': ['a'], 'value': [2.0]}),
        }
        model = sps.build(spec, sources)
        program = model._program
        expression = Power(VariableReference('p', dims=('g',)), Constant(2.0, dims=()), dims=('g',))
        patched = dataclasses.replace(program, objective=dataclasses.replace(program.objective, expression=expression))
        with pytest.raises((LanguageError, AssertionError), match='power over variables'):
            build_program(patched, dict(model._sources))
