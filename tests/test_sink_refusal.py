"""What a solve says where its sink cannot take the model that was built."""

from __future__ import annotations

import polars as pl
import pytest

import specsolve as sps
from tests.helpers import spec_mapping

#: A set over two generators beside one row, which HiGHS cannot take.
WITH_A_SET = spec_mapping("""
dimensions:
  g: {dtype: str}
parameters:
  cost: {dims: [g]}
variables:
  p: {dims: [g], bounds: {lower: 0, upper: 10}}
constraints:
  total: {dims: [], expression: 'sum(p, over=g) <= 5'}
sos:
  pick: {variable: p, along: g, type: 1}
objective: {sense: minimize, expression: 'sum(p * cost, over=g)'}
""")


class TestContract:
    class TestASinkThatCannotTakeTheModelSaysWhatCan:
        def test_a_set_on_highs_is_refused_before_the_load_naming_the_expansion(self) -> None:
            """Nothing is rewritten at the handoff, so the refusal names the sinks that take a set and the expansion that writes one out."""
            sources = {'g': ['a', 'b'], 'cost': pl.DataFrame({'g': ['a', 'b'], 'value': [1.0, 3.0]})}
            with pytest.raises(sps.errors.SpecsolveError) as refused:
                sps.solve(WITH_A_SET, sources).close()
            for words in ("'highs' sink cannot take special-ordered sets", 'gurobi', 'expand()'):
                assert words in str(refused.value), f'the refusal names {words}: {refused.value}'
