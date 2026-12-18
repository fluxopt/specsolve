"""The shape a build hands the solver, which a condition narrows."""

from __future__ import annotations

import polars as pl

import specsolve as sps
from tests.models import DISPATCH_YAML


class TestContract:
    class TestTheShapeIsReadOffTheBuiltModel:
        def test_a_condition_that_removes_a_column_removes_it_from_the_shape(self) -> None:
            """The shape is read off the built model, so a condition that admits other coordinates changes the counts with it."""
            sources = {
                'snapshot': [0, 1, 2, 3],
                'generator': ['wind', 'solar', 'gas'],
                'p_max': pl.DataFrame({'generator': ['wind', 'solar', 'gas'], 'value': [100.0, 60.0, 0.0]}),
                'cost': pl.DataFrame({'generator': ['wind', 'solar', 'gas'], 'value': [1.0, 2.0, 50.0]}),
                'load': pl.DataFrame({'snapshot': [0, 1, 2, 3], 'value': [40.0, 80.0, 55.0, 95.0]}),
            }
            with sps.build(DISPATCH_YAML, sources) as model:
                assert model.metrics().columns == 8, 'gas has no capacity, so p is wind and solar over four snapshots'
