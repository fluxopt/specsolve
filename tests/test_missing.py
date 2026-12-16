"""A parameter over no dimensions whose table arrives typed and empty: its one row is the missing one.

What ``missing:`` declares at every other position is in ``frozen/missing.yaml``.
"""

from __future__ import annotations

from typing import Any

import polars as pl
import pytest

from tests.conftest import override
from tests.differential import RTOL, both_lanes_refuse, differential

SCALAR: dict[str, Any] = {
    'dimensions': {'f': {'dtype': 'str'}},
    'parameters': {'omega': {'dims': [], 'missing': 0}},
    'variables': {
        'x': {'dims': ['f'], 'bounds': {'lower': 0, 'upper': 10}},
        'z': {'dims': [], 'where': 'omega', 'bounds': {'lower': 0, 'upper': 5}},
    },
    'constraints': {'c': {'dims': [], 'expression': 'sum(x, over=f) <= 4'}},
    'objective': {'sense': 'maximize', 'expression': 'sum(x)'},
}


class TestAMissingRowIsRefusedByDefault:
    def test_a_dimensionless_parameter_with_no_row_is_refused_by_default(self):
        """With no `missing:`, the one coordinate needs its row."""
        spec = override(SCALAR, **{'parameters.omega': {'dims': []}, 'variables.z.where': 'omega > 0'})
        empty = pl.DataFrame({'value': []}, schema={'value': pl.Float64})
        both_lanes_refuse(
            spec, {'f': ['a', 'b'], 'omega': empty}, match="parameter 'omega' is declared with no dimensions"
        )


class TestWhatMissingDeclares:
    def test_a_dimensionless_parameter_with_no_row_switches_off_what_it_narrows(self):
        """Under `missing: 0` an empty table is the one missing row, so `z`, which needs that row, is not built."""
        empty = pl.DataFrame({'value': []}, schema={'value': pl.Float64})
        with differential(SCALAR, {'f': ['a', 'b'], 'omega': empty}) as run:
            assert run.oracle == pytest.approx(4.0, rel=RTOL), 'the x sum to their cap of 4'
            assert run.relational.metrics().columns == 2, 'the two x and no z'
