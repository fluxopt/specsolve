"""What a re-solve begins from: `solve(start=...)` on a kept solver, and the basis or values a sink is started from.

Iteration counts are deterministic, so none of this needs an idle box; `tests/test_start.py` holds the public `start=`.
"""

from __future__ import annotations

import polars as pl
import pytest

import specsolve as sps
from specsolve.errors import NoSolutionError
from tests.models import (
    BUSY_DISPATCH,
    busy_sources,
)


class TestWhatAReSolveBeginsFrom:
    """Nothing, or the answer before it."""

    @pytest.mark.parametrize(
        'last', [pytest.param(True, id='the-last-answer'), pytest.param(False, id='an-older-answer')]
    )
    def test_a_start_from_an_answer_with_no_values_is_refused(self, last):
        """An infeasible answer gives nothing to start from, whether or not it is the model's last."""
        with sps.build(*BUSY_DISPATCH.inputs) as model:
            sources = busy_sources()
            infeasible = model.update({'load': sources['load'].with_columns(pl.col('value') * 100)}).solve()
            assert not infeasible.has_primal, 'a load past every generator leaves no values'
            if not last:
                model.solve()
            with pytest.raises(NoSolutionError):
                model.solve(start=infeasible)
