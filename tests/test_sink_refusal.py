"""What a solve says where its sink cannot take the model that was built."""

from __future__ import annotations

import pytest

import specsolve as sps
from tests.models import SINK_REFUSAL_SOURCES, SINK_REFUSAL_WITH_A_SET


class TestContract:
    class TestASinkThatCannotTakeTheModelSaysWhatCan:
        def test_a_set_on_highs_is_refused_before_the_load_naming_the_expansion(self) -> None:
            """Nothing is rewritten at the handoff, so the refusal names the sinks that take a set and the expansion that writes one out."""
            with pytest.raises(sps.errors.SpecsolveError) as refused:
                sps.solve(SINK_REFUSAL_WITH_A_SET, SINK_REFUSAL_SOURCES).close()
            for words in ("'highs' sink cannot take special-ordered sets", 'gurobi', 'expand()'):
                assert words in str(refused.value), f'the refusal names {words}: {refused.value}'
