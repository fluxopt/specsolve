"""`sps.evaluate(spec, sources, expression)`: a spec with no variables is a calculation, valued with no solver."""

from __future__ import annotations

import pytest

from tests.models import evaluate_on_the_spec


class TestWhatAnExpressionReads:
    def test_a_grouped_sum_relabels_through_a_relation(self):
        table = evaluate_on_the_spec('by_node').sort('snapshot', 'node')
        assert table.columns == ['node', 'snapshot', 'value'], (
            'sum(over=generator, by=bus[node]) replaces generator with the node it maps to, '
            'and the dimensions sort by name'
        )
        got = {(s, n): v for n, s, v in table.iter_rows()}
        assert got == pytest.approx(
            {(0, 'n1'): 10.0, (0, 'n2'): 2.0, (1, 'n1'): 20.0, (1, 'n2'): 3.0, (2, 'n1'): 5.0, (2, 'n2'): 7.0}
        ), 'each generator sits alone on its node, so the grouped value is its own dispatch'
