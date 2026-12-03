"""`sps.evaluate(spec, sources, expression)`: a spec with no variables is a calculation, valued with no solver."""

from __future__ import annotations

import polars as pl
import pytest

import specsolve as sps
from specsolve._engine.queries import QueryBuilder

SPEC = {
    'dimensions': {
        'snapshot': {'dtype': 'int', 'ordered': True},
        'generator': {'dtype': 'str'},
        'node': {'dtype': 'str'},
    },
    'parameters': {
        'dispatch': {'dims': ['snapshot', 'generator']},
        'cost': {'dims': ['generator']},
    },
    'relations': {'bus': {'key': 'generator', 'values': 'node'}},
    'expressions': {
        'cost_by_gen': 'dispatch * cost',
        'total_cost': 'sum(dispatch * cost)',
        'served': 'sum(dispatch, over=generator)',
        'by_node': 'sum(dispatch, over=generator, by=bus[node])',
    },
}

GENERATORS = ['wind', 'gas']


def sources() -> dict[str, object]:
    return {
        'snapshot': [0, 1, 2],
        'generator': GENERATORS,
        'node': ['n1', 'n2'],
        'cost': pl.DataFrame({'generator': GENERATORS, 'value': [1.0, 50.0]}),
        'dispatch': pl.DataFrame(
            {
                'snapshot': [0, 0, 1, 1, 2, 2],
                'generator': GENERATORS * 3,
                'value': [10.0, 2.0, 20.0, 3.0, 5.0, 7.0],
            }
        ),
        'bus': pl.DataFrame({'generator': GENERATORS, 'node': ['n1', 'n2']}),
    }


def evaluate(expression: str | dict) -> pl.DataFrame:
    return sps.evaluate(SPEC, sources(), expression)


class TestWhatAnExpressionReads:
    def test_a_grouped_sum_relabels_through_a_relation(self):
        table = evaluate('by_node').sort('snapshot', 'node')
        assert table.columns == ['node', 'snapshot', 'value'], (
            'sum(over=generator, by=bus[node]) replaces generator with the node it maps to, '
            'and the dimensions sort by name'
        )
        got = {(s, n): v for n, s, v in table.iter_rows()}
        assert got == pytest.approx(
            {(0, 'n1'): 10.0, (0, 'n2'): 2.0, (1, 'n1'): 20.0, (1, 'n2'): 3.0, (2, 'n1'): 5.0, (2, 'n2'): 7.0}
        ), 'each generator sits alone on its node, so the grouped value is its own dispatch'


class TestWhatEvaluateRefusesAndSkips:
    def test_only_the_expression_asked_for_is_queried(self, monkeypatch):
        queried = []
        original = QueryBuilder.expression

        def counting(self, expr, context, **kwargs):
            queried.append(context)
            return original(self, expr, context, **kwargs)

        monkeypatch.setattr(QueryBuilder, 'expression', counting)
        evaluate('served')
        assert queried == ["named expression 'served'"], (
            'four expressions are declared and one is asked for, so exactly that one is queried'
        )
