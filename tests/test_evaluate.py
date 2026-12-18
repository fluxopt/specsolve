"""A spec with no variables is a calculation, so `evaluate` gives each expression its value with no solver."""

from __future__ import annotations

import re

import polars as pl
import pytest
from mathspec import override

import specsolve as sps
from tests.helpers import by_coordinate
from tests.models import DISPATCHED, dispatched_sources

#: What `served` reads at each snapshot: the two generators' dispatch added.
SERVED = {('0',): 12.0, ('1',): 23.0, ('2',): 12.0}

WEIGHTED = override(DISPATCHED, [{'parameters': {'weight': {'dims': ['generator']}}}])


def weighted_sources(cost: list[float], weight: list[float]) -> dict[str, object]:
    """The dispatched data with *cost* and a *weight* on wind and gas."""
    return dispatched_sources() | {
        'cost': pl.DataFrame({'generator': ['wind', 'gas'], 'value': cost}),
        'weight': pl.DataFrame({'generator': ['wind', 'gas'], 'value': weight}),
    }


class TestContract:
    class TestTheValueOfAnExpression:
        def test_a_scalar_expression_is_the_arithmetic_the_data_implies(self) -> None:
            """An expression with no dimensions is a single value, here 10·1 + 2·50 + 20·1 + 3·50 + 5·1 + 7·50."""
            table = sps.evaluate(DISPATCHED, dispatched_sources(), 'total_cost')
            assert by_coordinate(table) == pytest.approx({(): 635.0}, rel=1e-9, abs=1e-9), 'one row, no labels'

        def test_a_sum_over_one_of_two_dims_is_the_per_coordinate_total(self) -> None:
            """A sum over the generators adds the two of them at each snapshot."""
            assert by_coordinate(sps.evaluate(DISPATCHED, dispatched_sources(), 'served')) == SERVED

        def test_an_expression_the_file_never_named_reads_the_same_arithmetic(self) -> None:
            """An undeclared expression is compiled against the spec and read as arithmetic."""
            table = sps.evaluate(DISPATCHED, dispatched_sources(), 'sum(dispatch, over=generator)')
            assert by_coordinate(table) == SERVED

        def test_a_mapping_is_the_other_form_the_language_writes_an_expression_in(self) -> None:
            """The mapping form of an entry reads the value its bare string reads, to the last bit."""
            table = sps.evaluate(DISPATCHED, dispatched_sources(), {'expression': 'sum(dispatch, over=generator)'})
            assert by_coordinate(table) == SERVED

        def test_the_table_carries_exactly_the_dims_the_expression_survives_over(self) -> None:
            """The table answers over the dimensions the expression still ranges over after its sums."""
            table = sps.evaluate(DISPATCHED, dispatched_sources(), 'cost_by_gen')
            assert by_coordinate(table) == pytest.approx(
                {
                    ('gas', '0'): 100.0,
                    ('gas', '1'): 150.0,
                    ('gas', '2'): 350.0,
                    ('wind', '0'): 10.0,
                    ('wind', '1'): 20.0,
                    ('wind', '2'): 5.0,
                },
                rel=1e-9,
                abs=1e-9,
            ), 'a value at each generator and snapshot, the two dimensions nothing sums'

        def test_a_quotient_is_absent_where_its_divisor_is_zero(self) -> None:
            """With no solve the data is the only source of a zero, and the quotient has no row there rather than inf (#1775)."""
            table = sps.evaluate(WEIGHTED, weighted_sources([1.0, 50.0], [2.0, 0.0]), 'cost / weight')
            assert by_coordinate(table) == pytest.approx({('wind',): 0.5}, rel=1e-9, abs=1e-9), 'and no row at gas'

    class TestWhatEvaluateRefuses:
        def test_a_name_the_spec_does_not_declare_is_refused(self) -> None:
            """A name nothing declares has nothing to read."""
            with pytest.raises(sps.errors.LanguageError, match='nope'):
                sps.evaluate(DISPATCHED, dispatched_sources(), 'nope')

        @pytest.mark.parametrize(
            ('patch', 'found'),
            [
                pytest.param({}, 'variables (x)', id='a-variable'),
                pytest.param(
                    {'objective': {'sense': 'minimize', 'expression': 'sum(x * cost)'}},
                    'an objective',
                    id='a-variable-and-objective',
                ),
            ],
        )
        def test_a_spec_that_declares_a_decision_is_refused_and_names_solve(self, patch: dict, found: str) -> None:
            """A spec with a decision belongs to solve, and the refusal names the decision it found."""
            decided = {'variables': {'x': {'dims': ['generator'], 'bounds': {'lower': 0, 'upper': 'cost'}}}} | patch
            with pytest.raises(sps.errors.SpecsolveError, match=re.escape('sps.solve')) as refused:
                sps.evaluate(override(DISPATCHED, [decided]), dispatched_sources(), 'total_cost')
            assert found in str(refused.value), 'the refusal names the decision it found'


class TestRefusals:
    class TestTheValueOfAnExpression:
        def test_an_infinite_value_under_a_quotient_is_refused_by_name(self) -> None:
            """An infinite cost over a weight that has a value is no number to report, so the read names the divisor and is not answered with inf."""
            with pytest.raises(
                sps.errors.DataError,
                match=re.escape("1 value(s) are not finite where the model divides by 'weight'"),
            ):
                sps.evaluate(WEIGHTED, weighted_sources([1.0, float('inf')], [2.0, 4.0]), 'cost / weight')


class TestEdgeCases:
    class TestTheValueOfAnExpression:
        @pytest.mark.parametrize(
            ('expression', 'value'),
            [
                pytest.param('sum(cost) ** 2', 2601.0, id='a-base'),
                pytest.param('2 ** sum(cost / 50)', 2.027918959580058, id='an-exponent'),
            ],
        )
        def test_an_operand_that_is_a_sum_is_taken_whole(self, expression: str, value: float) -> None:
            """The sum of cost is 51, and a power or a quotient reads that total rather than each term of the sum (#1777)."""
            table = sps.evaluate(DISPATCHED, dispatched_sources(), expression)
            assert by_coordinate(table) == pytest.approx({(): value}, rel=1e-9, abs=1e-9), 'one value, of the total'
