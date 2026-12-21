"""`**` over parameters, the one exponent the language reads off the data, added up before the power is taken."""

from __future__ import annotations

import polars as pl
import pytest
from mathspec import override

import specsolve as sps
from tests.helpers import in_coordinate_order, named_spec

#: Twelve units bought from three entries at a cost of 5 each, discounted by growth over the period of each.
DISCOUNTED = named_spec(
    'over_g',
    {
        'parameters': {'cost': {'dims': ['g']}, 'growth': {'dims': []}, 'period': {'dims': ['g']}},
        'constraints': {'meet': {'dims': [], 'expression': 'sum(x) >= 12'}},
        'objective': {'expression': 'sum(x * cost / growth ** period)'},
    },
)

#: ``period`` with a missing row read as 0.
PERIOD_MISSING_ZERO = {'dims': ['g'], 'missing': 0}


def discounted_sources() -> dict[str, object]:
    """Three entries at a cost of 5, a growth of 1.1, and periods 0, 1 and 2."""
    return {
        'g': ['a', 'b', 'c'],
        'cost': pl.DataFrame({'g': ['a', 'b', 'c'], 'value': [5.0, 5.0, 5.0]}),
        'growth': pl.DataFrame({'value': [1.1]}),
        'period': pl.DataFrame({'g': ['a', 'b', 'c'], 'value': [0.0, 1.0, 2.0]}),
    }


class TestContract:
    class TestWhatAPowerReads:
        @pytest.mark.parametrize(
            ('patch', 'sources'),
            [
                pytest.param({}, {}, id='a-growth-parameter'),
                pytest.param(
                    {
                        'parameters': {'rate': {'dims': []}},
                        'objective': {'expression': 'sum(x * cost / (1 + rate) ** period)'},
                    },
                    {'rate': pl.DataFrame({'value': [0.1]})},
                    id='a-base-that-adds',
                ),
            ],
        )
        def test_the_discount_factor_is_the_one_a_hand_computes(self, patch: dict, sources: dict) -> None:
            """Unit costs discount to 5, 5/1.1 and 5/1.21, a base of (1 + rate) added up before the power rather than read term by term as 1 ** period, so the cheapest twelve units are all ten of c and two of b."""
            with sps.solve(override(DISCOUNTED, [patch]), discounted_sources() | sources) as result:
                assert result.objective == pytest.approx(50.41322314049587, rel=1e-9, abs=1e-9), (
                    'ten units at 5/1.21 and two at 5/1.1'
                )
                assert in_coordinate_order(result.primal('x')) == pytest.approx([0.0, 2.0, 10.0], rel=1e-9, abs=1e-9), (
                    'none of a, two of b and all ten of c'
                )

        def test_a_missing_row_under_a_power_that_adds_reads_as_zero_on_both_lanes(self) -> None:
            """(1 + period) ** 2 is 1 where period has no row, so c is priced at 5 like a, and twelve units are ten of a and two of c."""
            from tests.differential import differential

            spec = override(
                DISCOUNTED,
                [
                    {
                        'parameters': {'period': PERIOD_MISSING_ZERO},
                        'objective': {'expression': 'sum(x * cost * (1 + period) ** 2)'},
                    }
                ],
            )
            sources = discounted_sources() | {'period': pl.DataFrame({'g': ['a', 'b'], 'value': [0.0, 1.0]})}
            with differential(spec, sources) as run:
                assert run.result.objective == pytest.approx(60.0, rel=1e-9, abs=1e-9), 'twelve units at 5'

        @pytest.mark.parametrize(
            ('expression', 'objective'),
            [
                pytest.param('sum(x * cost / growth ** period)', 50.41322314049587, id='a-discount-factor'),
                pytest.param('sum(x * cost * growth ** period)', 61.0, id='a-growth-factor'),
                pytest.param('sum(x * cost / growth ** 2)', 49.58677685950413, id='a-literal-exponent'),
                pytest.param('sum(x * cost / 2 ** period)', 17.5, id='a-literal-base'),
                pytest.param('sum(x * cost / (1 + growth) ** period)', 16.099773242630384, id='a-base-that-adds'),
                pytest.param('sum(x * cost / growth ** (period + 1))', 45.83020285499623, id='an-exponent-that-adds'),
                pytest.param(
                    'sum(x * cost / (growth - 0.5) ** (2 * period - 1))', 46.66666666666667, id='both-operands-add'
                ),
            ],
        )
        def test_both_lanes_reach_one_optimum(self, expression: str, objective: float) -> None:
            """A power is one number per coordinate on either lane."""
            from tests.differential import differential

            spec = override(DISCOUNTED, [{'objective': {'expression': expression}}])
            with differential(spec, discounted_sources()) as run:
                assert run.result.objective == pytest.approx(objective, rel=1e-9, abs=1e-9), (
                    'the optimum a hand computes'
                )


class TestEdgeCases:
    class TestWhatAPowerReads:
        @pytest.mark.parametrize(
            ('expression', 'objective'),
            [
                pytest.param('sum(x * cost * period ** 0)', 60.0, id='the-base'),
                pytest.param('sum(x * cost * growth ** period)', 61.0, id='the-exponent'),
            ],
        )
        def test_a_power_reads_a_missing_row_as_zero(self, expression: str, objective: float) -> None:
            """period ** 0 and growth ** period are 1 where period has no row, as 0 ** 0 is, so a is priced at 5, and twelve units cost 60 beside b and c at 5, or 61 under b at 5.5 (#2309)."""
            from tests.differential import differential

            spec = override(
                DISCOUNTED, [{'parameters': {'period': PERIOD_MISSING_ZERO}, 'objective': {'expression': expression}}]
            )
            sources = discounted_sources() | {'period': pl.DataFrame({'g': ['b', 'c'], 'value': [1.0, 2.0]})}
            with differential(spec, sources) as run:
                assert run.result.objective == pytest.approx(objective, rel=1e-9, abs=1e-9), 'a priced at 5'

        def test_a_power_reads_a_missing_row_as_zero_where_an_expression_is_read(self) -> None:
            """An expression read at the solution takes 0 ** 0 as 1 where period has no row, as the build does (#2309)."""
            spec = override(
                DISCOUNTED,
                [
                    {
                        'parameters': {'period': PERIOD_MISSING_ZERO},
                        'objective': {'expression': 'sum(x * cost * period ** 0)'},
                    }
                ],
            )
            sources = discounted_sources() | {'period': pl.DataFrame({'g': ['b', 'c'], 'value': [1.0, 2.0]})}
            with sps.solve(spec, sources) as result:
                assert in_coordinate_order(result.evaluate('2 ** period')) == pytest.approx(
                    [1.0, 2.0, 4.0], rel=1e-9, abs=1e-9
                ), '2 ** 0 at a, where period has no row'

        @pytest.mark.parametrize(
            ('expression', 'objective'),
            [pytest.param('sum(x * growth ** period ** period)', 13.2, id='right-associative')],
        )
        def test_both_lanes_reach_one_optimum(self, expression: str, objective: float) -> None:
            """A power is one number per coordinate on either lane."""
            from tests.differential import differential

            spec = override(DISCOUNTED, [{'objective': {'expression': expression}}])
            with differential(spec, discounted_sources()) as run:
                assert run.result.objective == pytest.approx(objective, rel=1e-9, abs=1e-9), (
                    'the optimum a hand computes'
                )
