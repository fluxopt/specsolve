"""What an objective sums when its terms do not carry the same dimensions (#197), and a model with none."""

from __future__ import annotations

from pathlib import Path

import polars as pl
import pytest

import specsolve as sps
from tests.helpers import override, spec_mapping

#: Two variables fixed at 1 over dimensions they do not share, and a third dimension only a parameter spans.
DISJOINT = spec_mapping("""
dimensions:
  i: {dtype: int}
  j: {dtype: int}
  k: {dtype: int}
parameters:
  a: {dims: [i]}
  b: {dims: [j]}
  c: {dims: [k]}
variables:
  x: {dims: [i], bounds: {lower: 1, upper: 1}}
  y: {dims: [j], bounds: {lower: 1, upper: 1}}
constraints:
  floor: {dims: [i], expression: x >= 0}
objective: {sense: minimize, expression: sum(x * a) + sum(y * b)}
""")

#: Two variables fixed at 1 over dimensions they do not share, with a cost over one of them and no objective yet.
BRACKETED = spec_mapping("""
dimensions:
  i: {dtype: int}
  j: {dtype: int}
parameters:
  c: {dims: [i]}
variables:
  x: {dims: [i], bounds: {lower: 1, upper: 1}}
  y: {dims: [j], bounds: {lower: 1, upper: 1}}
constraints:
  floor: {dims: [i], expression: x >= 0}
""")

#: A model with no objective, whose one constraint asks whether the caps meet a need.
FEASIBILITY = Path(__file__).parent / 'specs' / 'objective_feasibility.yaml'


def disjoint_sources() -> dict[str, object]:
    """Two labels of i, three of j and two of k, with a costing 1, b 10 and c 100 everywhere."""
    return {
        'i': [0, 1],
        'j': [0, 1, 2],
        'k': [0, 1],
        'a': pl.DataFrame({'i': [0, 1], 'value': [1.0, 1.0]}),
        'b': pl.DataFrame({'j': [0, 1, 2], 'value': [10.0, 10.0, 10.0]}),
        'c': pl.DataFrame({'k': [0, 1], 'value': [100.0, 100.0]}),
    }


class TestContract:
    class TestWhatAnObjectiveSumsOverDimensionsItsTermsDoNotShare:
        @pytest.mark.parametrize(
            ('expression', 'objective'),
            [
                pytest.param('sum(x * a) + sum(y * b)', 32.0, id='a-sum-per-term'),
                pytest.param('sum(x * a + y * b)', 66.0, id='one-sum-around-both-broadcasts'),
                pytest.param('sum(x * a * c) + sum(y * b * c)', 6400.0, id='a-factor-in-each-term'),
                pytest.param('sum((x * a + y * b) * c)', 13200.0, id='a-factor-over-the-broadcast-group'),
                pytest.param('sum(x * a, over=i) + sum(y * b, over=j)', 32.0, id='the-dimensions-named-one-at-a-time'),
            ],
        )
        def test_where_the_sum_is_written_decides_what_it_counts(self, expression: str, objective: float) -> None:
            """Two readings, both in the language; 32 against 66, and 6400 against 13200, differ only in where the bracket closes."""
            from tests.differential import differential

            spec = override(DISJOINT, **{'objective.expression': expression})
            with differential(spec, disjoint_sources()) as run:
                assert run.result.objective == pytest.approx(objective, rel=1e-9, abs=1e-9), (
                    'the objective counts each term as often as its sum spans'
                )

        def test_an_objective_carrying_dims_is_refused_with_the_wrapper_named(self) -> None:
            """An objective that carries dimensions is a load error that asks for a sum around each term."""
            with pytest.raises(sps.errors.DimensionError, match=r"carries dims \['i', 'j'\].*Wrap each additive term"):
                sps.check(override(DISJOINT, **{'objective.expression': 'x * a + y * b'}))

        @pytest.mark.parametrize(
            ('expression', 'objective'),
            [
                pytest.param('sum(c * (x + y))', 660.0, id='the-bracket-broadcasts-and-the-page-says-so'),
                pytest.param('sum(c * x) + sum(c * y)', 440.0, id='distributed-by-hand-is-a-different-model'),
            ],
        )
        def test_a_bracketed_addition_under_a_product_means_what_it_prints(
            self, expression: str, objective: float
        ) -> None:
            """c * (x + y) carrying dimensions is refused, so both readings are written down: bracketed, a unit of x[0] costs 30 here, and distributed by hand, where the sum closes around each term, 10 (#1046)."""
            from tests.differential import differential

            spec = override(BRACKETED, objective={'sense': 'minimize', 'expression': expression})
            sources = {'i': [0, 1], 'j': [0, 1, 2], 'c': pl.DataFrame({'i': [0, 1], 'value': [10.0, 100.0]})}
            with differential(spec, sources, lp=True) as run:
                assert run.result.objective == pytest.approx(objective, rel=1e-9, abs=1e-9), (
                    'both lanes and the LP file reach the reading the expression prints'
                )

    class TestAModelWithNoObjective:
        def test_a_model_with_no_objective_is_a_feasibility_problem(self) -> None:
            """The answer is a point at the zero the sink was handed, not an optimum, and the constraint binds it (#845)."""
            sources = {'g': ['wind', 'gas'], 'cap': pl.DataFrame({'g': ['wind', 'gas'], 'value': [40.0, 100.0]})}
            with sps.solve(FEASIBILITY, sources | {'need': 90.0}) as result:
                assert result.status == 'ok'
                assert result.objective == pytest.approx(0.0, rel=1e-9, abs=1e-9), 'the zero the sink was handed'
                assert result.metrics.rows == 1

        def test_a_model_with_no_objective_still_says_when_it_cannot_be_met(self) -> None:
            """The caps sum to 50 against a need of 90, and that is the answer a feasibility problem exists to give."""
            sources = {'g': ['wind', 'gas'], 'cap': pl.DataFrame({'g': ['wind', 'gas'], 'value': [40.0, 10.0]})}
            with sps.solve(FEASIBILITY, sources | {'need': 90.0}) as result:
                assert result.status == 'warning'
                assert result.termination_condition == 'infeasible'


class TestEdgeCases:
    class TestWhatAnObjectiveSumsOverDimensionsItsTermsDoNotShare:
        @pytest.mark.parametrize(
            ('expression', 'objective'),
            [
                pytest.param('(sum(x * a) + sum(y * b)) / 2', 16.0, id='a-divisor-applied-to-the-group'),
                pytest.param('sum(x * a) - sum(y * b)', -28.0, id='a-difference'),
                pytest.param('-(sum(x * a) + sum(y * b))', -32.0, id='negated'),
            ],
        )
        def test_where_the_sum_is_written_decides_what_it_counts(self, expression: str, objective: float) -> None:
            """Two readings, both in the language; 32 against 66, and 6400 against 13200, differ only in where the bracket closes."""
            from tests.differential import differential

            spec = override(DISJOINT, **{'objective.expression': expression})
            with differential(spec, disjoint_sources()) as run:
                assert run.result.objective == pytest.approx(objective, rel=1e-9, abs=1e-9), (
                    'the objective counts each term as often as its sum spans'
                )
