"""A number past a cut of HiGHS's own: a coefficient it would drop is kept or said to be dropped, and a cost it reads as infinite is refused."""

from __future__ import annotations

import polars as pl
import pytest

import specsolve as sps
from tests.helpers import named_spec
from tests.models import ONE_COEFFICIENT_ROW, ONE_COEFFICIENT_SQUARE

#: One variable in [0, 10], whose cost the data sets.
ONE_COST = named_spec('scalar', {'parameters': {'a': {'dims': []}}, 'objective': {'expression': 'a * x'}})


def coefficient(a: float) -> dict[str, pl.DataFrame]:
    """The one coefficient both models read."""
    return {'a': pl.DataFrame({'value': [a]})}


class TestEdgeCases:
    class TestACoefficientUnderTheCut:
        def test_a_coefficient_below_the_highs_default_reaches_the_solver(self) -> None:
            """5e-10 is under HiGHS's default cut of 1e-9, which read the row as 0 >= 0.001 and gave an infeasible solve."""
            with sps.solve(ONE_COEFFICIENT_ROW, coefficient(5e-10)) as result:
                assert result.termination_condition == 'optimal'
                assert result.objective == pytest.approx(2e6, rel=1e-9, abs=1e-9), (
                    'x = 0.001 / 5e-10, the row kept whole'
                )

        @pytest.mark.parametrize(
            ('spec', 'says'),
            [
                pytest.param(
                    ONE_COEFFICIENT_ROW,
                    'drops 1 constraint coefficient(s) with an absolute value in [5e-13, 5e-13], '
                    'at or below its small_matrix_value of 1e-12',
                    id='constraint',
                ),
                pytest.param(
                    ONE_COEFFICIENT_SQUARE,
                    'drops 1 quadratic objective coefficient(s) with an absolute value in [5e-13, 5e-13], '
                    'at or below its small_matrix_value of 1e-12',
                    id='quadratic-objective',
                ),
            ],
        )
        def test_a_coefficient_highs_cannot_take_warns(self, spec: dict, says: str) -> None:
            """5e-13 is under the lowest cut HiGHS accepts, so a row's coefficient or a square term is dropped, and the solve says so."""
            with pytest.warns(sps.errors.SpecsolveWarning) as warned:
                sps.solve(spec, coefficient(5e-13)).close()
            assert says in ' '.join(str(warning.message) for warning in warned)

        def test_the_callers_small_matrix_value_decides_what_is_dropped(self) -> None:
            """A caller who sets the cut back to 1e-9 loses the 5e-10 coefficient, is told so, and gets the infeasible row."""
            with pytest.warns(sps.errors.SpecsolveWarning) as warned:
                result = sps.solve(ONE_COEFFICIENT_ROW, coefficient(5e-10), solver_options={'small_matrix_value': 1e-9})
            with result:
                assert result.termination_condition == 'infeasible'
            assert 'in [5e-10, 5e-10], at or below its small_matrix_value of 1e-09' in ' '.join(
                str(warning.message) for warning in warned
            )

    class TestACostHighsReadsAsInfinite:
        """HiGHS reads a cost of 1e20 or more as infinite, reporting -inf as optimal or stopping with no reason (#2509)."""

        @pytest.mark.parametrize('cost', [pytest.param(1e20, id='positive'), pytest.param(-1e20, id='negative')])
        def test_a_cost_highs_reads_as_infinite_is_refused_with_its_value(self, cost: float) -> None:
            with pytest.raises(sps.errors.SpecsolveError) as refused:
                sps.solve(ONE_COST, coefficient(cost))
            assert 'reads 1 cost(s) with an absolute value in [1e+20, 1e+20] as infinite' in str(refused.value)

        def test_an_update_to_such_a_cost_is_refused_and_the_next_update_solves(self) -> None:
            with sps.build(ONE_COST, coefficient(1.0)) as model:
                model.solve().close()
                with pytest.raises(sps.errors.SpecsolveError, match='as infinite'):
                    model.update(coefficient(-1e20)).solve()
                assert model.update(coefficient(-1.0)).solve().objective == pytest.approx(-10.0), (
                    'the solve after the refusal answers the model as updated back'
                )

        @pytest.mark.parametrize(
            ('cost', 'options'),
            [
                pytest.param(-9e19, None, id='below-the-default'),
                pytest.param(-1e20, {'infinite_cost': 1e30}, id='below-the-one-given'),
            ],
        )
        def test_a_cost_below_the_infinite_cost_in_force_is_solved(self, cost: float, options: dict | None) -> None:
            with sps.solve(ONE_COST, coefficient(cost), solver_options=options) as result:
                assert result.objective == pytest.approx(10 * cost), 'x at its upper bound of 10'
