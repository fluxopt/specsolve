"""A coefficient under the cut HiGHS drops entries at is kept where it can be, and said to be dropped where not."""

from __future__ import annotations

import polars as pl
import pytest

import specsolve as sps
from tests.helpers import spec_mapping

#: One row, ``a * x >= 0.001``, whose coefficient the data sets.
ROW = spec_mapping("""
parameters:
  a: {dims: []}
variables:
  x: {dims: [], bounds: {lower: 0}}
constraints:
  c: {dims: [], expression: a * x >= 0.001}
objective: {sense: minimize, expression: x}
""")

#: One square term in the objective, ``a * x * x - x``, whose coefficient the data sets.
SQUARE = spec_mapping("""
parameters:
  a: {dims: []}
variables:
  x: {dims: [], bounds: {lower: 0, upper: 10}}
objective: {sense: minimize, expression: a * x * x - x}
""")


def coefficient(a: float) -> dict[str, pl.DataFrame]:
    """The one coefficient both models read."""
    return {'a': pl.DataFrame({'value': [a]})}


class TestEdgeCases:
    class TestACoefficientUnderTheCut:
        def test_a_coefficient_below_the_highs_default_reaches_the_solver(self) -> None:
            """5e-10 is under HiGHS's default cut of 1e-9, which read the row as 0 >= 0.001 and gave an infeasible solve."""
            with sps.solve(ROW, coefficient(5e-10)) as result:
                assert result.termination_condition == 'optimal'
                assert result.objective == pytest.approx(2e6, rel=1e-9, abs=1e-9), (
                    'x = 0.001 / 5e-10, the row kept whole'
                )

        @pytest.mark.parametrize(
            ('spec', 'says'),
            [
                pytest.param(
                    ROW,
                    'drops 1 constraint coefficient(s) with an absolute value in [5e-13, 5e-13], '
                    'at or below its small_matrix_value of 1e-12',
                    id='constraint',
                ),
                pytest.param(
                    SQUARE,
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
                result = sps.solve(ROW, coefficient(5e-10), solver_options={'small_matrix_value': 1e-9})
            with result:
                assert result.termination_condition == 'infeasible'
            assert 'in [5e-10, 5e-10], at or below its small_matrix_value of 1e-09' in ' '.join(
                str(warning.message) for warning in warned
            )
