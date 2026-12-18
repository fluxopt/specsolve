"""A where that compares two expressions, counts along a dimension, or reads a condition at the neighbouring coordinate.

Each condition sits on a variable worth one in the objective, so the optimum counts the coordinates it keeps.
"""

from __future__ import annotations

import polars as pl
import pytest

from tests.differential import differential
from tests.helpers import by_coordinate, override, spec_mapping

#: One pick per unit, worth one each, which a test narrows with a where over the unit's numbers.
PER_UNIT = spec_mapping("""
dimensions:
  unit: {dtype: str}
  step: {dtype: int, ordered: true}
parameters:
  p_min: {dims: [unit], missing: absent}
  p_max: {dims: [unit]}
  live: {dims: [unit, step], dtype: bool, missing: false}
variables:
  pick: {dims: [unit], bounds: {lower: 0, upper: 1}}
objective: {sense: maximize, expression: 'sum(pick, over=unit)'}
""")

#: A take per unit and step under a where and a row that both hold at every coordinate.
EVERYWHERE = spec_mapping("""
dimensions:
  unit: {dtype: str}
  step: {dtype: int, ordered: true}
parameters:
  cap: {dims: [unit, step]}
  share: {dims: [unit, step]}
variables:
  take: {dims: [unit, step], where: cap > 2 OR cap <= 2, bounds: {lower: 0, upper: cap}}
expressions:
  doubled: 2 * take
constraints:
  limit: {dims: [unit, step], where: cap > 2 OR cap <= 2, expression: share * take + take <= cap}
objective: {sense: maximize, expression: 'sum(sum(take, over=unit), over=step)'}
""")

#: The pick of :data:`PER_UNIT` over each step as well, counted over both.
PER_STEP = {
    'variables.pick.dims': ['unit', 'step'],
    'objective.expression': 'sum(sum(pick, over=unit), over=step)',
}


def per_unit_sources() -> dict[str, object]:
    """Three units: ``a`` runs three steps, ``b`` two and ``c`` one, and only ``b`` has ``p_min`` above half ``p_max``."""
    return {
        'unit': ['a', 'b', 'c'],
        'step': [0, 1, 2, 3],
        'p_min': pl.DataFrame({'unit': ['a', 'b', 'c'], 'value': [1.0, 4.0, 2.0]}),
        'p_max': pl.DataFrame({'unit': ['a', 'b', 'c'], 'value': [10.0, 6.0, 8.0]}),
        'live': pl.DataFrame(
            {
                'unit': ['a'] * 4 + ['b'] * 4 + ['c'] * 4,
                'step': [0, 1, 2, 3] * 3,
                'value': [True, True, True, False, True, False, True, False, True, False, False, False],
            }
        ),
    }


def with_no_p_min_at_c() -> dict[str, object]:
    """:func:`per_unit_sources` with no ``p_min`` row for ``c``."""
    return per_unit_sources() | {'p_min': pl.DataFrame({'unit': ['a', 'b'], 'value': [1.0, 4.0]})}


def everywhere_sources() -> dict[str, object]:
    """Two units over two steps, every cap and share given."""
    return {
        'unit': ['a', 'b'],
        'step': [0, 1],
        'cap': pl.DataFrame({'unit': ['a', 'a', 'b', 'b'], 'step': [0, 1, 0, 1], 'value': [1.0, 2.0, 3.0, 4.0]}),
        'share': pl.DataFrame({'unit': ['a', 'a', 'b', 'b'], 'step': [0, 1, 0, 1], 'value': [1.0, 1.0, 3.0, 1.0]}),
    }


class TestContract:
    class TestWhatAWhereReadsOfTheData:
        def test_a_where_comparing_arithmetic_admits_the_coordinates_it_holds_at(self) -> None:
            """`p_min <= 0.5 * p_max` is read per unit; `a` and `c` clear half their cap and `b` does not."""
            spec = override(PER_UNIT, **{'variables.pick.where': 'p_min <= 0.5 * p_max'})
            with differential(spec, per_unit_sources()) as run:
                assert run.result.objective == pytest.approx(2.0, rel=1e-9, abs=1e-9), 'a and c are picked'

        def test_a_where_counting_a_condition_reduces_the_dimension_it_counts_along(self) -> None:
            """`count(live, over=step)` is one number per unit; `a` runs three steps and `b` two, `c` runs one."""
            spec = override(PER_UNIT, **{'variables.pick.where': 'count(live, over=step) >= 2'})
            with differential(spec, per_unit_sources()) as run:
                assert run.result.objective == pytest.approx(2.0, rel=1e-9, abs=1e-9), 'a and b are picked'

        def test_a_where_shifting_a_condition_reads_it_one_coordinate_back(self) -> None:
            """`shift(live, along=step, offset=1)` is `live` at the step before, and only `a` has a step whose predecessor also runs."""
            spec = override(
                PER_UNIT, **PER_STEP, **{'variables.pick.where': 'live AND shift(live, along=step, offset=1)'}
            )
            with differential(spec, per_unit_sources()) as run:
                assert run.result.objective == pytest.approx(2.0, rel=1e-9, abs=1e-9), 'a at steps 1 and 2'

        def test_the_end_a_shift_vacates_is_false_rather_than_wrapped(self) -> None:
            """Step 0 is not carried round from the last step; the successors that run are those of `a` at 0 and 1 and of `b` at 1."""
            spec = override(PER_UNIT, **PER_STEP, **{'variables.pick.where': 'shift(live, along=step, offset=-1)'})
            with differential(spec, per_unit_sources()) as run:
                assert run.result.objective == pytest.approx(3.0, rel=1e-9, abs=1e-9), 'a at 0 and 1, b at 1'

    class TestASideWithNoValue:
        def test_a_null_spreads_through_the_arithmetic_of_a_side(self) -> None:
            """`p_min + p_max` has no value where either operand has none; read as a zero it admits every unit, not the two with both rows."""
            spec = override(PER_UNIT, **{'variables.pick.where': 'p_min + p_max >= 1'})
            with differential(spec, with_no_p_min_at_c()) as run:
                assert run.result.objective == pytest.approx(2.0, rel=1e-9, abs=1e-9), 'a and b, and not c'

        def test_a_side_with_no_value_makes_the_comparison_false(self) -> None:
            """A missing row is absence and a comparison over absence admits nothing; read as a zero, `c` would pass `0 <= 5`."""
            spec = override(PER_UNIT, **{'variables.pick.where': 'p_min <= 0.5 * p_max'})
            with differential(spec, with_no_p_min_at_c()) as run:
                assert run.result.objective == pytest.approx(1.0, rel=1e-9, abs=1e-9), 'a alone'


class TestEdgeCases:
    class TestWhatAWhereReadsOfTheData:
        def test_a_count_of_a_condition_nothing_admits_is_zero_rather_than_absent(self) -> None:
            """A unit the table has no row for is counted at zero, not dropped, so the one unit that runs nowhere is admitted."""
            spec = override(PER_UNIT, **{'variables.pick.where': 'count(live, over=step) == 0'})
            live = pl.DataFrame(
                {
                    'unit': ['a'] * 4 + ['b'] * 4,
                    'step': [0, 1, 2, 3] * 2,
                    'value': [True, True, True, False, True, False, True, False],
                }
            )
            with differential(spec, per_unit_sources() | {'live': live}) as run:
                assert run.result.objective == pytest.approx(1.0, rel=1e-9, abs=1e-9), 'c alone'

        def test_a_where_reading_a_variable_that_sorts_after_its_own_builds_that_variable_first(self) -> None:
            """`follow` exists only where `pick` does, so it builds after `pick` although its name sorts first (#2311)."""
            spec = override(
                PER_UNIT,
                **{
                    'variables.pick.where': 'p_min <= 0.5 * p_max',
                    'variables.follow': {'dims': ['unit'], 'bounds': {'lower': 0, 'upper': 1}, 'where': 'pick'},
                    'objective.expression': 'sum(follow, over=unit)',
                },
            )
            with differential(spec, per_unit_sources()) as run:
                assert run.relational.metrics().columns == 4, 'pick and follow, each at a and c'
                assert run.result.objective == pytest.approx(2.0, rel=1e-9, abs=1e-9), 'follow at a and c'

        def test_a_side_of_numbers_alone_is_one_of_the_two_sides(self) -> None:
            """`4.0 <= p_max` compares expressions too, the literal side carries no coordinate, and every cap clears four."""
            spec = override(PER_UNIT, **{'variables.pick.where': '4.0 <= p_max'})
            with differential(spec, per_unit_sources()) as run:
                assert run.result.objective == pytest.approx(3.0, rel=1e-9, abs=1e-9), 'every unit'

    class TestAWhereThatHoldsEverywhere:
        @pytest.mark.parametrize(
            'patch',
            [
                pytest.param({}, id='a-where-that-holds-everywhere-builds-the-entry-it-would-without-it'),
                pytest.param(
                    {'variables.take.missing': 0},
                    id='a-dense-variable-under-a-numeric-missing-is-read-back-with-nothing-to-fill',
                ),
            ],
        )
        def test_a_where_that_holds_everywhere_builds_the_entry_it_would_without_it(self, patch: dict) -> None:
            """A variable and a constraint the data leaves dense take the paths of entries with no `where`, `missing: 0` fills nothing, and `take` is `cap / (1 + share)`."""
            with differential(override(EVERYWHERE, **patch), everywhere_sources(), lp=True) as run:
                metrics = run.relational.metrics()
                assert (metrics.columns, metrics.rows) == (4, 4), 'a column and a row at each of the four coordinates'
                assert run.result.objective == pytest.approx(4.25, rel=1e-9, abs=1e-9), 'the sum of the takes'
                assert by_coordinate(run.result.primal('take')) == pytest.approx(
                    {('0', 'a'): 0.5, ('0', 'b'): 0.75, ('1', 'a'): 1.0, ('1', 'b'): 2.0}, rel=1e-9, abs=1e-9
                ), 'take is cap / (1 + share), by step and unit'
                assert by_coordinate(run.result.evaluate('doubled')) == pytest.approx(
                    {('0', 'a'): 1.0, ('0', 'b'): 1.5, ('1', 'a'): 2.0, ('1', 'b'): 4.0}, rel=1e-9, abs=1e-9
                ), 'doubled is twice take'
