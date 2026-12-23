"""An update of numbers applies the update plan: the model a fresh build gives, and a full build where the plan cannot give it."""

from __future__ import annotations

import gc
import weakref
from importlib.util import find_spec
from typing import Any

import polars as pl
import pytest
from mathspec import override
from polars.testing import assert_frame_equal

import specsolve as sps
from specsolve._engine import plans
from specsolve._sinks.highs import Highs
from tests.helpers import named_spec, same_tables

ROLES = named_spec('update_roles')

GENERATORS = ['a', 'b']


def _by_generator(*values: float) -> pl.DataFrame:
    return pl.DataFrame({'generator': GENERATORS, 'value': list(values)})


def _scalar(value: float) -> pl.DataFrame:
    return pl.DataFrame({'value': [value]})


DATA = {
    'generator': GENERATORS,
    'cap': _by_generator(10.0, 12.0),
    'on': _by_generator(1.0, 1.0),
    'eff': _by_generator(0.5, 2.0),
    'price': _by_generator(1.0, 2.0),
    'demand': _scalar(8.0),
}


def _pandas(table: pl.DataFrame) -> Any:
    pytest.importorskip('pandas')
    return table.to_pandas()


def _refusal(call: Any) -> str | None:
    """What *call* is refused with, or ``None``."""
    try:
        call()
    except sps.errors.SpecsolveError as refused:
        return str(refused)
    return None


def _patched(**entries: Any) -> Any:
    return override(ROLES, [entries])


def _meet(expression: str) -> dict[str, Any]:
    return {'constraints': {'meet': {'expression': expression}}}


def _each(expression: str, **more: Any) -> dict[str, Any]:
    return {'constraints': {'each': {'dims': ['generator'], 'expression': expression} | more}}


def _agrees(spec: Any, steps: list[dict[str, Any]], data: dict[str, Any] = DATA) -> None:
    """Each of *steps* put on one model in turn gives the tables, the ranges and the optimum of a build of the data then current."""
    given = dict(data)
    with sps.build(spec, given) as model:
        model.solve()
        for number, change in enumerate(steps):
            given |= change
            model.update(change)
            with sps.build(spec, given) as fresh:
                same_tables(model._built.tables, fresh._built.tables)
                got, want = model.diagnostics(), fresh.diagnostics()
                for table in ('omissions', 'coefficient_range', 'bound_range', 'constant_range'):
                    assert_frame_equal(getattr(got, table), getattr(want, table), rel_tol=1e-12, abs_tol=0.0)
                assert got.objective_range == pytest.approx(want.objective_range, rel=1e-12), f'step {number}'
                assert model.solve().objective == pytest.approx(fresh.solve().objective, nan_ok=True), f'step {number}'


class TestContract:
    class TestTheNumbersThePlanGives:
        @pytest.mark.parametrize(
            ('patch', 'steps'),
            [
                pytest.param({}, [{'cap': _by_generator(5.0, 7.0)}], id='a bound'),
                pytest.param(
                    {'variables': {'p': {'bounds': {'lower': 'on', 'upper': 'cap'}}}},
                    [{'cap': _by_generator(5.0, 7.0)}, {'on': _by_generator(0.5, 0.0)}],
                    id='both bounds, one after the other',
                ),
                pytest.param({}, [{'demand': _scalar(9.0)}, {'demand': _scalar(0.0)}], id='a constant, then none'),
                pytest.param({}, [{'price': _by_generator(0.0, 3.0)}, {'price': _by_generator(4.0, 3.0)}], id='a cost'),
                pytest.param(
                    _meet('sum(eff * p, over=generator) >= demand'),
                    [{'eff': _by_generator(0.7, 1.5)}],
                    id='a coefficient',
                ),
                pytest.param(
                    _meet('sum(p, over=generator) >= sum(3 * eff, over=generator) - 1'),
                    [{'eff': _by_generator(0.7, 1.5)}],
                    id='a sum of its values beside a number',
                ),
                pytest.param(
                    _meet('sum((eff + 1) * p + p, over=generator) >= demand'),
                    [{'eff': _by_generator(0.7, 1.5)}],
                    id='a coefficient with fixed parts beside it',
                ),
                pytest.param(
                    {'objective': {'expression': 'sum(p * price) + sum(p) + sum(2 * price * cap) + demand'}},
                    [{'price': _by_generator(3.0, 1.0)}, {'cap': _by_generator(5.0, 7.0)}, {'demand': _scalar(1.0)}],
                    id='a cost with a fixed part and the constant of the objective',
                ),
                pytest.param(
                    _meet('sum(p, over=generator) >= demand + cap_total') | {'parameters': {'cap_total': {'dims': []}}},
                    [{'cap_total': _scalar(2.0)}, {'demand': _scalar(3.0)}, {'cap_total': _scalar(1.0)}],
                    id='two parameters in one number, one after the other',
                ),
                pytest.param(
                    _meet('sum(p, over=generator) >= demand + cap_total') | {'parameters': {'cap_total': {'dims': []}}},
                    [{'cap_total': _scalar(2.0), 'demand': _scalar(3.0)}],
                    id='two parameters in one number at once',
                ),
                pytest.param(
                    _each('p * eff <= cap', where='on > 0'), [{'eff': _by_generator(2.0, 3.0)}], id='rows under a where'
                ),
                pytest.param(
                    _each('p * lim <= cap') | {'parameters': {'lim': {'dims': ['generator'], 'missing': 'absent'}}},
                    [{'cap': _by_generator(8.0, 9.0)}, {'lim': pl.DataFrame({'generator': ['a'], 'value': [2.0]})}],
                    id='a row an absence left out',
                ),
                pytest.param(
                    {'variables': {'p': {'domain': 'integer'}}}, [{'price': _by_generator(3.0, 1.0)}], id='integer'
                ),
                pytest.param(
                    {'variables': {'p': {'domain': 'integer'}}},
                    [{'cap': _by_generator(5.5, 7.2)}],
                    id='a rounded bound',
                ),
                pytest.param(
                    _meet('sum(p / eff, over=generator) >= demand'), [{'eff': _by_generator(0.5, 4.0)}], id='a divisor'
                ),
                pytest.param(
                    _meet('sum(p * price / (eff + 1), over=generator) >= demand'),
                    [{'eff': _by_generator(0.5, 4.0)}, {'price': _by_generator(3.0, 1.0)}],
                    id='a product over a sum',
                ),
                pytest.param(
                    _meet('sum(eff ** 2 * p, over=generator) >= demand'),
                    [{'eff': _by_generator(0.6, 1.5)}],
                    id='a power',
                ),
                pytest.param(
                    _meet('sum(eff * price * p, over=generator) >= demand'),
                    [
                        {'eff': _by_generator(0.6, 1.5)},
                        {'price': _by_generator(3.0, 1.0)},
                        {'eff': _by_generator(0.7, 1.1), 'price': _by_generator(2.0, 1.5)},
                    ],
                    id='two that are multiplied, apart and at once',
                ),
                pytest.param(
                    {'objective': {'expression': 'sum(price * p * p) + sum(eff * p)'}},
                    [{'eff': _by_generator(0.6, 1.5)}, {'price': _by_generator(3.0, 1.0)}],
                    id='a cost beside a quadratic one',
                ),
                pytest.param(
                    {'assumptions': {'warm': {'holds': 'eff > 0'}}} | _meet('sum(eff * p, over=generator) >= demand'),
                    [{'eff': _by_generator(0.6, 1.5)}],
                    id='an assumption that still holds',
                ),
                pytest.param(
                    _each('p >= on', where='on > 0'),
                    [{'on': _by_generator(0.5, 0.25)}],
                    id='a where that keeps its rows',
                ),
            ],
        )
        def test_an_update_gives_what_a_fresh_build_gives(self, applied, patch, steps):
            """Each step is applied, and every table, range and optimum is a fresh build's."""
            data = DATA | {'cap_total': _scalar(1.0), 'lim': pl.DataFrame({'generator': ['a'], 'value': [1.0]})}
            spec = _patched(**patch)
            _agrees(spec, steps, {name: data[name] for name in (*spec.parameters, 'generator')})
            assert len(applied) == len(steps), 'every step was applied'

        @pytest.mark.parametrize('row', ['x >= {}', 'x * ({}) >= 1'], ids=['a constant', 'a coefficient'])
        @pytest.mark.parametrize(
            'read',
            [
                pytest.param('shift(a, along=t, offset=1, edge=5)', id='a shift with a fill'),
                pytest.param('at(a, by=t[before], missing=5)', id='a lookup with a fill'),
                pytest.param('a * shift(b, along=t, offset=1, edge=5)', id='times a shift with a fill'),
                pytest.param('shift(b, along=t, offset=1, edge=5) * a', id='a shift with a fill, times another'),
                pytest.param('at(a, by=t[before], missing=5) * shift(b, along=t, offset=1, edge=3)', id='two fills'),
                pytest.param(
                    'shift(shift(a, along=t, offset=1, edge=3) * b, along=t, offset=1, edge=2)', id='a fill in a fill'
                ),
                pytest.param('a / shift(b, along=t, offset=1, edge=5)', id='a divisor with a fill'),
                pytest.param('(a * b) * (a * b)', id='two factors, each twice'),
                pytest.param('(a * a) * (a * b) * a', id='one factor four times'),
                pytest.param('(a - b) * (a + b)', id='sums multiplied out'),
                pytest.param('sum(a * b, over=t) * a', id='a sum over a product'),
                pytest.param('(a / b) ** 2 * a', id='a power of a quotient'),
            ],
        )
        def test_a_product_of_reads_gives_what_a_fresh_build_gives(self, applied, read, row):
            """Each factor is read at its own place, and a fill stands beside the factors that have a value there."""
            spec = named_spec(
                'over_t',
                {
                    'mappings': {'t': {'before': {'dim': 't', 'missing': 'absent'}}},
                    'parameters': {'a': {'dims': ['t']}, 'b': {'dims': ['t']}},
                    'constraints': {'c': {'dims': ['t'], 'expression': row.format(read)}},
                },
            )

            def over_t(*values: float) -> pl.DataFrame:
                return pl.DataFrame({'t': [0, 1, 2], 'value': list(values)})

            before = pl.DataFrame({'t': [1, 2], 'before': [0, 1]})
            data = {'t': [0, 1, 2], 't.before': before, 'a': over_t(1.0, 2.0, 3.0), 'b': over_t(4.0, 5.0, 7.0)}
            steps = [
                {'a': over_t(3.0, 0.0, 1.0)},
                {'b': over_t(2.0, 9.0, 4.0)},
                {'a': over_t(1.0, 5.0, 1.0), 'b': over_t(3.0, 3.0, 8.0)},
            ]
            _agrees(spec, steps, data)
            assert len(applied) == 3, 'every step was applied'

        def test_a_small_number_beside_a_large_one_is_kept_when_the_large_one_goes(self, applied):
            """What stands beside a parameter is read off the data, not off the sum, whose last bits the large one took."""
            spec = _patched(**_meet('sum(p, over=generator) >= demand + 0.3'))
            with sps.build(spec, DATA | {'demand': _scalar(1e15)}) as model:
                model.update({'demand': _scalar(0.0)})
                assert applied, 'the update was applied'
                assert model.row('meet').constant == 0.3, 'the number beside the demand, to its last bit'

        def test_a_run_of_updates_before_a_solve_reaches_the_solver_whole(self, applied):
            """The solver is sent what moved since it was last sent anything, whichever update moved it."""
            spec = _patched(**_each('p * eff <= cap'))
            steps = [
                {'price': _by_generator(3.0, 1.0)},
                {'cap': _by_generator(4.0, 9.0)},
                {'demand': _scalar(7.0)},
                {'eff': _by_generator(0.6, 1.5)},
            ]
            given = dict(DATA)
            with sps.build(spec, given) as model:
                model.solve()
                for change in steps:
                    given |= change
                    model.update(change)
                with sps.solve(spec, given) as fresh:
                    assert model.solve().objective == pytest.approx(fresh.objective), 'a fresh build answers alike'
                assert model.metrics().solver_instances == 1, 'and the solver stayed loaded'
            assert len(applied) == len(steps), 'every step was applied'


class TestEdgeCases:
    class TestWhatAFullBuildAnswers:
        @pytest.mark.parametrize(
            ('patch', 'change'),
            [
                pytest.param(_each('p >= 1', where='on > 0'), {'on': _by_generator(0.0, 1.0)}, id='a where'),
                pytest.param(
                    {'parameters': {'cap': {'missing': 'absent'}}},
                    {'cap': pl.DataFrame({'generator': ['a'], 'value': [8.0]})},
                    id='a coordinate that goes',
                ),
            ],
        )
        def test_a_change_of_coordinates_is_built_in_full(self, applied, patch, change):
            """What is there moved, so there is another model to build; the plan starts again from it."""
            steps = [change, {name: DATA[name] for name in change}]
            _agrees(_patched(**patch), steps)
            assert not applied, 'neither step was applied'

        def test_a_plan_ends_with_the_model_it_was_worked_out_on(self, applied):
            """An update applied, one that changes the coordinates, and one more of numbers: the last follows the new model."""
            spec = _patched(**_each('eff * p >= 1', where='on > 0'))
            numbers = [{'eff': _by_generator(2.0, 3.0)}, {'eff': _by_generator(4.0, 5.0)}]
            _agrees(spec, [numbers[0], {'on': _by_generator(0.0, 1.0)}, numbers[1]])
            assert len(applied) == 2, 'the first and the last were applied'

        def test_an_assumption_the_new_values_break_is_refused(self):
            """An update of numbers alone is checked by the spec's assumptions, as a build is."""
            spec = _patched(
                assumptions={'warm': {'holds': 'eff > 0.4'}}, **_meet('sum(eff * p, over=generator) >= demand')
            )
            cold = {'eff': _by_generator(0.1, 1.5)}
            with sps.build(spec, DATA) as model:
                got = _refusal(lambda: model.update(cold))
            assert got is not None, 'the assumption does not hold'
            assert got == _refusal(lambda: sps.build(spec, DATA | cold)), 'an update says what a build says'

        def test_a_parameter_with_rows_filled_in_is_read_in_full(self, applied):
            """The model reads a row the source lacks, so the source's rows are not the model's."""
            spec = _patched(parameters={'eff': {'missing': 1}}, **_meet('sum(p / eff, over=generator) >= demand'))
            some = {'eff': pl.DataFrame({'generator': ['b'], 'value': [2.0]})}
            _agrees(spec, [{'eff': some['eff'].with_columns(value=pl.lit(4.0))}], DATA | some)
            assert len(applied) == 1, 'its values alone moved, once the fill was written in'

        def test_numbers_the_plan_does_not_give_as_built_are_not_applied(self, applied, monkeypatch):
            """A formula is checked against the numbers it would replace, so one that is wrong is never applied."""
            read = plans.placed
            monkeypatch.setattr(
                plans, 'placed', lambda *args: read(*args).with_columns(pl.col('specsolve_coefficient') * 1.01)
            )
            _agrees(ROLES, [{'demand': _scalar(9.0)}])
            assert not applied, 'the wrong formula was not applied'

        def test_a_scalar_with_no_value_is_built_in_full(self, applied):
            """It has no row to stand in, and given again without one it still leaves its constraint out."""
            spec = _patched(
                parameters={'floor': {'dims': [], 'missing': 'absent'}},
                constraints={'least': {'dims': [], 'expression': 'sum(p, over=generator) >= floor'}},
            )
            none = _scalar(0.0).clear()
            _agrees(spec, [{'floor': _scalar(9.0)}], DATA | {'floor': none})
            assert not applied, 'a row came, so the model was built again'

        def test_a_number_that_overflows_is_left_to_the_full_build(self, applied):
            """Finite values give an infinite cost, which a fresh build answers for."""
            spec = _patched(objective={'expression': 'sum(1e200 * price * p)'})
            huge = {'price': _by_generator(1e200, 1.0)}
            with sps.build(spec, DATA) as model:
                got = _refusal(lambda: model.update(huge))
            assert got == _refusal(lambda: sps.build(spec, DATA | huge)), 'an update says what a build says'
            assert not applied, 'the model was built in full'

        def test_a_coefficient_that_overflows_beside_one_that_becomes_zero_is_left_to_the_full_build(self, applied):
            """The constraint gets another pattern and an infinite number in it, in one update."""
            spec = _patched(**_meet('sum(1e200 * eff * p, over=generator) >= demand'))
            huge = {'eff': _by_generator(1e200, 0.0)}
            with sps.build(spec, DATA) as model:
                got = _refusal(lambda: model.update(huge))
            assert got == _refusal(lambda: sps.build(spec, DATA | huge)), 'an update says what a build says'
            assert not applied, 'the model was built in full'

    class TestZeros:
        def test_a_coefficient_that_becomes_zero_leaves_the_matrix_and_a_repeat_of_it_keeps_the_structure(
            self, applied
        ):
            """The constraint that reads the zero gets another pattern, and the same zeros again change nothing in it."""
            spec = _patched(
                constraints={
                    'meet': {'expression': 'sum(eff * p, over=generator) >= demand'},
                    'each': {'dims': ['generator'], 'expression': 'p <= 100'},
                }
            )
            with sps.build(spec, DATA) as model:
                model.update({'eff': _by_generator(0.0, 1.5)})
                zero = model._built.tables
                model.update({'eff': _by_generator(0.0, 1.7)})
                again = model._built.tables
                model.update({'demand': _scalar(9.0)})
                after = model._built.tables
            assert zero.structure.matrix_columns.tolist() == [0, 1, 1], 'the zero is not in the last row'
            assert zero.row_starts.tolist() == [0, 1, 2, 3], 'which holds one coefficient'
            assert again.structure is zero.structure, 'the same zeros keep the same structure'
            assert again.numbers.coefficient.tolist() == [1.0, 1.0, 1.7], 'with the new number in it'
            assert after.numbers.coefficient is again.numbers.coefficient, (
                'a new constant leaves the coefficients alone'
            )
            assert len(applied) == 3, 'every update was applied'

        @pytest.mark.parametrize(
            ('patch', 'change'),
            [
                pytest.param(
                    _meet('sum(eff * p, over=generator) >= demand'), {'eff': _by_generator(0.0, 1.5)}, id='one'
                ),
                pytest.param(
                    _meet('sum(eff * p, over=generator) >= demand'), {'eff': _by_generator(0.0, 0.0)}, id='every one'
                ),
                pytest.param(
                    _meet('sum(eff * p + p, over=generator) >= demand'),
                    {'eff': _by_generator(-1.0, 1.0)},
                    id='a sum that comes to zero',
                ),
                pytest.param(
                    {'objective': {'expression': 'sum(price * p * p) + sum(eff * p)'}},
                    {'price': _by_generator(0.0, 3.0)},
                    id='a product of two columns',
                ),
                pytest.param(
                    {'objective': {'expression': 'sum(price * p * p) + sum(eff * p)'}},
                    {'price': _by_generator(0.0, 0.0)},
                    id='every product of two columns',
                ),
            ],
        )
        @pytest.mark.parametrize('zero_first', [False, True], ids=['zeros come', 'zeros go'])
        def test_zeros_that_come_or_go_give_what_a_fresh_build_gives(self, applied, patch, change, zero_first):
            """The pattern holds no zero after any update, whichever of the two the model was built with."""
            back = {name: DATA[name] for name in change}
            steps, data = ([back, change], DATA | change) if zero_first else ([change, back], DATA)
            _agrees(_patched(**patch), steps, data)
            assert len(applied) == 2, 'both updates were applied'

    class TestWhichTablesAreApplied:
        @pytest.mark.parametrize(
            'cap',
            [
                pytest.param(_by_generator(5.0, 7.0)[::-1], id='rows in another order'),
                pytest.param(_by_generator(5, 7), id='whole numbers for fractions'),
                pytest.param(_by_generator(5.0, 7.0).lazy(), id='a lazy table'),
                pytest.param({'b': 7.0, 'a': 5.0}, id='a dictionary in another order'),
                pytest.param([5, 7], id='a list of whole numbers for fractions'),
                pytest.param(_by_generator(5.0, 7.0).cast({'generator': pl.Categorical}), id='labels of another type'),
            ],
        )
        def test_the_same_coordinates_are_applied_however_the_table_says_them(self, applied, cap):
            """Each says one number per generator, so each is a change of numbers alone."""
            _agrees(ROLES, [{'cap': cap}, {'cap': _by_generator(6.0, 8.0)}])
            assert len(applied) == 2, 'both updates were applied'

        def test_a_file_is_applied(self, applied, tmp_path):
            """Its rows are read and checked, and then the numbers alone moved."""
            path = tmp_path / 'cap.parquet'
            _by_generator(5.0, 7.0)[::-1].write_parquet(path)
            _agrees(ROLES, [{'cap': path}, {'demand': _scalar(7.0)}, {'cap': _by_generator(6.0, 8.0)[::-1]}])
            assert len(applied) == 3, 'every update was applied, each table in the order of the file'

        @pytest.mark.parametrize(
            'written',
            [
                pytest.param(lambda t: dict(t.iter_rows()), id='a dictionary'),
                pytest.param(lambda t: t['value'].to_list(), id='a list'),
                pytest.param(lambda t: t['value'], id='a polars Series'),
                pytest.param(lambda t: t['value'].to_numpy(), id='a numpy array'),
                pytest.param(
                    lambda t: t.to_arrow(),
                    id='a pyarrow table',
                    marks=pytest.mark.skipif(find_spec('pyarrow') is None, reason='pyarrow is optional'),
                ),
                pytest.param(lambda t: _pandas(t), id='a pandas table'),
                pytest.param(lambda t: _pandas(t).set_index('generator')['value'], id='a pandas Series'),
            ],
        )
        def test_a_source_in_memory_is_applied_however_it_is_written(self, applied, written):
            """Each says the rows of the last table with other values, and so does the plain table after it."""
            _agrees(ROLES, [{'cap': written(_by_generator(5.0, 7.0))}, {'cap': _by_generator(6.0, 8.0)}])
            assert len(applied) == 2, 'both updates were applied'

        def test_one_number_is_applied(self, applied):
            """It is the whole of a parameter over no dimension, and every row of one over some."""
            _agrees(ROLES, [{'demand': 9.0}, {'cap': 11.0}])
            assert len(applied) == 2, 'both updates were applied'

        def test_a_list_after_a_table_in_another_order_is_read_by_the_labels(self, applied):
            """A list runs in label order, which is not the order of the table it follows."""
            _agrees(ROLES, [{'cap': [5.0, 7.0]}], DATA | {'cap': _by_generator(10.0, 12.0)[::-1]})
            assert applied, 'the list was put in the order of the table'

        @pytest.mark.parametrize(
            'cap',
            [
                pytest.param([5.0], id='a list that is too short'),
                pytest.param({'a': 5.0, 'c': 7.0}, id='a dictionary with a label it lacks'),
                pytest.param({'a': 5.0, 'b': 'seven'}, id='a dictionary of two types'),
                pytest.param([5.0, float('nan')], id='a list with no number'),
                pytest.param(_by_generator(5.0, float('nan')), id='not a number'),
                pytest.param(_by_generator(5.0, float('inf')), id='an infinite value'),
                pytest.param(pl.DataFrame({'generator': GENERATORS, 'value': [5.0, None]}), id='no value'),
                pytest.param(pl.DataFrame({'generator': ['a', 'c'], 'value': [5.0, 7.0]}), id='a label it lacks'),
                pytest.param(pl.DataFrame({'generator': ['a'], 'value': [5.0]}), id='a missing row'),
                pytest.param(pl.DataFrame({'plant': GENERATORS, 'value': [5.0, 7.0]}), id='a column it lacks'),
            ],
        )
        def test_a_table_a_build_refuses_is_refused_in_the_same_words(self, applied, cap):
            """The full read does the refusing, whatever the plan stands ready for."""
            with sps.build(ROLES, DATA) as model:
                model.update({'cap': _by_generator(9.0, 9.0)})
                with pytest.raises((sps.errors.DataError, TypeError)) as got:
                    model.update({'cap': cap})
            with pytest.raises(type(got.value)) as want:
                sps.build(ROLES, DATA | {'cap': cap})
            assert str(got.value) == str(want.value), 'an update says what a build says'
            assert len(applied) == 1, 'the first update alone was applied'

        def test_a_power_of_a_table_in_another_order_is_put_in_place(self, applied):
            """The rows of what the table is raised to come in the table's order, and the matrix reads them by the labels."""
            spec = _patched(**_meet('sum(eff ** 2 * p, over=generator) >= demand'))
            steps = [{'eff': _by_generator(0.6, 1.5)[::-1]}, {'eff': _by_generator(0.8, 1.1)}]
            _agrees(spec, steps, DATA | {'eff': _by_generator(0.5, 2.0)[::-1]})
            assert len(applied) == 2, 'both updates were applied'

        def test_the_ranges_after_a_close_are_those_of_the_last_update(self):
            """They are worked out where they are read, so a close reads them before it lets the model go."""
            with sps.build(ROLES, DATA) as model, sps.build(ROLES, DATA | {'demand': _scalar(9.0)}) as fresh:
                model.update({'demand': _scalar(9.0)})
                model.close()
                assert_frame_equal(model.diagnostics().constant_range, fresh.diagnostics().constant_range)

        def test_the_table_applied_is_the_one_an_archive_and_a_read_give_back(self, applied, tmp_path):
            """A parameter reads its new values wherever the model's data is read."""
            cap = _by_generator(5.0, 7.0)
            with sps.build(ROLES, DATA) as model:
                model.update({'cap': cap})
                assert applied, 'the update was applied'
                result = model.solve(archive=tmp_path / 'one.zip')
                assert result.evaluate('cap')['value'].to_list() == [5.0, 7.0], 'an expression reads the new values'
            assert_frame_equal(sps.read_inputs(tmp_path / 'one.zip').sources['cap'], cap)

    class TestWhatAnAppliedUpdateHolds:
        def test_a_run_of_updates_keeps_the_last_model_alone(self):
            """The plan holds what the numbers follow from, and no model an update made or replaced."""
            with sps.build(ROLES, DATA) as model:
                made = [weakref.ref(model._built.tables)]
                for step in range(3):
                    model.update({'cap': _by_generator(5.0 + step, 7.0)}).solve()
                    made.append(weakref.ref(model._built.tables))
                gc.collect()
                assert [tables() is None for tables in made] == [True, True, True, False], 'the last one alone'

        def test_a_number_written_with_an_error_closes_and_drops_the_solver(self, monkeypatch):
            """HiGHS stopped part-way holds some new numbers, so the next solve loads one that holds them all."""
            send, closed = Highs._send, []
            close = Highs.close

            def stop(self, *args):
                send(self, *args)
                raise KeyboardInterrupt

            with sps.build(ROLES, DATA) as model:
                model.solve()
                model.update({'cap': _by_generator(5.0, 7.0)})
                with monkeypatch.context() as patched:
                    patched.setattr(Highs, '_send', stop)
                    patched.setattr(Highs, 'close', lambda self: closed.append(self) or close(self))
                    with pytest.raises(KeyboardInterrupt):
                        model.solve()
                assert len(closed) == 1, 'the solver the push stopped on was closed once'
                with sps.solve(ROLES, DATA | {'cap': _by_generator(5.0, 7.0)}) as fresh:
                    assert model.solve().objective == pytest.approx(fresh.objective), 'a fresh build answers alike'

        def test_an_update_stopped_part_way_closes_the_model(self, monkeypatch):
            """Half an update is never left standing."""

            def stop(*args):
                raise KeyboardInterrupt

            with sps.build(ROLES, DATA) as model:
                monkeypatch.setattr(plans.UpdatePlan, 'apply', stop)
                with pytest.raises(KeyboardInterrupt):
                    model.update({'cap': _by_generator(5.0, 7.0)})
                with pytest.raises(sps.errors.SpecsolveError, match='no built model'):
                    model.solve()

        def test_a_result_taken_before_an_update_keeps_its_numbers(self):
            """An answer reads the build it was solved on."""
            with sps.build(ROLES, DATA) as model:
                before = model.solve()
                model.update({'cap': _by_generator(5.0, 3.0)}).solve()
                assert before.evaluate('cap')['value'].to_list() == [10.0, 12.0], 'the capacities it was solved with'
