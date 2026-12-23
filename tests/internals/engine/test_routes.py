"""An update of values alone follows its routes: the numbers a fresh build gives, and the full path where a route cannot give them."""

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


def _lazy(change: dict[str, pl.DataFrame]) -> dict[str, pl.LazyFrame]:
    """*change* as lazy tables, which no route is followed for."""
    return {name: table.lazy() for name, table in change.items()}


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
                assert model.solve().objective == pytest.approx(fresh.solve().objective), f'step {number}'


class TestContract:
    class TestTheNumbersARouteGives:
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
            ],
        )
        def test_an_update_gives_what_a_fresh_build_gives_and_reads_no_entry(self, followed, patch, steps):
            """Each step follows the routes, and every table, range and optimum is a fresh build's."""
            data = DATA | {'cap_total': _scalar(1.0), 'lim': pl.DataFrame({'generator': ['a'], 'value': [1.0]})}
            spec = _patched(**patch)
            _agrees(spec, steps, {name: data[name] for name in (*spec.parameters, 'generator')})
            assert len(followed) == len(steps), 'every step was followed'

        def test_a_small_number_beside_a_large_one_is_kept_when_the_large_one_goes(self, followed):
            """What stands beside a parameter is read off the data, not off the sum, whose last bits the large one took."""
            spec = _patched(**_meet('sum(p, over=generator) >= demand + 0.3'))
            with sps.build(spec, DATA | {'demand': _scalar(1e15)}) as model:
                model.update({'demand': _scalar(0.0)})
                assert followed, 'the update was followed'
                assert model.row('meet').constant == 0.3, 'the number beside the demand, to its last bit'

        def test_a_run_of_updates_before_a_solve_reaches_the_solver_whole(self, followed):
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
            assert len(followed) == len(steps), 'every step was followed'


class TestEdgeCases:
    class TestWhatNoRouteReaches:
        @pytest.mark.parametrize(
            ('patch', 'change'),
            [
                pytest.param(
                    _meet('sum(p / eff, over=generator) >= demand'), {'eff': _by_generator(0.5, 4.0)}, id='a divisor'
                ),
                pytest.param(
                    _meet('sum(eff ** 2 * p, over=generator) >= demand'), {'eff': _by_generator(0.6, 1.5)}, id='a power'
                ),
                pytest.param(
                    _meet('sum(eff * price * p, over=generator) >= demand'),
                    {'eff': _by_generator(0.6, 1.5), 'price': _by_generator(3.0, 1.0)},
                    id='two that are multiplied',
                ),
                pytest.param(
                    _meet('sum(eff * p, over=generator) >= demand'),
                    {'eff': _by_generator(0.0, 1.5)},
                    id='a coefficient that falls to zero',
                ),
                pytest.param(
                    {'variables': {'p': {'domain': 'integer'}}}, {'cap': _by_generator(5.5, 7.2)}, id='a rounded bound'
                ),
                pytest.param(
                    {'objective': {'expression': 'sum(price * p * p) + sum(eff * p)'}},
                    {'eff': _by_generator(0.6, 1.5)},
                    id='a cost beside a quadratic one',
                ),
                pytest.param(_each('p >= 1', where='on > 0'), {'on': _by_generator(0.0, 1.0)}, id='a where'),
                pytest.param(
                    {'assumptions': {'warm': {'holds': 'eff > 0'}}} | _meet('sum(eff * p, over=generator) >= demand'),
                    {'eff': _by_generator(0.6, 1.5)},
                    id='an assumption',
                ),
            ],
        )
        def test_a_change_no_route_gives_is_built_as_before(self, followed, patch, change):
            """The numbers are not linear in the values, or the values decide more than numbers: twice, since a refusal is remembered."""
            _agrees(_patched(**patch), [change, {name: DATA[name] for name in change}, change])
            assert not followed, 'no step was followed'

        def test_a_coefficient_that_is_zero_when_first_updated_is_built_as_before(self, followed):
            """The matrix leaves a zero out, so no route finds its place; the bound beside it is followed still."""
            spec = _patched(**_meet('sum(eff * p, over=generator) >= demand'))
            data = DATA | {'eff': _by_generator(0.0, 1.0)}
            _agrees(spec, [{'eff': _by_generator(2.0, 1.0)}, {'cap': _by_generator(5.0, 7.0)}], data)
            assert len(followed) == 1, 'the bound alone was followed'

        def test_a_parameter_with_no_routes_leaves_the_others_theirs(self, followed):
            """Two parameters multiplied have routes one at a time and none together, and the full path ends the ones it had."""
            spec = _patched(**_meet('sum(eff * price * p, over=generator) >= demand'))
            steps = [
                {'eff': _by_generator(0.6, 1.5)},
                {'price': _by_generator(3.0, 1.0)},
                {'demand': _scalar(7.0)},
                {'eff': _by_generator(0.7, 1.1), 'price': _by_generator(2.0, 1.5)},
                {'eff': _by_generator(0.9, 1.2)},
            ]
            _agrees(spec, steps)
            assert len(followed) == 4, 'every step but the one that moves both'

        def test_numbers_the_routes_do_not_give_as_built_are_not_followed(self, followed, monkeypatch):
            """A route is checked against the numbers it would replace, so one that is wrong is never followed."""
            from specsolve._engine import routes

            read = routes.placed
            monkeypatch.setattr(
                routes, 'placed', lambda *args: read(*args).with_columns(pl.col('specsolve_coefficient') * 1.01)
            )
            _agrees(ROLES, [{'demand': _scalar(9.0)}])
            assert not followed, 'the wrong route was not followed'

        @pytest.mark.parametrize(
            'read',
            [
                pytest.param('shift(level, along=t, offset=1, edge=5)', id='a shift'),
                pytest.param('at(level, by=t[before], missing=5)', id='a lookup'),
            ],
        )
        def test_a_nonzero_fill_over_a_parameter_is_built_as_before(self, followed, read):
            """The fill is a number of its own, which no variable in the parameter's place may carry."""
            spec = named_spec(
                'over_t',
                {
                    'mappings': {'t': {'before': {'dim': 't', 'missing': 'absent'}}},
                    'parameters': {'level': {'dims': ['t']}},
                    'constraints': {'c': {'dims': ['t'], 'expression': f'x >= {read}'}},
                },
            )
            level = pl.DataFrame({'t': [0, 1, 2], 'value': [1.0, 2.0, 3.0]})
            data = {
                't': [0, 1, 2],
                't.before': pl.DataFrame({'t': [1, 2], 'before': [0, 1]}),
                'level': level,
            }
            _agrees(spec, [{'level': level.with_columns(value=pl.Series([4.0, 0.5, 2.0]))}], data)
            assert not followed, 'the step was read in full'

        def test_a_scalar_with_no_value_is_built_as_before(self, followed):
            """It has no row to route, and given again without one it still leaves its constraint out."""
            spec = _patched(
                parameters={'floor': {'dims': [], 'missing': 'absent'}},
                constraints={'least': {'dims': [], 'expression': 'sum(p, over=generator) >= floor'}},
            )
            none = _scalar(0.0).clear()
            _agrees(spec, [{'floor': none}, {'floor': _scalar(9.0)}], DATA | {'floor': none})
            assert not followed, 'neither step was followed'

        @pytest.mark.parametrize(
            ('expression', 'names', 'asked_for'),
            [
                pytest.param('sum(p / eff, over=generator) >= demand', ['eff'] * 3, ['eff'], id='alone'),
                pytest.param(
                    'sum(eff * price * p, over=generator) >= demand',
                    ['eff', 'price', 'eff', 'price'],
                    ['eff', 'eff price', 'price', 'eff', 'price'],
                    id='beside another',
                ),
            ],
        )
        def test_parameters_without_routes_are_asked_for_them_once(self, monkeypatch, expression, names, asked_for):
            """Working out routes costs about a build, so a refusal is remembered."""
            from specsolve import _api

            asked, routes = [], _api.Routes
            monkeypatch.setattr(_api, 'Routes', lambda *args: asked.append(' '.join(sorted(args[-1]))) or routes(*args))
            _agrees(
                _patched(**_meet(expression)), [{name: _by_generator(0.4, 1 + i / 10)} for i, name in enumerate(names)]
            )
            assert asked == asked_for, 'a set that was refused is not asked for again'

        def test_a_number_that_overflows_is_left_to_the_full_build(self, followed):
            """Finite values give an infinite cost, which a fresh build answers for."""
            spec = _patched(objective={'expression': 'sum(1e200 * price * p)'})
            huge = {'price': _by_generator(1e200, 1.0)}
            with sps.build(spec, DATA) as model, sps.build(spec, DATA) as unrouted:
                got, want = (
                    _refusal(lambda m=m, c=c: m.update(c)) for m, c in ((model, huge), (unrouted, _lazy(huge)))
                )
            assert got == want, 'an update of a plain table says what one read in full says'
            assert not followed, 'the update was read in full'

    class TestWhichTablesAreFollowed:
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
        def test_a_source_that_is_not_the_last_table_with_other_values_is_read_in_full(self, followed, cap):
            """The answer is a fresh build's, and the next plain table is followed again."""
            _agrees(ROLES, [{'cap': cap}])
            assert not followed, 'the table was read in full'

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
        def test_a_source_in_memory_is_followed_however_it_is_written(self, followed, written):
            """Each says the rows of the last table with other values, and so does the plain table after it."""
            _agrees(ROLES, [{'cap': written(_by_generator(5.0, 7.0))}, {'cap': _by_generator(6.0, 8.0)}])
            assert len(followed) == 2, 'both updates were followed'

        def test_one_number_is_followed(self, followed):
            """It is the whole of a parameter over no dimension, and every row of one over some."""
            _agrees(ROLES, [{'demand': 9.0}, {'cap': 11.0}])
            assert len(followed) == 2, 'both updates were followed'

        def test_a_list_after_a_table_in_another_order_is_read_by_the_labels(self, followed):
            """A list runs in label order, so it is not the last table with other values."""
            _agrees(ROLES, [{'cap': [5.0, 7.0]}], DATA | {'cap': _by_generator(10.0, 12.0)[::-1]})
            assert not followed, 'the list was read in full'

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
            ],
        )
        def test_a_table_a_build_refuses_is_refused_in_the_same_words(self, followed, cap):
            """The full read does the refusing, whatever the routes stand ready for."""
            with sps.build(ROLES, DATA) as model:
                model.update({'cap': _by_generator(9.0, 9.0)})
                with pytest.raises((sps.errors.DataError, TypeError)) as got:
                    model.update({'cap': cap})
            with pytest.raises(type(got.value)) as want:
                sps.build(ROLES, DATA | {'cap': cap})
            assert str(got.value) == str(want.value), 'an update says what a build says'
            assert len(followed) == 1, 'the first update alone was followed'

        def test_the_table_followed_is_the_one_an_archive_and_a_read_give_back(self, followed, tmp_path):
            """A parameter reads its new values wherever the model's data is read."""
            cap = _by_generator(5.0, 7.0)
            with sps.build(ROLES, DATA) as model:
                model.update({'cap': cap})
                assert followed, 'the update was followed'
                result = model.solve(archive=tmp_path / 'one.zip')
                assert result.evaluate('cap')['value'].to_list() == [5.0, 7.0], 'an expression reads the new values'
            assert_frame_equal(sps.read_inputs(tmp_path / 'one.zip').sources['cap'], cap)

    class TestWhatAFollowedUpdateHolds:
        def test_a_run_of_updates_keeps_the_first_build_and_the_last_numbers(self):
            """The tables the routes run through stay, and no table made for an update in between does."""
            with sps.build(ROLES, DATA) as model:
                first = weakref.ref(model._built.tables.cols)
                between = []
                for step in range(3):
                    model.update({'cap': _by_generator(5.0 + step, 7.0)}).solve()
                    between.append(weakref.ref(model._built.tables.cols))
                gc.collect()
                assert first() is not None, 'the numbers are written over the first build'
                assert [table() is None for table in between] == [True, True, False], 'the last tables alone'
                model.update({'demand': _scalar(7.0)})
                gc.collect()
                assert first() is None, 'new routes run through the tables as they stand'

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

        def test_an_update_stopped_while_it_follows_closes_the_model(self, monkeypatch):
            """Half an update is never left standing."""
            from specsolve._engine import routes

            def stop(*args):
                raise KeyboardInterrupt

            with sps.build(ROLES, DATA) as model:
                monkeypatch.setattr(routes.Routes, 'followed', stop)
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
