"""The numbers of an entry as a linear map of a parameter's values: read at its first change, and applied at the later ones."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import numpy as np
import polars as pl
import pytest
from mathspec import override

import specsolve as sps
from specsolve._engine.assembly import Assembly
from specsolve._names import InternalColumn
from tests.helpers import same_tables
from tests.models import ONE_OF_EACH_ROLE

T = [3, 5, 7]
CONSTANT, COEFFICIENT = InternalColumn.CONSTANT, InternalColumn.COEFFICIENT


def _over_t(*values: float) -> pl.DataFrame:
    return pl.DataFrame({'t': T, 'value': list(values)})


DATA = {'t': T} | {name: _over_t(1.0, 2.0, 4.0) for name in ('cap', 'need', 'price', 'eff')}


def _updated(patch: dict[str, Any], name: str, *tables: pl.DataFrame) -> dict[tuple[str, str], Any]:
    """`ONE_OF_EACH_ROLE` under *patch* with *name* updated to each of *tables* in turn, and the entry maps the last update left."""
    spec = override(ONE_OF_EACH_ROLE, [patch])
    with sps.build(spec, DATA) as model:
        for table in tables:
            model.update({name: table})
            with sps.build(spec, DATA | {name: table}) as fresh:
                same_tables(model._built.tables, fresh._built.tables)
        return dict(model._built.maps)


def _each(expression: str) -> dict[str, Any]:
    return {'constraints': {'each': {'dims': ['t'], 'expression': expression}}}


def _beside(expression: str) -> dict[str, Any]:
    """`each` as *expression*, which may read a variable before `x` and one after it."""
    return _each(expression) | {'variables': {'w': {'dims': ['t']}, 'y': {'dims': ['t']}}}


def _built_again(model: Any) -> list[str]:
    """The constraints built after the first time each was."""
    steps = model.timings().filter(phase='build', step='constraints').get_column('entry').to_list()
    return [name for i, name in enumerate(steps) if name in steps[:i]]


class TestContract:
    class TestTheNumbersAMapGives:
        @pytest.mark.parametrize(
            ('patch', 'name', 'entry', 'columns'),
            [
                pytest.param({}, 'need', ('constraint', 'each'), {CONSTANT}, id='a constant'),
                pytest.param({}, 'eff', ('constraint', 'each'), {COEFFICIENT}, id='a coefficient'),
                pytest.param({}, 'price', ('objective', ''), {COEFFICIENT}, id='a cost'),
                pytest.param({}, 'cap', ('variable', 'x'), {InternalColumn.UB}, id='a bound'),
                pytest.param(
                    {'variables': {'x': {'bounds': {'lower': 'need', 'upper': 'cap'}, 'domain': 'integer'}}},
                    'need',
                    ('variable', 'x'),
                    {InternalColumn.LB},
                    id='a bound of whole numbers',
                ),
                pytest.param(
                    _each('x >= sum(need, over=t) + eff'), 'need', ('constraint', 'each'), {CONSTANT}, id='a sum'
                ),
                pytest.param(
                    _each('eff * x + price * x + 2 * x >= need * eff + price'),
                    'eff',
                    ('constraint', 'each'),
                    {CONSTANT, COEFFICIENT},
                    id='beside other terms and in both',
                ),
                pytest.param(
                    _each('eff * x / price >= shift(need, along=t, offset=1, edge=0)'),
                    'need',
                    ('constraint', 'each'),
                    {CONSTANT},
                    id='shifted',
                ),
            ],
        )
        def test_an_entry_linear_in_a_parameter_has_a_map_of_it(self, patch, name, entry, columns):
            """Each of four updates in a row holds what a fresh build does, and the map gives the numbers the parameter is in."""
            maps = _updated(patch, name, *(_over_t(1.0 * i, 3.3, 0.5) for i in range(1, 5)))
            assert maps[entry].maps.keys() == columns, 'the map gives the numbers the parameter is in, and no other'


class TestEdgeCases:
    class TestWhatIsReadAgain:
        @pytest.mark.parametrize(
            ('expression', 'name'),
            [
                pytest.param('x / eff >= need', 'eff', id='a divisor'),
                pytest.param('eff * eff * x >= need', 'eff', id='squared'),
                pytest.param('x * eff ** 2 >= need', 'eff', id='a power'),
            ],
        )
        def test_an_entry_not_linear_in_a_parameter_is_read_again_at_every_change(self, expression, name):
            """No map gives these, so none is kept, and each update still holds what a fresh build does."""
            maps = _updated(_each(expression), name, *(_over_t(1.0 * i, 3.0, 0.5) for i in range(1, 5)))
            assert ('constraint', 'each') not in maps, 'the entry has no map'

        @pytest.mark.parametrize(
            ('patch', 'entry'),
            [
                pytest.param(
                    {'objective': {'sense': 'minimize', 'expression': 'sum((eff * x) * x) + sum(price * x)'}},
                    ('objective', ''),
                    id='the objective, scaled first',
                ),
                pytest.param(
                    {'objective': {'sense': 'minimize', 'expression': 'sum(eff * (x * x)) + sum(price * x)'}},
                    ('objective', ''),
                    id='the objective, squared first',
                ),
                pytest.param(_each('(eff * x) * x <= need'), ('constraint', 'each'), id='a constraint, scaled first'),
            ],
        )
        def test_a_factor_in_a_quadratic_entry_is_read_again(self, patch, entry):
            """No map gives the numbers of pairs of columns."""
            maps = _updated(patch, 'eff', *(_over_t(1.0 * i, 3.0, 0.5) for i in range(1, 5)))
            assert entry not in maps, 'the entry has no map'

        def test_a_factor_in_the_linear_part_of_a_quadratic_constraint_has_a_map(self):
            """The pairs of columns read nothing of `eff`, so they stand as they were."""
            patch = _each('eff * x + x * x <= need')
            maps = _updated(patch, 'eff', *(_over_t(1.0 * i, 3.0, 0.5) for i in range(1, 5)))
            assert COEFFICIENT in maps['constraint', 'each'].maps, (
                'the map gives a linear coefficient as in any other entry'
            )

        def test_a_parameter_with_gaps_a_value_fills_is_filled_at_every_change(self):
            """What the update passes has a row less than what the build filled, so its values do not stand beside those rows."""
            sparse = [_over_t(1.0 * i, 3.0, 0.5).head(2) for i in range(1, 5)]
            maps = _updated({'parameters': {'need': {'missing': 6}}}, 'need', *sparse)
            assert CONSTANT in maps['constraint', 'each'].maps, 'the map reads a filled value as any other'

        def test_a_coefficient_another_term_cancels_comes_back(self):
            """It is gone while the two add up to zero, and what the other adds is there again when they do not."""
            patch = _each('eff * x - price * x + x >= need')
            tables = [_over_t(0.0, 3.0, 5.0), _over_t(0.0, 4.0, 6.0), _over_t(1.0, 1.0, 1.0), _over_t(0.0, 4.0, 3.0)]
            _updated(patch, 'eff', *tables)

        @pytest.mark.parametrize(
            ('patch', 'name'),
            [
                pytest.param({}, 'eff', id='alone in its row'),
                pytest.param(_beside('w + eff * x + y >= need'), 'eff', id='between two others'),
                pytest.param(_beside('w + eff * x + y >= need * eff'), 'eff', id='and in the constant'),
                pytest.param(_beside('w + (eff - price) * x + y >= need'), 'eff', id='where two cancel'),
                pytest.param(_beside('w + eff * x + y * y <= need'), 'eff', id='beside a product'),
                pytest.param(
                    _beside('w + x >= need')
                    | {
                        'constraints': {
                            'a': {'dims': ['t'], 'expression': 'w + eff * y >= need'},
                            'each': {'dims': ['t'], 'expression': 'w + x >= need'},
                            'z': {'dims': ['t'], 'expression': 'eff * w + y >= need'},
                        }
                    },
                    'eff',
                    id='in two constraints around one that stands',
                ),
            ],
        )
        def test_a_coefficient_that_becomes_zero_and_back_keeps_its_map(self, patch, name):
            """The constraint was read again and built again at every such change."""
            zeros = [(1.0, 0.0, 4.0), (0.0, 2.0, 3.0), (0.0, 0.0, 0.0), (3.0, 0.0, 0.0), (1.0, 2.0, 4.0)]
            with sps.build(override(ONE_OF_EACH_ROLE, [patch]), DATA) as model:
                model.update({name: _over_t(2.0, 3.0, 0.5)})
                known = dict(model._built.maps)
                for values in zeros:
                    model.update({name: _over_t(*values)})
                    with sps.build(override(ONE_OF_EACH_ROLE, [patch]), DATA | {name: _over_t(*values)}) as fresh:
                        same_tables(model._built.tables, fresh._built.tables)
                        assert model.metrics().nonzeros == fresh.metrics().nonzeros, 'counted as a fresh build counts'
                applied = model._built.maps
            assert _built_again(model) == [], 'no entry was built after the first build'
            assert all(applied[key].maps[c].scale is m.scale for key in known for c, m in known[key].maps.items()), (
                'every map is the one found at the first change'
            )

        @pytest.mark.parametrize('grows', [False, True], ids=['a variable of other coordinates', 'a label more'])
        def test_a_coefficient_comes_back_in_its_own_column_after_others_come_before_it(self, grows):
            """A map has the column of each coefficient, and `a` and its like come before `x`, so its column is another one after them."""
            patch = {
                'dimensions': {'k': {'dtype': 'int'}},
                'parameters': {'on': {'dims': ['k']}},
                'variables': {'a': {'dims': ['k'], 'bounds': {'lower': 0}, 'where': 'on > 0'}, 'y': {'dims': ['t']}},
                'constraints': {'each': {'dims': ['t'], 'expression': 'eff * x + y >= need'}},
            }
            on = pl.DataFrame({'k': [0, 1, 2], 'value': [1.0, 0.0, 1.0]})
            more = pl.DataFrame({'k': [0, 1, 2, 3], 'value': [1.0, 0.0, 1.0, 1.0]})
            columns = {'k': more['k'].to_list(), 'on': more} if grows else {'on': on.with_columns(value=pl.lit(1.0))}
            spec, data = override(ONE_OF_EACH_ROLE, [patch]), DATA | {'k': [0, 1, 2], 'on': on}
            with sps.build(spec, data) as model:
                for change in (
                    {'eff': _over_t(1.0, 0.0, 3.0)},
                    columns,
                    {'eff': _over_t(0.0, 2.0, 3.0)},
                    {'eff': _over_t(1.0, 2.0, 0.0)},
                ):
                    data |= change
                    model.update(change)
                    with sps.build(spec, data) as fresh:
                        same_tables(model._built.tables, fresh._built.tables)
            assert 'each' not in _built_again(model), 'the constraint was built once'

        def test_a_shift_that_fills_its_edge_is_read_again(self):
            """The edge is a number no value of `need` gives, so the entry is not linear in it."""
            patch = _each('x >= shift(need, along=t, offset=1, edge=3)')
            maps = _updated(patch, 'need', *(_over_t(1.0 * i, 3.0, 0.5) for i in range(1, 5)))
            assert ('constraint', 'each') not in maps, 'the entry has no map'

        @pytest.mark.parametrize('value', [float('inf'), float('nan'), None], ids=['infinite', 'nan', 'missing'])
        def test_a_value_that_is_no_number_is_answered_as_a_fresh_build_answers_it(self, value):
            """An update that applies the map refuses what the queries refuse, in the same words."""
            strange = _over_t(1.0, value, 2.0)

            def answer(build):
                try:
                    return build()._built.tables.matrix
                except sps.errors.SpecsolveError as e:
                    return str(e)

            with sps.build(ONE_OF_EACH_ROLE, DATA) as model:
                for i in range(1, 4):
                    model.update({'eff': _over_t(1.0 * i, 3.0, 0.5)})
                got = answer(lambda: model.update({'eff': strange}))
            want = answer(lambda: sps.build(ONE_OF_EACH_ROLE, DATA | {'eff': strange}))
            assert got == want if isinstance(want, str) else got.equals(want)

        @pytest.mark.parametrize(
            ('patch', 'subject'),
            [
                pytest.param(_each('eff * price * x >= need'), "constraint 'each'", id='a coefficient'),
                pytest.param(
                    {'objective': {'sense': 'minimize', 'expression': 'sum(eff * price * x)'}}, 'objective', id='a cost'
                ),
            ],
        )
        def test_a_product_that_overflows_is_refused(self, patch, subject):
            """The map gave the infinite number to the solver, where the queries refuse it by name."""
            huge = _over_t(1e200, 1.0, 1.0)
            with sps.build(override(ONE_OF_EACH_ROLE, [patch]), DATA | {'price': huge}) as model:
                model.update({'eff': _over_t(2.0, 3.0, 0.5)})
                with pytest.raises(sps.errors.DataError, match=rf'{subject}: 1 value\(s\) are not finite'):
                    model.update({'eff': huge})

        def test_a_product_of_two_new_values_that_overflows_is_what_a_fresh_build_makes_of_it(self):
            """Each of the two is finite, and only their product in the constant is not."""
            spec, huge = override(ONE_OF_EACH_ROLE, [_each('x >= eff * price')]), _over_t(1e200, 1.0, 1.0)
            with sps.build(spec, DATA) as model, sps.build(spec, DATA | {'eff': huge, 'price': huge}) as fresh:
                model.update({'eff': _over_t(2.0, 3.0, 0.5), 'price': _over_t(1.0, 5.0, 0.5)})
                assert ('constraint', 'each') in model._built.maps, 'the entry was read for its map'
                same_tables(model.update({'eff': huge, 'price': huge})._built.tables, fresh._built.tables)

        @pytest.mark.parametrize(
            'zeros',
            [
                pytest.param([(1.0, 2.0, 3.0)] * 3 + [(1.0, 0.0, 3.0), (1.0, 2.0, 3.0)], id='comes and goes'),
                pytest.param([(1.0, 0.0, 3.0)] * 3 + [(2.0, 0.0, 6.0), (1.0, 2.0, 3.0)], id='stays, then goes'),
            ],
        )
        def test_a_coefficient_that_becomes_zero_or_stops_being_zero_changes_the_pattern(self, zeros):
            """No zero is kept in the matrix, whichever update brings it."""
            _updated({}, 'eff', *(_over_t(*values) for values in zeros))

        @pytest.mark.parametrize(
            ('patch', 'names', 'entry', 'mapped'),
            [
                pytest.param(
                    {'objective': {'expression': 'sum(x * price) - sum(x * eff * 2)'}},
                    ('price', 'eff'),
                    ('objective', ''),
                    True,
                    id='two terms of the objective',
                ),
                pytest.param(
                    _each('eff * x + price * x >= need - eff'),
                    ('eff', 'need', 'price'),
                    ('constraint', 'each'),
                    True,
                    id='three on both sides',
                ),
                pytest.param(
                    {'objective': {'expression': 'sum(price * x) + sum(eff * price)'}},
                    ('eff', 'price'),
                    ('objective', ''),
                    True,
                    id='multiplied in the constant of the objective',
                ),
                pytest.param(
                    {'objective': {'expression': 'sum(price * x) + sum(need / 2 * (x - eff) * (x - eff))'}},
                    ('eff', 'price'),
                    ('objective', ''),
                    True,
                    id='a square, as in progressive hedging',
                ),
                pytest.param(
                    _each('x + eff <= 9 + sum(eff * price * need, over=t) - cap'),
                    ('cap', 'eff', 'price'),
                    ('constraint', 'each'),
                    True,
                    id='multiplied in the constant of a constraint',
                ),
                pytest.param(
                    _each('(x - eff) * (x - eff) + price * x <= need'),
                    ('eff', 'need', 'price'),
                    ('constraint', 'each'),
                    True,
                    id='a square in a constraint',
                ),
                pytest.param(
                    _each('eff * price * x >= need'),
                    ('eff', 'price'),
                    ('constraint', 'each'),
                    False,
                    id='two and a variable multiplied',
                ),
                pytest.param(
                    {'objective': {'expression': 'sum(x) + sum(eff * price * need)'}},
                    ('eff', 'need', 'price'),
                    ('objective', ''),
                    False,
                    id='three multiplied',
                ),
                pytest.param(
                    {'objective': {'expression': 'sum(x) + sum(eff ** 2)'}},
                    ('eff',),
                    ('objective', ''),
                    False,
                    id='a power',
                ),
                pytest.param(
                    {'objective': {'expression': 'sum(x) + sum(price / eff)'}},
                    ('eff', 'price'),
                    ('objective', ''),
                    False,
                    id='divided by one another',
                ),
            ],
        )
        def test_parameters_that_change_together_share_a_map_where_no_term_has_more_than_two_factors(
            self, patch, names, entry, mapped
        ):
            """Each of them is read as a variable, so a term holds two of them, or one beside a variable, and one that stops changing keeps its place."""
            spec = override(ONE_OF_EACH_ROLE, [patch])
            with sps.build(spec, DATA) as model:
                given = dict(DATA)
                for change in (
                    {name: _over_t(2.0 + i, 3.0, 5.0 * (i + 1)) for i, name in enumerate(names)},
                    {name: _over_t(1.5, 7.0 + i, 2.0) for i, name in enumerate(names)},
                    {names[0]: _over_t(6.0, 1.0, 3.0)},
                    {name: _over_t(4.0, 2.0 + i, 9.0) for i, name in enumerate(names)},
                ):
                    given |= change
                    model.update(change)
                    with sps.build(spec, given) as fresh:
                        same_tables(model._built.tables, fresh._built.tables)
                    known = model._built.maps.get(entry)
                    if mapped:
                        assert known is not None, 'the entry was read for its map'
                        assert known.parameters == tuple(sorted(names)), 'all that ever changed, in one map'
                    elif len(change) == len(names):
                        assert known is None, 'the entry is built again'

        @pytest.mark.parametrize(
            ('expression', 'reads'),
            [
                pytest.param('eff * x + price * x >= need', 2, id='linear in both'),
                pytest.param('eff * price * x >= need', 4, id='multiplied'),
            ],
        )
        def test_parameters_that_take_turns_share_a_map_where_the_entry_is_linear_in_both(
            self, monkeypatch, expression, reads
        ):
            """What else adds to a number is part of the map, so a change outside it reads the entry again, for both at once where it can."""
            asked: list[tuple[str, ...]] = []
            real = Assembly.entry_map

            def spied(self, key, names, build):
                entry_map = real(self, key, names, build)
                asked.extend([names] if key[0] == 'constraint' and entry_map is not None else [])
                return entry_map

            monkeypatch.setattr(Assembly, 'entry_map', spied)
            spec, data = override(ONE_OF_EACH_ROLE, [_each(expression)]), dict(DATA)
            with sps.build(spec, data) as model:
                for name, by in [
                    ('eff', 2.0),
                    ('eff', 3.0),
                    ('price', 5.0),
                    ('eff', 4.0),
                    ('eff', 6.0),
                    ('price', 7.0),
                ]:
                    data[name] = _over_t(by, 1.0, 2.0)
                    model.update({name: data[name]})
                    with sps.build(spec, data) as fresh:
                        same_tables(model._built.tables, fresh._built.tables)
            assert len(asked) == reads, f'the entry was read for a map of each of {asked}'

        @pytest.mark.parametrize(
            ('caps', 'read'),
            [
                pytest.param([(3.0, 4.0, 0.0), (5.0, 6.0, 0.0)], ['each', 'other'], id='the coordinates it had'),
                pytest.param([(3.0, 0.0, 0.0), (5.0, 6.0, 0.0)], [], id='fewer, then more'),
                pytest.param([(3.0, 0.0, 4.0), (0.0, 6.0, 5.0)], [], id='as many others'),
            ],
        )
        def test_no_map_is_read_for_an_entry_over_a_variable_that_gains_or_loses_columns(self, monkeypatch, caps, read):
            """`cap` decides where `x` is and is a factor in both constraints, which such an update builds again whatever their numbers."""
            asked, real = [], Assembly.entry_map

            def spied(self, key, names, build):
                asked.extend([key[1]] if key[0] == 'constraint' else [])
                return real(self, key, names, build)

            monkeypatch.setattr(Assembly, 'entry_map', spied)
            other = {'constraints': {'other': {'dims': ['t'], 'expression': 'x + cap * x >= need'}}}
            where = {'variables': {'x': {'where': 'cap > 0'}}}
            spec = override(ONE_OF_EACH_ROLE, [_each('cap * x >= need'), other, where])
            now = DATA | {'cap': _over_t(1.0, 2.0, 0.0)}
            with sps.build(spec, now) as model:
                for values in caps:
                    now |= {'cap': _over_t(*values)}
                    model.update({'cap': now['cap']})
                    with sps.build(spec, now) as fresh:
                        same_tables(model._built.tables, fresh._built.tables)
            assert asked == read, 'the map of each is read once, and only where the entry stands'

        def test_a_map_that_does_not_give_the_numbers_that_stand_is_not_applied(self, monkeypatch):
            """It is asked for the numbers there are before it gives any, so one read wrongly costs a build and changes no answer."""
            real = Assembly.entry_map

            def doubled(self, *args):
                entry_map = real(self, *args)
                maps = {column: replace(m, scale=2 * m.scale) for column, m in entry_map.maps.items()}
                return replace(entry_map, maps=maps)

            monkeypatch.setattr(Assembly, 'entry_map', doubled)
            assert not _updated({}, 'need', _over_t(5.0, 6.0, 7.0)), 'the map is thrown away, and the entry built'

        def test_a_cost_that_reaches_and_leaves_zero_keeps_its_map(self):
            """A solver takes every cost, so the objective needs no place for one that is zero."""
            tables = [_over_t(0.0, 2.0, 4.0), _over_t(0.0, 0.0, 0.0), _over_t(3.0, 0.0, 1.0)]
            assert ('objective', '') in _updated({}, 'price', *tables), 'the objective was never built again'

        def test_a_new_cost_is_in_its_own_column_after_more_columns_come_before_it(self):
            """`z` follows `x`, so a label more of `t` moves the column of every cost that was found before."""
            fee = {
                'parameters': {'fee': {'dims': []}},
                'variables': {'z': {'dims': []}},
                'constraints': {'peak': {'dims': ['t'], 'expression': 'z >= need'}},
                'objective': {'expression': 'z * fee'},
            }
            spec = override(ONE_OF_EACH_ROLE, [fee])
            longer = {n: pl.concat([DATA[n], pl.DataFrame({'t': [9], 'value': [1.0]})]) for n in DATA if n != 't'}
            data = DATA | {'fee': 1.0}
            with sps.build(spec, data) as model:
                for change in ({'fee': 2.0}, {'t': [*T, 9]} | longer, {'fee': 3.0}):
                    data |= change
                    with sps.build(spec, data) as fresh:
                        same_tables(model.update(change)._built.tables, fresh._built.tables)

        def test_an_array_written_into_after_an_update_is_not_read_again(self):
            """`eff` in another row order builds `each` again, which read `need` out of the caller's array."""
            values, eff = pl.Series('value', [1.0, 2.0, 4.0]).to_numpy().copy(), _over_t(3.0, 5.0, 6.0)
            with sps.build(ONE_OF_EACH_ROLE, DATA) as model:
                model.update({'need': pl.DataFrame({'t': T, 'value': values})})
                values *= 2
                model.update({'eff': eff.reverse()})
                with sps.build(ONE_OF_EACH_ROLE, DATA | {'eff': eff}) as fresh:
                    same_tables(model._built.tables, fresh._built.tables)

        def test_coordinates_written_into_between_updates_are_read_again(self):
            """The model compared the caller's `t` with itself, so numbers in another order stayed in the order before."""
            t, values = np.array(T), np.array([1.0, 2.0, 4.0])
            with sps.build(ONE_OF_EACH_ROLE, DATA | {'need': pl.DataFrame({'t': t, 'value': values})}) as model:
                for order in ([0, 1, 2], [0, 1, 2], [2, 0, 1], [1, 2, 0]):
                    t[:] = np.array(T)[order]
                    values += 1
                    change = {'need': pl.DataFrame({'t': t, 'value': values})}
                    with sps.build(ONE_OF_EACH_ROLE, DATA | change) as fresh:
                        same_tables(model.update(change)._built.tables, fresh._built.tables)

        def test_an_array_written_into_between_updates_gives_the_new_numbers(self):
            """The caller holds one array throughout, and each update reads what it holds then."""
            values = pl.Series('value', [1.0, 2.0, 4.0]).to_numpy().copy()
            with sps.build(ONE_OF_EACH_ROLE, DATA) as model:
                for _ in range(4):
                    values *= 2
                    model.update({'need': pl.DataFrame({'t': T, 'value': values})})
                got = model._built.tables.rows[InternalColumn.CONSTANT].to_list()[:3]
            assert got == [16.0, 32.0, 64.0], 'the fourth doubling, in row order'
