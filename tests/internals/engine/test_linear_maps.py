"""The numbers of an entry as a linear map of a parameter's values: read at its first change, and applied for as long as it alone changes."""

from __future__ import annotations

from typing import Any

import numpy as np
import polars as pl
import pytest
from mathspec import override

import specsolve as sps
from specsolve._names import InternalColumn
from tests.helpers import same_tables
from tests.models import ONE_OF_EACH_ROLE

T = [3, 5, 7]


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


class TestContract:
    class TestTheNumbersAMapGives:
        @pytest.mark.parametrize(
            ('patch', 'name', 'entry', 'constants', 'coefficients'),
            [
                pytest.param({}, 'need', ('constraint', 'each'), True, False, id='a constant'),
                pytest.param({}, 'eff', ('constraint', 'each'), False, True, id='a coefficient'),
                pytest.param({}, 'price', ('objective', ''), False, True, id='a cost'),
                pytest.param(
                    _each('x >= sum(need, over=t) + eff'), 'need', ('constraint', 'each'), True, False, id='a sum'
                ),
                pytest.param(
                    _each('eff * x + price * x + 2 * x >= need * eff + price'),
                    'eff',
                    ('constraint', 'each'),
                    True,
                    True,
                    id='beside other terms and in both',
                ),
                pytest.param(
                    _each('eff * x / price >= shift(need, along=t, offset=1, edge=0)'),
                    'need',
                    ('constraint', 'each'),
                    True,
                    False,
                    id='shifted',
                ),
            ],
        )
        def test_an_entry_linear_in_a_parameter_has_a_map_of_it(self, patch, name, entry, constants, coefficients):
            """Each of four updates in a row holds what a fresh build does, and the map gives the numbers the parameter is in."""
            maps = _updated(patch, name, *(_over_t(1.0 * i, 3.0, 0.5) for i in range(1, 5)))
            found = maps[entry]
            assert (found.constants is not None, found.coefficients is not None) == (constants, coefficients), (
                'the map gives the numbers the parameter is in, and no other'
            )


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
            assert maps['constraint', 'each'].coefficients is not None, (
                'the map gives a linear coefficient as in any other entry'
            )

        def test_a_parameter_with_gaps_a_value_fills_is_filled_at_every_change(self):
            """What the update passes has a row less than what the build filled, so its values do not stand beside those rows."""
            sparse = [_over_t(1.0 * i, 3.0, 0.5).head(2) for i in range(1, 5)]
            maps = _updated({'parameters': {'need': {'missing': 6}}}, 'need', *sparse)
            assert maps['constraint', 'each'].constants is not None, 'the map reads a filled value as any other'

        def test_a_coefficient_another_term_cancels_comes_back(self):
            """It is gone while the two add up to zero, and what the other adds is there again when they do not."""
            patch = _each('eff * x - price * x + x >= need')
            tables = [_over_t(0.0, 3.0, 5.0), _over_t(0.0, 4.0, 6.0), _over_t(1.0, 1.0, 1.0), _over_t(0.0, 4.0, 3.0)]
            _updated(patch, 'eff', *tables)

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
                    _each('eff * price * x >= need'), ('eff', 'price'), ('constraint', 'each'), False, id='multiplied'
                ),
            ],
        )
        def test_parameters_that_change_together_share_a_map_unless_they_are_multiplied(
            self, patch, names, entry, mapped
        ):
            """Each of them is read as a variable, so a product of two is no map, and one that stops changing asks for a new one."""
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
                        assert known.parameters == tuple(sorted(change)), 'those that changed, and no other'
                    elif len(change) > 1:
                        assert known is None, 'a product of two that change is read again'

        def test_another_parameter_changing_makes_the_map_be_read_again(self):
            """What else adds to a number is part of the map, so a change of `price` drops the map of `eff`."""
            spec = override(ONE_OF_EACH_ROLE, [_each('eff * x + price * x >= need')])
            changes = [('eff', 2.0), ('eff', 3.0), ('price', 5.0), ('eff', 4.0), ('eff', 6.0), ('eff', 7.0)]
            data = dict(DATA)
            with sps.build(spec, data) as model:
                for name, by in changes:
                    data[name] = _over_t(by, 1.0, 2.0)
                    model.update({name: data[name]})
                    with sps.build(spec, data) as fresh:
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
