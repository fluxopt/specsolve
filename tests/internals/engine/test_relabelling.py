"""An update to other labels, as many as before, as the next time window of a rolling horizon has: the build is kept, and read at the new labels."""

from __future__ import annotations

import datetime as dt
from typing import Any

import polars as pl
import pytest

import specsolve as sps
from specsolve.errors import DataError
from tests.helpers import named_spec, same_tables


def _over(dim: str, labels: list[Any], values: list[Any]) -> pl.DataFrame:
    return pl.DataFrame({dim: labels, 'value': values})


def _labelled(labels: list[Any], factor: float = 1.0) -> dict[str, Any]:
    return {'d': labels, 'p': _over('d', labels, [4.0 * factor, 5.0 * factor, 6.0 * factor])}


def _hours(day: int, *hours: int) -> list[dt.datetime]:
    return [dt.datetime(2030, 1, day, hour) for hour in hours]


def _built_again(spec: Any, before: dict[str, Any], change: dict[str, Any]) -> set[str]:
    """The entries that an update from *before* by *change* builds or gives new numbers, its tables and its answers checked against a fresh build's."""
    with sps.build(spec, before) as model, sps.build(spec, before | change) as fresh:
        model.solve()
        since = model.timings().height
        model.update(change)
        laps = model.timings().slice(since).filter(phase='build')
        same_tables(model._built.tables, fresh._built.tables)
        got, want = model.solve(), fresh.solve()
        for name in fresh._built.variables:
            assert got.primal(name).equals(want.primal(name)), f'{name} is read at the new labels'
        for name in fresh._built.constraints:
            assert got.dual(name).equals(want.dual(name)), f'{name} is read at the new labels'
        entries = {*fresh._built.variables, *fresh._built.constraints}
        return entries & {*laps.filter(pl.col('step') != 'kept').get_column('entry')}


class TestContract:
    class TestLabelsReadByTheirPlace:
        @pytest.mark.parametrize(
            ('dtype', 'was', 'now'),
            [
                pytest.param('int', [0, 1, 2], [3, 4, 5], id='the next integers'),
                pytest.param('int', [0, 1, 2], [2, 3, 4], id='integers that overlap'),
                pytest.param('int', [0, 1, 2], [3, 5, 9], id='integers at other distances'),
                pytest.param('int', [0, 1, 2], [2, 0, 1], id='the same in another order'),
                pytest.param('datetime', _hours(1, 0, 1, 2), _hours(2, 0, 1, 2), id='the next day'),
                pytest.param('datetime', _hours(1, 0, 1, 2), _hours(2, 0, 6, 7), id='hours at other distances'),
                pytest.param('str', ['a', 'b', 'c'], ['b', 'c', 'd'], id='names'),
            ],
        )
        def test_only_new_numbers_are_read(self, dtype, was, now):
            """A variable stands where it stood, and answers at the new labels."""
            again = _built_again(named_spec(f'api_labels_{dtype}'), _labelled(was), _labelled(now, 1.5))
            assert again == {'c'}, 'only `p` is new'

        def test_a_mask_at_the_places_it_had_moves_nothing_else(self):
            """The variable under the mask is placed again, and what reads it is kept."""
            on = {'parameters': {'on': {'dims': ['d'], 'missing': 'absent'}}, 'variables': {'x': {'where': 'on'}}}
            spec = named_spec(
                'api_labels_int', on | {'constraints': {'all': {'dims': [], 'expression': 'sum(x) >= 11'}}}
            )

            def given(labels: list[int]) -> dict[str, Any]:
                return _labelled(labels) | {'on': _over('d', labels[::2], [1.0, 1.0])}

            assert _built_again(spec, given([0, 1, 2]), given([3, 4, 5])) == {'x', 'c'}, 'the sum is kept'

        def test_a_row_built_again_finds_a_kept_variable_at_the_new_ones(self):
            """A variable placed by position is kept, and a row whose own mask is new still knows where it is absent."""
            spec = named_spec(
                'api_labels_int',
                {
                    'dimensions': {'d': {'ordered': True}},
                    'parameters': {'on': {'dims': ['d'], 'missing': 'absent'}},
                    'variables': {'x': {'where': 'position(d) > 0'}},
                    'constraints': {'c': {'where': 'on'}},
                },
            )

            def given(labels: list[int]) -> dict[str, Any]:
                return _labelled(labels) | {'on': _over('d', labels[:2], [1.0, 1.0])}

            assert _built_again(spec, given([0, 1, 2]), given([3, 4, 5])) == {'c'}, 'x stands where it stood'

        def test_cases_keep_the_places_they_claim(self):
            """A row that reads a variable with cases is read at the new labels."""
            spec = named_spec('cases_moved')

            def given(labels: list[int]) -> dict[str, Any]:
                return {
                    't': labels,
                    'cost': _over('t', labels, [1.0, 2.0, 4.0]),
                    'flag': _over('t', labels[1:2], [1.0]),
                }

            assert _built_again(spec, given([0, 1, 2]), given([3, 4, 5])) <= {'c'}, 'the variable is kept'

        def test_a_dimension_with_members_follows_them(self):
            """The tuples hold the new labels of a member, and are read by place too."""

            def given(first: int) -> dict[str, Any]:
                units = pl.DataFrame({'plant': ['a', 'a', 'b'], 'period': [first, first + 1, first + 1]})
                cap = units.with_columns(value=pl.Series([1.0, 2.0, 3.0]))
                return {'period': [first, first + 1], 'plant': ['a', 'b'], 'unit': units, 'cap': cap}

            again = _built_again(named_spec('dimension_tables_units'), given(0), given(2))
            assert again <= {'capped'}, 'the variable is kept, and its row has new numbers at most'

        def test_an_alias_and_a_window_over_it_follow_the_dimension(self):
            """A dimension read under two names moves under both."""

            def given(first: int) -> dict[str, Any]:
                labels = [first, first + 1, first + 2]
                cover = pl.DataFrame({'start': [first, first, first + 1], 'snapshot': [first, first + 1, first + 2]})
                return {'snapshot': labels, 'cover': cover, 'cost': _over('snapshot', labels, [1.0, 2.0, 4.0])}

            assert not _built_again(named_spec('dimension_tables_two_roles'), given(0), given(3)), 'every entry is kept'

        @pytest.mark.parametrize(
            ('dtype', 'was', 'now'),
            [
                pytest.param(
                    'str', ['a', 'b', 'c'], pl.Series(['b', 'c', 'd'], dtype=pl.Categorical), id='categorical'
                ),
                pytest.param('int', [0, 1, 2], pl.Series([3, 4, 5], dtype=pl.Int32), id='narrower integers'),
                pytest.param('int', [0, 1, 2], pl.Series([3, 5, 9], dtype=pl.UInt8), id='unsigned and apart'),
            ],
        )
        def test_labels_of_another_type_are_the_labels_they_say(self, dtype, was, now):
            """The numbers may still come over labels of the type before."""
            given = _labelled(now.to_list(), 1.5)
            assert _built_again(named_spec(f'api_labels_{dtype}'), _labelled(was), given | {'d': now}) <= {'c'}, (
                'x is kept'
            )

        @pytest.mark.parametrize('passed', [False, True], ids=['left as it was', 'passed again'])
        def test_a_filled_parameter_at_the_labels_before_is_refused_as_a_fresh_build_refuses_it(self, passed):
            """The rows it had were taken as checked, so one at a label the window left was dropped without a word (#2507)."""
            spec = named_spec('api_labels_int', {'parameters': {'p': {'missing': 5}}})
            before = {'d': [0, 1, 2], 'p': _over('d', [0, 1], [4.0, 5.0])}
            change = {'d': [1, 2, 3]} | ({'p': _over('d', [0, 1], [4.0, 5.0])} if passed else {})
            with pytest.raises(DataError) as fresh:
                sps.build(spec, before | change)
            with sps.build(spec, before) as model, pytest.raises(DataError) as updated:
                model.update(change)
            assert str(updated.value) == str(fresh.value), 'an update refuses it in the words of a fresh build'

    class TestLabelsAConditionCompares:
        def test_a_label_read_through_a_member_is_compared_at_the_new_ones(self):
            """A row on the period of a unit stands at other units once the periods move."""
            spec = named_spec('dimension_tables_units', {'constraints': {'capped': {'where': 'unit[period] > 2'}}})

            def given(first: int) -> dict[str, Any]:
                units = pl.DataFrame({'plant': ['a', 'a', 'b'], 'period': [first, first + 1, first + 1]})
                cap = units.with_columns(value=pl.Series([1.0, 2.0, 3.0]))
                return {'period': [first, first + 1], 'plant': ['a', 'b'], 'unit': units, 'cap': cap}

            assert 'capped' in _built_again(spec, given(0), given(2)), 'no unit was above 2, and now two are'

        def test_a_missing_row_reads_the_kind_it_now_has(self):
            """Two kinds that swap places swap what a missing row reads."""
            spec = named_spec('missing_over_the_members')

            def given(kinds: list[str]) -> dict[str, Any]:
                at = pl.DataFrame({'bus': ['n', 's'], 'generator': ['g', 'g']})
                return {
                    'generator': ['g'],
                    'bus': ['n', 's'],
                    'kind': kinds,
                    'connection': at,
                    'connection.kind': at.with_columns(kind=pl.Series(kinds)),
                }

            cap = pl.DataFrame(
                {'bus': [], 'generator': [], 'value': []},
                schema={'bus': pl.String, 'generator': pl.String, 'value': pl.Float64},
            )
            _built_again(spec, given(['main', 'spare']) | {'cap': cap}, given(['spare', 'main']))

        @pytest.mark.parametrize('where', ['d > 3', 'late > 3'], ids=['the dimension', 'its alias'])
        def test_the_condition_is_read_at_the_new_ones(self, where):
            """A label a condition states stands at another place once the window moves, whichever name reads it."""
            dim = where.split()[0]
            spec = named_spec(
                'api_labels_int',
                {
                    'dimensions': {'late': {'alias': 'd'}},
                    'variables': {'y': {'dims': [dim], 'where': where, 'bounds': {'lower': 1}}},
                },
            )
            before, after = (_labelled(labels) for labels in ([0, 1, 5], [3, 4, 5]))
            assert 'y' in _built_again(spec, before, after), 'more of the labels are above the one compared'
