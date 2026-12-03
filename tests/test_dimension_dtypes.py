"""A dimension's labels are of the type its `dtype` declares, `str` unless declared, or refused at load.

The declared `dtype` is the type of a label. Labels of another type used to be
taken as they came, so a spec could declare one type and its data supply
another, and only a later comparison noticed. Two conversions are made:
string labels in any encoding read as `String`, and a date under
`dtype: datetime` reads as the microsecond its day starts on.
"""

from __future__ import annotations

import datetime as dt

import polars as pl
import pytest

import specsolve as sps
from specsolve._answer.outputs import OUTPUTS
from tests.differential import both_lanes_refuse

DAYS = [dt.date(2030, 1, 1), dt.date(2030, 1, 2)]
ENUM = pl.Enum(['a', 'b'])


def _spec(dtype: str | None) -> dict[str, object]:
    return {
        'dimensions': {'d': {} if dtype is None else {'dtype': dtype}},
        'parameters': {'cap': {'dims': ['d']}},
        'variables': {'x': {'dims': ['d'], 'bounds': {'lower': 0, 'upper': 'cap'}}},
        'objective': {'sense': 'maximize', 'expression': 'sum(x)'},
    }


def _sources(labels: pl.Series) -> dict[str, object]:
    return {'d': pl.DataFrame({'d': labels}), 'cap': pl.DataFrame({'d': labels, 'value': [1.0, 2.0]})}


MICROSECONDS = pl.Datetime('us')


#: Every way a table with a label column leaves a result.
READERS = [
    pytest.param(lambda result: result.primal('x'), id='primal'),
    pytest.param(lambda result: result.dual('c'), id='dual'),
    pytest.param(lambda result: result.reduced_cost('x'), id='reduced_cost'),
    pytest.param(lambda result: result.activity('c'), id='activity'),
    pytest.param(lambda result: result.slack('c'), id='slack'),
    pytest.param(lambda result: result.variable_basis('x'), id='variable_basis'),
    pytest.param(lambda result: result.constraint_basis('c'), id='constraint_basis'),
    pytest.param(lambda result: result.evaluate('doubled'), id='a-named-expression'),
    pytest.param(lambda result: result.evaluate('3 * x'), id='an-expression-the-spec-does-not-name'),
]

#: String labels in an encoding of the caller's.
ENCODED = [
    pytest.param(pl.Series(['a', 'b'], dtype=pl.Categorical), id='a-categorical'),
    pytest.param(pl.Series(['a', 'b'], dtype=ENUM), id='an-enum'),
]

READ_SPEC = _spec(None) | {
    'constraints': {'c': {'dims': ['d'], 'expression': 'x <= cap'}},
    'expressions': {'doubled': {'dims': ['d'], 'expression': '2 * x'}},
}


class TestWhatADeclaredDtypeTakes:
    @pytest.mark.parametrize(
        ('dtype', 'labels', 'given'),
        [
            pytest.param('int', pl.Series(['1', '2']), 'String', id='int-given-strings'),
            pytest.param(None, pl.Series([1, 2]), 'Int64', id='str-by-default-given-integers'),
            pytest.param(
                'str',
                pl.Series([dt.datetime(2030, 1, 1), dt.datetime(2030, 1, 2)]),
                'Datetime',
                id='str-given-datetimes',
            ),
            pytest.param('datetime', pl.Series(['2030-01-01', '2030-01-02']), 'String', id='datetime-given-strings'),
            pytest.param('float', pl.Series([1, 2]), 'Int64', id='float-given-integers'),
            pytest.param('str', pl.Series(DAYS), 'Date', id='str-given-dates'),
        ],
    )
    def test_labels_of_another_type_than_the_declared_dtype_are_refused(self, dtype, labels, given):
        """The refusal names the dimension, the type given and the type declared, on both lanes."""
        sentence = both_lanes_refuse(_spec(dtype), _sources(labels), match='declares')
        assert sentence.startswith(f"the labels of dimension 'd' are {given}"), (
            'it names the dimension and the type given'
        )
        assert f'dtype: {dtype or "str"}' in sentence, 'and the dtype the spec declares, `str` where it declares none'

    @pytest.mark.parametrize(
        ('dtype', 'labels'),
        [
            pytest.param('datetime', pl.Series(DAYS), id='dates-under-datetime'),
            pytest.param('int', pl.Series([1, 2], dtype=pl.Int32), id='a-narrower-integer'),
            pytest.param('str', pl.Series(['a', 'b'], dtype=pl.Categorical), id='categorical-strings'),
            pytest.param('str', pl.Series(['a', 'b'], dtype=pl.Enum(['a', 'b'])), id='enum-strings'),
            pytest.param(
                'datetime',
                pl.Series([dt.datetime(2030, 1, 1), dt.datetime(2030, 1, 2)]).dt.cast_time_unit('ns'),
                id='datetimes-in-nanoseconds',
            ),
        ],
    )
    def test_labels_the_declared_dtype_holds_build(self, dtype, labels):
        """Within a dtype any width, encoding or unit builds; a date under `datetime` is its day's first microsecond."""
        with sps.build(_spec(dtype), _sources(labels)) as model:
            assert model.metrics().columns == 2, 'one column per label'

    def test_an_empty_labels_table_takes_the_declared_dtype(self):
        """No label is held, so an empty table, even one polars typed `Null`, reads as the declared type."""
        spec = _spec('int') | {'parameters': {'cap': {'dims': ['d'], 'missing': 'absent'}}}
        sources = {'d': pl.DataFrame({'d': []}), 'cap': pl.DataFrame(schema={'d': pl.Int64, 'value': pl.Float64})}
        tables = sps.tidy(spec, sources)
        assert tables['d'].schema['d'] == pl.Int64, 'the empty labels are read as the declared int'


class TestStringLabels:
    """A `str` label is a plain string wherever it is read, whatever encoding it arrived in."""

    @pytest.mark.parametrize(
        'encoding',
        [
            pytest.param(pl.Categorical, id='categorical'),
            pytest.param(pl.Enum(['a', 'b', 'c']), id='an-enum-in-another-order-with-a-category-to-spare'),
        ],
    )
    def test_string_labels_with_a_dictionary_of_their_own_are_read_as_plain_strings(self, encoding):
        """A `Categorical` or an `Enum` is an encoding of strings, and the labels are the strings, in the order of their rows.

        The labels were held in the dictionary they arrived in. `Categorical` labels left a result as `Categorical`,
        which a caller's `String` column does not join, and `Enum` labels failed the build with a polars error (#2255).
        """
        labels = pl.Series('d', ['b', 'a'], dtype=encoding)
        cap = pl.DataFrame({'d': ['a', 'b'], 'value': [1.0, 2.0]})
        with sps.solve(_spec(None), {'d': labels, 'cap': cap}) as result:
            primal = result.primal('x')
        assert primal.schema['d'] == pl.String, 'what leaves is what a caller can join against'
        assert primal.rows() == [('b', 2.0), ('a', 1.0)], 'each label in the order of its row, at its own cap'

    @pytest.mark.parametrize(
        ('dtype', 'labels', 'held', 'column'),
        [
            pytest.param(
                None, pl.Series(['a', 'b'], dtype=pl.Categorical), pl.String, pl.Categorical, id='a-categorical'
            ),
            pytest.param(None, pl.Series(['a', 'b'], dtype=ENUM), pl.String, ENUM, id='an-enum'),
            pytest.param('int', pl.Series([1, 2], dtype=pl.Int8), pl.Int8, pl.Int8, id='a-narrower-integer'),
            pytest.param(
                'float', pl.Series([0.5, 1.5], dtype=pl.Float32), pl.Float32, pl.Float32, id='a-narrower-float'
            ),
            pytest.param('datetime', pl.Series(DAYS), MICROSECONDS, MICROSECONDS, id='dates'),
        ],
    )
    def test_the_tidy_returns_string_labels_as_strings_and_any_other_column_as_it_arrived(
        self, dtype, labels, held, column
    ):
        """The labels of a `str` dimension are `String` whatever encoding they arrived in.

        A column of a parameter over the dimension stays the caller's, and so do labels of another
        `dtype` in the width they arrived in. A datetime is read in microseconds on both sides.
        """
        tables = sps.tidy(_spec(dtype), _sources(labels))
        assert tables['d'].schema['d'] == held, f'the labels of a `{dtype or "str"}` dimension'
        assert tables['cap'].schema['d'] == column, 'the column of a parameter over it'

    @pytest.mark.parametrize('read', READERS)
    @pytest.mark.parametrize('labels', ENCODED)
    def test_every_table_a_result_returns_names_a_str_label_as_a_string(self, labels, read):
        """A `str` label leaves as a `String`, never in the encoding a source arrived in or the one a build holds it in."""
        with sps.solve(READ_SPEC, _sources(labels), outputs=OUTPUTS) as result:
            assert read(result).schema['d'] == pl.String

    @pytest.mark.parametrize('labels', ENCODED)
    def test_an_archived_answer_names_a_str_label_as_a_string(self, tmp_path, labels):
        """An archive holds the tidy tables and the answer, and a `str` label comes back from both as a `String`."""
        sps.solve(READ_SPEC, _sources(labels), archive=tmp_path / 'a').close()
        with sps.read_archive(tmp_path / 'a') as result:
            assert result.primal('x').schema['d'] == pl.String, 'the answer'
        assert sps.read_inputs(tmp_path / 'a').sources['d'].collect_schema()['d'] == pl.String, (
            'the labels it was solved from'
        )

    @pytest.mark.parametrize(
        'labels',
        [
            pytest.param(pl.Series(['a', 'b'], dtype=pl.Categorical), id='categorical'),
            pytest.param(pl.Series(['a', 'b'], dtype=pl.Enum(['b', 'a'])), id='enum'),
        ],
    )
    def test_encoded_string_labels_build_under_a_where_as_plain_strings_do(self, labels):
        """Labels in a polars string encoding read as the same strings, where a `where` joins them to a parameter.

        A `str` dimension whose labels arrived `Categorical` or `Enum` was held in
        that encoding, while a parameter's label column was read as plain strings,
        so the join behind the `where` was refused by polars: `cat on left does not
        match str on right`.
        """
        spec = _spec('str') | {
            'parameters': {'cap': {'dims': ['d']}, 'on': {'dims': ['d'], 'dtype': 'bool'}},
            'variables': {'x': {'dims': ['d'], 'where': 'on', 'bounds': {'lower': 0, 'upper': 'cap'}}},
        }

        def solved(series: pl.Series) -> float:
            sources = _sources(series) | {'on': pl.DataFrame({'d': series, 'value': [True, False]})}
            return sps.solve(spec, sources).objective

        assert solved(labels) == solved(labels.cast(pl.String)) == 1.0, 'only `a` is on, and its cap is 1'
