"""The widths, encodings and units a declared `dtype` holds, and a `str` label read as a plain string everywhere.

Labels of another type than the declared `dtype`, refused on both lanes, are in ``frozen/dimension_dtypes.yaml``.
"""

from __future__ import annotations

import datetime as dt

import polars as pl
import pytest

import specsolve as sps
from specsolve._answer import OUTPUTS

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
        """No label is given, so an empty table, even one polars typed `Null`, reads as the declared type."""
        spec = _spec('int') | {'parameters': {'cap': {'dims': ['d'], 'missing': 'absent'}}}
        sources = {'d': pl.DataFrame({'d': []}), 'cap': pl.DataFrame(schema={'d': pl.Int64, 'value': pl.Float64})}
        tables = sps.tidy(spec, sources)
        assert tables['d'].schema['d'] == pl.Int64, 'the empty labels are read as the declared int'


class TestWhatAParameterDtypeTakes:
    """A value column is one of the types its parameter's `dtype` names, an integer serving a `float` the one widening."""

    @pytest.mark.parametrize(
        ('dtype', 'values'),
        [
            pytest.param('float', pl.Series([1, 2], dtype=pl.UInt64), id='an-unsigned-integer-under-float'),
            pytest.param('int', pl.Series([1, 2], dtype=pl.Int8), id='a-narrow-integer-under-int'),
        ],
    )
    def test_a_value_column_the_declared_dtype_names_builds(self, dtype, values):
        """Any width the dtype names builds."""
        spec = _spec('str') | {'parameters': {'cap': {'dims': ['d'], 'dtype': dtype}}}
        with sps.build(spec, {'d': ['a', 'b'], 'cap': pl.DataFrame({'d': ['a', 'b'], 'value': values})}) as model:
            assert model.metrics().columns == 2, 'one column per label'

    @pytest.mark.parametrize(
        ('dtype', 'values'),
        [
            pytest.param('float', pl.Series([1, 2], dtype=pl.Int128), id='a-128-bit-integer-under-float'),
            pytest.param('int', pl.Series([1, 2], dtype=pl.Int128), id='a-128-bit-integer-under-int'),
            pytest.param('float', pl.Series([dt.datetime(2030, 1, 1)] * 2), id='datetimes-under-float'),
        ],
    )
    def test_a_value_column_the_declared_dtype_does_not_name_is_refused(self, dtype, values):
        """A 128-bit integer or a datetime is no parameter dtype, so the refusal suggests none."""
        spec = _spec('str') | {'parameters': {'cap': {'dims': ['d'], 'dtype': dtype}}}
        sources = {'d': ['a', 'b'], 'cap': pl.DataFrame({'d': ['a', 'b'], 'value': values})}
        with pytest.raises(sps.errors.DataError, match=f"is declared '{dtype}'") as refused:
            sps.build(spec, sources)
        assert 'dtype: datetime' not in str(refused.value), 'a parameter cannot declare datetime'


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
        """A `Categorical` or an `Enum` encodes strings, and the labels are the strings, in row order (#2255)."""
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
        """A `str` dimension's labels are `String`; a parameter's column and labels of another `dtype` stay as given."""
        tables = sps.tidy(_spec(dtype), _sources(labels))
        assert tables['d'].schema['d'] == held, f'the labels of a `{dtype or "str"}` dimension'
        assert tables['cap'].schema['d'] == column, 'the column of a parameter over it'

    @pytest.mark.parametrize('read', READERS)
    @pytest.mark.parametrize('labels', ENCODED)
    def test_every_table_a_result_returns_names_a_str_label_as_a_string(self, labels, read):
        """A `str` label leaves as a `String`, never in the encoding a source arrived in or a build holds it in."""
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
        """Labels in a polars string encoding read as the same strings where a `where` joins them to a parameter."""
        spec = _spec('str') | {
            'parameters': {'cap': {'dims': ['d']}, 'on': {'dims': ['d'], 'dtype': 'bool'}},
            'variables': {'x': {'dims': ['d'], 'where': 'on', 'bounds': {'lower': 0, 'upper': 'cap'}}},
        }

        def solved(series: pl.Series) -> float:
            sources = _sources(series) | {'on': pl.DataFrame({'d': series, 'value': [True, False]})}
            return sps.solve(spec, sources).objective

        assert solved(labels) == solved(labels.cast(pl.String)) == 1.0, 'only `a` is on, and its cap is 1'
