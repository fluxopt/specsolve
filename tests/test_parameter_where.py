"""A parameter's `where:` limits its coordinates: rows are dropped where it is false, and `missing:` applies where it is true.

mathspec's reference: where the condition is false, the parameter is absent and a tool drops its rows of data there.
"""

from __future__ import annotations

import polars as pl
import pytest

import specsolve as sps
from specsolve.errors import DataError

G = pl.Series('g', ['a', 'b', 'c'])
ON = pl.DataFrame({'g': ['a', 'b', 'c'], 'value': [True, False, True]})


def spec(**cap: object) -> dict:
    """`x <= cap` at each generator, `cap` limited to where `on` holds."""
    return {
        'dimensions': {'g': {}},
        'parameters': {'on': {'dims': ['g'], 'dtype': 'bool'}, 'cap': {'dims': ['g'], 'where': 'on', **cap}},
        'variables': {'x': {'dims': ['g'], 'bounds': {'lower': 0, 'upper': 100}}},
        'constraints': {'limit': {'dims': ['g'], 'expression': 'x <= cap'}},
        'objective': {'sense': 'maximize', 'expression': 'sum(x)'},
    }


def rows_of(declared: dict, cap: pl.DataFrame) -> dict[str, float]:
    """The right-hand side of each row of `limit`, by generator."""
    with sps.build(declared, {'g': G, 'on': ON, 'cap': cap}) as model:
        found = {}
        for g in G:
            try:
                found[g] = model.row('limit', g=g).rhs
            except sps.errors.SpecsolveError:
                continue
        return found


def test_a_missing_row_where_the_condition_is_false_is_not_refused():
    """The refusal of a missing row read the whole product, so a parameter limited by `where:` needed a row it never has."""
    cap = pl.DataFrame({'g': ['a', 'c'], 'value': [5.0, 7.0]})
    assert rows_of(spec(), cap) == {'a': 5.0, 'c': 7.0}, 'b has no row, as on is false there'


def test_a_row_where_the_condition_is_false_is_dropped():
    """The row at b was read as data, so `limit` had a row the condition rules out."""
    cap = pl.DataFrame({'g': ['a', 'b', 'c'], 'value': [5.0, 6.0, 7.0]})
    assert rows_of(spec(), cap) == {'a': 5.0, 'c': 7.0}, "b's row is dropped, as on is false there"


def test_a_missing_row_where_the_condition_is_true_is_still_refused():
    cap = pl.DataFrame({'g': ['a'], 'value': [5.0]})
    with pytest.raises(DataError, match=r"parameter 'cap' has no row at g=c"):
        rows_of(spec(), cap)


@pytest.mark.parametrize(
    ('missing', 'expected'),
    [
        pytest.param(3.0, {'a': 5.0, 'c': 3.0}, id='a-value-fills-only-where-it-holds'),
        pytest.param('absent', {'a': 5.0}, id='absent-is-absent-where-it-holds-too'),
    ],
)
def test_missing_applies_only_where_the_condition_holds(missing, expected):
    """A missing value filled every coordinate, so b read 3 where the condition makes cap absent."""
    cap = pl.DataFrame({'g': ['a'], 'value': [5.0]})
    assert rows_of(spec(missing=missing), cap) == expected, 'the condition rules b out whatever missing says'


def test_a_bare_name_tests_the_rows_the_data_gave_where_a_missing_value_fills_the_rest():
    """The value written in for a missing row made a bare name true there, so `where: cap` admitted every generator."""
    declared = spec(missing=3.0)
    declared['constraints']['limit']['where'] = 'cap'
    cap = pl.DataFrame({'g': ['a'], 'value': [5.0]})
    assert rows_of(declared, cap) == {'a': 5.0}, 'only a has a row of cap, so only a has a row of limit'
