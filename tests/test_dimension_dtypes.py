"""A dimension's labels are of the type its dtype declares, str unless declared, or refused at load on both lanes."""

from __future__ import annotations

import datetime as dt

import polars as pl
import pytest

from tests.differential import both_lanes_refuse
from tests.helpers import override, spec_mapping

#: One dimension of declared dtype, its labels bounding one variable each.
ONE_DIMENSION = spec_mapping("""
dimensions:
  d: {dtype: int}
parameters:
  cap: {dims: [d]}
variables:
  x: {dims: [d], bounds: {lower: 0, upper: cap}}
objective: {sense: maximize, expression: sum(x)}
""")

DAYS = [dt.date(2030, 1, 1), dt.date(2030, 1, 2)]
MIDNIGHTS = [dt.datetime(2030, 1, 1), dt.datetime(2030, 1, 2)]


class TestContract:
    class TestALabelOfAnotherTypeThanItsDtype:
        @pytest.mark.parametrize(
            ('declared', 'labels', 'given', 'dtype'),
            [
                pytest.param({'dtype': 'int'}, ['1', '2'], 'String', 'int', id='int-given-strings'),
                pytest.param({}, [1, 2], 'Int64', 'str', id='str-by-default-given-integers'),
                pytest.param({'dtype': 'str'}, MIDNIGHTS, 'Datetime', 'str', id='str-given-datetimes'),
                pytest.param(
                    {'dtype': 'datetime'},
                    ['2030-01-01', '2030-01-02'],
                    'String',
                    'datetime',
                    id='datetime-given-strings',
                ),
                pytest.param({'dtype': 'float'}, [1, 2], 'Int64', 'float', id='float-given-integers'),
                pytest.param({'dtype': 'str'}, DAYS, 'Date,', 'str', id='str-given-dates'),
            ],
        )
        def test_labels_of_another_type_than_the_declared_dtype_are_refused(
            self, declared: dict, labels: list, given: str, dtype: str
        ) -> None:
            """The refusal names the dimension, the type given and the type declared, str where the spec declares none."""
            sources = {'d': pl.DataFrame({'d': labels}), 'cap': pl.DataFrame({'d': labels, 'value': [1.0, 2.0]})}
            sentence = both_lanes_refuse(
                override(ONE_DIMENSION, **{'dimensions.d': declared}),
                sources,
                match=f"^the labels of dimension 'd' are {given}",
            )
            assert 'declares' in sentence, 'the refusal says what the spec declares'
            assert f'dtype: {dtype}' in sentence, 'and names the declared dtype'
