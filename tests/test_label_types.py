"""An empty table and an integer column of another width are read in their dimension's label type (#2220).

A label column of another type, refused at load by name on both lanes, is in ``frozen/label_types.yaml``.
"""

from __future__ import annotations

from pathlib import Path

import polars as pl
import pytest

import specsolve as sps
from tests.conftest import raw_of

PORTS = raw_of(Path(__file__).parent / 'frozen' / 'models' / 'label_types_ports.yaml')


def _ports(**replaced: object) -> dict[str, object]:
    return {
        'unit': ['a', 'b'],
        'port': [0, 1],
        'unit.port': pl.DataFrame({'unit': ['a', 'b'], 'port': [0, 1]}),
        'eff': pl.DataFrame({'unit': ['a', 'a', 'b', 'b'], 'port': [0, 1, 0, 1], 'value': 1.0}),
        'delay': pl.DataFrame({'unit': ['a'], 'port': [1], 'value': [1.0]}),
    } | replaced


class TestTheTypeOfALabelColumn:
    @pytest.mark.parametrize(
        'empty',
        [
            pytest.param(
                pl.DataFrame(schema={'unit': pl.String, 'port': pl.String, 'value': pl.Float64}), id='typed-as-strings'
            ),
            pytest.param(
                pl.DataFrame(schema={'unit': pl.String, 'port': pl.Null, 'value': pl.Float64}), id='typed-as-null'
            ),
        ],
    )
    def test_an_empty_table_takes_its_labels_type(self, empty):
        """An empty table holds no label to misread, so its column is read in the labels' type."""
        with sps.build(
            PORTS, _ports(delay=pl.DataFrame(schema={'unit': pl.String, 'port': pl.Int64, 'value': pl.Float64}))
        ) as typed:
            expected = typed.metrics()
        with sps.build(PORTS, _ports(delay=empty)) as model:
            got = model.metrics()
        assert (got.columns, got.rows, got.nonzeros) == (expected.columns, expected.rows, expected.nonzeros), (
            'an empty table of another column type builds the model an empty table of the labels type does'
        )

    def test_an_integer_column_of_another_width_is_read_as_its_labels(self):
        """Int32 beside Int64 labels is the same kind of label, so it builds, as it always has."""
        narrow = pl.DataFrame({'unit': ['a'], 'port': pl.Series([1], dtype=pl.Int32), 'value': [1.0]})
        with sps.build(PORTS, _ports(delay=narrow)) as model:
            assert model.metrics().columns == 4, 'one column per (unit, port)'
