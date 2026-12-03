"""A dense parameter table is held to one row per coordinate and real labels, on the path a large table takes.

PyPSA hands its spec millions of dense rows, checked by position in the product of their dimensions' labels.
"""

from __future__ import annotations

import polars as pl
import pytest

import specsolve as sps
from tests.models import (
    DENSE_SOURCES_SPEC,
    dense_sources_dense,
    dense_sources_sources,
)


class TestADenseParameterTable:
    def test_a_dense_table_with_one_row_per_coordinate_builds(self):
        with sps.build(DENSE_SOURCES_SPEC, dense_sources_sources(dense_sources_dense())) as model:
            assert model.metrics().columns == 60_000, 'one column per row of `cap`'

    @pytest.mark.parametrize(
        ('cap', 'refusal'),
        [
            pytest.param(
                pl.concat([dense_sources_dense(), dense_sources_dense().tail(1)]),
                'more than one row for a coordinate',
                id='a-row-twice',
            ),
            pytest.param(
                dense_sources_dense().with_columns(
                    g=pl.when(pl.int_range(pl.len()) == 7).then(pl.lit('gx')).otherwise('g')
                ),
                "dimension 'g' that are not labels of it: 'gx'",
                id='a-label-outside-its-dimension',
            ),
            pytest.param(
                dense_sources_dense().with_columns(t=pl.when(pl.int_range(pl.len()) == 7).then(999).otherwise('t')),
                "dimension 't' that are not labels of it: 999",
                id='a-label-outside-an-integer-dimension',
            ),
            pytest.param(
                pl.concat([dense_sources_dense(), dense_sources_dense().tail(1)]).with_columns(
                    pl.col('t').cast(pl.Int32)
                ),
                'more than one row for a coordinate',
                id='a-row-twice-under-a-column-of-another-dtype',
            ),
        ],
    )
    def test_a_dense_table_is_refused_as_a_small_one_is(self, cap, refusal):
        with pytest.raises(sps.errors.DataError, match=refusal):
            sps.build(DENSE_SOURCES_SPEC, dense_sources_sources(cap))
