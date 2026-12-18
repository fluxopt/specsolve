"""A label column in another type than its dimension's labels is refused at load by name, on both lanes (#2220)."""

from __future__ import annotations

import datetime as dt
from typing import TYPE_CHECKING

import polars as pl
import pytest

from tests.differential import both_lanes_refuse
from tests.helpers import override, spec_mapping
from tests.models import PORTS_YAML, ports_sources

if TYPE_CHECKING:
    from pathlib import Path

#: A load over snapshots, met by one variable at each.
SNAPSHOTS = spec_mapping("""
dimensions:
  snapshot: {dtype: str}
parameters:
  load: {dims: [snapshot]}
variables:
  p: {dims: [snapshot], bounds: {lower: 0}}
constraints:
  meet: {dims: [snapshot], expression: p >= load}
objective: {sense: minimize, expression: sum(p)}
""")

STAMPS = ['2013-05-01 00:00:00', '2013-05-01 03:00:00']
INSTANTS = [dt.datetime(2013, 5, 1, 0), dt.datetime(2013, 5, 1, 3)]


class TestContract:
    class TestALabelColumnOfAnotherType:
        @pytest.mark.parametrize(
            ('spec', 'sources', 'refused'),
            [
                pytest.param(
                    PORTS_YAML,
                    ports_sources(delay=pl.DataFrame({'unit': ['a'], 'port': ['1'], 'value': [1.0]})),
                    "^parameter 'delay' holds 'port' as String",
                    id='an-int-dimension-given-as-strings-in-a-parameter',
                ),
                pytest.param(
                    PORTS_YAML,
                    ports_sources(**{'unit.port': pl.DataFrame({'unit': ['a', 'b'], 'port': ['0', '1']})}),
                    "^mapping 'unit.port' holds 'port' as String",
                    id='an-int-dimension-given-as-strings-in-a-mapping',
                ),
                pytest.param(
                    SNAPSHOTS,
                    {'snapshot': STAMPS, 'load': pl.DataFrame({'snapshot': INSTANTS, 'value': [1.0, 2.0]})},
                    "^parameter 'load' holds 'snapshot' as Datetime",
                    id='string-labels-given-as-datetimes',
                ),
                pytest.param(
                    override(SNAPSHOTS, dimensions={'snapshot': {'dtype': 'datetime'}}),
                    {
                        'snapshot': pl.DataFrame({'snapshot': INSTANTS}),
                        'load': pl.DataFrame({'snapshot': STAMPS, 'value': [1.0, 2.0]}),
                    },
                    "^parameter 'load' holds 'snapshot' as String",
                    id='datetime-labels-given-as-strings',
                ),
            ],
        )
        def test_a_label_column_of_another_type_than_its_labels_is_refused_by_name(
            self, spec: Path | dict, sources: dict, refused: str
        ) -> None:
            """The refusal names the source, the column, the type given and the labels' type, where polars used to fail in a join (#2220)."""
            both_lanes_refuse(spec, sources, match=refused)
