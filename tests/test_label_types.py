"""A label column in another type than its dimension's labels is refused at load by name, on both lanes (#2220)."""

from __future__ import annotations

import datetime as dt
from typing import TYPE_CHECKING

import polars as pl
import pytest
from mathspec import override, rename

from tests.differential import both_lanes_refuse
from tests.helpers import named_spec
from tests.models import PORTS_YAML, ports_sources

if TYPE_CHECKING:
    from pathlib import Path

#: A load over `g` that `x` meets, patched onto `over_g` or onto `over_t_datetime` with `t` renamed `g`.
LOADED = {'parameters': {'load': {'dims': ['g']}}, 'constraints': {'meet': {'dims': ['g'], 'expression': 'x >= load'}}}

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
                    named_spec('over_g', LOADED),
                    {'g': STAMPS, 'load': pl.DataFrame({'g': INSTANTS, 'value': [1.0, 2.0]})},
                    "^parameter 'load' holds 'g' as Datetime",
                    id='string-labels-given-as-datetimes',
                ),
                pytest.param(
                    override(rename(named_spec('over_t_datetime'), {'t': 'g'}), [LOADED]),
                    {'g': pl.DataFrame({'g': INSTANTS}), 'load': pl.DataFrame({'g': STAMPS, 'value': [1.0, 2.0]})},
                    "^parameter 'load' holds 'g' as String",
                    id='datetime-labels-given-as-strings',
                ),
            ],
        )
        def test_a_label_column_of_another_type_than_its_labels_is_refused_by_name(
            self, spec: Path | dict, sources: dict, refused: str
        ) -> None:
            """The refusal names the source, the column, the type given and the labels' type, where polars used to fail in a join (#2220)."""
            both_lanes_refuse(spec, sources, match=refused)
