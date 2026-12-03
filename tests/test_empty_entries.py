"""An entry that holds nothing, as most of PyPSA's do on any one network, is not queried and changes no model."""

from __future__ import annotations

from typing import TYPE_CHECKING

import polars as pl
import pytest

import specsolve as sps
from tests.models import (
    EMPTY_ENTRIES_EVERYWHERE_PARAMETERS,
    EMPTY_ENTRIES_EVERYWHERE_SOURCES,
    EMPTY_ENTRIES_SOURCES,
    EMPTY_ENTRIES_SPEC,
    EMPTY_ENTRIES_TABLED_SOURCES,
    EMPTY_ENTRIES_TABLED_SPEC,
)

if TYPE_CHECKING:
    from pathlib import Path


#: `e` with labels and `size` over them, so `y`, `over_nothing` and `sized` hold rows.
GROWN = {'e': ['p', 'q'], 'size': pl.DataFrame({'e': ['p', 'q'], 'value': [0.5, 0.25]})}


class TestAnEntryThatHoldsNoRow:
    """An entry that holds nothing is not queried, and the model is the one without it."""

    def test_a_model_with_entries_that_hold_no_row_is_the_model_without_them(self, tmp_path: Path):
        without = {
            **EMPTY_ENTRIES_SPEC,
            'constraints': {'live': EMPTY_ENTRIES_SPEC['constraints']['live']},
            'assumptions': {},
        }
        sps.write(EMPTY_ENTRIES_SPEC, EMPTY_ENTRIES_SOURCES, tmp_path / 'with.lp')
        sps.write(without, EMPTY_ENTRIES_SOURCES, tmp_path / 'without.lp')
        assert (tmp_path / 'with.lp').read_text() == (tmp_path / 'without.lp').read_text(), (
            'an entry without a row changed the written model'
        )
        assert sps.solve(EMPTY_ENTRIES_SPEC, EMPTY_ENTRIES_SOURCES).objective == pytest.approx(2.0), (
            'each x is capped at 1 by `live` alone'
        )

    @pytest.mark.parametrize(
        ('first', 'then'),
        [
            pytest.param(EMPTY_ENTRIES_SOURCES, EMPTY_ENTRIES_SOURCES | GROWN, id='a-dimension-gains-labels'),
            pytest.param(EMPTY_ENTRIES_SOURCES | GROWN, EMPTY_ENTRIES_SOURCES, id='a-dimension-loses-its-labels'),
            pytest.param(
                EMPTY_ENTRIES_SOURCES,
                EMPTY_ENTRIES_SOURCES | {'cap': pl.DataFrame({'g': ['a', 'b'], 'value': [200.0, 3.0]})},
                id='a-where-gains-a-row',
            ),
        ],
    )
    def test_an_update_across_what_holds_no_row_is_the_model_a_fresh_build_gives(self, tmp_path: Path, first, then):
        """A skip is decided on the data a build reads, so `update` decides it again, even where only numbers moved."""
        with sps.build(EMPTY_ENTRIES_SPEC, first) as model:
            model.update(then)
            model.write(tmp_path / 'updated.lp')
        sps.write(EMPTY_ENTRIES_SPEC, then, tmp_path / 'fresh.lp')
        assert (tmp_path / 'updated.lp').read_text() == (tmp_path / 'fresh.lp').read_text(), (
            'the update kept a skip that its new data undoes'
        )


class TestAWhereTheDataSettles:
    """A condition that admits nothing, or everything, is decided without building what it would filter."""

    def test_a_where_that_holds_everywhere_builds_the_model_without_it(self, tmp_path: Path):
        spec = {**EMPTY_ENTRIES_TABLED_SPEC, 'parameters': EMPTY_ENTRIES_EVERYWHERE_PARAMETERS}
        gated = {**spec, 'constraints': {'probe': {'dims': ['g', 't'], 'where': 'active', 'expression': 'x <= 0.5'}}}
        plain = {**spec, 'constraints': {'probe': {'dims': ['g', 't'], 'expression': 'x <= 0.5'}}}
        sps.write(gated, EMPTY_ENTRIES_EVERYWHERE_SOURCES, tmp_path / 'gated.lp')
        sps.write(plain, EMPTY_ENTRIES_EVERYWHERE_SOURCES, tmp_path / 'plain.lp')
        assert (tmp_path / 'gated.lp').read_text() == (tmp_path / 'plain.lp').read_text(), (
            'a where that holds everywhere changed the written model'
        )

    @pytest.mark.parametrize(
        ('where', 'rows'),
        [
            pytest.param('unset != 1', 6, id='a-parameter-without-a-row-whose-missing-value-passes'),
            pytest.param('level < 1', 5, id='a-parameter-whose-rows-all-fail-and-whose-missing-value-passes'),
        ],
    )
    def test_a_where_holds_where_its_parameter_has_no_row_and_the_missing_value_passes(self, where, rows):
        """Fuzz seeds 441 and 884: `p != 1` under `missing: 0`, with no row of `p`, admits every coordinate."""
        spec = {
            **EMPTY_ENTRIES_TABLED_SPEC,
            'parameters': {**EMPTY_ENTRIES_EVERYWHERE_PARAMETERS, 'unset': {'dims': ['g', 't'], 'missing': 0.0}},
            'constraints': {'probe': {'dims': ['g', 't'], 'where': where, 'expression': 'x >= 0'}},
        }
        sources = EMPTY_ENTRIES_EVERYWHERE_SOURCES | {
            'unset': pl.DataFrame(schema={'g': pl.String, 't': pl.Int64, 'value': pl.Float64})
        }
        with sps.build(spec, sources) as model:
            assert model.metrics().rows == rows, f'`{where}` admits {rows} of the 6 rows of `probe`'


class TestAssumptions:
    def test_a_build_with_assumptions_reports_the_time_its_attach_took(self):
        """The assumptions attach the sources before the engine runs, and that attach is the one the build times."""
        spec = {**EMPTY_ENTRIES_TABLED_SPEC, 'assumptions': {'capped': {'holds': 'cap > 0'}}}
        with sps.build(spec, EMPTY_ENTRIES_TABLED_SOURCES) as model:
            attach = model.metrics().attach_seconds
        assert attach > 0, 'the one attach of a build with assumptions is timed, whoever asked for it'
