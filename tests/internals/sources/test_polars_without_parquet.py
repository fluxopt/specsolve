"""A polars built without parquet, such as the browser's: every file goes through pyarrow, or is refused by name, from the inside: these tests patch a function or read a private name."""

from __future__ import annotations

import shutil
import sys
import zoneinfo
from typing import TYPE_CHECKING

import polars as pl
import pytest

import specsolve as sps
from specsolve import _parquet as parquet
from specsolve._names import InternalColumn
from tests.models import BASIS_ONLY, VERTEX

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path


def _missing(*args: object, **kwargs: object) -> None:
    raise AttributeError("'builtins.PyLazyFrame' object has no attribute 'sink_parquet'")


def _take_parquet_away(monkeypatch: pytest.MonkeyPatch, *, pyarrow: bool = False) -> None:
    """Every polars parquet call raise ``AttributeError``, as the browser build's do, pyarrow present or not."""
    for owner, name in (
        (pl.DataFrame, 'write_parquet'),
        (pl.LazyFrame, 'sink_parquet'),
        (pl, 'read_parquet'),
        (pl, 'scan_parquet'),
        (pl, 'read_parquet_schema'),
    ):
        monkeypatch.setattr(owner, name, _missing)
    if not pyarrow:
        monkeypatch.setattr(parquet, 'find_spec', lambda name: None)
    parquet._polars_has_parquet.cache_clear()


@pytest.fixture
def polars_without_parquet(monkeypatch):
    """A polars without parquet, and no pyarrow, for the whole test."""
    _take_parquet_away(monkeypatch)
    yield
    parquet._polars_has_parquet.cache_clear()


class TestTheProbe:
    def test_the_probe_sees_no_parquet(self, polars_without_parquet):
        assert not parquet._polars_has_parquet(), 'the probe reads the missing parquet as no parquet'

    def test_polars_has_parquet_where_it_was_built_with_it(self):
        parquet._polars_has_parquet.cache_clear()
        assert parquet.require('a test') == 'polars', 'the polars this suite runs on reads and writes parquet'


def _saved(dispatch_yaml: Path, inputs: dict[str, object], tmp_path: Path) -> dict[str, Path]:
    """One of each thing on disk a reader takes, written while parquet still works."""
    sps.solve(dispatch_yaml, inputs, archive=tmp_path / 'archive')
    sps.solve_over(dispatch_yaml, _by_scenario(inputs), sps.EachLabel('scenario'), archive=tmp_path / 'sweep')
    inputs['load'].write_parquet(tmp_path / 'load.parquet')
    return {
        'archive': tmp_path / 'archive',
        'sweep': tmp_path / 'sweep',
        'path': tmp_path / 'load.parquet',
    }


def _by_scenario(inputs: dict[str, object]) -> dict[str, object]:
    load = inputs['load']
    assert isinstance(load, pl.DataFrame)
    scenarios = pl.concat([load.with_columns(scenario=pl.lit(name)) for name in ('low', 'high')])
    return {**inputs, 'load': scenarios}


CALLS: list[tuple[str, Callable[..., object], str]] = [
    (
        'a-source-path',
        lambda yaml, inputs, saved, tmp: sps.solve(yaml, {**inputs, 'load': saved['path']}),
        'a source given as the path',
    ),
    ('solve-archive', lambda yaml, inputs, saved, tmp: sps.solve(yaml, inputs, archive=tmp / 'new'), 'archive='),
    (
        'solve-over-archive',
        lambda yaml, inputs, saved, tmp: sps.solve_over(
            yaml, _by_scenario(inputs), sps.EachLabel('scenario'), archive=tmp / 'new'
        ),
        'archive=',
    ),
    (
        'solve-over-zip',
        lambda yaml, inputs, saved, tmp: sps.solve_over(
            yaml, _by_scenario(inputs), sps.EachLabel('scenario'), archive=tmp / 'new.zip'
        ),
        'archive=',
    ),
    ('read-sweep-archive', lambda yaml, inputs, saved, tmp: sps.read_archive(saved['sweep']), 'reading an archive'),
    ('scan-sweep-archive', lambda yaml, inputs, saved, tmp: sps.scan_archive(saved['sweep']), 'reading an archive'),
    ('read-archive', lambda yaml, inputs, saved, tmp: sps.read_archive(saved['archive']), 'reading an archive'),
    ('scan-archive', lambda yaml, inputs, saved, tmp: sps.scan_archive(saved['archive']), 'reading an archive'),
    ('read-inputs', lambda yaml, inputs, saved, tmp: sps.read_inputs(saved['archive']), 'reading an archive'),
]


@pytest.fixture
def no_time_zone_database(monkeypatch):
    """A Python that can name no time zone, as the browser's is until ``tzdata`` is loaded."""
    monkeypatch.setitem(sys.modules, 'tzdata', None)
    zoneinfo.reset_tzpath(to=[])
    zoneinfo.ZoneInfo.clear_cache()
    yield
    zoneinfo.reset_tzpath()
    zoneinfo.ZoneInfo.clear_cache()


class TestEveryFileGoesThroughPyarrowOrIsRefused:
    def test_a_solve_from_tables_needs_no_parquet(self, polars_without_parquet, dispatch_yaml, dispatch_table_inputs):
        result = sps.solve(dispatch_yaml, dispatch_table_inputs)
        assert result.termination_condition == 'optimal'
        sweep = sps.solve_over(dispatch_yaml, _by_scenario(dispatch_table_inputs), sps.EachLabel('scenario'))
        assert sweep.records['termination_condition'].unique().to_list() == ['optimal'], 'every scenario solved'

    @pytest.mark.parametrize(('call', 'names'), [pytest.param(call, names, id=label) for label, call, names in CALLS])
    def test_every_call_that_needs_parquet_says_so_by_name(
        self, monkeypatch, call, names, dispatch_yaml, dispatch_table_inputs, tmp_path
    ):
        """The refusal names the call, where polars would raise an ``AttributeError`` from inside itself."""
        saved = _saved(dispatch_yaml, dispatch_table_inputs, tmp_path)
        _take_parquet_away(monkeypatch)
        try:
            with pytest.raises(sps.errors.SpecsolveError, match='this polars was built without it') as raised:
                call(dispatch_yaml, dispatch_table_inputs, saved, tmp_path)
        finally:
            parquet._polars_has_parquet.cache_clear()
        assert names in str(raised.value), 'the refusal names the call'
        assert 'Load pyarrow first' in str(raised.value), 'and names what lifts it'
        assert not list(tmp_path.glob('new*')), 'nothing was written before the refusal'

    @pytest.mark.parametrize('call', [pytest.param(call, id=label) for label, call, _ in CALLS])
    def test_every_call_that_needs_parquet_goes_through_pyarrow_where_it_can_be_imported(
        self, monkeypatch, call, dispatch_yaml, dispatch_table_inputs, tmp_path
    ):
        """The same calls succeed where pyarrow is importable, reading what polars wrote and writing what it reads."""
        pytest.importorskip('pyarrow')
        saved = _saved(dispatch_yaml, dispatch_table_inputs, tmp_path)
        _take_parquet_away(monkeypatch, pyarrow=True)
        try:
            call(dispatch_yaml, dispatch_table_inputs, saved, tmp_path)
        finally:
            parquet._polars_has_parquet.cache_clear()

    def test_a_sweep_is_archived_and_read_back_with_no_time_zone_database(
        self, monkeypatch, no_time_zone_database, dispatch_yaml, dispatch_table_inputs, tmp_path
    ):
        """Archiving a sweep read each slice's record out as Python values, and its UTC timestamp needs the database."""
        pytest.importorskip('pyarrow')
        _take_parquet_away(monkeypatch, pyarrow=True)
        try:
            sources = _by_scenario(dispatch_table_inputs)
            runs = sps.solve_over(dispatch_yaml, sources, sps.EachLabel('scenario'), archive=tmp_path / 'study.zip')
            study = sps.read_archive(tmp_path / 'study.zip', tmp_path / 'study')
            again = sps.solve_over(study.spec, study.sources, study.axis)
        finally:
            parquet._polars_has_parquet.cache_clear()
        assert study.records.drop(InternalColumn.RUN).equals(runs.records.drop(InternalColumn.RUN)), (
            'every record, its timestamp included'
        )
        assert study.primal('p').equals(runs.primal('p')), 'and every value'
        assert again.records['objective'].to_list() == pytest.approx(runs.records['objective'].to_list()), (
            'and it solves again from what the archive holds'
        )

    def test_an_archived_basis_reads_back_as_the_enum_it_was(self, monkeypatch, tmp_path):
        """An Enum is a dictionary of string views, which pyarrow writes to no parquet file until it is cast."""
        pytest.importorskip('pyarrow')
        _take_parquet_away(monkeypatch, pyarrow=True)
        try:
            with sps.solve(*VERTEX.inputs, outputs=BASIS_ONLY, archive=tmp_path / 'case') as solved:
                columns, rows = solved.variable_basis('x'), solved.constraint_basis('cap')
            archived = sps.read_archive(tmp_path / 'case')
        finally:
            parquet._polars_has_parquet.cache_clear()
        assert isinstance(archived, sps.types.Result)
        assert archived.variable_basis('x').equals(columns), "a column's status, its Enum included"
        assert archived.constraint_basis('cap').equals(rows), "and a row's"

    def test_a_scanned_answer_reads_its_file_at_the_call_that_asks(
        self, monkeypatch, dispatch_yaml, dispatch_table_inputs, tmp_path
    ):
        """Through pyarrow a scan reads the footer at once and the rows at the call, so a file gone raises as polars' own scan does."""
        pytest.importorskip('pyarrow')
        saved = tmp_path / 'solution'
        _take_parquet_away(monkeypatch, pyarrow=True)
        try:
            with sps.solve(dispatch_yaml, dispatch_table_inputs, archive=saved) as solved:
                was = solved.primal('p')
            scanned = sps.scan_archive(saved)
            parquet.write(was.with_columns(pl.col('value') * 2), saved / 'answer' / 'primal' / 'p.parquet')
            rewritten = scanned.primal('p')
            shutil.rmtree(saved)
            with pytest.raises(FileNotFoundError):
                scanned.primal('p')
        finally:
            parquet._polars_has_parquet.cache_clear()
        assert rewritten['value'].to_list() == (was['value'] * 2).to_list(), (
            'the rows are read at the call, not the scan'
        )
