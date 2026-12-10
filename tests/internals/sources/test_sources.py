"""A polars without streaming or parquet, from the inside: these tests patch polars or read a private name."""

from __future__ import annotations

import shutil
import sys

import polars as pl
import pytest

import specsolve as sps
from specsolve import _collect as collect
from specsolve import _parquet as parquet
from tests.models import (
    BASIS_ONLY,
    DATA_PARITY_MAP,
    DATA_PARITY_P_MAX,
    DATA_PARITY_RELATION_SPEC,
    VERTEX,
    data_parity_tidy,
    data_parity_written,
)


class PanicException(BaseException):
    """What pyo3 raises when polars panics: not an ``Exception``, so an ordinary ``except`` misses it."""


class TestHowATableIsCollected:
    def test_a_polars_without_streaming_is_probed_and_a_solve_falls_back_to_the_in_memory_engine(
        self, monkeypatch, dispatch_yaml, dispatch_table_inputs
    ):
        """The browser build's polars has no streaming engine, and refuses it with a panic an ``except`` misses."""
        collect.collect_engine.cache_clear()
        assert collect.collect_engine() == 'auto', 'the polars this suite runs on has the streaming engine'
        original = pl.LazyFrame.collect

        def refuse(self, *args, engine='auto', **kwargs):
            if engine == 'streaming':
                raise PanicException("activate 'new_streaming, ' feature")
            return original(self, *args, engine=engine, **kwargs)

        monkeypatch.setattr(pl.LazyFrame, 'collect', refuse)
        collect.collect_engine.cache_clear()
        try:
            assert collect.collect_engine() == 'in-memory'
            result = sps.solve(dispatch_yaml, dispatch_table_inputs, outputs={'activity'})
        finally:
            collect.collect_engine.cache_clear()
        assert result.termination_condition == 'optimal'
        assert result.primal('p')['value'].sum() == pytest.approx(result.activity('power_balance')['value'].sum()), (
            'the primals and the activities were read back through the same engine and agree'
        )
        assert (result.dual('power_balance')['value'] > 0).all(), 'every snapshot has a price'


def _missing(*args, **kwargs):
    raise AttributeError("'builtins.PyLazyFrame' object has no attribute 'sink_parquet'")


def _take_parquet_away(monkeypatch, *, pyarrow=False):
    """Every polars parquet call raise ``AttributeError``, as the browser build's do, pyarrow present or not."""
    for owner, name in (
        (pl.DataFrame, 'write_parquet'), (pl.LazyFrame, 'sink_parquet'),
        (pl, 'read_parquet'), (pl, 'scan_parquet'), (pl, 'read_parquet_schema'),
    ):  # fmt: skip
        monkeypatch.setattr(owner, name, _missing)
    if not pyarrow:
        monkeypatch.setattr(parquet, 'find_spec', lambda name: None)
    parquet._polars_has_parquet.cache_clear()


@pytest.fixture
def without_parquet(monkeypatch):
    """Takes parquet away from polars with ``without_parquet(pyarrow=...)``, and gives it back after the test."""
    yield lambda pyarrow=False: _take_parquet_away(monkeypatch, pyarrow=pyarrow)
    parquet._polars_has_parquet.cache_clear()


def _by_scenario(inputs):
    return {**inputs, 'load': pl.concat([inputs['load'].with_columns(scenario=pl.lit(n)) for n in ('low', 'high')])}


def _saved(dispatch_yaml, inputs, tmp_path):
    """One of each thing on disk a reader takes, written while parquet still works."""
    sps.solve(dispatch_yaml, inputs, archive=tmp_path / 'archive')
    sps.solve_over(dispatch_yaml, _by_scenario(inputs), sps.EachLabel('scenario'), archive=tmp_path / 'sweep')
    inputs['load'].write_parquet(tmp_path / 'load.parquet')
    return {'archive': tmp_path / 'archive', 'sweep': tmp_path / 'sweep', 'path': tmp_path / 'load.parquet'}


CALLS = [
    ('a-source-path', lambda yaml, inputs, saved, tmp: sps.solve(yaml, {**inputs, 'load': saved['path']}), 'a source given as the path'),
    ('solve-archive', lambda yaml, inputs, saved, tmp: sps.solve(yaml, inputs, archive=tmp / 'new'), 'archive='),
    ('solve-over-zip', lambda yaml, inputs, saved, tmp: sps.solve_over(yaml, _by_scenario(inputs), sps.EachLabel('scenario'), archive=tmp / 'new.zip'), 'archive='),
    ('read-sweep-archive', lambda yaml, inputs, saved, tmp: sps.read_archive(saved['sweep']), 'reading an archive'),
]  # fmt: skip


class TestEveryFileGoesThroughPyarrowOrIsRefused:
    @pytest.mark.parametrize(('call', 'names'), [pytest.param(call, names, id=label) for label, call, names in CALLS])
    def test_every_call_that_needs_parquet_says_so_by_name_and_goes_through_pyarrow_where_it_can(
        self, monkeypatch, without_parquet, call, names, dispatch_yaml, dispatch_table_inputs, tmp_path
    ):
        """The refusal names the call, where polars raises from inside itself; with pyarrow the same call succeeds."""
        saved = _saved(dispatch_yaml, dispatch_table_inputs, tmp_path)
        without_parquet()
        with pytest.raises(sps.errors.SpecsolveError, match='this polars was built without it') as raised:
            call(dispatch_yaml, dispatch_table_inputs, saved, tmp_path)
        assert names in str(raised.value), 'the refusal names the call'
        assert 'Load pyarrow first' in str(raised.value), 'and names what lifts it'
        assert not list(tmp_path.glob('new*')), 'nothing was written before the refusal'
        monkeypatch.undo()
        pytest.importorskip('pyarrow')
        without_parquet(pyarrow=True)
        call(dispatch_yaml, dispatch_table_inputs, saved, tmp_path)

    def test_a_dimension_s_labels_may_be_a_parquet_path_without_pyarrow(self, tmp_path, monkeypatch):
        """A polars built with parquet reads a path itself, so nothing asks for pyarrow."""
        path = data_parity_written(tmp_path, DATA_PARITY_RELATION_SPEC)
        labels = tmp_path / 'g.parquet'
        data_parity_tidy(g=['w', 's']).write_parquet(labels)
        sources = {**DATA_PARITY_P_MAX, **DATA_PARITY_MAP, 'b': data_parity_tidy(b=['n', 'e']), 'g': str(labels)}

        monkeypatch.setitem(sys.modules, 'pyarrow', None)
        with sps.solve(path, sources) as relational:
            assert relational.is_ok

    def test_an_answer_archived_through_pyarrow_reads_back_its_enums_and_a_scan_reads_at_the_call(
        self, without_parquet, dispatch_yaml, dispatch_table_inputs, tmp_path
    ):
        """pyarrow writes no Enum until it is cast, and a scan through it reads the footer at once and the rows later."""
        pytest.importorskip('pyarrow')
        without_parquet(pyarrow=True)
        with sps.solve(*VERTEX.inputs, outputs=BASIS_ONLY, archive=tmp_path / 'case') as solved:
            columns, rows = solved.variable_basis('x'), solved.constraint_basis('cap')
        archived = sps.read_archive(tmp_path / 'case')
        assert isinstance(archived, sps.types.Result)
        assert archived.variable_basis('x').equals(columns), "a column's status, its Enum included"
        assert archived.constraint_basis('cap').equals(rows), "and a row's"

        saved = tmp_path / 'solution'
        with sps.solve(dispatch_yaml, dispatch_table_inputs, archive=saved) as solved:
            was = solved.primal('p')
        scanned = sps.scan_archive(saved)
        parquet.write(was.with_columns(pl.col('value') * 2), saved / 'answer' / 'primal' / 'p.parquet')
        assert scanned.primal('p')['value'].to_list() == (was['value'] * 2).to_list(), 'the rows are read at the call'
        shutil.rmtree(saved)
        with pytest.raises(FileNotFoundError):
            scanned.primal('p')

    def test_polars_has_parquet_where_it_was_built_with_it(self):
        parquet._polars_has_parquet.cache_clear()
        assert parquet.require('a test') == 'polars', 'the polars this suite runs on reads and writes parquet'
