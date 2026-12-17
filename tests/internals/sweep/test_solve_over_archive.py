"""A sweep and its archive: written as the fold goes, resumed, rebuilt slice by slice and asked for a quantity, from the inside: these tests patch a function or read a private name."""

from __future__ import annotations

import shutil
import zipfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from typing import TYPE_CHECKING

import polars as pl
import pytest

import specsolve as sps
from specsolve import _archive_layout as archive_layout
from specsolve._answer import Answer, whole_kind_reason
from specsolve._answer.layout import read_reasons, write_reasons, write_whole
from specsolve._inputs import as_program
from specsolve._names import InternalColumn
from specsolve._sources import as_sources
from specsolve._sweep import solve_over as driver
from specsolve._sweep import sweep as sweep_module
from specsolve._sweep.axes import CarryRule, Slice, as_built
from specsolve.types import Metrics, Record
from tests.conftest import (
    DISPATCH_SPEC,
    CrashError,
    answer_of,
    load_by_scenario,
    rolling_archive,
)
from tests.models import (
    CARRIED_AXIS,
    SOLVE_OVER_ARCHIVE_CARRIED,
    SPENDING,
    WINDOW,
    WINDOW_AXIS,
    scenario_sources,
    solve_over_archive_scenarios,
    span_sources,
)

if TYPE_CHECKING:
    from pathlib import Path


def _archiving(directory, **kwargs) -> sweep_module.Sweep:
    return sps.solve_over(SPENDING, span_sources(12), SOLVE_OVER_ARCHIVE_CARRIED, archive=directory, **kwargs)


#: A knapsack of whole items with a price on its budget, which a mixed-integer solve cannot give.
PRICED_KNAPSACK = {
    'dimensions': {'f': {'dtype': 'str'}},
    'parameters': {'cost': {'dims': ['f']}, 'budget': {'dims': []}},
    'variables': {'x': {'dims': ['f'], 'domain': 'integer', 'bounds': {'lower': 0, 'upper': 100}}},
    'constraints': {'budget_row': {'dims': [], 'expression': 'sum(x, over=f) <= budget'}},
    'expressions': {'price': {'dims': [], 'expression': 'dual(budget_row)'}},
    'objective': {'sense': 'maximize', 'expression': 'sum(x * cost)'},
}


class TestArchivingAsTheFoldGoes:
    """Each slice is written as it is solved, in the files a single solve writes."""

    def test_an_archive_holds_every_kind_and_the_same_call_reads_it_back(self, priced, builds, tmp_path):
        """The answer holds all three kinds and the record, so the same call reads it back and solves no slice."""
        first = _archiving(tmp_path / 'sweep')
        out = tmp_path / 'sweep' / 'answer'
        assert sorted(p.name for p in out.iterdir()) == [
            'dual', 'expression', 'format.json', 'horizon.parquet', 'keys.parquet', 'metrics', 'primal', 'record',
            'sweep.json',
        ], (
            'the three kinds, the record, the manifest, the keys, the layout it is in, and the way back; the spec is '
            "the archive's, beside answer/"
        )  # fmt: skip
        assert sorted(p.name for p in (out / 'expression').iterdir()) == ['spend', 'window_spend'], (
            'every declared expression the slices evaluated'
        )

        built = builds(driver)
        reopened = _archiving(tmp_path / 'sweep')
        assert built == [], 'an archive the sweep finished is a sweep already done'
        assert reopened.records.equals(first.records)
        assert reopened.scan('soc').collect().equals(priced.primal('soc'))
        assert reopened.scan('balance', 'dual').collect().equals(priced.dual('balance'))
        assert reopened.scan('spend', 'expression').collect().equals(priced.evaluate('spend'))

    def test_a_sweep_keys_every_file_it_writes_with_one_type(self, priced, tmp_path):
        """`pl.lit` reads an int as `Int32` where a Python value infers `Int64`, and polars concatenates neither."""
        _archiving(tmp_path / 'sweep')
        out = tmp_path / 'sweep' / 'answer'
        keyed = {
            str(file.relative_to(out)): pl.read_parquet_schema(file)[priced.key_name]
            for file in sorted(out.rglob('*.parquet'))
            if priced.key_name in pl.read_parquet_schema(file)
        }
        assert len(set(keyed.values())) == 1, f'one type for {priced.key_name!r}, and these files disagree: {keyed}'
        assert set(keyed.values()) == {pl.Int64}, 'the type a Python int infers to everywhere else here'

    @pytest.mark.parametrize(
        ('table', 'reader', 'row_type'),
        [
            pytest.param('record', 'records', Record, id='record'),
            pytest.param('metrics', 'metrics', Metrics, id='metrics'),
        ],
    )
    def test_a_slices_rows_are_written_in_the_columns_a_single_solve_writes(self, tmp_path, table, reader, row_type):
        """A slice is named in `slice_axis` and `slice`, not in a column of the key's name, as one solve is."""
        runs = _archiving(tmp_path / 'sweep')
        written = pl.read_parquet(sorted((tmp_path / 'sweep' / 'answer' / table).glob('*.parquet')))

        assert written.columns == list(row_type._fields), (
            'the columns the type declares, in its order, and no key column'
        )
        assert written['slice_axis'].unique().to_list() == [runs.key_name], 'the axis the sweep is cut on'
        assert written['slice'].to_list() == [str(key) for key in runs.keys], 'each slice key as text'
        held = getattr(runs, reader)
        assert held.columns == [runs.key_name, *written.columns], 'the stored table is the written one, keyed'

    def test_a_slice_written_in_another_layout_is_refused_by_name(self, tmp_path):
        """A resume reads a slice's record back as values, so a file short of a column is refused by name."""
        _archiving(tmp_path / 'sweep')
        first = min((tmp_path / 'sweep' / 'answer' / 'metrics').glob('*.parquet'))
        pl.read_parquet(first).drop('solver_instances').write_parquet(first)

        with pytest.raises(sps.errors.LayoutError, match=r"Metrics row that is short of \['solver_instances'\]"):
            _archiving(tmp_path / 'sweep')

    def test_an_archived_sweep_holds_nothing_and_scans_back_what_it_wrote(self, priced, tmp_path):
        """`archive=` keeps no table in memory, and `scan` gives back what the in-memory reader would."""
        runs = _archiving(tmp_path / 'sweep')
        assert answer_of(runs).equals(answer_of(priced))
        assert runs.scan('soc').collect().equals(priced.primal('soc'))
        assert runs.scan('balance', 'dual').collect().equals(priced.dual('balance'))
        assert runs.scan('spend', 'expression').collect().equals(priced.evaluate('spend'))
        assert runs.scan('soc', per_window=True).collect().equals(priced.primal('soc', per_window=True))
        assert not list(tmp_path.rglob('*.part')), 'every file landed under its final name'
        shutil.rmtree(tmp_path / 'sweep')
        with pytest.raises(FileNotFoundError):
            runs.primal('soc')

    @pytest.mark.parametrize(
        'read',
        [
            pytest.param(lambda runs: runs.primal('soc'), id='primal'),
            pytest.param(lambda runs: runs.dual('balance'), id='dual'),
            pytest.param(lambda runs: runs.evaluate('spend'), id='expression'),
        ],
    )
    def test_the_table_readers_answer_off_an_archived_sweep_as_off_one_in_memory(self, read, priced, tmp_path):
        """A table reader reads the one name it is asked for off the disk, as the sweep in memory answers it."""
        assert read(_archiving(tmp_path)).equals(read(priced))

    def test_an_export_reads_an_archived_sweep_as_one_in_memory(self, priced, tmp_path):
        """`to_dataset` reads each name off the files, as the table readers do."""
        pytest.importorskip('xarray')
        assert _archiving(tmp_path).to_dataset().equals(priced.to_dataset())

    def test_scan_on_an_archived_sweep_says_what_it_does_hold(self, tmp_path):
        """A name no slice wrote has no directory, and the message lists the names that do."""
        runs = _archiving(tmp_path)
        with pytest.raises(
            sps.errors.SpecsolveError, match=r"no variable 'nope' in this sweep — it holds 'charge', 'discharge'"
        ):
            runs.scan('nope')

    def test_an_archived_sweep_evaluates_each_slice_by_the_key_its_rows_carry(self, monkeypatch, tmp_path):
        """A name is stored per slice that produced it, so evaluate reads the key off the rows and skips a slice with none."""
        answered = Answer.in_memory
        calls: list[object] = []

        def the_second_without_a_primal(whole):
            answer = answered(whole)
            calls.append(answer)
            if len(calls) != 2:
                return answer
            return replace(answer, tables={kind: held for kind, held in answer.tables.items() if kind != 'primal'})

        monkeypatch.setattr(Answer, 'in_memory', the_second_without_a_primal)
        sps.solve_over(DISPATCH_SPEC, scenario_sources(), sps.EachLabel('scenario'), archive=tmp_path)
        valued = sps.read_archive(tmp_path).evaluate('sum(p, over=generator)')
        assert sorted(valued['scenario'].unique()) == ['high', 'mid'], (
            "the slice that left no primal is skipped, and each other one is keyed by its own rows' key"
        )


class TestResuming:
    """A sweep run again into its directory solves only what the directory does not hold."""

    @pytest.mark.parametrize('lost', ['keys.parquet', 'horizon.parquet'])
    def test_an_archive_stamped_halfway_is_stamped_again_rather_than_resumed(self, monkeypatch, tmp_path, lost) -> None:
        """``sweep.json`` was written first, so a crash before the files beside it left a directory read as stamped."""
        write_whole = archive_layout.write_whole

        def crashing(table: pl.DataFrame, path) -> None:
            if path.name == lost:
                raise CrashError
            write_whole(table, path)

        out = tmp_path / 'sweep'
        with monkeypatch.context() as patched:
            patched.setattr(archive_layout, 'write_whole', crashing)
            with pytest.raises(CrashError):
                sps.solve_over(WINDOW, span_sources(8), WINDOW_AXIS, archive=out)

        ran = sps.solve_over(WINDOW, span_sources(8), WINDOW_AXIS, archive=out)
        assert sps.scan_archive(out).records.drop('specsolve_run').equals(ran.records.drop('specsolve_run'))

    def test_an_archived_sweep_resumes_after_the_slice_that_failed(self, builds, monkeypatch, tmp_path):
        """The third of three scenarios fails, and the second run builds one model and equals a sweep that never did."""
        axis = sps.EachLabel('scenario')
        answered = Answer.in_memory
        seen: list[int] = []

        def two_then_fail(whole):
            if len(seen) == 2:
                raise RuntimeError('the box went away')
            seen.append(1)
            return answered(whole)

        with monkeypatch.context() as patched:
            patched.setattr(Answer, 'in_memory', two_then_fail)
            with pytest.raises(RuntimeError, match='went away'):
                sps.solve_over(DISPATCH_SPEC, scenario_sources(), axis, archive=tmp_path)

        built = builds(driver)
        resumed = sps.solve_over(DISPATCH_SPEC, scenario_sources(), axis, archive=tmp_path)
        assert len(built) == 1, 'only the slice that failed is built again'

        fresh = sps.solve_over(DISPATCH_SPEC, scenario_sources(), axis)
        assert answer_of(resumed).equals(answer_of(fresh))
        assert resumed.scan('p').collect().equals(fresh.primal('p'))

    def test_a_resumed_sweep_keeps_the_reasons_of_the_slices_it_reads_back(self, monkeypatch, tmp_path):
        """A slice's reasons land before the record that marks it done, so a resume that solves nothing has them."""
        sources = {
            'f': ['a', 'b'],
            'cost': pl.DataFrame({'f': ['a', 'b'], 'value': [1.0, 2.0]}),
            'budget': pl.DataFrame({'draw': [1, 2], 'value': [5.0, 7.0]}),
        }
        out = tmp_path / 'case'
        write = archive_layout.write_whole

        def stops_after_the_last_record(table, path) -> None:
            write(table, path)
            if (path.parent.name, path.name) == ('record', '000001.parquet'):
                raise CrashError

        with monkeypatch.context() as patched:
            patched.setattr(archive_layout, 'write_whole', stops_after_the_last_record)
            with pytest.raises(CrashError):
                sps.solve_over(PRICED_KNAPSACK, sources, sps.EachLabel('draw'), archive=out)

        resumed = sps.solve_over(PRICED_KNAPSACK, sources, sps.EachLabel('draw'), archive=out)
        for read in (resumed, sps.scan_archive(out)):
            with pytest.raises(sps.errors.SpecsolveError, match='duals are undefined for a mixed-integer model'):
                read.evaluate('price')

    def test_a_resumed_carry_reads_its_state_off_the_disk(self, monkeypatch, tmp_path):
        """Interrupted after two windows, a rolling horizon goes on from the second's file, each window started cold."""
        answered = Answer.in_memory
        seen: list[int] = []

        def two_then_fail(*args):
            if len(seen) == 2:
                raise RuntimeError('the box went away')
            seen.append(1)
            return answered(*args)

        monkeypatch.setattr(Answer, 'in_memory', two_then_fail)
        with pytest.raises(RuntimeError, match='went away'):
            _archiving(tmp_path, start=None)
        monkeypatch.setattr(Answer, 'in_memory', answered)
        assert sps.scan_archive(tmp_path).keys == [0, 3], (
            'the interrupted archive reads back keyed by the two it finished'
        )

        resumed = _archiving(tmp_path, start=None)
        cold = sps.solve_over(SPENDING, span_sources(12), SOLVE_OVER_ARCHIVE_CARRIED, start=None)
        assert answer_of(resumed).equals(answer_of(cold))
        assert resumed.scan('soc').collect().equals(cold.primal('soc'))
        assert resumed.scan('soc', per_window=True).collect().equals(cold.primal('soc', per_window=True))
        loads = cold.metrics['solver_instances'].to_list()
        loads[2] = 1
        assert resumed.metrics['solver_instances'].to_list() == loads, (
            'the two read back are the record they left, and the third loads where the uninterrupted run updated'
        )

    def test_a_slice_written_part_way_is_solved_again(self, builds, tmp_path):
        """The record is written last and marks a slice done, so a slice whose tables landed without it is redone."""
        _archiving(tmp_path)
        (tmp_path / 'answer' / 'record' / '000001.parquet').unlink()
        built = builds(driver)
        resumed = _archiving(tmp_path)
        assert len(built) == 1, 'the slice without its record is the one built'
        assert resumed.keys == [0, 3, 6, 9], 'the sweep comes back whole'

    def test_a_slice_solved_again_leaves_none_of_its_first_attempt(self, monkeypatch, tmp_path):
        """The retry wrote only the tables it produced, so a primal its first attempt left was read as the answer."""
        solve_over_archive_scenarios()(tmp_path)
        (tmp_path / 'answer' / 'record' / '000001.parquet').unlink()
        answered = Answer.in_memory

        def without_a_primal(whole):
            answer = answered(whole)
            return replace(answer, tables={kind: held for kind, held in answer.tables.items() if kind != 'primal'})

        monkeypatch.setattr(Answer, 'in_memory', without_a_primal)
        resumed = solve_over_archive_scenarios()(tmp_path)
        assert sorted(resumed.scan('p').collect()['scenario'].unique()) == ['high', 'mid'], (
            "the retried slice wrote no primal, so its first attempt's is gone"
        )

    def test_a_directory_holding_another_sweep_is_refused(self, tmp_path):
        """A directory answers for one sweep, and another pointed at it would read the first one's slices as its own."""
        _archiving(tmp_path)
        before = (tmp_path / 'sources' / 'load.parquet').read_bytes()
        with pytest.raises(sps.errors.SpecsolveError, match='holds a sweep keyed by'):
            sps.solve_over(DISPATCH_SPEC, scenario_sources(), sps.EachLabel('scenario'), archive=tmp_path)
        assert (tmp_path / 'sources' / 'load.parquet').read_bytes() == before, 'and its data is left as it was found'

    def test_a_pooled_sweep_resumes_too(self, builds, tmp_path):
        """A slice the directory holds is never submitted, and the fold reads it back in order beside the others."""
        sps.solve_over(DISPATCH_SPEC, scenario_sources(), sps.EachLabel('scenario'), archive=tmp_path)
        (tmp_path / 'answer' / 'record' / '000001.parquet').unlink()
        built = builds(driver)
        with ThreadPoolExecutor(2) as pool:
            resumed = sps.solve_over(
                DISPATCH_SPEC, scenario_sources(), sps.EachLabel('scenario'), executor=pool, archive=tmp_path
            )
        assert len(built) == 1, 'the slice without its record is the one submitted'
        assert resumed.keys == ['high', 'low', 'mid'], 'the sweep comes back whole and in order'


class TestBuildSlice:
    """The model of one slice, built as the sweep built it."""

    def test_a_slice_is_built_from_its_cut_and_what_the_one_before_handed_on(self):
        """`as_built` threads a carry for every caller, and asks for a slice's primal only when the next is wanted."""
        slices = [Slice(key, {'seed': f'the seed of {key}', 'own': key}, cut=lambda table: table) for key in 'abc']
        asked: list[object] = []

        def primals_of(before: Slice) -> dict[str, pl.DataFrame]:
            asked.append(before.key)
            return {'state': pl.DataFrame({'value': [float(len(asked))]})}

        walk = as_built(slices, {'seed': CarryRule('state', None)}, primals_of)
        first = next(walk)
        assert (first.key, first.sources['seed'], asked) == ('a', 'the seed of a', []), (
            'the first slice is its own cut, and no primal is asked for yet'
        )
        rest = list(walk)
        assert asked == ['a', 'b'], 'each slice is asked once the next one is, and the last never'
        assert [built.sources['seed'].item() for built in rest] == [1.0, 2.0], (
            'each takes what the one before it handed on'
        )
        assert [built.sources['own'] for built in rest] == ['b', 'c'], 'beside its own cut of everything else'


def _cuts(axis, spec, sources) -> list[dict[str, object]]:
    """The sources of each slice *axis* cuts for *spec*, in slice order."""
    program = as_program(spec)
    slices, _ = axis._slice(program, as_sources(program, sources), 'key')
    return [dict(current.sources) for current in slices]


def _attached_differently(spec, sources, archived: sps.types.Sweep) -> list[tuple[int, str]]:
    """``(slice, source)`` where a slice cut from *archived* attaches other than one cut from *sources*."""
    before = [sps.tidy(spec, cut) for cut in _cuts(archived.axis, spec, sources)]
    after = [sps.tidy(archived.spec, cut) for cut in _cuts(archived.axis, archived.spec, archived.sources)]
    return [
        (position, name)
        for position, (attached, again) in enumerate(zip(before, after, strict=True))
        for name in attached
        if not attached[name].equals(again[name])
    ]


class TestASweepArchive:
    def test_a_scenario_sweep_is_an_archive_and_runs_again(
        self, dispatch_yaml: Path, dispatch_table_inputs, tmp_path: Path
    ) -> None:
        """The axis travels with the sweep's sources, which the archive holds whole."""
        axis = sps.EachLabel('scenario')
        sources = {**dispatch_table_inputs, 'load': load_by_scenario(['low', 'high'])}
        runs = sps.solve_over(dispatch_yaml, sources, axis, archive=tmp_path / 'study.zip')
        study = sps.read_archive(tmp_path / 'study.zip', tmp_path / 'study')

        assert study.axis == axis, 'the axis comes back as the value it went in as'
        assert study.records.drop(InternalColumn.RUN).equals(runs.records.drop(InternalColumn.RUN))
        assert study.records[InternalColumn.RUN].unique().to_list() == ['study'], (
            'and the archive stamped its own name on every slice, which the sweep in memory had none of'
        )
        assert study.sources['load'].columns == ['scenario', 'snapshot', 'value'], (
            'the sliced source is archived whole and tidy, the column the axis cuts on first'
        )
        differing = _attached_differently(dispatch_yaml, sources, study)
        assert not differing, f'(slice, source) pairs the archive attaches differently: {differing}'
        again = sps.solve_over(study.spec, study.sources, study.axis)
        assert again.records['objective'].to_list() == pytest.approx(runs.records['objective'].to_list()), (
            'the archive re-runs to the sweep it recorded, slice for slice'
        )

    @pytest.mark.parametrize(
        'horizon',
        [pytest.param(4, id='the-last-window-shorter'), pytest.param((2, 4, 4), id='the-first-window-shorter')],
    )
    @pytest.mark.parametrize(
        'price',
        [
            pytest.param(1.0, id='one-number'),
            pytest.param({s: float(s % 3) for s in range(10)}, id='a-map-from-label-to-value'),
            pytest.param([float(s % 3) for s in range(10)], id='a-sequence-in-label-order'),
            pytest.param(
                pl.DataFrame({'snapshot': range(10), 'value': [float(s % 3) for s in range(10)]}), id='a-table'
            ),
        ],
    )
    def test_a_windowed_sweep_runs_again_from_its_archive_whatever_shape_a_source_over_the_window_took(
        self, price: object, horizon: int | tuple[int, ...], tmp_path: Path
    ) -> None:
        """A source over the windowed dimension is cut per window whatever shape it arrived in, and archived whole."""
        spec = {**WINDOW, 'parameters': {**WINDOW['parameters'], 'price': {'dims': ['snapshot'], 'missing': 0}}}
        spec['objective'] = {'sense': 'minimize', 'expression': 'sum(p * cost) + sum(price * charge)'}
        axis = sps.EachWindow('snapshot', horizon=horizon, lookahead=0, carry={'soc_initial': 'soc'})
        sources = {**span_sources(10), 'price': price, 'soc_initial': 0.0}
        runs = sps.solve_over(spec, sources, axis, archive=tmp_path / 'roll.zip')
        archived = sps.read_archive(tmp_path / 'roll.zip', tmp_path / 'roll')

        differing = _attached_differently(spec, sources, archived)
        assert not differing, f'(window, source) pairs the archive attaches differently: {differing}'
        again = sps.solve_over(archived.spec, archived.sources, archived.axis)
        assert again.records['objective'].to_list() == pytest.approx(runs.records['objective'].to_list()), (
            'the archive re-runs to the sweep it recorded, window for window'
        )

    @pytest.mark.parametrize('windowed', [False, True], ids=['a-label-sweep', 'a-rolling-horizon'])
    def test_a_zipped_sweep_archive_holds_its_answer_as_a_directory_one_does(
        self, windowed: bool, dispatch_yaml: Path, dispatch_table_inputs, tmp_path: Path
    ) -> None:
        """A directory archive is written slice by slice and a zip packed at the end, and the two hold one layout."""
        if windowed:
            rolling_archive(tmp_path)
            sps.solve_over(WINDOW, span_sources(12), CARRIED_AXIS, archive=tmp_path / 'roll')
            name, out, laid = 'soc', tmp_path / 'roll.zip', tmp_path / 'roll'
        else:
            sources = {**dispatch_table_inputs, 'load': load_by_scenario(['low', 'high'])}
            out, laid = tmp_path / 'study.zip', tmp_path / 'study'
            for target in (out, laid):
                sps.solve_over(dispatch_yaml, sources, sps.EachLabel('scenario'), archive=target)
            name = 'p'
        with zipfile.ZipFile(out) as packed:
            archived = set(packed.namelist())
            first = pl.read_parquet(packed.read(f'answer/primal/{name}/000000.parquet'))

        assert archived == {file.relative_to(laid).as_posix() for file in laid.rglob('*') if file.is_file()}, (
            'the same files, under the same names'
        )
        assert first[InternalColumn.RUN].unique().to_list() == [out.stem], (
            'the archived file carries the run it came from'
        )
        assert first.equals(pl.read_parquet(laid / 'answer' / 'primal' / name / '000000.parquet')), (
            'and it is the file the directory holds'
        )

    @pytest.mark.parametrize('windowed', [False, True], ids=['a-label-sweep', 'a-rolling-horizon'])
    def test_a_sweep_read_off_its_archive_names_its_run_in_the_metrics_as_in_the_record(
        self, windowed: bool, dispatch_yaml: Path, dispatch_table_inputs, tmp_path: Path
    ) -> None:
        """The archive stamps `specsolve_run` on the metrics as on the record, and both read back."""
        if windowed:
            runs, name, out = rolling_archive(tmp_path), 'soc', tmp_path / 'roll.zip'
        else:
            sources = {**dispatch_table_inputs, 'load': load_by_scenario(['low', 'high'])}
            out = tmp_path / 'study.zip'
            runs, name = sps.solve_over(dispatch_yaml, sources, sps.EachLabel('scenario'), archive=out), 'p'
        saved = sps.read_archive(out, tmp_path / 'loaded')

        assert saved.primal(name).equals(runs.primal(name)), 'the answer comes back'
        assert saved.metrics.drop(InternalColumn.RUN).equals(runs.metrics.drop(InternalColumn.RUN)), (
            'and the metrics are the slices own'
        )
        assert saved.metrics[InternalColumn.RUN].unique().to_list() == [out.stem], 'naming the run they came from'
        assert saved.metrics[InternalColumn.RUN].equals(saved.records[InternalColumn.RUN]), 'as the record does'

    def test_a_reason_for_one_dual_is_not_a_reason_for_every_dual(self, tmp_path: Path) -> None:
        """A dual left out by name reads back under its name, never as the reason the whole kind is absent."""
        write_reasons(tmp_path, {'dual': {'cap_limit': 'not over the window'}}, write_whole)
        read = read_reasons(tmp_path)
        assert read == {'dual': {'cap_limit': 'not over the window'}}, 'the one name left out keeps its reason'
        assert whole_kind_reason(read, 'dual') is None, 'and the whole kind keeps its duals'


class TestARollingHorizonArchive:
    """A rolling horizon reads the same names off its archive as it does live."""

    def test_a_rolling_horizon_archive_stamps_every_table_and_reads_back_without_the_stamp(
        self, tmp_path: Path
    ) -> None:
        """The windows, their keys and their horizons all carry the run on disk, and no reader returns it."""
        out = tmp_path / 'nightly-2026-09-10.zip'
        runs = sps.solve_over(WINDOW, span_sources(12), CARRIED_AXIS, archive=out)
        loaded = sps.read_archive(out, tmp_path / 'out')
        scanned = sps.scan_archive(out, tmp_path / 'out')
        tables = sorted((tmp_path / 'out').rglob('*.parquet'))
        stamps = {
            table.relative_to(tmp_path / 'out').as_posix(): pl.read_parquet(table)[InternalColumn.RUN]
            .unique()
            .to_list()
            for table in tables
        }
        kept = {'answer/horizon.parquet', 'answer/keys.parquet', 'answer/primal/soc/000000.parquet'}

        assert kept <= stamps.keys(), 'the windows, their keys and their horizons are all archived'
        assert stamps == {table: ['nightly-2026-09-10'] for table in stamps}, 'and every one of them carries the run'
        assert loaded.primal('soc').equals(runs.primal('soc')), 'the answer read whole is the live one'
        assert scanned.scan('soc').collect().equals(runs.primal('soc')), 'and read off disk'
        assert loaded.primal('soc', per_window=True).equals(runs.primal('soc', per_window=True)), 'per window too'
        assert scanned.scan('soc', per_window=True).collect().equals(runs.primal('soc', per_window=True))
        assert loaded.evaluate('soc').equals(runs.primal('soc')), (
            "an expression valued per window off the archive is stitched through each window's horizon, stamp left out"
        )
