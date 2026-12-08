"""A sweep and its archive: written as the fold goes, resumed, rebuilt slice by slice and asked for a quantity."""

from __future__ import annotations

import json
import re
import shutil
import zipfile
import zoneinfo
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from datetime import datetime

import polars as pl
import pytest

import specsolve as sps
from specsolve import _archive_layout as archive_layout
from specsolve._answer import whole_kind_reason
from specsolve._answer.layout import read_reasons, write_reasons, write_whole
from specsolve._inputs import as_program
from specsolve._names import RUN
from specsolve._sweep import solve_over as driver
from specsolve._sweep.axes import CarryRule, Slice, as_built
from specsolve.types import Metrics, Record
from tests.conftest import (
    DISPATCH_SPEC,
    CrashError,
    answer_of,
    load_by_scenario,
    objective_alone,
    override,
    rolling_archive,
)
from tests.models import (
    CARRIED_AXIS,
    ROLLING_AXIS,
    SOLVE_OVER_ARCHIVE_CARRIED,
    SOLVE_OVER_ARCHIVE_PRICED_AXIS,
    SPENDING,
    SWEEP_GENERATORS,
    WINDOW,
    WINDOW_AXIS,
    charging_at_each_horizon_end,
    scenario_sources,
    span_sources,
)

SCENARIO = sps.EachLabel('scenario')


def _archiving(directory, **kwargs):
    """The priced rolling horizon, each window carrying its state on, archived to *directory*."""
    return sps.solve_over(SPENDING, span_sources(12), SOLVE_OVER_ARCHIVE_CARRIED, archive=directory, **kwargs)


def _the_files_under(directory):
    return {
        str(file.relative_to(directory)): file.read_bytes() for file in sorted(directory.rglob('*')) if file.is_file()
    }


class TestArchivingAsTheFoldGoes:
    @pytest.mark.parametrize(
        ('spec', 'sources', 'axis'),
        [
            pytest.param(WINDOW, span_sources, WINDOW_AXIS, id='each-window-over-the-uncut-sources'),
            pytest.param(DISPATCH_SPEC, scenario_sources, SCENARIO, id='each-label-over-the-first-slice'),
        ],
    )
    def test_a_sweep_its_assumptions_refuse_leaves_no_archive_behind(self, spec, sources, axis, tmp_path):
        """The inputs were written before the first slice refused the data, so the corrected call was refused too."""
        assumed = {**spec, 'assumptions': {'load_is_non_negative': 'load >= 0'}}
        good = sources()
        negative_at_the_start = pl.when(pl.col('snapshot') == 0).then(-1.0).otherwise(pl.col('value')).alias('value')
        bad = {**good, 'load': good['load'].with_columns(negative_at_the_start)}
        out = tmp_path / 'sweep'
        with pytest.raises(sps.errors.DataError, match="assumption 'load_is_non_negative'"):
            sps.solve_over(assumed, bad, axis, archive=out)
        assert not out.exists(), 'a refused sweep writes nothing where its archive would go'
        sps.solve_over(assumed, good, axis, archive=out)

    def test_an_archived_sweep_holds_every_kind_keeps_nothing_in_memory_and_is_done_when_asked_again(
        self, priced, builds, tmp_path
    ):
        """Every kind, the record and the metrics land per slice, and the same call reads them back and solves nothing."""
        runs = _archiving(tmp_path / 'sweep')
        out = tmp_path / 'sweep' / 'answer'
        assert sorted(p.name for p in out.iterdir()) == [
            'dual', 'expression', 'format.json', 'horizon.parquet', 'keys.parquet', 'metrics', 'primal', 'record',
            'spec.yaml', 'sweep.json',
        ], 'the three kinds, the record, the spec, the manifest, the keys, the layout it is in, and the way back'  # fmt: skip
        assert sorted(p.name for p in (out / 'expression').iterdir()) == ['spend', 'window_spend'], 'every expression'
        assert not list(tmp_path.rglob('*.part')), 'every file landed under its final name'
        keyed = {
            str(file.relative_to(out)): pl.read_parquet_schema(file)[runs.key_name]
            for file in sorted(out.rglob('*.parquet'))
            if runs.key_name in pl.read_parquet_schema(file)
        }
        assert set(keyed.values()) == {pl.Int64}, f'one type for the key, the one a Python int infers to: {keyed}'
        for table, reader, row_type in (('record', 'records', Record), ('metrics', 'metrics', Metrics)):
            written = pl.read_parquet(sorted((out / table).glob('*.parquet')))
            assert written.columns == list(row_type._fields), f'{table}: the columns a single solve writes, no key'
            assert written['slice_axis'].unique().to_list() == [runs.key_name], 'the axis the sweep is cut on'
            assert written['slice'].to_list() == [str(key) for key in runs.keys], 'each slice key as text'
            assert getattr(runs, reader).columns == [runs.key_name, *written.columns], 'what is stored is it, keyed'

        assert answer_of(runs).equals(answer_of(priced))
        assert runs.primal('soc').equals(priced.primal('soc')), 'a reader answers off the disk as off memory'
        assert runs.dual('balance').equals(priced.dual('balance'))
        assert runs.evaluate('spend').equals(priced.evaluate('spend'))
        assert runs.scan('soc', per_window=True).collect().equals(priced.primal('soc', per_window=True))
        with pytest.raises(
            sps.errors.SpecsolveError, match=r"no variable 'nope' in this sweep — it holds 'charge', 'discharge'"
        ):
            runs.scan('nope')

        built = builds(driver)
        reopened = _archiving(tmp_path / 'sweep')
        assert built == [], 'an archive the sweep finished is a sweep already done'
        assert reopened.records.equals(runs.records)
        assert reopened.scan('soc').collect().equals(priced.primal('soc'))
        assert reopened.scan('balance', 'dual').collect().equals(priced.dual('balance'))
        assert reopened.scan('spend', 'expression').collect().equals(priced.evaluate('spend'))
        pytest.importorskip('xarray')
        assert runs.to_dataset().equals(priced.to_dataset()), '`to_dataset` reads each name off the files'
        shutil.rmtree(tmp_path / 'sweep')
        with pytest.raises(FileNotFoundError):
            runs.primal('soc')

    @pytest.mark.parametrize('target', ['study', 'study.zip'], ids=['a-directory', 'a-zip'])
    def test_a_sweep_read_whole_owes_its_archive_nothing_and_a_scanned_one_reads_it(
        self, target, dispatch_yaml, dispatch_table_inputs, tmp_path
    ):
        """`scan_archive` leaves the tables on disk and owes the files every read; `read_archive` reads them in."""
        sources = {**dispatch_table_inputs, 'load': load_by_scenario(['low', 'high'])}
        expected = sps.solve_over(dispatch_yaml, sources, SCENARIO, archive=tmp_path / target).scan('p').collect()
        into = [tmp_path / 'opened'] if target.endswith('.zip') else []
        loaded = sps.read_archive(tmp_path / target, *into)
        scanned = sps.scan_archive(tmp_path / target, *into)
        assert scanned.primal('p').equals(expected), 'both read the study the archive holds'
        assert scanned.scan('p').collect().equals(loaded.primal('p')), 'and lazily'
        shutil.rmtree((into or [tmp_path / target])[0])

        assert loaded.primal('p').equals(expected), 'the sweep read whole answers off no directory at all'
        with pytest.raises(FileNotFoundError):
            scanned.primal('p')
        assert loaded.keys == scanned.keys, 'and is keyed as the sweep was solved either way'

    @pytest.mark.parametrize('target', ['study', 'study.zip'], ids=['a-directory', 'a-zip'])
    def test_an_archived_sweep_keyed_by_datetimes_in_a_time_zone_reads_back(
        self, target, dispatch_yaml, dispatch_table_inputs, tmp_path
    ):
        """An archive holds every datetime in UTC, and a record names its slice by the key's text as it was solved."""
        paris = zoneinfo.ZoneInfo('Europe/Paris')
        days = {'low': datetime(2025, 1, 1, tzinfo=paris), 'high': datetime(2025, 1, 2, tzinfo=paris)}
        by_day = load_by_scenario(list(days)).with_columns(
            pl.col('scenario').replace_strict(days, return_dtype=pl.Datetime('us', 'Europe/Paris'))
        )
        runs = sps.solve_over(
            dispatch_yaml, {**dispatch_table_inputs, 'load': by_day}, SCENARIO, archive=tmp_path / target
        )
        study = sps.read_archive(tmp_path / target, *([tmp_path / 'unpacked'] if target.endswith('.zip') else []))

        assert study.keys == runs.keys, 'the same instants, whichever zone each is written in'
        assert study.records['objective'].to_list() == runs.records['objective'].to_list()
        assert study.records['slice'].to_list() == runs.records['slice'].to_list(), 'a record names its slice as solved'
        in_utc = pl.col('scenario').dt.convert_time_zone('UTC')
        assert study.primal('p').with_columns(in_utc).equals(runs.primal('p').with_columns(in_utc)), (
            'each row keeps the instant it was solved at, as well as its value'
        )

    @pytest.mark.parametrize('windowed', [False, True], ids=['a-label-sweep', 'a-rolling-horizon'])
    def test_a_zipped_sweep_archive_holds_what_a_directory_one_does_and_names_its_run(
        self, windowed, dispatch_yaml, dispatch_table_inputs, tmp_path
    ):
        """A directory is written slice by slice and a zip packed at the end, in one layout, metrics stamped as records."""
        if windowed:
            runs = rolling_archive(tmp_path)
            sps.solve_over(WINDOW, span_sources(12), CARRIED_AXIS, archive=tmp_path / 'roll')
            name, out, laid = 'soc', tmp_path / 'roll.zip', tmp_path / 'roll'
        else:
            sources = {**dispatch_table_inputs, 'load': load_by_scenario(['low', 'high'])}
            name, out, laid = 'p', tmp_path / 'study.zip', tmp_path / 'study'
            runs = sps.solve_over(dispatch_yaml, sources, SCENARIO, archive=out)
            sps.solve_over(dispatch_yaml, sources, SCENARIO, archive=laid)
        with zipfile.ZipFile(out) as packed:
            archived = set(packed.namelist())
            first = pl.read_parquet(packed.read(f'answer/primal/{name}/000000.parquet'))
        assert archived == {file.relative_to(laid).as_posix() for file in laid.rglob('*') if file.is_file()}, (
            'the same files, under the same names'
        )
        assert first[RUN].unique().to_list() == [out.stem], 'the archived file carries the run it came from'
        assert first.equals(pl.read_parquet(laid / 'answer' / 'primal' / name / '000000.parquet')), 'the directory file'
        saved = sps.read_archive(out, tmp_path / 'loaded')
        assert saved.primal(name).equals(runs.primal(name)), 'the answer comes back'
        assert saved.metrics.drop(RUN).equals(runs.metrics.drop(RUN)), 'and the metrics are the slices own'
        assert saved.metrics[RUN].unique().to_list() == [out.stem], 'naming the run they came from'
        assert saved.metrics[RUN].equals(saved.records[RUN]), 'as the record does'

    def test_a_scenario_sweep_is_an_archive_and_runs_again(self, dispatch_yaml, dispatch_table_inputs, tmp_path):
        """The axis travels with the sweep's sources, which the archive holds whole."""
        sources = {**dispatch_table_inputs, 'load': load_by_scenario(['low', 'high'])}
        runs = sps.solve_over(dispatch_yaml, sources, SCENARIO, archive=tmp_path / 'study.zip')
        study = sps.read_archive(tmp_path / 'study.zip', tmp_path / 'study')

        assert study.axis == SCENARIO, 'the axis comes back as the value it went in as'
        assert study.records.drop(RUN).equals(runs.records.drop(RUN))
        assert study.records[RUN].unique().to_list() == ['study'], 'the archive stamped its own name on every slice'
        assert study.sources['load'].columns == ['scenario', 'snapshot', 'value'], (
            'the sliced source is archived whole and tidy, the column the axis cuts on first'
        )
        differing = _attached_differently(dispatch_yaml, sources, study)
        assert not differing, f'(slice, source) pairs the archive attaches differently: {differing}'
        again = sps.solve_over(study.spec, study.sources, study.axis)
        assert again.records['objective'].to_list() == pytest.approx(runs.records['objective'].to_list()), 're-runs it'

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
        self, price, horizon, tmp_path
    ):
        """A source over the windowed dimension is cut per window whatever shape it arrived in, and archived whole."""
        spec = override(
            WINDOW,
            **{
                'parameters.price': {'dims': ['snapshot'], 'missing': 0},
                'objective.expression': 'sum(p * cost) + sum(price * charge)',
            },
        )
        axis = sps.EachWindow('snapshot', horizon=horizon, lookahead=0, carry={'soc_initial': 'soc'})
        sources = {**span_sources(10), 'price': price, 'soc_initial': 0.0}
        runs = sps.solve_over(spec, sources, axis, archive=tmp_path / 'roll.zip')
        archived = sps.read_archive(tmp_path / 'roll.zip', tmp_path / 'roll')

        differing = _attached_differently(spec, sources, archived)
        assert not differing, f'(window, source) pairs the archive attaches differently: {differing}'
        again = sps.solve_over(archived.spec, archived.sources, archived.axis)
        assert again.records['objective'].to_list() == pytest.approx(runs.records['objective'].to_list()), 're-runs it'

    def test_a_reason_for_one_dual_is_not_a_reason_for_every_dual(self, tmp_path):
        """A dual left out by name reads back under its name, never as the reason the whole kind is absent."""
        write_reasons(tmp_path, {'dual': {'cap_limit': 'not over the window'}}, write_whole)
        read = read_reasons(tmp_path)
        assert read == {'dual': {'cap_limit': 'not over the window'}}, 'the one name left out keeps its reason'
        assert whole_kind_reason(read, 'dual') is None, 'and the whole kind keeps its duals'


def _cuts(axis, spec, sources):
    """The sources of each slice *axis* cuts for *spec*, in slice order."""
    slices, _ = axis._slice(as_program(spec), sources, axis._key_name())
    return [dict(current.sources) for current in slices]


def _attached_differently(spec, sources, archived):
    """``(slice, source)`` where a slice cut from *archived* attaches other than one cut from *sources*."""
    before = [sps.tidy(spec, cut) for cut in _cuts(archived.axis, spec, sources)]
    after = [sps.tidy(archived.spec, cut) for cut in _cuts(archived.axis, archived.spec, archived.sources)]
    return [
        (position, name)
        for position, (attached, again) in enumerate(zip(before, after, strict=True))
        for name in attached
        if not attached[name].equals(again[name])
    ]


def _a_load_raised():
    sources = scenario_sources()
    return {**sources, 'load': sources['load'].with_columns(pl.col('value') + 1.0)}


def _a_generator_added():
    added = [*SWEEP_GENERATORS, 'coal']
    return {
        **scenario_sources(),
        'generator': pl.DataFrame({'generator': added}),
        'p_max': pl.DataFrame({'generator': added, 'value': [10.0, 100.0, 0.0]}),
        'cost': pl.DataFrame({'generator': added, 'value': [1.0, 50.0, 0.0]}),
    }


#: A knapsack of whole items with a price on its budget, which a mixed-integer solve cannot give.
PRICED_KNAPSACK = {
    'dimensions': {'f': {'dtype': 'str'}},
    'parameters': {'cost': {'dims': ['f']}, 'budget': {'dims': []}},
    'variables': {'x': {'dims': ['f'], 'domain': 'integer', 'bounds': {'lower': 0, 'upper': 100}}},
    'constraints': {'budget_row': {'dims': [], 'expression': 'sum(x, over=f) <= budget'}},
    'expressions': {'price': {'dims': [], 'expression': 'dual(budget_row)'}},
    'objective': {'sense': 'maximize', 'expression': 'sum(x * cost)'},
}


class TestResuming:
    @pytest.mark.parametrize(
        ('stamped', 'refusal'),
        [
            pytest.param('answer/format.json', 'layout 99', id='the-answer'),
            pytest.param('format.json', 'spec and sources are in layout 99', id='the-spec-and-sources'),
        ],
    )
    def test_a_resume_checks_the_layout_it_is_extending_rather_than_restamping_it(self, stamped, refusal, tmp_path):
        """`archive=` at a directory an earlier build wrote is where each stamp has to hold, so none is restamped."""
        out = tmp_path / 'sweep'
        sps.solve_over(DISPATCH_SPEC, scenario_sources(), SCENARIO, archive=out)
        (out / stamped).write_text(json.dumps({'layout': 99}))
        with pytest.raises(sps.errors.LayoutError, match=refusal):
            sps.solve_over(DISPATCH_SPEC, scenario_sources(), SCENARIO, archive=out)
        assert json.loads((out / stamped).read_text()) == {'layout': 99}, (
            'the stamp it was refused over is left as found'
        )

    @pytest.mark.parametrize(
        'read', [pytest.param(sps.read_archive, id='read'), pytest.param(sps.scan_archive, id='scan')]
    )
    def test_an_interrupted_archive_reads_back_only_the_slices_it_finished(self, read, tmp_path):
        """The tables were read off every file under a name, so a slice with no record was in the answer."""
        infeasible = scenario_sources()
        infeasible['load'] = infeasible['load'].with_columns(
            pl.when(pl.col('scenario') == 'low').then(pl.col('value')).otherwise(1000.0).alias('value')
        )
        for name, sources in (('solved', scenario_sources()), ('infeasible', infeasible)):
            sps.solve_over(DISPATCH_SPEC, sources, SCENARIO, archive=tmp_path / name)
            (tmp_path / name / 'answer' / 'record' / '000001.parquet').unlink()
        stopped, unsolved = read(tmp_path / 'solved'), read(tmp_path / 'infeasible')

        assert stopped.keys == unsolved.keys == ['high', 'mid'], 'the records hold the two slices that finished'
        assert sorted(stopped.scan('p').collect()['scenario'].unique()) == stopped.keys, 'and so do the tables'
        assert not unsolved.records['has_primal'].any(), 'and where neither left a primal, none is read off no file'

    @pytest.mark.parametrize('pooled', [pytest.param(False, id='serial'), pytest.param(True, id='pooled')])
    def test_a_slice_without_its_record_is_solved_again_and_nothing_else_is_written(self, pooled, builds, tmp_path):
        """The record marks a slice done, so only the slice whose record is missing is built, its inputs left alone."""
        sps.solve_over(DISPATCH_SPEC, scenario_sources(), SCENARIO, archive=tmp_path)
        (tmp_path / 'answer' / 'record' / '000001.parquet').unlink()
        inputs = [
            *sorted((tmp_path / 'sources').glob('*.parquet')),
            *(tmp_path / f for f in ('spec.yaml', 'axis.json', 'format.json')),
        ]
        written = {file.name: file.stat().st_mtime_ns for file in inputs}
        built = builds(driver)
        with ThreadPoolExecutor(2) if pooled else ThreadPoolExecutor(1) as pool:
            resumed = sps.solve_over(
                DISPATCH_SPEC, scenario_sources(), SCENARIO, executor=pool if pooled else None, archive=tmp_path
            )
        assert len(built) == 1, 'the slice without its record is the one built'
        assert resumed.keys == ['high', 'low', 'mid'], 'the sweep comes back whole and in order'
        assert {file.name: file.stat().st_mtime_ns for file in inputs} == written, 'no input was written again'

    @pytest.mark.parametrize(
        ('first', 'second', 'named'),
        [
            pytest.param(
                (DISPATCH_SPEC, scenario_sources(), SCENARIO), (DISPATCH_SPEC, _a_load_raised(), SCENARIO),
                'sources/load.parquet', id='a parameter',
            ),
            pytest.param(
                (DISPATCH_SPEC, scenario_sources(), SCENARIO), (DISPATCH_SPEC, _a_generator_added(), SCENARIO),
                'sources/generator.parquet', id="a dimension's labels",
            ),
            pytest.param(
                (DISPATCH_SPEC, scenario_sources(), SCENARIO),
                (override(DISPATCH_SPEC, **{'objective.expression': 'sum(p * cost) * 2'}), scenario_sources(), SCENARIO),
                'spec.yaml', id='the spec',
            ),
            pytest.param(
                (SPENDING, span_sources(12), SOLVE_OVER_ARCHIVE_CARRIED),
                (SPENDING, span_sources(12), SOLVE_OVER_ARCHIVE_PRICED_AXIS),
                'axis.json', id='the carry',
            ),
            pytest.param(
                (SPENDING, span_sources(12), SOLVE_OVER_ARCHIVE_CARRIED),
                (SPENDING, span_sources(12), replace(SOLVE_OVER_ARCHIVE_CARRIED, lookahead=2)),
                'axis.json', id='the lookahead',
            ),
        ],
    )  # fmt: skip
    def test_a_resume_from_other_inputs_is_refused_and_touches_nothing(self, first, second, named, tmp_path):
        """A resume rewrote the inputs with the second call's, and the manifest had neither carry nor lookahead."""
        sps.solve_over(*first, archive=tmp_path)
        (tmp_path / 'answer' / 'record' / '000001.parquet').unlink()
        before = _the_files_under(tmp_path)
        with pytest.raises(sps.errors.SpecsolveError, match=re.escape(named)):
            sps.solve_over(*second, archive=tmp_path)
        assert _the_files_under(tmp_path) == before, 'the directory is left byte for byte as it was found'

    @pytest.mark.parametrize(
        ('there', 'refusal'),
        [
            pytest.param('a file of its own', 'already holds something', id='a-file-of-the-callers'),
            pytest.param('a single solve', 'already holds something', id='a-single-solve'),
            pytest.param('another sweep', 'holds a sweep keyed by', id='another-sweep'),
        ],
    )
    def test_a_directory_that_holds_something_else_is_refused_and_left_as_found(
        self, there, refusal, dispatch_yaml, dispatch_table_inputs, tmp_path
    ):
        """An empty directory is written into, and one holding something is refused, since an archive never merges."""
        out = tmp_path / 'case'
        if there == 'a file of its own':
            out.mkdir()
            (out / 'mine.txt').write_text('not an archive')
        elif there == 'a single solve':
            out.mkdir()
            sps.solve(dispatch_yaml, dispatch_table_inputs, archive=out).close()
        else:
            _archiving(out)
        before = _the_files_under(out)
        with pytest.raises(sps.errors.SpecsolveError, match=refusal):
            if there == 'a file of its own':
                sps.solve(dispatch_yaml, dispatch_table_inputs, archive=out)
            else:
                sps.solve_over(DISPATCH_SPEC, scenario_sources(), SCENARIO, archive=out)
        assert _the_files_under(out) == before, 'and what was there is left byte for byte'

    @pytest.mark.parametrize('lost', ['keys.parquet', 'horizon.parquet'])
    def test_an_archive_stamped_halfway_is_stamped_again_rather_than_resumed(self, monkeypatch, tmp_path, lost):
        """``sweep.json`` was written first, so a crash before the files beside it left a directory read as stamped."""
        write = archive_layout.write_whole

        def crashing(table, path):
            if path.name == lost:
                raise CrashError
            write(table, path)

        out = tmp_path / 'sweep'
        with monkeypatch.context() as patched:
            patched.setattr(archive_layout, 'write_whole', crashing)
            with pytest.raises(CrashError):
                sps.solve_over(WINDOW, span_sources(8), WINDOW_AXIS, archive=out)
        ran = sps.solve_over(WINDOW, span_sources(8), WINDOW_AXIS, archive=out)
        assert sps.scan_archive(out).records.drop('specsolve_run').equals(ran.records.drop('specsolve_run'))

    @pytest.mark.parametrize(
        ('spec', 'sources', 'axis', 'name', 'asked'),
        [
            pytest.param(DISPATCH_SPEC, scenario_sources, SCENARIO, 'p', {}, id='a-label-sweep'),
            pytest.param(SPENDING, span_sources, SOLVE_OVER_ARCHIVE_CARRIED, 'soc', {'start': None}, id='a-carry-cold'),
        ],
    )
    def test_an_archived_sweep_resumes_after_the_slice_that_failed(
        self, spec, sources, axis, name, asked, builds, monkeypatch, tmp_path
    ):
        """The third slice fails; the second run reads the two before it off the disk, a carry its state too."""
        answered = driver._answers
        seen: list[int] = []

        def two_then_fail(*args):
            if len(seen) == 2:
                raise RuntimeError('the box went away')
            seen.append(1)
            return answered(*args)

        with monkeypatch.context() as patched:
            patched.setattr(driver, '_answers', two_then_fail)
            with pytest.raises(RuntimeError, match='went away'):
                sps.solve_over(spec, sources(), axis, archive=tmp_path, **asked)
        fresh = sps.solve_over(spec, sources(), axis, **asked)
        assert sps.scan_archive(tmp_path).keys == fresh.keys[:2], (
            'the interrupted archive is keyed by the two it finished'
        )

        built = builds(driver)
        resumed = sps.solve_over(spec, sources(), axis, archive=tmp_path, **asked)
        assert len(built) == 1, 'only what is left is built, once'
        assert answer_of(resumed).equals(answer_of(fresh))
        assert resumed.scan(name).collect().equals(fresh.primal(name))
        if isinstance(axis, sps.EachWindow):
            assert resumed.scan(name, per_window=True).collect().equals(fresh.primal(name, per_window=True))
        loads = fresh.metrics['solver_instances'].to_list()
        loads[2] = 1
        assert resumed.metrics['solver_instances'].to_list() == loads, (
            'the two read back are the record they left, and the third loads where the uninterrupted run updated'
        )

    def test_a_resumed_sweep_keeps_the_reasons_of_the_slices_it_reads_back(self, monkeypatch, tmp_path):
        """A slice's reasons land before the record that marks it done, so a resume that solves nothing has them."""
        sources = {
            'f': ['a', 'b'],
            'cost': pl.DataFrame({'f': ['a', 'b'], 'value': [1.0, 2.0]}),
            'budget': pl.DataFrame({'draw': [1, 2], 'value': [5.0, 7.0]}),
        }
        out = tmp_path / 'case'
        write = archive_layout.write_whole

        def stops_after_the_last_record(table, path):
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

    def test_a_slice_solved_again_leaves_none_of_its_first_attempt(self, monkeypatch, tmp_path):
        """The retry wrote only the tables it produced, so a primal its first attempt left was read as the answer."""
        sps.solve_over(DISPATCH_SPEC, scenario_sources(), SCENARIO, archive=tmp_path)
        (tmp_path / 'answer' / 'record' / '000001.parquet').unlink()
        answered = driver._answers

        def without_a_primal(result):
            answer = answered(result)
            return replace(answer, tables={kind: held for kind, held in answer.tables.items() if kind != 'primal'})

        monkeypatch.setattr(driver, '_answers', without_a_primal)
        resumed = sps.solve_over(DISPATCH_SPEC, scenario_sources(), SCENARIO, archive=tmp_path)
        assert sorted(resumed.scan('p').collect()['scenario'].unique()) == ['high', 'mid'], (
            "the retried slice wrote no primal, so its first attempt's is gone"
        )


#: Two draws chained by a carry that switches a variable off: `p` exists only while `seed` is positive.
SWITCHED_OFF = {
    'dimensions': {'g': {'dtype': 'str'}},
    'parameters': {'seed': {'dims': []}, 'demand': {'dims': []}},
    'variables': {
        'state': {'dims': [], 'bounds': {'lower': 0, 'upper': 0}},
        'p': {'dims': ['g'], 'bounds': {'lower': 0, 'upper': 10}, 'where': 'seed > 0'},
        'q': {'dims': [], 'bounds': {'lower': 0, 'upper': 100}},
    },
    'constraints': {'meet': {'dims': [], 'expression': 'q >= demand'}},
    'objective': {'sense': 'minimize', 'expression': 'q + state + sum(p)'},
}

#: Three snapshots kept and three looked ahead, the state of charge handed on.
OVERLAPPING = sps.EachWindow('snapshot', horizon=3, lookahead=3, carry={'soc_initial': 'soc'})


class TestBuildSlice:
    def test_one_slice_of_a_sweep_builds_alone_and_starts_from_the_carried_parameter_its_sources_give(self):
        """Each window built alone reaches the sweep's optimum, and under a carry from the level its sources give."""
        sources = span_sources(12)
        axis = sps.EachWindow('snapshot', horizon=3, lookahead=3)
        sweep = sps.solve_over(WINDOW, sources, axis)
        assert sweep.keys == [0, 3, 6, 9], 'one slice per window, keyed by where it starts'
        with sps.build_slice(WINDOW, sources, axis.to_dict(), 3) as model:
            assert str(model.row('soc_open', snapshot=3)).startswith('soc_open[snapshot=3]'), (
                'one window builds alone, its axis given as the plain data solve_over takes too'
            )
        alone = [objective_alone(WINDOW, sources, axis, key) for key in sweep.keys]
        assert alone == pytest.approx(sweep.records['objective'].to_list()), 'each window alone is the one swept'

        carried = sps.solve_over(WINDOW, sources, OVERLAPPING)
        solved = carried.records['objective'][1]
        ended_at = carried.primal('soc').filter(pl.col('snapshot') == 2).select('value')
        assert objective_alone(WINDOW, {**sources, 'soc_initial': ended_at}, OVERLAPPING, 3) == pytest.approx(solved), (
            'the second window, from the level the first ended at'
        )
        full = pl.DataFrame({'value': [100.0]})
        assert objective_alone(WINDOW, {**sources, 'soc_initial': full}, OVERLAPPING, 3) < solved - 1.0, (
            'and from a full store it is a cheaper window than the sweep solved'
        )

    @pytest.mark.parametrize(
        ('over', 'without', 'key', 'refusal'),
        [
            pytest.param('snapshot', None, 0, 'over= takes EachLabel or EachWindow', id='no-axis'),
            pytest.param(
                sps.EachLabel('snapshot'),
                None,
                0,
                "EachLabel('snapshot') squeezes 'snapshot' out of every source, and the spec declares it",
                id='an-axis-the-spec-does-not-allow',
            ),
            pytest.param(OVERLAPPING, 'soc_initial', 0, "supply 'soc_initial' in sources as the seed", id='a-carry-with-no-seed'),
            pytest.param(
                sps.EachWindow('snapshot', horizon=3, lookahead=0, key_name='snapshot'),
                None,
                0,
                "key_name='snapshot' is a dimension the spec declares",
                id='a-key-name-that-is-a-dimension',
            ),
            pytest.param(
                sps.EachWindow('snapshot', horizon=3, lookahead=0),
                None,
                99,
                'key=99 is no slice of this axis, whose 4 slices are keyed 0, 3, 6, 9.',
                id='a-key-that-is-no-slice-of-few',
            ),
            pytest.param(
                sps.EachWindow('snapshot', horizon=1, lookahead=0),
                None,
                99,
                'key=99 is no slice of this axis, whose 12 slices are keyed 0, 1, 2, 3, 4 and 7 more.',
                id='a-key-that-is-no-slice-of-many',
            ),
        ],
    )  # fmt: skip
    def test_build_slice_refuses_the_axis_the_carry_and_the_key_solve_over_would_not_cut(
        self, over, without, key, refusal
    ):
        """One slice is built as the sweep builds it, so what the sweep refuses is refused here, and a key names a cut."""
        sources = {name: source for name, source in span_sources().items() if name != without}
        with pytest.raises(sps.errors.SpecsolveError, match=re.escape(refusal)):
            sps.build_slice(WINDOW, sources, over, key)

    @pytest.mark.parametrize(
        'read',
        [
            pytest.param(lambda sweep, archived: sweep, id='the-sweep-as-it-came-back'),
            pytest.param(lambda sweep, archived: sps.scan_archive(archived), id='its-archive-scanned'),
            pytest.param(lambda sweep, archived: sps.read_archive(archived), id='its-archive-read'),
        ],
    )
    def test_a_slice_of_a_carried_sweep_is_built_as_the_sweep_built_it_given_the_sweep(self, read, tmp_path):
        """Under a carry a window after the first is built from what the one before it left, which the sweep holds."""
        sources = charging_at_each_horizon_end()
        sweep = sps.solve_over(WINDOW, sources, OVERLAPPING, archive=tmp_path / 'runs')
        solved = sweep.records['objective'].to_list()

        from_the_seed = [objective_alone(WINDOW, sources, OVERLAPPING, key) for key in sweep.keys]
        assert from_the_seed[0] == pytest.approx(solved[0]), 'the first window is built from the seed either way'
        assert from_the_seed[1] != pytest.approx(solved[1]), 'and the second, from the seed, is another model'

        held = read(sweep, tmp_path / 'runs')
        as_the_sweep_built = [objective_alone(WINDOW, sources, OVERLAPPING, key, sweep=held) for key in sweep.keys]
        assert as_the_sweep_built == pytest.approx(solved), 'each window built alone is the window the sweep solved'
        full = {**sources, 'soc_initial': pl.DataFrame({'value': [100.0]})}
        assert objective_alone(WINDOW, full, OVERLAPPING, 3, sweep=held) == pytest.approx(solved[1]), (
            'the sweep says what the window started from, whatever the sources hold'
        )

    def test_the_window_a_carried_sweep_stopped_at_builds_alone_and_none_after_it(self, tmp_path):
        """The second window cannot meet a load beyond every generator, leaves nothing to carry, and stops the sweep."""
        sources = span_sources()
        beyond = sources['load'].with_columns(
            pl.when(pl.col('snapshot').is_between(6, 8)).then(pl.col('value') + 1_000).otherwise(pl.col('value'))
        )
        stopped = {**sources, 'load': beyond}
        with pytest.raises(sps.errors.SpecsolveError, match='leaves nothing to carry'):
            sps.solve_over(WINDOW, stopped, OVERLAPPING, archive=tmp_path / 'runs')
        ran = sps.scan_archive(tmp_path / 'runs')
        assert ran.keys == [0, 3], 'the window that solved, and the one the sweep stopped at'
        with sps.build_slice(WINDOW, stopped, OVERLAPPING, 3, sweep=ran) as model:
            assert model.solve().termination_condition == 'infeasible', 'built alone, it is the window that failed'

        before_left_nothing = "slice 3 terminated infeasible in sweep=, so it left no ['soc'] to build slice 6 from."
        with pytest.raises(sps.errors.SpecsolveError, match=re.escape(before_left_nothing)):
            sps.build_slice(WINDOW, stopped, OVERLAPPING, 6, sweep=ran)
        never_ran = (
            "sweep= did not run slice 6, the one before 9, so it holds no ['soc'] to build slice 9 from. "
            'It ran 2 slice(s), keyed 0, 3.'
        )
        with pytest.raises(sps.errors.SpecsolveError, match=re.escape(never_ran)):
            sps.build_slice(WINDOW, stopped, OVERLAPPING, 9, sweep=ran)

    def test_an_archived_sweep_rebuilds_each_slice_with_the_carry_it_was_solved_with(self, tmp_path):
        """The first draw leaves `seed` at 0 so the second builds no `p`, which a rebuild from the first seed wanted."""
        sources = {
            'g': ['a', 'b'],
            'seed': pl.DataFrame({'value': [1.0]}),
            'demand': pl.DataFrame({'draw': [1, 2], 'value': [3.0, 4.0]}),
        }
        live = sps.solve_over(
            SWITCHED_OFF, sources, sps.EachLabel('draw', carry={'seed': 'state'}), archive=tmp_path / 's'
        )
        assert live.primal('p')['draw'].unique().to_list() == [1], 'the second draw builds no p'
        read = sps.read_archive(tmp_path / 's').evaluate('state + q').sort('draw')
        assert read['value'].to_list() == [3.0, 4.0], 'each draw read against the model it was solved as'

    def test_a_slice_is_built_from_its_cut_and_what_the_one_before_handed_on(self):
        """`as_built` threads a carry for every caller, and asks for a slice's primal only when the next is wanted."""
        slices = [Slice(key, {'seed': f'the seed of {key}', 'own': key}, cut=lambda table: table) for key in 'abc']
        asked: list[object] = []

        def primals_of(before):
            asked.append(before.key)
            return {'state': pl.DataFrame({'value': [float(len(asked))]})}

        walk = as_built(slices, {'seed': CarryRule('state', None)}, primals_of)
        first = next(walk)
        assert (first.key, first.sources['seed'], asked) == ('a', 'the seed of a', []), 'its own cut, no primal asked'
        rest = list(walk)
        assert asked == ['a', 'b'], 'each slice is asked once the next one is, and the last never'
        assert [built.sources['seed'].item() for built in rest] == [1.0, 2.0], 'each takes what the one before left'
        assert [built.sources['own'] for built in rest] == ['b', 'c'], 'beside its own cut of everything else'


class TestEvaluateAcrossASweep:
    @pytest.mark.parametrize('target', ['study', 'study.zip'], ids=['a-directory', 'a-zip'])
    def test_a_sweep_archive_evaluates_a_quantity_the_file_never_named_at_each_slice(self, target, tmp_path):
        """A label sweep's answer is its slices, so the archive alone puts each back against its model, no re-solve."""
        expr = 'sum(p * cost, over=generator)'
        runs = sps.solve_over(DISPATCH_SPEC, scenario_sources(), SCENARIO, archive=tmp_path / target)
        zipped = target.endswith('.zip')
        whole = sps.read_archive(tmp_path / target, *([tmp_path / 'whole'] if zipped else []))
        scanned = sps.scan_archive(tmp_path / target, *([tmp_path / 'scan'] if zipped else []))
        swept = whole.evaluate(expr)
        assert scanned.evaluate(expr).equals(swept), 'a scanned sweep evaluates against the tables on disk alike'
        for key in whole.keys:
            with sps.build_slice(DISPATCH_SPEC, scenario_sources(), SCENARIO, key) as model:
                live = model.solve().evaluate(expr)
            got = swept.filter(pl.col(whole.key_name) == key).drop(whole.key_name)
            columns = live.columns[:-1]
            assert got.sort(columns).equals(live.sort(columns)), f'slice {key!r} evaluates at its own primal'
        by_hand = runs.scan('p').collect().group_by('scenario', 'snapshot').agg(pl.col('value').sum())
        valued = scanned.evaluate('sum(p, over=generator)')
        assert valued.sort('scenario', 'snapshot').equals(by_hand.sort('scenario', 'snapshot')), (
            'each slice valued at its own solution, keyed by it'
        )

    def test_a_live_sweep_has_no_model_to_evaluate_against(self):
        """A live sweep keeps no model, so an undeclared expression names the archive and a declared one still reads."""
        spec = override(DISPATCH_SPEC, **{'expressions.spend': 'sum(p * cost, over=generator)'})
        runs = sps.solve_over(spec, scenario_sources(), SCENARIO)
        with pytest.raises(sps.errors.SpecsolveError, match='no model behind it') as refused:
            runs.evaluate('sum(p, over=generator)')
        assert 'archive=' in str(refused.value), 'the refusal names what gives a sweep its models back'
        assert 'read_archive' in str(refused.value), 'and where the sweep that reads any expression comes from'
        assert 'sps.solve(' not in str(refused.value), (
            "one solve of a sweep's sources is another question, and here it is refused: they hold a row per scenario"
        )
        assert runs.evaluate('spend')['scenario'].n_unique() == len(runs), 'a declared name answers, stitched'

    def test_a_rolling_horizon_archive_evaluates_as_an_answer_and_refuses_what_has_none(self, tmp_path):
        """`evaluate` stitches as `primal` does, so a total per window reads per window and a carried value not at all."""
        sps.solve_over(
            WINDOW, span_sources(), replace(WINDOW_AXIS, carry={'soc_initial': 'soc'}), archive=tmp_path / 'r.zip'
        )
        answer = sps.read_archive(tmp_path / 'r.zip', tmp_path / 'roll')
        reindexed = answer.evaluate('sum(p, over=generator)')
        assert reindexed.columns == ['snapshot', 'value'], 'the sliced dimension is restored and the slice key dropped'
        by_hand = answer.primal('p').group_by('snapshot').agg(pl.col('value').sum()).sort('snapshot')
        assert reindexed.sort('snapshot').equals(by_hand.select('snapshot', 'value')), 'the primal summed by hand'
        assert answer.evaluate('sum(p * cost)', per_window=True).height == len(answer), 'one total per window'
        with pytest.raises(sps.errors.SpecsolveError, match=r"no answer over 'snapshot'.*per_window=True"):
            answer.evaluate('sum(p * cost)')
        with pytest.raises(sps.errors.SpecsolveError, match='carried'):
            answer.evaluate('soc_initial')


#: The window model with a capacity that is not over the windowed dimension,
#: so each window solves one and it has no answer over `snapshot`.
CAPPED = override(
    WINDOW,
    **{
        'variables.cap': {'dims': ['generator'], 'bounds': {'lower': 0}},
        'constraints.capped': {'dims': ['snapshot', 'generator'], 'expression': 'p <= cap'},
        'constraints.cap_limit': {'dims': ['generator'], 'expression': 'cap <= 50'},
    },
)


class TestARollingHorizonArchive:
    @pytest.mark.parametrize('suffix', ['.zip', ''], ids=['a-zip', 'a-directory'])
    def test_a_rolling_horizon_archive_stamps_every_table_and_reads_its_windows_back_without_the_stamp(
        self, suffix, tmp_path
    ):
        """A zip packed at the end or a directory written as the fold went: its windows, keys and horizons all read."""
        out = tmp_path / f'nightly-2026-09-10{suffix}'
        runs = sps.solve_over(WINDOW, span_sources(12), CARRIED_AXIS, archive=out)
        into = [tmp_path / 'out'] if suffix else []
        loaded, scanned = sps.read_archive(out, *into), sps.scan_archive(out, *into)
        laid = (into or [out])[0]
        stamps = {
            table.relative_to(laid).as_posix(): pl.read_parquet(table)[RUN].unique().to_list()
            for table in sorted(laid.rglob('*.parquet'))
        }
        kept = {'answer/horizon.parquet', 'answer/keys.parquet', 'answer/primal/soc/000000.parquet'}
        assert kept <= stamps.keys(), 'the windows, their keys and their horizons are all archived'
        assert stamps == {table: ['nightly-2026-09-10'] for table in stamps}, 'and every one of them carries the run'

        assert loaded.axis == CARRIED_AXIS, 'the axis reads back with its carry'
        assert all(RUN not in source.columns for source in loaded.sources.values()), 'a source read back is as given'
        assert loaded.primal('soc').equals(runs.primal('soc')), 'the answer read whole is the live one'
        assert scanned.scan('soc').collect().equals(runs.primal('soc')), 'and read off disk'
        assert loaded.primal('soc', per_window=True).equals(runs.primal('soc', per_window=True)), 'per window too'
        assert scanned.scan('soc', per_window=True).collect().equals(runs.primal('soc', per_window=True))
        assert loaded.dual('balance', per_window=True).equals(runs.dual('balance', per_window=True))
        assert loaded.evaluate('soc').equals(runs.primal('soc')), 'stitched per window, stamp left out'

    @pytest.mark.parametrize('suffix', ['.zip', ''], ids=['a-zip', 'a-directory'])
    def test_a_rolling_horizon_whose_windows_wrote_nothing_says_so_off_its_archive(self, suffix, tmp_path):
        """Every window infeasible, so none writes a table, and `per_window=True` says so as the live sweep does."""
        sources = span_sources(12)
        sources['load'] = sources['load'].with_columns(pl.col('value') + 1_000)
        out = tmp_path / f'roll{suffix}'
        runs = sps.solve_over(WINDOW, sources, ROLLING_AXIS, archive=out)
        with pytest.raises(sps.errors.SpecsolveError) as live:
            runs.primal('soc', per_window=True)
        assert 'holds no variable tables at all' in str(live.value), 'no window solved, and the live sweep says so'

        with pytest.raises(sps.errors.SpecsolveError) as read:
            sps.read_archive(out, *([tmp_path / 'read'] if suffix else [])).primal('soc', per_window=True)
        with pytest.raises(sps.errors.SpecsolveError) as scanned:
            sps.scan_archive(out, *([tmp_path / 'scan'] if suffix else [])).scan('soc', per_window=True)
        assert str(read.value) == str(scanned.value) == str(live.value), 'the archive says what the live sweep says'

    @pytest.mark.parametrize(
        ('spec', 'kind', 'name'),
        [
            pytest.param(SPENDING, 'expression', 'window_spend', id='an-expression-reduced-over-the-window'),
            pytest.param(CAPPED, 'primal', 'cap', id='a-variable-not-over-the-window'),
            pytest.param(CAPPED, 'dual', 'cap_limit', id='a-constraint-not-over-the-window'),
        ],
    )
    def test_a_name_with_no_answer_has_none_live_or_off_the_archive_and_reads_per_window(
        self, spec, kind, name, tmp_path
    ):
        """A quantity a rolling horizon cannot stitch has no answer off the archive either, and `to_dataset` leaves it out."""
        runs = rolling_archive(tmp_path, spec)
        loaded = sps.read_archive(tmp_path / 'roll.zip', tmp_path / 'loaded')
        read = {'expression': 'evaluate', 'primal': 'primal', 'dual': 'dual'}[kind]
        with pytest.raises(sps.errors.SpecsolveError, match=r'not over the windowed dimension.*per_window=True'):
            getattr(loaded, read)(name, per_window=False)
        assert getattr(loaded, read)(name, per_window=True).equals(getattr(runs, read)(name, per_window=True)), (
            'per window it is all there'
        )

        pytest.importorskip('xarray')
        live = runs.to_dataset(kind=kind)
        assert live.equals(loaded.to_dataset(kind=kind)), 'every name with an answer, read live or off the archive'
        assert name not in live.data_vars, 'the name with no answer over the window is left out of both'
        assert name in runs.to_dataset(kind=kind, per_window=True).data_vars, 'and per window it is read'
        with pytest.raises(sps.errors.SpecsolveError, match='not over the windowed dimension'):
            runs.to_dataset(name, kind=kind)

    def test_a_kind_with_no_answer_over_the_window_names_what_it_left_out(self, tmp_path):
        """Every slice solved, so `to_dataset()` names the expression it could not stitch and blames no solve."""
        window_total = override(
            WINDOW, **{'expressions.window_spend': 'sum(sum(p * cost, over=generator), over=snapshot)'}
        )
        runs = rolling_archive(tmp_path, window_total)
        for sweep in (runs, sps.read_archive(tmp_path / 'roll.zip', tmp_path / 'loaded')):
            with pytest.raises(sps.errors.SpecsolveError, match=r'window_spend.*not over the windowed dimension'):
                sweep.to_dataset(kind='expression')
