"""A sweep and its archive: written as the fold goes, resumed, rebuilt slice by slice and asked for a quantity."""

from __future__ import annotations

import json
import math
import re
import shutil
import warnings
import zipfile
import zoneinfo
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from datetime import datetime
from typing import TYPE_CHECKING

import numpy as np
import polars as pl
import pytest
from mathspec import override, to_spec

import specsolve as sps
from specsolve import _archive_layout as archive_layout
from specsolve._answer import Answer, whole_kind_reason
from specsolve._answer import layout as answer_layout
from specsolve._answer.layout import read_reasons, write_reasons
from specsolve._inputs import as_program
from specsolve._sinks import SOLVERS
from specsolve._sources import as_sources
from specsolve._sweep import solve_over as driver
from specsolve._sweep import sweep as sweep_module
from specsolve._sweep.axes import CarryRule, Slice, as_built
from specsolve.types import Metrics, Record
from tests.helpers import (
    EXECUTORS,
    CrashError,
    answer_of,
    entered,
    named_spec,
    objective_alone,
    rolling_archive,
    with_dimension,
)
from tests.models import (
    CARRIED_AXIS,
    DISPATCH_BY_SCENARIO,
    DISPATCH_SPEC,
    DISPATCH_YAML,
    OUTPUTS_SCENARIO,
    ROLLING_AXIS,
    SCENARIO_DISPATCH,
    SOLVE_OVER_ARCHIVE_PRICED_AXIS,
    SPENDING,
    SWEEP_GENERATORS,
    WINDOW,
    WINDOW_AXIS,
    charging_at_each_horizon_end,
    dispatch_by_scenario,
    dispatch_table_inputs,
    load_by_scenario,
    one_scenario,
    scenario_sources,
    span_sources,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping
    from pathlib import Path


SOLVE_OVER_ARCHIVE_CARRIED = replace(SOLVE_OVER_ARCHIVE_PRICED_AXIS, carry={'soc_initial': 'soc'})


def solve_over_archive_scenarios(spec: dict = SCENARIO_DISPATCH, sources: dict | None = None):
    """The scenario sweep of *spec* over *sources*, archived where it is given."""
    return lambda out: sps.solve_over(spec, sources or scenario_sources(), sps.EachLabel('scenario'), archive=out)


SCENARIO = sps.EachLabel('scenario')

#: An assumption the data is checked against at the first slice.
LOAD_IS_NON_NEGATIVE = {'assumptions': {'load_is_non_negative': 'load >= 0'}}


def _archiving(directory, **kwargs):
    """The priced rolling horizon, each window carrying its state on, archived to *directory*."""
    return sps.solve_over(SPENDING, span_sources(12), SOLVE_OVER_ARCHIVE_CARRIED, archive=directory, **kwargs)


#: The storage window over hours, with a price on the energy its store keeps, which leaves it one optimum.
BY_THE_HOUR = named_spec(
    'solve_over_window_by_the_hour', {'objective': {'expression': 'sum(p * cost) + sum(soc) * 0.01'}}
)
BY_THE_HOUR_AXIS = sps.EachWindow('snapshot', horizon=4, lookahead=2)
BY_THE_HOUR_CARRIED = replace(BY_THE_HOUR_AXIS, carry={'soc_initial': 'soc'})


def _by_the_hour(zone: str | None) -> dict[str, object]:
    """`span_sources` over twelve hours, in *zone* where one is given."""
    hours = pl.Series('snapshot', [datetime(2030, 1, 1, hour) for hour in range(12)])
    hours = hours if zone is None else hours.dt.replace_time_zone(zone)
    sources = span_sources(12)
    return {**sources, 'snapshot': hours, 'load': sources['load'].with_columns(hours)}


def _the_files_under(directory):
    return {
        str(file.relative_to(directory)): file.read_bytes() for file in sorted(directory.rglob('*')) if file.is_file()
    }


def _a_load_raised():
    sources = scenario_sources()
    return {**sources, 'load': sources['load'].with_columns(pl.col('value') + 1.0)}


def _a_generator_added() -> dict[str, object]:
    added = [*SWEEP_GENERATORS, 'coal']
    return {
        **scenario_sources(),
        'generator': pl.DataFrame({'generator': added}),
        'p_max': pl.DataFrame({'generator': added, 'value': [10.0, 100.0, 0.0]}),
        'cost': pl.DataFrame({'generator': added, 'value': [1.0, 50.0, 0.0]}),
    }


INTEGER = named_spec('archive_integer')

SWITCHED_OFF = named_spec('solve_over_archive_switched_off')


def _stopped_at_the_second_window(archived) -> tuple[sps.EachWindow, dict[str, object]]:
    """A carried sweep run to where it stops: its second window cannot meet a load beyond every generator."""
    axis = sps.EachWindow('snapshot', horizon=3, lookahead=3, carry={'soc_initial': 'soc'})
    sources = span_sources()
    beyond = sources['load'].with_columns(
        pl.when(pl.col('snapshot').is_between(6, 8)).then(pl.col('value') + 1_000).otherwise(pl.col('value'))
    )
    stopped = {**sources, 'load': beyond}
    with pytest.raises(sps.errors.SpecsolveError, match='leaves nothing to carry'):
        sps.solve_over(WINDOW, stopped, axis, archive=archived)
    return axis, stopped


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


#: The window model with a capacity that is not over the windowed dimension,
#: so each window solves one and it has no answer over `snapshot`.
CAPPED = override(
    WINDOW,
    [
        {
            'variables': {'cap': {'dims': ['generator'], 'bounds': {'lower': 0}}},
            'constraints': {
                'capped': {'dims': ['snapshot', 'generator'], 'expression': 'p <= cap'},
                'cap_limit': {'dims': ['generator'], 'expression': 'cap <= 50'},
            },
        }
    ],
)


class TestContract:
    class TestArchivingAsTheFoldGoes:
        def test_an_archived_sweep_holds_every_kind_keeps_nothing_in_memory_and_is_done_when_asked_again(
            self, priced, builds, tmp_path
        ):
            """Every kind, the record and the metrics land per slice, and the same call reads them back and solves nothing (#2386)."""
            runs = _archiving(tmp_path / 'sweep')
            out = tmp_path / 'sweep' / 'answer'
            assert sorted(p.name for p in out.iterdir()) == [
                'dual', 'expression', 'format.json', 'horizon.parquet', 'keys.parquet', 'metrics', 'primal', 'record',
                'sweep.json',
            ], (
                'the three kinds, the record, the manifest, the keys, the layout it is in, and the way back; the spec is '
            "the archive's, beside answer/"
            )  # fmt: skip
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
            assert runs.scan('soc', per_window=True).collect().equals(priced.primal('soc', per_window=True))

            built = builds(driver)
            reopened = _archiving(tmp_path / 'sweep')
            assert built == [], 'an archive the sweep finished is a sweep already done'
            assert reopened.records.equals(runs.records)
            assert reopened.scan('spend', 'expression').collect().equals(priced.evaluate('spend'))
            shutil.rmtree(tmp_path / 'sweep')
            with pytest.raises(FileNotFoundError):
                runs.primal('soc')

        def test_scan_reads_an_in_memory_sweep_too(self, sweep):
            """`scan` means the same on both, so code written for an archived sweep runs unchanged on one in memory."""
            assert sweep.scan('p').collect().equals(sweep.primal('p'))
            with pytest.raises(sps.errors.SpecsolveError, match="no variable 'nope'"):
                sweep.scan('nope')
            with pytest.raises(sps.errors.SpecsolveError, match='primal, dual, expression'):
                sweep.scan('p', 'objective')

        def test_a_slice_written_in_another_layout_is_refused_by_name(self, tmp_path):
            """A resume reads a slice's record back as values, so a file short of a column is refused by name."""
            _archiving(tmp_path / 'sweep')
            first = min((tmp_path / 'sweep' / 'answer' / 'metrics').glob('*.parquet'))
            pl.read_parquet(first).drop('solver_instances').write_parquet(first)

            with pytest.raises(sps.errors.LayoutError, match=r"000000\.parquet' is short of \['solver_instances'\]"):
                _archiving(tmp_path / 'sweep')

        def test_scan_on_an_archived_sweep_says_what_it_does_hold(self, tmp_path):
            """A name no slice wrote has no directory, and the message lists the names that do."""
            runs = _archiving(tmp_path)
            with pytest.raises(
                sps.errors.SpecsolveError, match=r"no variable 'nope' in this sweep — it holds 'charge', 'discharge'"
            ):
                runs.scan('nope')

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

        def test_an_archived_result_carries_the_row_a_sweep_keys(self, sweep, tmp_path):
            """One solve's record is one slice's, so cases solved apart concatenate."""
            sps.solve(DISPATCH_SPEC, one_scenario('low'), archive=tmp_path / 'low')
            one = pl.read_parquet(tmp_path / 'low' / 'answer' / 'record.parquet')

            assert one.columns == [column for column in sweep.records.columns if column != sweep.key_name], (
                'the fold keys the record it writes; a lone solve writes the same columns unkeyed'
            )
            row = one.row(0, named=True)
            slice_of_the_fold = sweep.records.filter(pl.col('scenario') == 'low').drop('scenario').row(0, named=True)
            assert (row['status'], row['termination_condition']) == (
                slice_of_the_fold['status'],
                slice_of_the_fold['termination_condition'],
            ), 'the lone solve and the slice of the fold terminated the same way'
            assert row['objective'] == pytest.approx(slice_of_the_fold['objective']), (
                'and reached the same number, the two being the same model over the same numbers'
            )

        def test_a_sweep_read_whole_owes_its_archive_nothing_and_a_scanned_one_reads_it(self, tmp_path):
            """`scan_archive` leaves the tables on disk and owes the directory every read; `read_archive` reads them in."""
            archived = sps.solve_over(
                SCENARIO_DISPATCH, scenario_sources(), sps.EachLabel('scenario'), archive=tmp_path / 'sweep'
            )
            expected = archived.scan('p').collect()
            loaded = sps.read_archive(tmp_path / 'sweep')
            scanned = sps.scan_archive(tmp_path / 'sweep')

            assert scanned.primal('p').equals(expected), 'both read the study the archive holds'
            shutil.rmtree(tmp_path / 'sweep')

            assert loaded.primal('p').equals(expected), 'the sweep read whole answers off no directory at all'
            with pytest.raises(FileNotFoundError):
                scanned.primal('p')
            assert loaded.keys == scanned.keys, 'and is keyed as the sweep was solved either way'

        @pytest.mark.parametrize('make_executor', EXECUTORS)
        def test_every_executor_archives_the_same_files(self, make_executor, sweep, tmp_path):
            """Under a pool the answers still land in the directory, in slice order."""
            with entered(make_executor()) as executor:
                runs = sps.solve_over(
                    SCENARIO_DISPATCH,
                    scenario_sources(),
                    sps.EachLabel('scenario'),
                    executor=executor,
                    archive=tmp_path,
                )
            assert runs.scan('p').collect().equals(sweep.primal('p'))
            assert sorted(p.name for p in (tmp_path / 'answer' / 'primal' / 'p').iterdir()) == [
                '000000.parquet',
                '000001.parquet',
                '000002.parquet',
            ], 'one file per slice, numbered by position'

        @pytest.mark.parametrize(
            'axis', [pytest.param(BY_THE_HOUR_AXIS, id='windows'), pytest.param(BY_THE_HOUR_CARRIED, id='a-carry')]
        )
        @pytest.mark.parametrize('archive', ['run', 'run.zip'])
        @pytest.mark.parametrize('zone', [pytest.param('Europe/Berlin', id='berlin'), pytest.param(None, id='none')])
        def test_an_archived_sweep_answers_in_the_time_zone_of_its_data(self, axis, archive, zone, tmp_path):
            """An archive has its timestamps in UTC, and the sweep that wrote it could not read its own answer (#2568)."""
            given = (BY_THE_HOUR, _by_the_hour(zone), axis)
            archived, whole = sps.solve_over(*given, archive=tmp_path / archive), sps.solve_over(*given)
            for name, kind in (('soc', 'primal'), ('balance', 'dual')):
                table = archived.scan(name, kind).collect()
                assert table.equals(whole.scan(name, kind).collect()), f'the {kind} is as without archive='
            per_window = archived.primal('p', per_window=True)
            assert per_window.equals(whole.primal('p', per_window=True)), 'and so is the key of each window'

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
            sps.solve_over(SCENARIO_DISPATCH, scenario_sources(), SCENARIO, archive=out)
            (out / stamped).write_text(json.dumps({'layout': 99}))
            with pytest.raises(sps.errors.LayoutError, match=refusal):
                sps.solve_over(SCENARIO_DISPATCH, scenario_sources(), SCENARIO, archive=out)
            assert json.loads((out / stamped).read_text()) == {'layout': 99}, (
                'the stamp it was refused over is left as found'
            )

        def test_an_interrupted_archive_reads_back_only_the_slices_it_finished(self, tmp_path):
            """The tables were read off every file under a name, so a slice with no record was in the answer."""
            infeasible = scenario_sources()
            infeasible['load'] = infeasible['load'].with_columns(
                pl.when(pl.col('scenario') == 'mid').then(pl.col('value')).otherwise(1000.0).alias('value')
            )
            for name, sources in (('solved', scenario_sources()), ('infeasible', infeasible)):
                sps.solve_over(SCENARIO_DISPATCH, sources, SCENARIO, archive=tmp_path / name)
                (tmp_path / name / 'answer' / 'record' / '000001.parquet').unlink()
            stopped, unsolved = sps.read_archive(tmp_path / 'solved'), sps.read_archive(tmp_path / 'infeasible')

            assert stopped.keys == unsolved.keys == ['low', 'high'], 'the records hold the two slices that finished'
            assert set(stopped.scan('p').collect()['scenario']) == set(stopped.keys), 'and so do the tables'
            assert not unsolved.records['has_primal'].any(), 'and where neither left a primal, none is read off no file'

        @pytest.mark.parametrize(
            'read', [pytest.param(sps.read_archive, id='read'), pytest.param(sps.scan_archive, id='scan')]
        )
        def test_an_interrupted_archive_read_or_scanned_holds_only_the_slices_it_finished(self, read, tmp_path):
            """The tables were read off every file under a name, so a slice with no record was in the answer."""
            solve_over_archive_scenarios()(tmp_path)
            (tmp_path / 'answer' / 'record' / '000001.parquet').unlink()
            stopped = read(tmp_path)
            assert stopped.keys == ['low', 'high'], 'the records hold the two slices that finished'
            assert set(stopped.scan('p').collect()['scenario']) == set(stopped.keys), 'and so do the tables'

        def test_a_slice_without_its_record_is_solved_again_and_nothing_else_is_written(self, builds, tmp_path):
            """The record marks a slice done, so only the slice whose record is missing is built, its inputs left alone."""
            sps.solve_over(SCENARIO_DISPATCH, scenario_sources(), SCENARIO, archive=tmp_path)
            (tmp_path / 'answer' / 'record' / '000001.parquet').unlink()
            inputs = [
                *sorted((tmp_path / 'sources').glob('*.parquet')),
                *(tmp_path / f for f in ('spec.yaml', 'axis.json', 'format.json')),
            ]
            written = {file.name: file.stat().st_mtime_ns for file in inputs}
            built = builds(driver)
            with ThreadPoolExecutor(2) as pool:
                resumed = sps.solve_over(
                    SCENARIO_DISPATCH, scenario_sources(), SCENARIO, executor=pool, archive=tmp_path
                )
            assert len(built) == 1, 'the slice without its record is the one built'
            assert resumed.keys == ['low', 'mid', 'high'], 'the sweep comes back whole and in order'
            assert {file.name: file.stat().st_mtime_ns for file in inputs} == written, 'no input was written again'

        @pytest.mark.parametrize(
            'axis', [pytest.param(BY_THE_HOUR_AXIS, id='windows'), pytest.param(BY_THE_HOUR_CARRIED, id='a-carry')]
        )
        @pytest.mark.parametrize('reused', [pytest.param(False, id='resumed'), pytest.param(True, id='reused')])
        def test_a_slice_in_another_time_zone_than_utc_is_read_back(self, axis, reused, tmp_path):
            """An archive has its timestamps in UTC, so a slice it read back did not match data in another zone (#2568)."""
            given = (BY_THE_HOUR, _by_the_hour('Europe/Berlin'), axis)
            first = sps.solve_over(*given, archive=tmp_path / 'first')
            (tmp_path / 'first' / 'answer' / 'record' / '000001.parquet').unlink()
            where = {'archive': tmp_path / 'next', 'reuse': tmp_path / 'first'}
            again = sps.solve_over(*given, **(where if reused else {'archive': tmp_path / 'first'}))
            kept = again.records['solved_at'].is_in(first.records['solved_at'].implode()).to_list()
            assert kept == [True, False, True], 'only the slice without its record is solved'
            whole = sps.solve_over(*given)
            assert answer_of(again).equals(answer_of(whole)), 'the keys are in the zone of the data'
            assert again.primal('soc').equals(whole.primal('soc')), 'and so is the answer'

        @pytest.mark.parametrize(
            ('first', 'second', 'named'),
            [
                pytest.param(
                    (SCENARIO_DISPATCH, scenario_sources(), SCENARIO), (SCENARIO_DISPATCH, _a_load_raised(), SCENARIO),
                    'sources/load.parquet', id='a parameter',
                ),
                pytest.param(
                    (SCENARIO_DISPATCH, scenario_sources(), SCENARIO), (SCENARIO_DISPATCH, _a_generator_added(), SCENARIO),
                    'sources/generator.parquet', id="a dimension's labels",
                ),
                pytest.param(
                    (SCENARIO_DISPATCH, scenario_sources(), SCENARIO),
                    (override(SCENARIO_DISPATCH, [{'objective': {'expression': 'sum(p * cost) * 2'}}]), scenario_sources(), SCENARIO),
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
        def test_a_directory_that_holds_something_else_is_refused_and_left_as_found(self, there, refusal, tmp_path):
            """An empty directory is written into, and one holding something is refused, since an archive never merges."""
            out = tmp_path / 'case'
            if there == 'a file of its own':
                out.mkdir()
                (out / 'mine.txt').write_text('not an archive')
            elif there == 'a single solve':
                out.mkdir()
                sps.solve(DISPATCH_YAML, dispatch_table_inputs(), archive=out).close()
            else:
                _archiving(out)
            before = _the_files_under(out)
            with pytest.raises(sps.errors.SpecsolveError, match=refusal):
                if there == 'a file of its own':
                    sps.solve(DISPATCH_YAML, dispatch_table_inputs(), archive=out)
                else:
                    sps.solve_over(SCENARIO_DISPATCH, scenario_sources(), SCENARIO, archive=out)
            assert _the_files_under(out) == before, 'and what was there is left byte for byte'

        def test_another_sweep_in_the_directory_is_refused_before_a_source_is_checked(self, tmp_path):
            """A directory holding another sweep is refused before the sources are tidied, so a refused source does not hide it (#2369)."""
            sps.solve_over(SCENARIO_DISPATCH, scenario_sources(), SCENARIO, archive=tmp_path)
            sources = scenario_sources()
            other = {
                **sources,
                'scenario': ['low', 'high'],
                'load': sources['load'].filter(pl.col('scenario') != 'mid'),
                'p_max': pl.DataFrame({'generator': SWEEP_GENERATORS, 'value': [float('nan'), 100.0]}),
            }
            with pytest.raises(sps.errors.SpecsolveError) as refused:
                sps.solve_over(SCENARIO_DISPATCH, other, SCENARIO, archive=tmp_path)
            assert 'holds a sweep keyed by' in str(refused.value), 'the other sweep is named, not the NaN in p_max'

        def test_an_archive_solved_with_other_outputs_is_refused_rather_than_resumed(self, tmp_path):
            """A slice on disk carries what it was solved with, so a resume asking for more would mix two answers."""
            at = tmp_path / 'run'
            sps.solve_over(SCENARIO_DISPATCH, scenario_sources(), OUTPUTS_SCENARIO, archive=at)
            with pytest.raises(
                sps.errors.SpecsolveError, match=r"outputs=\[\], and this run asks for outputs=\['activity'\]"
            ):
                sps.solve_over(
                    SCENARIO_DISPATCH, scenario_sources(), OUTPUTS_SCENARIO, archive=at, outputs={'activity'}
                )

        @pytest.mark.parametrize(
            ('first', 'second', 'named'),
            [
                pytest.param(
                    {'solver_options': {'mip_rel_gap': 0.5, 'presolve': 'off'}}, {'solver_options': {'mip_rel_gap': 0.0}},
                    "solved with mip_rel_gap=0.5, presolve='off', and this call asks for mip_rel_gap=0.0, no presolve",
                    id='another-value-and-one-left-out',
                ),
                pytest.param(
                    {}, {'solver_options': {'time_limit': 60.0}},
                    'solved with no time_limit, and this call asks for time_limit=60.0', id='one-given-later',
                ),
                pytest.param(
                    {'solver_name': 'highs'}, {'solver_name': 'gurobi'},
                    "solved with solver_name='highs', and this call asks for solver_name='gurobi'", id='another-solver',
                    marks=pytest.mark.skipif(not SOLVERS['gurobi'].is_available(), reason='gurobi is not installed'),
                ),
                pytest.param(
                    {'solver_options': {'mip_max_nodes': 5}, 'also_record': ['mip_max_nodes']},
                    {'solver_options': {'mip_max_nodes': 9}, 'also_record': ['mip_max_nodes']},
                    'solved with mip_max_nodes=5, and this call asks for mip_max_nodes=9', id='one-the-caller-records',
                ),
            ],
        )  # fmt: skip
        def test_a_resume_with_another_solver_or_other_options_warns_which_slices_it_reads_back(
            self, first, second, named, tmp_path
        ):
            """A resume read the slices of the earlier solver options back without a message (#2561)."""
            earlier = sps.solve_over(SCENARIO_DISPATCH, scenario_sources(), SCENARIO, archive=tmp_path, **first)
            (tmp_path / 'answer' / 'record' / '000000.parquet').unlink()
            with pytest.warns(sps.errors.SpecsolveWarning, match=re.escape(f"slice 'mid' and 1 more: {named}")):
                resumed = sps.solve_over(SCENARIO_DISPATCH, scenario_sources(), SCENARIO, archive=tmp_path, **second)
            settings, columns = resumed.records, ['solver', 'solver_options']
            asked = sps.solve_over(SCENARIO_DISPATCH, scenario_sources(), SCENARIO, **second).records
            assert settings[:1].select(columns).equals(asked[:1].select(columns)), 'the slice left is solved as asked'
            assert settings[1:].select(columns).equals(earlier.records[1:].select(columns)), 'the finished ones stand'

        @pytest.mark.parametrize(
            ('first', 'second'),
            [
                pytest.param({'time_limit': math.inf}, {'time_limit': math.inf}, id='the-same-infinite-limit'),
                pytest.param({'time_limit': 60.0}, {'time_limit': np.int64(60)}, id='the-same-number-from-numpy'),
                pytest.param({'log_file': ''}, {}, id='one-not-recorded-left-out'),
                pytest.param({'mip_max_nodes': 5}, {'mip_max_nodes': 9}, id='a-value-not-recorded'),
            ],
        )
        def test_a_resume_with_the_options_the_slices_recorded_warns_of_nothing(
            self, first, second, builds, recwarn, tmp_path
        ):
            """An option recorded by name alone is no reason to warn, since the archive cannot say it differs."""
            sps.solve_over(SCENARIO_DISPATCH, scenario_sources(), SCENARIO, archive=tmp_path, solver_options=first)
            built = builds(driver)
            sps.solve_over(SCENARIO_DISPATCH, scenario_sources(), SCENARIO, archive=tmp_path, solver_options=second)
            assert not built, 'every slice was read back'
            assert not recwarn.list, 'the slices were solved as the call asks'

        def test_a_resume_names_each_setting_its_slices_were_solved_with(self, tmp_path):
            """The slices of two earlier runs differ from the call in two ways, and one warning names both."""
            for options in ({'mip_rel_gap': 0.5}, {'time_limit': 60.0}):
                for record in tmp_path.glob('answer/record/000002.parquet'):
                    record.unlink()
                with warnings.catch_warnings(record=True) as warned:
                    warnings.simplefilter('always')
                    sps.solve_over(
                        SCENARIO_DISPATCH, scenario_sources(), SCENARIO, archive=tmp_path, solver_options=options
                    )
            with warnings.catch_warnings(record=True) as warned:
                warnings.simplefilter('always')
                sps.solve_over(SCENARIO_DISPATCH, scenario_sources(), SCENARIO, archive=tmp_path)
            (message,) = [str(w.message) for w in warned if issubclass(w.category, sps.errors.SpecsolveWarning)]
            assert "slice 'low' and 1 more: solved with mip_rel_gap=0.5, and this call asks for no mip_rel" in message
            assert "slice 'high': solved with time_limit=60.0, and this call asks for no time_limit" in message
            assert warned[0].filename == __file__, 'the warning points at the call'

        def test_an_archive_whose_answer_is_deleted_solves_every_slice_again(self, recwarn, tmp_path):
            """Without ``answer/`` no slice is finished, so other options reach them all, and the inputs are not written again."""
            sps.solve_over(SCENARIO_DISPATCH, scenario_sources(), SCENARIO, archive=tmp_path)
            shutil.rmtree(tmp_path / 'answer')
            inputs = {file: file.stat().st_mtime_ns for file in (tmp_path / 'sources').iterdir()}
            again = sps.solve_over(
                SCENARIO_DISPATCH, scenario_sources(), SCENARIO, archive=tmp_path, solver_options={'time_limit': 60.0}
            )
            assert again.records['solver_options'].to_list() == ['{"time_limit": 60.0}'] * 3, (
                'each slice is solved again'
            )
            assert {file: file.stat().st_mtime_ns for file in inputs} == inputs, 'the sources stay as they were'
            assert not recwarn.list, 'no slice of the earlier options is left to warn of'

        def test_an_archive_with_no_finished_slice_resumes_with_other_options(self, tmp_path):
            """A run stopped in its first slice solved nothing to keep, so the next one names the solver options anew."""
            sps.solve_over(SCENARIO_DISPATCH, scenario_sources(), SCENARIO, archive=tmp_path)
            for record in (tmp_path / 'answer' / 'record').iterdir():
                record.unlink()
            resumed = sps.solve_over(
                SCENARIO_DISPATCH, scenario_sources(), SCENARIO, archive=tmp_path, solver_options={'time_limit': 60.0}
            )
            assert resumed.records['solver_options'].to_list() == ['{"time_limit": 60.0}'] * 3, (
                'each of the three slices is solved with the options asked for now'
            )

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
                    sps.solve_over(SCENARIO_DISPATCH, scenario_sources(), axis, archive=tmp_path)

            built = builds(driver)
            resumed = sps.solve_over(SCENARIO_DISPATCH, scenario_sources(), axis, archive=tmp_path)
            assert len(built) == 1, 'only the slice that failed is built again'

            fresh = sps.solve_over(SCENARIO_DISPATCH, scenario_sources(), axis)
            assert answer_of(resumed).equals(answer_of(fresh))
            assert resumed.scan('p').collect().equals(fresh.primal('p'))

        def test_a_slice_written_part_way_is_solved_again(self, builds, tmp_path):
            """The record is written last and marks a slice done, so a slice whose tables landed without it is redone."""
            _archiving(tmp_path)
            (tmp_path / 'answer' / 'record' / '000001.parquet').unlink()
            built = builds(driver)
            resumed = _archiving(tmp_path)
            assert len(built) == 1, 'the slice without its record is the one built'
            assert resumed.keys == [0, 3, 6, 9], 'the sweep comes back whole'

        def test_a_directory_holding_a_single_solve_is_refused(self, tmp_path):
            """A single solve's archive is not a sweep to resume, so a sweep pointed at it is refused before it solves."""
            sps.solve(DISPATCH_YAML, dispatch_table_inputs(), archive=tmp_path)
            with pytest.raises(sps.errors.LayoutError, match='already holds something'):
                sps.solve_over(SCENARIO_DISPATCH, scenario_sources(), sps.EachLabel('scenario'), archive=tmp_path)

    class TestTheCarryInAnArchive:
        @pytest.mark.parametrize(
            'carry', [pytest.param({'soc_initial': 'soc'}, id='a-carry'), pytest.param({}, id='no-carry')]
        )
        def test_a_sweep_archive_carries_its_carry(self, carry, tmp_path):
            """The carry is config the tables do not hold, so the archive stores it beside the axis, and no key for none."""
            sps.solve_over(WINDOW, span_sources(), replace(WINDOW_AXIS, carry=carry), archive=tmp_path / 'roll')
            assert sps.read_archive(tmp_path / 'roll').axis.carry == carry, (
                'the carry reads back as it was given, and an empty mapping where none was given and none stored'
            )

        def test_a_carried_sweep_reruns_from_its_archive_with_the_stored_carry(self, tmp_path):
            """The stored carry is what makes a re-run the same sweep: with it the chained answer is reproduced."""
            original = sps.solve_over(
                WINDOW, span_sources(), replace(WINDOW_AXIS, carry={'soc_initial': 'soc'}), archive=tmp_path / 'roll'
            )
            packed = sps.read_archive(tmp_path / 'roll')
            rerun = sps.solve_over(packed.spec, packed.sources, packed.axis)
            assert rerun.primal('soc').equals(original.primal('soc')), (
                'the re-run with the stored carry matches the archive'
            )

    class TestBuildSlice:
        @pytest.mark.parametrize(
            ('over', 'without', 'key', 'refusal'),
            [
                pytest.param('snapshot', None, 0, 'over= takes EachLabel or EachWindow', id='no-axis'),
                pytest.param(sps.EachWindow('generator', horizon=1, lookahead=0), None, 'wind', "EachWindow('generator') reads the order of 'generator', which is not declared ordered", id='an-axis-the-spec-does-not-allow'),
                pytest.param(SOLVE_OVER_ARCHIVE_CARRIED, 'soc_initial', 0, "supply 'soc_initial' in sources as the seed", id='a-carry-with-no-seed'),
                pytest.param(sps.EachWindow('snapshot', horizon=3, lookahead=0, key_name='snapshot'), None, 0, "key_name='snapshot' is a dimension the spec declares", id='a-key-name-that-is-a-dimension'),
                pytest.param(sps.EachWindow('snapshot', horizon=3, lookahead=0), None, 99, 'key=99 is no slice of this axis, whose 4 slices are keyed 0, 3, 6, 9.', id='a-key-that-is-no-slice-of-few'),
                pytest.param(sps.EachWindow('snapshot', horizon=1, lookahead=0), None, 99, 'key=99 is no slice of this axis, whose 12 slices are keyed 0, 1, 2, 3, 4 and 7 more.', id='a-key-that-is-no-slice-of-many'),
            ],
        )  # fmt: skip
        def test_build_slice_refuses_the_axis_the_carry_and_the_key_solve_over_would_not_cut(
            self, over, without, key, refusal
        ):
            """One slice is built as the sweep builds it, so what the sweep refuses is refused here, and a key names a cut."""
            sources = {name: source for name, source in span_sources().items() if name != without}
            with pytest.raises(sps.errors.SpecsolveError, match=re.escape(refusal)):
                sps.build_slice(WINDOW, sources, over, key)

        def test_a_slice_of_a_carried_sweep_is_built_as_the_sweep_built_it_given_the_sweep(self, tmp_path):
            """Under a carry a window after the first is built from what the one before it left, which the sweep holds."""
            sources = charging_at_each_horizon_end()
            sweep = sps.solve_over(WINDOW, sources, SOLVE_OVER_ARCHIVE_CARRIED, archive=tmp_path / 'runs')
            solved = sweep.records['objective'].to_list()

            from_the_seed = [objective_alone(WINDOW, sources, SOLVE_OVER_ARCHIVE_CARRIED, key) for key in sweep.keys]
            assert from_the_seed[0] == pytest.approx(solved[0]), 'the first window is built from the seed either way'
            assert from_the_seed[1] != pytest.approx(solved[1]), 'and the second, from the seed, is another model'

            held = sps.read_archive(tmp_path / 'runs')
            as_the_sweep_built = [
                objective_alone(WINDOW, sources, SOLVE_OVER_ARCHIVE_CARRIED, key, sweep=held) for key in sweep.keys
            ]
            assert as_the_sweep_built == pytest.approx(solved), 'each window built alone is the window the sweep solved'
            full = {**sources, 'soc_initial': pl.DataFrame({'value': [100.0]})}
            assert objective_alone(WINDOW, full, SOLVE_OVER_ARCHIVE_CARRIED, 3, sweep=held) == pytest.approx(
                solved[1]
            ), 'the sweep says what the window started from, whatever the sources hold'

        @pytest.mark.parametrize(
            'read',
            [
                pytest.param(lambda sweep, archived: sweep, id='the-sweep-as-it-came-back'),
                pytest.param(lambda sweep, archived: sps.scan_archive(archived), id='its-archive-scanned'),
                pytest.param(lambda sweep, archived: sps.read_archive(archived), id='its-archive-read'),
            ],
        )
        def test_a_slice_of_a_carried_sweep_is_built_as_the_sweep_built_it_given_the_sweep_live_scanned_or_read(
            self, read, tmp_path
        ):
            """Under a carry a window after the first is built from what the one before it left, which the sweep holds."""
            axis = sps.EachWindow('snapshot', horizon=3, lookahead=3, carry={'soc_initial': 'soc'})
            sources = charging_at_each_horizon_end()
            sweep = sps.solve_over(WINDOW, sources, axis, archive=tmp_path / 'runs')
            solved = sweep.records['objective'].to_list()

            from_the_seed = [objective_alone(WINDOW, sources, axis, key) for key in sweep.keys]
            assert from_the_seed[0] == pytest.approx(solved[0]), 'the first window is built from the seed either way'
            assert from_the_seed[1] != pytest.approx(solved[1]), 'and the second, from the seed, is another model'

            held = read(sweep, tmp_path / 'runs')
            as_the_sweep_built = [objective_alone(WINDOW, sources, axis, key, sweep=held) for key in sweep.keys]
            assert as_the_sweep_built == pytest.approx(solved), 'each window built alone is the window the sweep solved'

            full = {**sources, 'soc_initial': pl.DataFrame({'value': [100.0]})}
            assert objective_alone(WINDOW, full, axis, 3, sweep=held) == pytest.approx(solved[1]), (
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
                sps.solve_over(WINDOW, stopped, SOLVE_OVER_ARCHIVE_CARRIED, archive=tmp_path / 'runs')
            ran = sps.scan_archive(tmp_path / 'runs')
            assert ran.keys == [0, 3], 'the window that solved, and the one the sweep stopped at'
            with sps.build_slice(WINDOW, stopped, SOLVE_OVER_ARCHIVE_CARRIED, 3, sweep=ran) as model:
                assert model.solve().termination_condition == 'infeasible', 'built alone, it is the window that failed'

            before_left_nothing = (
                "slice 3 terminated infeasible in sweep=, so it left no ['soc'] to build slice 6 from."
            )
            with pytest.raises(sps.errors.SpecsolveError, match=re.escape(before_left_nothing)):
                sps.build_slice(WINDOW, stopped, SOLVE_OVER_ARCHIVE_CARRIED, 6, sweep=ran)
            never_ran = (
                "sweep= did not run slice 6, the one before 9, so it holds no ['soc'] to build slice 9 from. "
                'It ran 2 slice(s), keyed 0, 3.'
            )
            with pytest.raises(sps.errors.SpecsolveError, match=re.escape(never_ran)):
                sps.build_slice(WINDOW, stopped, SOLVE_OVER_ARCHIVE_CARRIED, 9, sweep=ran)

        def test_one_slice_of_a_sweep_builds_alone(self):
            """`build_slice` is the model of one slice the sweep ran, so each solved alone reaches its window's optimum."""
            sources = span_sources(12)
            axis = sps.EachWindow('snapshot', horizon=3, lookahead=3)
            sweep = sps.solve_over(WINDOW, sources, axis)
            assert sweep.keys == [0, 3, 6, 9], 'one slice per window, keyed by where it starts'

            with sps.build_slice(WINDOW, sources, axis.to_dict(), 3) as model:
                assert str(model.row('soc_open', snapshot=3)).startswith('soc_open[snapshot=3]'), (
                    'one window builds alone, its axis given as the plain data solve_over takes too'
                )

            alone = [objective_alone(WINDOW, sources, axis, key) for key in sweep.keys]
            assert alone == pytest.approx(sweep.records['objective'].to_list()), (
                'each window solved alone is the window the sweep solved'
            )

        def test_a_slice_starts_from_the_carried_parameter_its_sources_give(self):
            """A carried parameter is a source like any other, so a slice built without the sweep starts from it."""
            axis = sps.EachWindow('snapshot', horizon=3, lookahead=3, carry={'soc_initial': 'soc'})
            sources = span_sources()
            sweep = sps.solve_over(WINDOW, sources, axis)
            solved = sweep.records['objective'][1]

            ended_at = sweep.primal('soc').filter(pl.col('snapshot') == 2).select('value')
            assert objective_alone(WINDOW, {**sources, 'soc_initial': ended_at}, axis, 3) == pytest.approx(solved), (
                'the second window, from the level the first ended at'
            )
            full = pl.DataFrame({'value': [100.0]})
            assert objective_alone(WINDOW, {**sources, 'soc_initial': full}, axis, 3) < solved - 1.0, (
                'and from a full store it is a cheaper window than the sweep solved'
            )

    class TestEvaluateAcrossASweep:
        def test_a_live_sweep_has_no_model_to_evaluate_against(self):
            """A live sweep keeps no model, so an undeclared expression names the archive and a declared one still reads."""
            spec = override(SCENARIO_DISPATCH, [{'expressions': {'spend': 'sum(p * cost, over=generator)'}}])
            runs = sps.solve_over(spec, scenario_sources(), SCENARIO)
            with pytest.raises(sps.errors.SpecsolveError, match='no model behind it') as refused:
                runs.evaluate('sum(p, over=generator)')
            assert 'archive=' in str(refused.value), 'the refusal names what gives a sweep its models back'
            assert 'read_archive' in str(refused.value), 'and where the sweep that reads any expression comes from'
            assert 'sps.solve(' not in str(refused.value), (
                "one solve of a sweep's sources is another question: it answers every scenario at once"
            )
            assert runs.evaluate('spend')['scenario'].n_unique() == len(runs), 'a declared name answers, stitched'

        def test_a_sweep_archive_evaluates_a_quantity_the_file_never_named_per_slice(self, tmp_path):
            """`Sweep.evaluate` reads an undeclared quantity at each slice's own solution, as that slice alone does."""
            axis = sps.EachLabel('scenario')
            sps.solve_over(SCENARIO_DISPATCH, scenario_sources(), axis, archive=tmp_path / 'study.zip')
            sweep = sps.read_archive(tmp_path / 'study.zip', tmp_path / 'out')
            expr = 'sum(p * cost, over=generator)'
            swept = sweep.evaluate(expr)
            for key in sweep.keys:
                with sps.build_slice(SCENARIO_DISPATCH, scenario_sources(), axis, key) as model:
                    live = model.solve().evaluate(expr)
                got = swept.filter(pl.col(sweep.key_name) == key)
                columns = live.columns[:-1]
                assert got.sort(columns).equals(live.sort(columns)), (
                    f'slice {key!r} evaluates at its own primal, no re-solve'
                )

        def test_a_scanned_sweep_archive_evaluates_the_same(self, tmp_path):
            """A sweep left on disk (`scan_archive`) evaluates against those tables, the same values a sweep in memory reads."""
            sps.solve_over(
                SCENARIO_DISPATCH, scenario_sources(), sps.EachLabel('scenario'), archive=tmp_path / 'study.zip'
            )
            expr = 'sum(p * cost, over=generator)'
            whole = sps.read_archive(tmp_path / 'study.zip', tmp_path / 'whole').evaluate(expr)
            scanned = sps.scan_archive(tmp_path / 'study.zip', tmp_path / 'scan').evaluate(expr)
            assert scanned.equals(whole), 'a scanned sweep evaluates against the tables on disk, the same answer'

    class TestASweepArchive:
        def test_a_scenario_sweep_is_an_archive_and_runs_again(self, tmp_path: Path) -> None:
            """The axis travels with the sweep's sources, which the archive holds whole."""
            axis = sps.EachLabel('scenario')
            sources = dispatch_by_scenario(['low', 'high'])
            runs = sps.solve_over(DISPATCH_BY_SCENARIO, sources, axis, archive=tmp_path / 'study.zip')
            study = sps.read_archive(tmp_path / 'study.zip', tmp_path / 'study')

            assert study.axis == axis, 'the axis comes back as the value it went in as'
            assert study.records.equals(runs.records), 'the records are the ones the sweep in memory has'
            assert study.sources['load'].columns == ['scenario', 'snapshot', 'value'], (
                'the sliced source is archived whole and tidy, the column the axis cuts on first'
            )
            differing = _attached_differently(DISPATCH_BY_SCENARIO, sources, study)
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
            spec = override(
                WINDOW,
                [
                    {
                        'parameters': {'price': {'dims': ['snapshot'], 'missing': 0}},
                        'objective': {'sense': 'minimize', 'expression': 'sum(p * cost) + sum(price * charge)'},
                    }
                ],
            )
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
        def test_a_sweep_read_off_its_archive_has_its_answer_and_its_metrics(
            self, windowed: bool, tmp_path: Path
        ) -> None:
            """The archive holds each slice's metrics beside its record, and both read back."""
            if windowed:
                runs, name, out = rolling_archive(tmp_path), 'soc', tmp_path / 'roll.zip'
            else:
                sources = dispatch_by_scenario(['low', 'high'])
                out = tmp_path / 'study.zip'
                runs, name = sps.solve_over(DISPATCH_BY_SCENARIO, sources, sps.EachLabel('scenario'), archive=out), 'p'
            saved = sps.read_archive(out, tmp_path / 'loaded')

            assert saved.primal(name).equals(runs.primal(name)), 'the answer comes back'
            assert saved.metrics.equals(runs.metrics), 'and the metrics are the slices own'
            assert saved.records.equals(runs.records), 'as the record is'

        def test_an_archive_read_whole_owes_the_members_nothing_and_a_scanned_one_owes_them_everything(
            self, tmp_path: Path
        ) -> None:
            """`read_archive` holds sources and answer in memory; `scan_archive` reads them off the members."""
            sps.solve(DISPATCH_YAML, dispatch_table_inputs(), archive=tmp_path / 'case.zip')
            loaded = sps.read_archive(tmp_path / 'case.zip', tmp_path / 'out')
            scanned = sps.scan_archive(tmp_path / 'case.zip', tmp_path / 'out')
            expected = loaded.primal('p')

            assert isinstance(loaded.sources['load'], pl.DataFrame), 'a source read whole is the table the member holds'
            assert scanned.sources['load'] == tmp_path / 'out' / 'sources' / 'load.parquet', (
                'a scanned one is the path to it'
            )
            shutil.rmtree(tmp_path / 'out')

            assert loaded.primal('p').equals(expected), 'the answer was read whole before the members went'
            with pytest.raises(FileNotFoundError):
                scanned.primal('p')

        def test_a_sweep_archive_read_whole_answers_the_table_readers(self, tmp_path: Path) -> None:
            """`read_archive` returns a `Sweep` in memory, `scan_archive` one that reads off the unpacked files."""
            axis = sps.EachLabel('scenario')
            sources = dispatch_by_scenario(['low', 'high'])
            sps.solve_over(DISPATCH_BY_SCENARIO, sources, axis, archive=tmp_path / 'study.zip')

            loaded = sps.read_archive(tmp_path / 'study.zip', tmp_path / 'study')
            scanned = sps.scan_archive(tmp_path / 'study.zip', tmp_path / 'study')

            assert loaded.primal('p').equals(scanned.primal('p')), 'the same study, read two ways'
            assert loaded.primal('p').equals(scanned.scan('p').collect()), 'and lazily'

        def test_a_label_sweep_archive_evaluates_an_undeclared_expression_per_slice(self, tmp_path: Path) -> None:
            """A label sweep's answer is its slices, so the archive alone puts each slice back against its model."""
            sources = dispatch_by_scenario(['low', 'high'])
            runs = sps.solve_over(DISPATCH_BY_SCENARIO, sources, sps.EachLabel('scenario'), archive=tmp_path / 'study')
            for read in (sps.read_archive, sps.scan_archive):
                valued = read(tmp_path / 'study').evaluate('sum(p, over=generator)')
                by_hand = runs.primal('p').group_by('scenario', 'snapshot').agg(pl.col('value').sum())
                assert valued.sort('scenario', 'snapshot').equals(by_hand.sort('scenario', 'snapshot')), (
                    f'{read.__name__}: each slice valued at its own solution, keyed by it'
                )

    class TestARollingHorizonArchive:
        def test_a_rolling_horizon_archive_reads_its_windows_back_and_evaluates_as_an_answer(self, tmp_path):
            """`evaluate` stitches as `primal` does, a total reads per window, a carry not at all."""
            runs = rolling_archive(tmp_path)
            loaded, scanned = (
                sps.read_archive(tmp_path / 'roll.zip', tmp_path / 'out'),
                sps.scan_archive(tmp_path / 'roll.zip', tmp_path / 'scan'),
            )
            held = {table.relative_to(tmp_path / 'out').as_posix() for table in (tmp_path / 'out').rglob('*.parquet')}
            kept = {'answer/horizon.parquet', 'answer/keys.parquet', 'answer/primal/soc/000000.parquet'}
            assert kept <= held, 'the windows, their keys and their horizons are all archived'

            assert loaded.axis == sps.read_inputs(tmp_path / 'out').axis == CARRIED_AXIS, (
                'the axis reads back with its carry'
            )
            assert loaded.primal('soc', per_window=True).equals(runs.primal('soc', per_window=True))
            assert scanned.scan('soc').collect().equals(runs.primal('soc')), 'and read off disk'
            assert loaded.dual('balance', per_window=True).equals(runs.dual('balance', per_window=True))
            assert loaded.evaluate('soc').equals(runs.primal('soc')), 'stitched per window'
            reindexed = loaded.evaluate('sum(p, over=generator)')
            by_hand = loaded.primal('p').group_by('snapshot').agg(pl.col('value').sum()).sort('snapshot')
            assert reindexed.sort('snapshot').equals(by_hand.select('snapshot', 'value')), 'the primal summed by hand'
            assert loaded.evaluate('sum(p * cost)', per_window=True).height == len(loaded), 'one total per window'
            with pytest.raises(sps.errors.SpecsolveError, match=r"no answer over 'snapshot'.*per_window=True"):
                loaded.evaluate('sum(p * cost)')
            with pytest.raises(sps.errors.SpecsolveError, match='carried'):
                loaded.evaluate('soc_initial')

        def test_a_kind_with_no_answer_over_the_window_names_what_it_left_out(self, tmp_path):
            """Every slice solved, so `to_dataset()` names the expression it could not stitch and blames no solve."""
            window_total = override(
                WINDOW, [{'expressions': {'window_spend': 'sum(sum(p * cost, over=generator), over=snapshot)'}}]
            )
            runs = rolling_archive(tmp_path, window_total)
            for sweep in (runs, sps.read_archive(tmp_path / 'roll.zip', tmp_path / 'loaded')):
                with pytest.raises(sps.errors.SpecsolveError, match=r'window_spend.*not over the windowed dimension'):
                    sweep.to_dataset(kind='expression')

        def test_a_rolling_horizon_zip_unpacked_once_reads_back_whole_and_scanned(self, tmp_path: Path) -> None:
            """Both readers answer off one unpacked zip, per window too."""
            out = tmp_path / 'nightly-2026-09-10.zip'
            runs = sps.solve_over(WINDOW, span_sources(12), CARRIED_AXIS, archive=out)
            loaded = sps.read_archive(out, tmp_path / 'out')
            scanned = sps.scan_archive(out, tmp_path / 'out')

            assert loaded.primal('soc').equals(runs.primal('soc')), 'the answer read whole is the live one'
            assert scanned.scan('soc').collect().equals(runs.primal('soc')), 'and read off disk'
            assert loaded.primal('soc', per_window=True).equals(runs.primal('soc', per_window=True)), 'per window too'
            assert scanned.scan('soc', per_window=True).collect().equals(runs.primal('soc', per_window=True))
            assert loaded.evaluate('soc').equals(runs.primal('soc')), (
                "an expression valued per window off the archive is stitched through each window's horizon"
            )

        def test_a_rolling_horizon_archive_reads_back_its_answer(self, tmp_path: Path) -> None:
            """The answer off the archive is the answer off the sweep, read whole or off disk."""
            runs = rolling_archive(tmp_path)
            loaded = sps.read_archive(tmp_path / 'roll.zip', tmp_path / 'loaded')
            scanned = sps.scan_archive(tmp_path / 'roll.zip', tmp_path / 'scanned')

            assert loaded.axis == CARRIED_AXIS, 'the axis reads back with its carry'
            assert loaded.primal('soc').equals(runs.primal('soc')), 'the answer read whole'
            assert scanned.scan('soc').collect().equals(runs.primal('soc')), 'and read off disk'

        @pytest.mark.parametrize(
            ('read', 'asked'),
            [
                pytest.param(
                    sps.read_archive, lambda sweep, out: sweep.primal('soc', per_window=True), id='primal-per-window'
                ),
                pytest.param(
                    sps.scan_archive, lambda sweep, out: sweep.scan('soc', per_window=True), id='scan-per-window'
                ),
                pytest.param(
                    sps.read_archive,
                    lambda sweep, out: sweep.evaluate('sum(p, over=generator)'),
                    id='evaluate-undeclared',
                ),
            ],
        )
        def test_a_rolling_horizon_archive_answers_every_read_a_live_sweep_does(
            self,
            read: Callable[..., sps.types.Sweep],
            asked: Callable[[sps.types.Sweep, Path], object],
            tmp_path: Path,
        ) -> None:
            """An archive holds every window, so nothing a live sweep reads is refused off it."""
            rolling_archive(tmp_path)
            sweep = read(tmp_path / 'roll.zip', tmp_path / 'opened')
            assert asked(sweep, tmp_path / 'resaved') is not None, 'the read answers'

        @pytest.mark.parametrize('suffix', ['.zip', ''], ids=['a-zip', 'a-directory'])
        def test_a_rolling_horizon_archive_reads_its_windows_back(self, suffix: str, tmp_path: Path) -> None:
            """`per_window=True` reads off the archive, a zip packed at the end or a directory written as the fold went."""
            out = tmp_path / f'roll{suffix}'
            runs = sps.solve_over(WINDOW, span_sources(12), CARRIED_AXIS, archive=out)
            into = {'into': tmp_path / 'loaded'} if suffix else {}
            loaded = sps.read_archive(out, **into)
            scanned = sps.scan_archive(out, **({'into': tmp_path / 'scanned'} if suffix else {}))

            assert (tmp_path / ('scanned' if suffix else 'roll') / 'answer' / 'primal' / 'soc').is_dir()
            assert loaded.primal('soc').equals(runs.primal('soc')), 'the answer is read the same way'
            assert loaded.primal('soc', per_window=True).equals(runs.primal('soc', per_window=True))
            assert scanned.scan('soc', per_window=True).collect().equals(runs.primal('soc', per_window=True))
            assert loaded.dual('balance', per_window=True).equals(runs.dual('balance', per_window=True))

        @pytest.mark.parametrize('suffix', ['.zip', ''], ids=['a-zip', 'a-directory'])
        @pytest.mark.parametrize(
            ('read', 'per_window'),
            [
                pytest.param(sps.read_archive, lambda sweep: sweep.primal('soc', per_window=True), id='read'),
                pytest.param(sps.scan_archive, lambda sweep: sweep.scan('soc', per_window=True), id='scan'),
            ],
        )
        def test_a_rolling_horizon_whose_windows_wrote_nothing_says_so_off_its_archive(
            self,
            read: Callable[..., sps.types.Sweep],
            per_window: Callable[[sps.types.Sweep], object],
            suffix: str,
            tmp_path: Path,
        ) -> None:
            """Every window infeasible, so none writes a table, and `per_window=True` says so as the live sweep does."""
            sources = span_sources(12)
            sources['load'] = sources['load'].with_columns(pl.col('value') + 1_000)
            out = tmp_path / f'roll{suffix}'
            runs = sps.solve_over(WINDOW, sources, ROLLING_AXIS, archive=out)
            with pytest.raises(sps.errors.SpecsolveError) as live:
                runs.primal('soc', per_window=True)
            archived = read(out, tmp_path / 'opened' if suffix else None)

            assert 'holds no variable tables at all' in str(live.value), 'no window solved, and the live sweep says so'
            with pytest.raises(sps.errors.SpecsolveError) as raised:
                per_window(archived)
            assert str(raised.value) == str(live.value), 'the archive says what the live sweep says'

        @pytest.mark.parametrize(
            ('spec', 'kind', 'name', 'read'),
            [
                pytest.param(
                    SPENDING,
                    'expression',
                    'window_spend',
                    lambda sweep, per_window: sweep.evaluate('window_spend', per_window=per_window),
                    id='an-expression-reduced-over-the-window',
                ),
                pytest.param(
                    CAPPED,
                    'primal',
                    'cap',
                    lambda sweep, per_window: sweep.primal('cap', per_window=per_window),
                    id='a-variable-not-over-the-window',
                ),
                pytest.param(
                    CAPPED,
                    'dual',
                    'cap_limit',
                    lambda sweep, per_window: sweep.dual('cap_limit', per_window=per_window),
                    id='a-constraint-not-over-the-window',
                ),
            ],
        )
        def test_a_name_with_no_answer_has_none_off_the_archive_and_reads_per_window(
            self, spec: Mapping[str, object], kind: str, name: str, read: Callable[..., pl.DataFrame], tmp_path: Path
        ) -> None:
            """A quantity a rolling horizon cannot stitch has no answer off the archive either, and reads per window."""
            runs = rolling_archive(tmp_path, spec)
            loaded = sps.read_archive(tmp_path / 'roll.zip', tmp_path / 'loaded')

            with pytest.raises(sps.errors.SpecsolveError, match=r'not over the windowed dimension.*per_window=True'):
                read(loaded, False)
            assert read(loaded, True).equals(read(runs, True)), 'per window it is all there'

        @pytest.mark.parametrize(
            ('kind', 'unstitchable'),
            [pytest.param('primal', 'cap', id='primal'), pytest.param('dual', 'cap_limit', id='dual')],
        )
        def test_a_rolling_horizon_reads_the_same_names_live_and_off_its_archive(
            self, kind: str, unstitchable: str, tmp_path: Path
        ) -> None:
            """`to_dataset()` with no names reads every name that has an answer, live and off the archive alike."""
            pytest.importorskip('xarray')
            runs = rolling_archive(tmp_path, CAPPED)
            archived = sps.read_archive(tmp_path / 'roll.zip', tmp_path / 'loaded').to_dataset(kind=kind)
            live = runs.to_dataset(kind=kind)

            assert live.equals(archived), 'the same answer, read live or off the archive'
            assert unstitchable not in live.data_vars, 'the name with no answer over the window is left out of both'
            assert unstitchable in runs.to_dataset(kind=kind, per_window=True).data_vars, 'and per window it is read'
            with pytest.raises(sps.errors.SpecsolveError, match='not over the windowed dimension'):
                runs.to_dataset(unstitchable, kind=kind)


class TestRefusals:
    class TestArchivingAsTheFoldGoes:
        def test_a_sweep_its_assumptions_refuse_leaves_no_archive_behind(self, tmp_path):
            """The inputs were written before the first slice refused the data, so the corrected call was refused too."""
            assumed = override(SCENARIO_DISPATCH, [LOAD_IS_NON_NEGATIVE])
            good = scenario_sources()
            negative_at_the_start = (
                pl.when(pl.col('snapshot') == 0).then(-1.0).otherwise(pl.col('value')).alias('value')
            )
            bad = {**good, 'load': good['load'].with_columns(negative_at_the_start)}
            out = tmp_path / 'sweep'
            with pytest.raises(sps.errors.DataError, match="assumption 'load_is_non_negative'"):
                sps.solve_over(assumed, bad, SCENARIO, archive=out)
            assert not out.exists(), 'a refused sweep writes nothing where its archive would go'
            sps.solve_over(assumed, good, SCENARIO, archive=out)

        @pytest.mark.parametrize(
            ('spec', 'sources', 'axis'),
            [
                pytest.param(WINDOW, span_sources, WINDOW_AXIS, id='each-window-over-the-uncut-sources'),
                pytest.param(
                    SCENARIO_DISPATCH, scenario_sources, sps.EachLabel('scenario'), id='each-label-over-the-first-slice'
                ),
            ],
        )
        def test_a_sweep_of_windows_or_labels_its_assumptions_refuse_leaves_no_archive_behind(
            self, spec, sources, axis, tmp_path
        ) -> None:
            """The inputs were written before the first slice refused the data, so the corrected call was refused too."""
            assumed = override(spec, [LOAD_IS_NON_NEGATIVE])
            good = sources()
            negative_at_the_start = (
                pl.when(pl.col('snapshot') == 0).then(-1.0).otherwise(pl.col('value')).alias('value')
            )
            bad = {**good, 'load': good['load'].with_columns(negative_at_the_start)}
            out = tmp_path / 'sweep'

            with pytest.raises(sps.errors.DataError, match="assumption 'load_is_non_negative'"):
                sps.solve_over(assumed, bad, axis, archive=out)
            assert not out.exists(), 'a refused sweep writes nothing where its archive would go'
            sps.solve_over(assumed, good, axis, archive=out)

        @pytest.mark.parametrize('lost', ['record', 'metrics'], ids=str)
        def test_a_sweep_directory_missing_its_record_is_refused_by_name(self, lost: str, tmp_path) -> None:
            """Both are written per slice as the fold goes, so a directory with one and not the other was interrupted."""
            out = tmp_path / 'sweep'
            sps.solve_over(SCENARIO_DISPATCH, scenario_sources(), sps.EachLabel('scenario'), archive=out)
            assert sps.read_archive(out).records.height == 3, 'the whole one reads back first'
            shutil.rmtree(out / 'answer' / lost)

            with pytest.raises(sps.errors.LayoutError, match=f"holds no slice under '{lost}'"):
                sps.read_archive(out)

        def test_a_sweep_whose_first_record_never_landed_is_no_sweep_to_read(self, tmp_path):
            """A `record/` with no file in it reached polars, which raised a `ValueError` about concatenating nothing."""
            out = tmp_path / 'case'
            sps.solve_over(SCENARIO_DISPATCH, scenario_sources(), sps.EachLabel('scenario'), archive=out)
            for written in (out / 'answer' / 'record').glob('*.parquet'):
                written.unlink()
            with pytest.raises(sps.errors.LayoutError, match="holds no slice under 'record'"):
                sps.read_archive(out)


class TestEdgeCases:
    class TestArchivingAsTheFoldGoes:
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
            sps.solve_over(SCENARIO_DISPATCH, scenario_sources(), sps.EachLabel('scenario'), archive=tmp_path)
            valued = sps.read_archive(tmp_path).evaluate('sum(p, over=generator)')
            assert set(valued['scenario']) == {'low', 'high'}, (
                "the slice that left no primal is skipped, and each other one is keyed by its own rows' key"
            )

    class TestResuming:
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
            assert sps.scan_archive(out).records.equals(ran.records)

        def test_a_carried_sweep_resumes_from_the_state_the_slice_before_left_on_disk(self, builds, tmp_path):
            """The record marks a slice done, so the third window is solved again from the state the second wrote."""
            fresh = sps.solve_over(SPENDING, span_sources(), SOLVE_OVER_ARCHIVE_CARRIED, archive=tmp_path)
            (tmp_path / 'answer' / 'record' / '000002.parquet').unlink()
            built = builds(driver)
            resumed = sps.solve_over(SPENDING, span_sources(), SOLVE_OVER_ARCHIVE_CARRIED, archive=tmp_path)
            assert len(built) == 1, 'only what is left is built, once'
            assert answer_of(resumed).equals(answer_of(fresh))
            assert resumed.scan('soc', per_window=True).collect().equals(fresh.primal('soc', per_window=True))

        def test_a_resumed_sweep_keeps_the_reasons_of_the_slices_it_reads_back(self, monkeypatch, tmp_path):
            """A slice's reasons land before the record that marks it done, so a resume that solves nothing has them."""
            drawn = with_dimension(INTEGER, 'draw', 'load', dtype='int')
            load = pl.DataFrame({'draw': [1, 2], 't': [0, 0], 'value': [5.5, 7.5]})
            sources = {'draw': [1, 2], 't': [0], 'load': load}
            out = tmp_path / 'case'
            write = archive_layout.write_whole

            def stops_after_the_last_record(table, path):
                write(table, path)
                if (path.parent.name, path.name) == ('record', '000001.parquet'):
                    raise CrashError

            with monkeypatch.context() as patched:
                patched.setattr(answer_layout, 'write_whole', stops_after_the_last_record)
                with pytest.raises(CrashError):
                    sps.solve_over(drawn, sources, sps.EachLabel('draw'), archive=out)

            resumed = sps.solve_over(drawn, sources, sps.EachLabel('draw'), archive=out)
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
            assert set(resumed.scan('p').collect()['scenario']) == {'low', 'high'}, (
                "the retried slice wrote no primal, so its first attempt's is gone"
            )

        def test_a_copied_slice_lands_its_record_last(self, tmp_path):
            """The record marks a slice done, so a copy that was interrupted leaves a slice to solve (#2559)."""
            given = (SCENARIO_DISPATCH, scenario_sources(), sps.EachLabel('scenario'))
            asked = {'outputs': {'reduced_cost', 'activity'}}
            sps.solve_over(*given, archive=tmp_path / 'before', **asked)
            landed = []
            with pytest.MonkeyPatch.context() as patched:
                patched.setattr(sweep_module, 'write_whole', lambda table, path: landed.append(path.parent.name))
                copied = sweep_module.SliceFiles(tmp_path / 'after', pl.Series(), as_program(SCENARIO_DISPATCH), {})
                copied.copy(tmp_path / 'before' / 'answer', {0: 1})
            assert set(landed) == {'metrics', 'record', 'p', 'balance'}, 'every file of the slice, by its directory'
            assert landed.index('record') == len(landed) - 1, 'the record lands after every other file'

        @pytest.mark.parametrize(
            'read', [pytest.param(sps.read_archive, id='read'), pytest.param(sps.scan_archive, id='scan')]
        )
        def test_an_interrupted_archive_whose_finished_slices_left_no_primal_reads_back(self, read, tmp_path):
            """Only the unfinished slice solved, so no finished one wrote a primal and none is read off no file."""
            sources = scenario_sources()
            sources['load'] = sources['load'].with_columns(
                pl.when(pl.col('scenario') == 'mid').then(pl.col('value')).otherwise(1000.0).alias('value')
            )
            sps.solve_over(SCENARIO_DISPATCH, sources, sps.EachLabel('scenario'), archive=tmp_path)
            (tmp_path / 'answer' / 'record' / '000001.parquet').unlink()
            stopped = read(tmp_path)
            assert stopped.keys == ['low', 'high'], 'the records hold the two infeasible slices that finished'
            assert not stopped.records['has_primal'].any(), 'and neither left a primal'

    class TestBuildSlice:
        @pytest.mark.parametrize('opened', [sps.scan_archive, sps.read_archive], ids=['scanned', 'read'])
        def test_a_carried_sweep_that_stopped_evaluates_the_slices_it_solved(self, opened, tmp_path):
            """Past the window a carried sweep stopped at, nothing was built, so `evaluate` reads the windows before it (#2392)."""
            _stopped_at_the_second_window(tmp_path / 'runs')
            sweep = opened(tmp_path / 'runs')
            per_window = sweep.evaluate('sum(p * cost)', per_window=True)
            assert per_window[sweep.key_name].to_list() == [0], 'only the first window left a primal to read at'

        def test_an_archived_sweep_rebuilds_each_slice_with_the_carry_it_was_solved_with(self, tmp_path):
            """The first draw leaves `seed` at 0 so the second builds no `p`, which a rebuild from the first seed wanted."""
            sources = {
                'draw': [1, 2],
                'g': ['a', 'b'],
                'seed': pl.DataFrame({'value': [1.0]}),
                'demand': pl.DataFrame({'draw': [1, 2], 'value': [3.0, 4.0]}),
            }
            axis = sps.EachLabel('draw', carry={'seed': 'state'})
            live = sps.solve_over(SWITCHED_OFF, sources, axis, archive=tmp_path / 'study')
            assert live.primal('p')['draw'].unique().to_list() == [1], 'the second draw builds no p'

            read = sps.read_archive(tmp_path / 'study').evaluate('state + q').sort('draw')
            assert read['value'].to_list() == [3.0, 4.0], 'each draw read against the model it was solved as'

        def test_a_slice_is_built_from_its_cut_and_what_the_one_before_handed_on(self):
            """`as_built` threads a carry for every caller, and asks for a slice's primal only when the next is wanted."""
            slices = [Slice(key, {'seed': f'the seed of {key}', 'own': key}, lambda table: table, key) for key in 'abc']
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

    class TestASweepArchive:
        @pytest.mark.parametrize('windowed', [False, True], ids=['a-label-sweep', 'a-rolling-horizon'])
        def test_a_zipped_sweep_archive_holds_its_answer_as_a_directory_one_does(
            self, windowed: bool, tmp_path: Path
        ) -> None:
            """A directory archive is written slice by slice and a zip packed at the end, and the two hold one layout."""
            if windowed:
                rolling_archive(tmp_path)
                sps.solve_over(WINDOW, span_sources(12), CARRIED_AXIS, archive=tmp_path / 'roll')
                name, out, laid = 'soc', tmp_path / 'roll.zip', tmp_path / 'roll'
            else:
                sources = dispatch_by_scenario(['low', 'high'])
                out, laid = tmp_path / 'study.zip', tmp_path / 'study'
                for target in (out, laid):
                    sps.solve_over(DISPATCH_BY_SCENARIO, sources, sps.EachLabel('scenario'), archive=target)
                name = 'p'
            with zipfile.ZipFile(out) as packed:
                archived = set(packed.namelist())
                first = pl.read_parquet(packed.read(f'answer/primal/{name}/000000.parquet'))

            assert archived == {file.relative_to(laid).as_posix() for file in laid.rglob('*') if file.is_file()}, (
                'the same files, under the same names'
            )
            assert first.equals(pl.read_parquet(laid / 'answer' / 'primal' / name / '000000.parquet')), (
                'and it is the file the directory holds'
            )

        def test_a_reason_for_one_dual_is_not_a_reason_for_every_dual(self, tmp_path: Path) -> None:
            """A dual left out by name reads back under its name, never as the reason the whole kind is absent."""
            write_reasons(tmp_path, {'dual': {'cap_limit': 'not over the window'}})
            read = read_reasons(tmp_path)
            assert read == {'dual': {'cap_limit': 'not over the window'}}, 'the one name left out keeps its reason'
            assert whole_kind_reason(read, 'dual') is None, 'and the whole kind keeps its duals'

        @pytest.mark.parametrize('target', ['study', 'study.zip'], ids=['a-directory', 'a-zip'])
        def test_an_archived_sweep_keyed_by_datetimes_in_a_time_zone_reads_back(
            self, target: str, tmp_path: Path
        ) -> None:
            """An archive holds every datetime in UTC, and a record names its slice by the key's text as it was solved."""
            paris = zoneinfo.ZoneInfo('Europe/Paris')
            days = {'low': datetime(2025, 1, 1, tzinfo=paris), 'high': datetime(2025, 1, 2, tzinfo=paris)}
            by_day = load_by_scenario(list(days)).with_columns(
                pl.col('scenario').replace_strict(days, return_dtype=pl.Datetime('us', 'Europe/Paris'))
            )
            spec = with_dimension(to_spec(DISPATCH_YAML), 'scenario', 'load', dtype='datetime')
            sources = {**dispatch_table_inputs(), 'scenario': by_day['scenario'].unique().sort(), 'load': by_day}
            runs = sps.solve_over(spec, sources, sps.EachLabel('scenario'), archive=tmp_path / target)
            unpacked = [tmp_path / 'unpacked'] if target.endswith('.zip') else []
            study = sps.read_archive(tmp_path / target, *unpacked)

            assert study.keys == runs.keys, 'the same instants, whichever zone each is written in'
            assert study.records['objective'].to_list() == runs.records['objective'].to_list()
            assert study.records['slice'].to_list() == runs.records['slice'].to_list(), (
                'a record still names its slice as the solve did'
            )
            in_utc = pl.col('scenario').dt.convert_time_zone('UTC')
            assert study.primal('p').with_columns(in_utc).equals(runs.primal('p').with_columns(in_utc)), (
                'each row keeps the instant it was solved at, as well as its value'
            )
