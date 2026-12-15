"""A sweep and its archive: written as the fold goes, resumed, rebuilt slice by slice and asked for a quantity.

``test_solve_over.py`` holds the fold itself; every claim here is about what a sweep leaves on disk.
"""

from __future__ import annotations

import json
import re
import shutil
import zoneinfo
from dataclasses import replace
from datetime import datetime
from typing import TYPE_CHECKING

import polars as pl
import pytest

import specsolve as sps
from tests.conftest import (
    DISPATCH_SPEC,
    EXECUTORS,
    entered,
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
    solve_over_archive_scenarios,
    span_sources,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping
    from pathlib import Path


def _the_files_under(directory) -> dict[str, bytes]:
    return {
        str(file.relative_to(directory)): file.read_bytes() for file in sorted(directory.rglob('*')) if file.is_file()
    }


def _windows(axis: sps.EachWindow):
    """The priced rolling horizon over *axis*, archived where it is given."""
    return lambda out: sps.solve_over(SPENDING, span_sources(12), axis, archive=out)


def _a_load_raised() -> dict[str, object]:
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


class TestArchivingAsTheFoldGoes:
    """Each slice is written as it is solved, in the files a single solve writes."""

    @pytest.mark.parametrize(
        ('spec', 'sources', 'axis'),
        [
            pytest.param(WINDOW, span_sources, WINDOW_AXIS, id='each-window-over-the-uncut-sources'),
            pytest.param(
                DISPATCH_SPEC, scenario_sources, sps.EachLabel('scenario'), id='each-label-over-the-first-slice'
            ),
        ],
    )
    def test_a_sweep_its_assumptions_refuse_leaves_no_archive_behind(self, spec, sources, axis, tmp_path) -> None:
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

    def test_an_archived_result_carries_the_row_a_sweep_keys(self, sweep, tmp_path):
        """One solve's record is one slice's, so cases solved apart concatenate."""
        sources = scenario_sources()
        low = {**sources, 'load': sources['load'].filter(pl.col('scenario') == 'low').drop('scenario')}
        sps.solve(DISPATCH_SPEC, low, archive=tmp_path / 'low')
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

    def test_a_bulk_export_of_a_sweep_that_solved_nothing_is_refused(self):
        """`to_dataset` writes no empty answer, and gives `primal`'s sentence before it reaches for xarray."""
        sources = scenario_sources()
        sources['load'] = sources['load'].with_columns(pl.col('value') + 1_000)
        runs = sps.solve_over(DISPATCH_SPEC, sources, sps.EachLabel('scenario'))

        with pytest.raises(sps.errors.SpecsolveError, match='holds no variable tables at all'):
            runs.to_dataset()

    def test_a_sweep_that_solved_nothing_still_archives_its_records(self, tmp_path):
        """An archive is not an export: an infeasible study writes its record and no tables, as a single solve does."""
        sources = scenario_sources()
        sources['load'] = sources['load'].with_columns(pl.col('value') + 1_000)
        sps.solve_over(DISPATCH_SPEC, sources, sps.EachLabel('scenario'), archive=tmp_path / 'sweep')

        out = tmp_path / 'sweep' / 'answer'
        records = pl.read_parquet(sorted((out / 'record').glob('*.parquet')))
        assert records['termination_condition'].unique().to_list() == ['infeasible'], (
            'every slice terminated infeasible, and the record says so'
        )
        assert not (out / 'primal').exists(), 'and no tables are written, there being none'
        assert sps.read_archive(tmp_path / 'sweep').records.height == records.height, 'the archived study reads back'

    @pytest.mark.parametrize('lost', ['record', 'metrics'], ids=str)
    def test_a_sweep_directory_missing_its_record_is_refused_by_name(self, lost: str, tmp_path) -> None:
        """Both are written per slice as the fold goes, so a directory with one and not the other was interrupted."""
        out = tmp_path / 'sweep'
        sps.solve_over(DISPATCH_SPEC, scenario_sources(), sps.EachLabel('scenario'), archive=out)
        assert sps.read_archive(out).records.height == 3, 'the whole one reads back first'
        shutil.rmtree(out / 'answer' / lost)

        with pytest.raises(sps.errors.LayoutError, match=f"holds no slice under '{lost}'"):
            sps.read_archive(out)

    def test_a_sweep_read_whole_owes_its_archive_nothing_and_a_scanned_one_reads_it(self, tmp_path):
        """`scan_archive` leaves the tables on disk and owes the directory every read; `read_archive` reads them in."""
        archived = sps.solve_over(
            DISPATCH_SPEC, scenario_sources(), sps.EachLabel('scenario'), archive=tmp_path / 'sweep'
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

    def test_a_sweep_whose_first_record_never_landed_is_no_sweep_to_read(self, tmp_path):
        """A `record/` with no file in it reached polars, which raised a `ValueError` about concatenating nothing."""
        out = tmp_path / 'case'
        sps.solve_over(DISPATCH_SPEC, scenario_sources(), sps.EachLabel('scenario'), archive=out)
        for written in (out / 'answer' / 'record').glob('*.parquet'):
            written.unlink()
        with pytest.raises(sps.errors.LayoutError, match="holds no slice under 'record'"):
            sps.read_archive(out)

    def test_scan_reads_an_in_memory_sweep_too(self, sweep):
        """`scan` means the same on both, so code written for an archived sweep runs unchanged on one in memory."""
        assert sweep.scan('p').collect().equals(sweep.primal('p'))
        with pytest.raises(sps.errors.SpecsolveError, match="no variable 'nope'"):
            sweep.scan('nope')
        with pytest.raises(sps.errors.SpecsolveError, match='primal, dual, expression'):
            sweep.scan('p', 'objective')

    @pytest.mark.parametrize('make_executor', EXECUTORS)
    def test_every_executor_archives_the_same_files(self, make_executor, sweep, tmp_path):
        """Under a pool the answers still land in the directory, in slice order."""
        with entered(make_executor()) as executor:
            runs = sps.solve_over(
                DISPATCH_SPEC, scenario_sources(), sps.EachLabel('scenario'), executor=executor, archive=tmp_path
            )
        assert runs.scan('p').collect().equals(sweep.primal('p'))
        assert sorted(p.name for p in (tmp_path / 'answer' / 'primal' / 'p').iterdir()) == [
            '000000.parquet',
            '000001.parquet',
            '000002.parquet',
        ], 'one file per slice, numbered by position'


class TestResuming:
    """A sweep run again into its directory solves only what the directory does not hold."""

    @pytest.mark.parametrize(
        ('stamped', 'refusal'),
        [
            pytest.param('answer/format.json', 'layout 99', id='the-answer'),
            pytest.param('format.json', 'spec and sources are in layout 99', id='the-spec-and-sources'),
        ],
    )
    def test_a_resume_checks_the_layout_it_is_extending_rather_than_restamping_it(
        self, stamped, refusal, tmp_path
    ) -> None:
        """`archive=` at a directory an earlier build wrote is where each stamp has to hold, so none is restamped."""
        out = tmp_path / 'sweep'
        sps.solve_over(DISPATCH_SPEC, scenario_sources(), sps.EachLabel('scenario'), archive=out)
        stamp = out / stamped
        stamp.write_text(json.dumps({'layout': 99}))

        with pytest.raises(sps.errors.LayoutError, match=refusal):
            sps.solve_over(DISPATCH_SPEC, scenario_sources(), sps.EachLabel('scenario'), archive=out)
        assert json.loads(stamp.read_text()) == {'layout': 99}, (
            'and the stamp it was refused over is left as it was found'
        )

    @pytest.mark.parametrize(
        'read', [pytest.param(sps.read_archive, id='read'), pytest.param(sps.scan_archive, id='scan')]
    )
    def test_an_interrupted_archive_reads_back_only_the_slices_it_finished(self, read, tmp_path):
        """The tables were read off every file under a name, so a slice with no record was in the answer."""
        solve_over_archive_scenarios()(tmp_path)
        (tmp_path / 'answer' / 'record' / '000001.parquet').unlink()
        stopped = read(tmp_path)
        assert stopped.keys == ['high', 'mid'], 'the records hold the two slices that finished'
        assert sorted(stopped.scan('p').collect()['scenario'].unique()) == stopped.keys, 'and so do the tables'

    @pytest.mark.parametrize(
        'read', [pytest.param(sps.read_archive, id='read'), pytest.param(sps.scan_archive, id='scan')]
    )
    def test_an_interrupted_archive_whose_finished_slices_left_no_primal_reads_back(self, read, tmp_path):
        """Only the unfinished slice solved, so no finished one wrote a primal and none is read off no file."""
        sources = scenario_sources()
        sources['load'] = sources['load'].with_columns(
            pl.when(pl.col('scenario') == 'low').then(pl.col('value')).otherwise(1000.0).alias('value')
        )
        sps.solve_over(DISPATCH_SPEC, sources, sps.EachLabel('scenario'), archive=tmp_path)
        (tmp_path / 'answer' / 'record' / '000001.parquet').unlink()
        stopped = read(tmp_path)
        assert stopped.keys == ['high', 'mid'], 'the records hold the two infeasible slices that finished'
        assert not stopped.records['has_primal'].any(), 'and neither left a primal'

    def test_a_resume_with_the_same_inputs_writes_none_of_them_again(self, tmp_path):
        """A resume rewrote the spec, the sources, the axis and their stamp, so a stop part way left a broken stamp."""
        solve_over_archive_scenarios()(tmp_path)
        (tmp_path / 'answer' / 'record' / '000001.parquet').unlink()
        inputs = [
            *sorted((tmp_path / 'sources').glob('*.parquet')),
            *(tmp_path / name for name in ('spec.yaml', 'axis.json', 'format.json')),
        ]
        written = {file.name: file.stat().st_mtime_ns for file in inputs}
        solve_over_archive_scenarios()(tmp_path)
        assert {file.name: file.stat().st_mtime_ns for file in inputs} == written, 'no input was written again'

    @pytest.mark.parametrize(
        ('first', 'second', 'named'),
        [
            pytest.param(
                solve_over_archive_scenarios(),
                solve_over_archive_scenarios(sources=_a_load_raised()),
                'sources/load.parquet',
                id='a parameter',
            ),
            pytest.param(
                solve_over_archive_scenarios(),
                solve_over_archive_scenarios(sources=_a_generator_added()),
                'sources/generator.parquet',
                id="a dimension's labels",
            ),
            pytest.param(
                solve_over_archive_scenarios(),
                solve_over_archive_scenarios(
                    {**DISPATCH_SPEC, 'objective': {'sense': 'minimize', 'expression': 'sum(p * cost) * 2'}}
                ),
                'spec.yaml',
                id='the spec',
            ),
            pytest.param(
                _windows(SOLVE_OVER_ARCHIVE_CARRIED),
                _windows(SOLVE_OVER_ARCHIVE_PRICED_AXIS),
                'axis.json',
                id='the carry',
            ),
            pytest.param(
                _windows(SOLVE_OVER_ARCHIVE_CARRIED),
                _windows(replace(SOLVE_OVER_ARCHIVE_CARRIED, lookahead=2)),
                'axis.json',
                id='the lookahead',
            ),
        ],
    )
    def test_a_resume_from_other_inputs_is_refused_and_touches_nothing(self, first, second, named, tmp_path):
        """A resume rewrote the inputs with the second call's, and the manifest had neither carry nor lookahead."""
        first(tmp_path)
        (tmp_path / 'answer' / 'record' / '000001.parquet').unlink()
        before = _the_files_under(tmp_path)
        with pytest.raises(sps.errors.SpecsolveError, match=re.escape(named)):
            second(tmp_path)
        assert _the_files_under(tmp_path) == before, 'the directory is left byte for byte as it was found'

    def test_another_sweep_in_the_directory_is_refused_before_a_source_is_checked(self, tmp_path):
        """A directory holding another sweep is refused before the sources are tidied, so a refused source does not hide it (#2369)."""
        sps.solve_over(DISPATCH_SPEC, scenario_sources(), sps.EachLabel('scenario'), archive=tmp_path)
        sources = scenario_sources()
        other = {
            **sources,
            'load': sources['load'].filter(pl.col('scenario') != 'mid'),
            'p_max': pl.DataFrame({'generator': SWEEP_GENERATORS, 'value': [float('nan'), 100.0]}),
        }
        with pytest.raises(sps.errors.SpecsolveError) as refused:
            sps.solve_over(DISPATCH_SPEC, other, sps.EachLabel('scenario'), archive=tmp_path)
        assert 'holds a sweep keyed by' in str(refused.value), 'the other sweep is named, not the NaN in p_max'

    def test_a_directory_holding_a_single_solve_is_refused(self, dispatch_yaml, dispatch_table_inputs, tmp_path):
        """A single solve's archive is not a sweep to resume, so a sweep pointed at it is refused before it solves."""
        sps.solve(dispatch_yaml, dispatch_table_inputs, archive=tmp_path)
        with pytest.raises(sps.errors.LayoutError, match='already holds something'):
            sps.solve_over(DISPATCH_SPEC, scenario_sources(), sps.EachLabel('scenario'), archive=tmp_path)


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


class TestBuildSlice:
    """The model of one slice, built as the sweep built it."""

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

    @pytest.mark.parametrize(
        ('over', 'without', 'refusal'),
        [
            pytest.param('snapshot', None, 'over= takes EachLabel or EachWindow', id='no-axis'),
            pytest.param(
                sps.EachLabel('snapshot'),
                None,
                "EachLabel('snapshot') squeezes 'snapshot' out of every source, and the spec declares it",
                id='an-axis-the-spec-does-not-allow',
            ),
            pytest.param(
                sps.EachWindow('snapshot', horizon=3, lookahead=3, carry={'soc_initial': 'soc'}),
                'soc_initial',
                "supply 'soc_initial' in sources as the seed",
                id='a-carry-with-no-seed',
            ),
            pytest.param(
                sps.EachWindow('snapshot', horizon=3, lookahead=0, key_name='snapshot'),
                None,
                "key_name='snapshot' is a dimension the spec declares",
                id='a-key-name-that-is-a-dimension',
            ),
        ],
    )
    def test_build_slice_refuses_the_axis_and_the_carry_solve_over_refuses(self, over, without, refusal):
        """One slice is built as the sweep builds it, so what the sweep refuses of an axis is refused here too."""
        sources = {name: source for name, source in span_sources().items() if name != without}
        with pytest.raises(sps.errors.SpecsolveError, match=re.escape(refusal)):
            sps.build_slice(WINDOW, sources, over, 0)

    @pytest.mark.parametrize(
        ('horizon', 'keyed'),
        [
            pytest.param(3, '0, 3, 6, 9', id='every-key-where-they-are-few'),
            pytest.param(1, '0, 1, 2, 3, 4 and 7 more', id='the-first-five-where-they-are-many'),
        ],
    )
    def test_a_key_that_is_no_slice_is_refused_naming_the_keys(self, horizon, keyed):
        """A key is where a window starts, so a label inside one names no slice."""
        axis = sps.EachWindow('snapshot', horizon=horizon, lookahead=0)
        refusal = f'key=99 is no slice of this axis, whose {12 // horizon} slices are keyed {keyed}.'
        with pytest.raises(sps.errors.SpecsolveError, match=re.escape(refusal)):
            sps.build_slice(WINDOW, span_sources(), axis, 99)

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

    def test_the_window_a_carried_sweep_stopped_at_builds_alone(self, tmp_path):
        """A carried sweep stops at a window that leaves nothing to hand on, and that window builds alone."""
        axis, stopped = _stopped_at_the_second_window(tmp_path / 'runs')
        ran = sps.scan_archive(tmp_path / 'runs')
        assert ran.keys == [0, 3], 'the window that solved, and the one the sweep stopped at'
        with sps.build_slice(WINDOW, stopped, axis, 3, sweep=ran) as model:
            assert model.solve().termination_condition == 'infeasible', 'built alone, it is the window that failed'

    @pytest.mark.parametrize(
        ('key', 'refusal'),
        [
            pytest.param(
                6,
                "slice 3 terminated infeasible in sweep=, so it left no ['soc'] to build slice 6 from.",
                id='the-slice-before-left-nothing',
            ),
            pytest.param(
                9,
                "sweep= did not run slice 6, the one before 9, so it holds no ['soc'] to build slice 9 from. "
                'It ran 2 slice(s), keyed 0, 3.',
                id='the-slice-before-never-ran',
            ),
        ],
    )
    def test_a_slice_the_sweep_never_reached_is_refused(self, key, refusal, tmp_path):
        """Past where a carried sweep stopped, no slice was built, so there is nothing to build one from."""
        axis, stopped = _stopped_at_the_second_window(tmp_path / 'runs')
        with pytest.raises(sps.errors.SpecsolveError, match=re.escape(refusal)):
            sps.build_slice(WINDOW, stopped, axis, key, sweep=sps.scan_archive(tmp_path / 'runs'))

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
            'g': ['a', 'b'],
            'seed': pl.DataFrame({'value': [1.0]}),
            'demand': pl.DataFrame({'draw': [1, 2], 'value': [3.0, 4.0]}),
        }
        axis = sps.EachLabel('draw', carry={'seed': 'state'})
        live = sps.solve_over(SWITCHED_OFF, sources, axis, archive=tmp_path / 'study')
        assert live.primal('p')['draw'].unique().to_list() == [1], 'the second draw builds no p'

        read = sps.read_archive(tmp_path / 'study').evaluate('state + q').sort('draw')
        assert read['value'].to_list() == [3.0, 4.0], 'each draw read against the model it was solved as'


class TestEvaluateAcrossASweep:
    def test_a_sweep_archive_evaluates_a_quantity_the_file_never_named_per_slice(self, tmp_path):
        """`Sweep.evaluate` reads an undeclared quantity at each slice's own solution, as that slice alone does."""
        axis = sps.EachLabel('scenario')
        sps.solve_over(DISPATCH_SPEC, scenario_sources(), axis, archive=tmp_path / 'study.zip')
        sweep = sps.read_archive(tmp_path / 'study.zip', tmp_path / 'out')
        expr = 'sum(p * cost, over=generator)'
        swept = sweep.evaluate(expr)
        for key in sweep.keys:
            with sps.build_slice(DISPATCH_SPEC, scenario_sources(), axis, key) as model:
                live = model.solve().evaluate(expr)
            got = swept.filter(pl.col(sweep.key_name) == key).drop(sweep.key_name)
            columns = live.columns[:-1]
            assert got.sort(columns).equals(live.sort(columns)), (
                f'slice {key!r} evaluates at its own primal, no re-solve'
            )

    def test_a_scanned_sweep_archive_evaluates_the_same(self, tmp_path):
        """A sweep left on disk (`scan_archive`) evaluates against those tables, the same values a sweep in memory reads."""
        sps.solve_over(DISPATCH_SPEC, scenario_sources(), sps.EachLabel('scenario'), archive=tmp_path / 'study.zip')
        expr = 'sum(p * cost, over=generator)'
        whole = sps.read_archive(tmp_path / 'study.zip', tmp_path / 'whole').evaluate(expr)
        scanned = sps.scan_archive(tmp_path / 'study.zip', tmp_path / 'scan').evaluate(expr)
        assert scanned.equals(whole), 'a scanned sweep evaluates against the tables on disk, the same answer'

    def test_a_live_sweep_has_no_model_to_evaluate_against(self):
        """A live sweep keeps no model, so an undeclared expression names the archive and a declared one still reads."""
        spec = override(DISPATCH_SPEC, **{'expressions.spend': 'sum(p * cost, over=generator)'})
        runs = sps.solve_over(spec, scenario_sources(), sps.EachLabel('scenario'))
        with pytest.raises(sps.errors.SpecsolveError, match='no model behind it') as refused:
            runs.evaluate('sum(p, over=generator)')
        assert 'archive=' in str(refused.value), 'the refusal names what gives a sweep its models back'
        assert 'read_archive' in str(refused.value), 'and where the sweep that reads any expression comes from'
        assert 'sps.solve(' not in str(refused.value), (
            "one solve of a sweep's sources is another question, and here it is refused: they hold a row per scenario"
        )
        assert runs.evaluate('spend')['scenario'].n_unique() == len(runs), (
            'the declared name answers without a model, stitched from every slice'
        )

    def test_evaluate_across_a_sweep_refuses_an_expression_that_reads_a_carried_parameter(self, tmp_path):
        """The narrow gap: a carried value is a previous slice's answer, not stored data, so evaluate refuses it."""
        sps.solve_over(
            WINDOW,
            span_sources(),
            replace(WINDOW_AXIS, carry={'soc_initial': 'soc'}),
            archive=tmp_path / 'roll.zip',
        )
        sweep = sps.read_archive(tmp_path / 'roll.zip', tmp_path / 'roll')
        assert sweep.evaluate('sum(p * cost)', per_window=True).height, (
            'an expression over static data evaluates per slice'
        )
        with pytest.raises(sps.errors.SpecsolveError, match='carried'):
            sweep.evaluate('soc_initial')

    def test_evaluate_reads_an_undeclared_expression_as_an_answer_like_primal(self, tmp_path):
        """`evaluate` stitches as `primal` does — the sliced dimension back, the slice key gone."""
        sps.solve_over(WINDOW, span_sources(), WINDOW_AXIS, archive=tmp_path / 'roll.zip')
        answer = sps.read_archive(tmp_path / 'roll.zip', tmp_path / 'roll')
        reindexed = answer.evaluate('sum(p, over=generator)')
        assert reindexed.columns == ['snapshot', 'value'], 'the sliced dimension is restored and the slice key dropped'
        by_hand = answer.primal('p').group_by('snapshot').agg(pl.col('value').sum()).sort('snapshot')
        assert reindexed.sort('snapshot').equals(by_hand.select('snapshot', 'value')), (
            'the evaluated expression equals the answer of the primal summed by hand'
        )
        assert answer.evaluate('sum(p * cost)', per_window=True).height == len(answer), 'one total per window'

    def test_evaluate_refuses_a_quantity_reduced_over_the_sliced_dim_and_names_per_window(self, tmp_path):
        """A scalar per window has no labels of the sliced dimension to restore, so its answer is refused."""
        sps.solve_over(WINDOW, span_sources(), WINDOW_AXIS, archive=tmp_path / 'roll.zip')
        answer = sps.read_archive(tmp_path / 'roll.zip', tmp_path / 'roll')
        with pytest.raises(sps.errors.SpecsolveError, match=r"no answer over 'snapshot'.*per_window=True"):
            answer.evaluate('sum(p * cost)')


class TestASweepArchive:
    def test_an_archive_read_whole_owes_the_members_nothing_and_a_scanned_one_owes_them_everything(
        self, dispatch_yaml: Path, dispatch_table_inputs, tmp_path: Path
    ) -> None:
        """`read_archive` holds sources and answer in memory; `scan_archive` reads them off the members."""
        sps.solve(dispatch_yaml, dispatch_table_inputs, archive=tmp_path / 'case.zip')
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

    def test_a_sweep_archive_read_whole_answers_the_table_readers(
        self, dispatch_yaml: Path, dispatch_table_inputs, tmp_path: Path
    ) -> None:
        """`read_archive` returns a `Sweep` in memory, `scan_archive` one that reads off the unpacked files."""
        axis = sps.EachLabel('scenario')
        sources = {**dispatch_table_inputs, 'load': load_by_scenario(['low', 'high'])}
        sps.solve_over(dispatch_yaml, sources, axis, archive=tmp_path / 'study.zip')

        loaded = sps.read_archive(tmp_path / 'study.zip', tmp_path / 'study')
        scanned = sps.scan_archive(tmp_path / 'study.zip', tmp_path / 'study')

        assert loaded.primal('p').equals(scanned.primal('p')), 'the same study, read two ways'
        assert loaded.primal('p').equals(scanned.scan('p').collect()), 'and lazily'

    @pytest.mark.parametrize('target', ['study', 'study.zip'], ids=['a-directory', 'a-zip'])
    def test_an_archived_sweep_keyed_by_datetimes_in_a_time_zone_reads_back(
        self, target: str, dispatch_yaml: Path, dispatch_table_inputs, tmp_path: Path
    ) -> None:
        """An archive holds every datetime in UTC, and a record names its slice by the key's text as it was solved."""
        paris = zoneinfo.ZoneInfo('Europe/Paris')
        days = {'low': datetime(2025, 1, 1, tzinfo=paris), 'high': datetime(2025, 1, 2, tzinfo=paris)}
        by_day = load_by_scenario(list(days)).with_columns(
            pl.col('scenario').replace_strict(days, return_dtype=pl.Datetime('us', 'Europe/Paris'))
        )
        sources = {**dispatch_table_inputs, 'load': by_day}
        runs = sps.solve_over(dispatch_yaml, sources, sps.EachLabel('scenario'), archive=tmp_path / target)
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

    def test_a_label_sweep_archive_evaluates_an_undeclared_expression_per_slice(
        self, dispatch_yaml: Path, dispatch_table_inputs, tmp_path: Path
    ) -> None:
        """A label sweep's answer is its slices, so the archive alone puts each slice back against its model."""
        sources = {**dispatch_table_inputs, 'load': load_by_scenario(['low', 'high'])}
        runs = sps.solve_over(dispatch_yaml, sources, sps.EachLabel('scenario'), archive=tmp_path / 'study')
        for read in (sps.read_archive, sps.scan_archive):
            valued = read(tmp_path / 'study').evaluate('sum(p, over=generator)')
            by_hand = runs.primal('p').group_by('scenario', 'snapshot').agg(pl.col('value').sum())
            assert valued.sort('scenario', 'snapshot').equals(by_hand.sort('scenario', 'snapshot')), (
                f'{read.__name__}: each slice valued at its own solution, keyed by it'
            )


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


#: The window model whose one named expression is reduced over the window, so
#: no expression has an answer over `snapshot`.
WINDOW_TOTAL = override(WINDOW, **{'expressions.window_spend': 'sum(sum(p * cost, over=generator), over=snapshot)'})


class TestARollingHorizonArchive:
    """A rolling horizon reads the same names off its archive as it does live."""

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
            pytest.param(sps.scan_archive, lambda sweep, out: sweep.scan('soc', per_window=True), id='scan-per-window'),
            pytest.param(
                sps.read_archive, lambda sweep, out: sweep.evaluate('sum(p, over=generator)'), id='evaluate-undeclared'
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

    @pytest.mark.parametrize('archived', [False, True], ids=['live', 'archived'])
    def test_a_kind_with_no_answer_over_the_window_names_what_it_left_out(self, archived: bool, tmp_path: Path) -> None:
        """Every slice solved, so `to_dataset()` names the expression it could not stitch and blames no solve."""
        runs = rolling_archive(tmp_path, WINDOW_TOTAL)
        sweep = sps.read_archive(tmp_path / 'roll.zip', tmp_path / 'loaded') if archived else runs
        with pytest.raises(sps.errors.SpecsolveError, match=r'window_spend.*not over the windowed dimension'):
            sweep.to_dataset(kind='expression')
