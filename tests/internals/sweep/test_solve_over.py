"""The fold: one plan per slice; what a sweep refuses and what a carry hands on are in ``tests/test_solve_over.py``."""

from __future__ import annotations

import contextlib
import datetime
import importlib.metadata
import json
import math
import multiprocessing
import re
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from dataclasses import replace
from itertools import accumulate
from unittest import mock

import polars as pl
import pytest
from mathspec import override

import specsolve as sps
from specsolve._engine import linear_update
from specsolve._inputs import as_program
from specsolve._sources import as_sources
from specsolve._sweep import axes
from specsolve._sweep import solve_over as driver
from specsolve._sweep import sweep as sweep_module
from specsolve._sweep.axes import axis_from
from specsolve.types import Metrics, Provenance
from tests.helpers import EXECUTORS, SWEEP_SHAPES, Inline, answer_of, entered, named_spec
from tests.models import (
    DISPATCH_SPEC,
    DISPATCH_YAML,
    MULTI_STORE,
    SPENDING,
    STATIC,
    SWEEP_GENERATORS,
    WINDOW,
    WINDOW_AXIS,
    charging_at_each_horizon_end,
    dispatch_table_inputs,
    load_by_scenario,
    scenario_sources,
    span_sources,
)

#: Dispatch, declaring no scenario: the slice column never appears in the model.
SOLVE_OVER_DISPATCH = DISPATCH_SPEC


def solve_over_p_max_as_a_path(directory) -> tuple[dict[str, object], pl.DataFrame]:
    """The scenario sources with `p_max` written under *directory* and given as its file name, beside the table."""
    sources = scenario_sources()
    table = sources.pop('p_max')
    assert isinstance(table, pl.DataFrame)
    table.write_parquet(directory / 'p_max.parquet')
    return {**sources, 'p_max': 'p_max.parquet'}, table


#: Every slice carries its own state into the next window.
CARRIED = replace(WINDOW_AXIS, carry={'soc_initial': 'soc'})

#: A window refuses a reader asked `per_window=True` of a sweep that was not cut into windows.
NOT_CUT = 'not cut into windows: its answer already is one table per slice'

STORES = ['battery', 'pumped']


def _draw(base: dict, scenario: str, snapshots: int = 4) -> pl.DataFrame:
    """One scenario's load, cut to its first *snapshots* coordinates."""
    return base['load'].filter(pl.col('scenario') == scenario).drop('scenario').head(snapshots)


def multi_store_sources() -> dict[str, object]:
    """Two stores, each with a real starting level worth handing on at a horizon end."""
    return {
        **span_sources(12),
        'storage': pl.DataFrame({'storage': STORES}),
        'soc_initial': pl.DataFrame({'storage': STORES, 'value': [40.0, 20.0]}),
        'efficiency': pl.DataFrame({'storage': STORES, 'value': [0.9, 0.75]}),
    }


_OPTIONS = {'time_limit': math.inf, 'presolve': 'on'}


def _by_scenario(shape):
    """The record of the scenario sweep in one of ``SWEEP_SHAPES``."""
    return lambda tmp_path: (
        shape(
            tmp_path, SOLVE_OVER_DISPATCH, scenario_sources(), sps.EachLabel('scenario'), solver_options=_OPTIONS
        ).records
    )


def _rolling(tmp_path) -> pl.DataFrame:
    carry = {'soc_initial': 'soc'}
    return sps.solve_over(WINDOW, span_sources(), replace(WINDOW_AXIS, carry=carry), solver_options=_OPTIONS).records


def _archived(tmp_path) -> pl.DataFrame:
    axis = sps.EachLabel('scenario')
    sps.solve_over(SOLVE_OVER_DISPATCH, scenario_sources(), axis, archive=tmp_path / 'case', solver_options=_OPTIONS)
    return pl.read_parquet(sorted((tmp_path / 'case' / 'answer' / 'record').glob('*.parquet')))


def _archived_by_label(tmp_path):
    return sps.solve_over(SOLVE_OVER_DISPATCH, scenario_sources(), sps.EachLabel('scenario'), archive=tmp_path / 'runs')


@pytest.fixture(scope='module')
def overlapping() -> sweep_module.Sweep:
    """The overlapping-window sweep, solved once for every test that only reads it."""
    return sps.solve_over(
        WINDOW,
        span_sources(12),
        sps.EachWindow('snapshot', horizon=3, lookahead=3, carry={'soc_initial': 'soc'}),
    )


HOURS = [datetime.datetime(2030, 1, 1, h) for h in range(6)]

#: The window model over hours, a datetime dimension.
BY_THE_HOUR = named_spec('solve_over_window_by_the_hour')

#: Six coordinates, three windows of two, whatever the coordinates *are*:
#: `horizon` and `lookahead` count coordinates rather than coordinate values.
COORDINATE_TYPES = [
    pytest.param(list(range(6)), id='dense-ints'),
    pytest.param([0, 10, 20, 30, 40, 50], id='gapped-ints'),
    pytest.param(list(range(100, 106)), id='ints-not-from-zero'),
    pytest.param(HOURS, id='datetimes'),
    pytest.param([f's{i}' for i in range(6)], id='strings'),
]

#: Window horizons that are not all the same size. Between them: a telescoping
#: sequence that coarsens, one that refines, months of unequal length, and a
#: sequence overshooting the axis so its tail horizons have nothing to cover.
HORIZONS = [
    pytest.param([1, 2, 3, 6], id='coarsening'),
    pytest.param([6, 3, 2, 1], id='refining'),
    pytest.param([4, 4, 4], id='uniform-spelled-as-a-sequence'),
    pytest.param([5, 7], id='two-unequal-months'),
    pytest.param([5, 7, 99], id='a-horizon-past-the-end-of-the-axis'),
]


def _starts(horizons: list[int], total: int) -> list[int]:
    """Where each window starts — the keys a horizon list implies, a horizon past the end contributing none."""
    starts, at = [], 0
    for horizon in horizons:
        if at >= total:
            break
        starts.append(at)
        at += horizon
    return starts


#: Horizon lists whose last element overshoots what the axis has left — an int that
#: does not divide, and a sequence whose tail reaches past the end.
OVERSHOOTING = [
    pytest.param(5, 12, [5, 5, 2], id='an-int-that-does-not-divide'),
    pytest.param(7, 12, [7, 5], id='an-int-larger-than-the-remainder'),
    pytest.param(20, 12, [12], id='an-int-larger-than-the-axis'),
    pytest.param([5, 7, 99], 12, [5, 7], id='a-sequence-reaching-past-the-end'),
    pytest.param([5, 20], 12, [5, 7], id='a-sequence-whose-last-horizon-overshoots'),
]


def _in_unit(unit, *, nanoseconds=0):
    """``HOURS`` stored in *unit*, the first *nanoseconds* past the hour."""
    return (
        pl.Series(HOURS).cast(pl.Datetime('ns')) + pl.Series([nanoseconds, *[0] * 5]).cast(pl.Duration('ns'))
    ).dt.cast_time_unit(unit)


def windowed(coordinates):
    """``WINDOW`` with ``snapshot`` declared the dtype its *coordinates* are."""
    first = coordinates[0]
    if isinstance(first, datetime.datetime):
        return BY_THE_HOUR
    if isinstance(first, str):
        return named_spec('solve_over_window_by_name')
    return WINDOW


def coordinate_sources(coordinates, load=10.0):
    """Six coordinates of flat load, whatever the coordinates are."""
    return {
        **STATIC,
        'snapshot': pl.DataFrame({'snapshot': coordinates}),
        'load': pl.DataFrame({'snapshot': coordinates, 'value': [load] * 6}),
        'soc_initial': pl.DataFrame({'value': [0.0]}),
    }


def _keyed_by_datetime(keys):
    """``scenario_sources`` with its first three keys keyed by *keys* rather than by name."""
    sources = scenario_sources()
    named = pl.DataFrame({'scenario': ['low', 'mid', 'high'], 'key': keys[:3]})
    load = pl.DataFrame(sources['load']).join(named, on='scenario').drop('scenario').rename({'key': 'scenario'})
    return {**sources, 'load': load}


#: Axis lengths, horizons and lookaheads, each tail included: a horizon of one, and one that does not divide.
GEOMETRIES = [
    pytest.param(periods, horizon, lookahead, id=f'n{periods}-h{horizon}-la{lookahead}')
    for periods in (1, 2, 5, 7, 12)
    for horizon in (1, 2, 3, 6)
    for lookahead in range(7 - horizon)
]


def _typed_apart(in_load, in_cost):
    """Dispatch sources whose `load` and `cost` each carry one `draw`; a label given as a series keeps its type."""
    load = pl.DataFrame({'draw': [in_load] * 4, 'snapshot': range(4), 'value': [5.0, 6.0, 7.0, 8.0]})
    drawn = in_cost.extend_constant(in_cost[0], 1) if isinstance(in_cost, pl.Series) else [in_cost] * 2
    cost = pl.DataFrame({'draw': drawn, 'generator': SWEEP_GENERATORS, 'value': [1.0, 50.0]})
    return {**STATIC, 'snapshot': range(4), 'load': load, 'cost': cost}


def _window_with(constraint, **parameters):
    """`WINDOW` with one more constraint over `snapshot`, and any parameter it reads."""
    return override(
        WINDOW,
        [{'parameters': parameters, 'constraints': {'extra': constraint}}],
    )


#: Every shape `build` takes for a source that does not carry the axis: a number for a scalar parameter, a bare
#: sequence for a dimension's labels, a `{label: value}` map. None is a table, so the axis has nothing to filter in it.
NOT_A_TABLE = [
    pytest.param(WINDOW, span_sources, WINDOW_AXIS, {'soc_initial': 0.0}, id='a-number'),
    pytest.param(SOLVE_OVER_DISPATCH, scenario_sources, sps.EachLabel('scenario'), {'snapshot': range(4)}, id='bare-labels'),
    pytest.param(SOLVE_OVER_DISPATCH, scenario_sources, sps.EachLabel('scenario'), {'cost': {'wind': 1.0, 'gas': 50.0}}, id='a-map'),
]  # fmt: skip


class Elsewhere(Inline):
    """An executor whose worker runs in another directory, as a cluster's worker does on another machine."""

    def __init__(self, directory):
        self.directory = directory

    def submit(self, fn, /, *args, **kwargs):
        with contextlib.chdir(self.directory):
            return super().submit(fn, *args, **kwargs)


def _dated_sources(labels: list[datetime.datetime], load_labels: pl.Series) -> dict[str, object]:
    """The full span over *labels*, its load keyed by *load_labels*."""
    sources = span_sources(len(labels))
    return {
        **sources,
        'snapshot': pl.DataFrame({'snapshot': labels}),
        'load': sources['load'].with_columns(load_labels.alias('snapshot')),
    }


class TestContract:
    class TestEachLabel:
        @pytest.mark.parametrize(
            ('read', 'args', 'kwargs', 'refusal'),
            [
                pytest.param('primal', ('q',), {}, "no variable 'q' in this sweep", id='primal'),
                pytest.param(
                    'scan', ('p', 'objective'), {}, 'primal, dual, expression', id='scan-a-kind-that-is-no-table'
                ),
                pytest.param(
                    'to_pandas', ('p', 'cost'), {}, 'primal, dual, expression', id='to_pandas-a-kind-that-is-no-table'
                ),
                pytest.param(
                    'evaluate',
                    ('2 * p',),
                    {},
                    'holds no named expression tables, though 3 of its 3 slices left values',
                    id='an-expression-it-holds-no-table-of',
                ),
                pytest.param('dual', ('balance',), {'per_window': True}, NOT_CUT, id='dual-per-window'),
                pytest.param('to_dataset', (), {'per_window': True}, NOT_CUT, id='to_dataset-per-window'),
            ],
        )
        def test_a_read_the_sweep_cannot_answer_says_what_it_does_hold(self, read, args, kwargs, refusal, sweep):
            """Everything a slice produced is kept, so a miss is a name, and `per_window` is refused rather than ignored."""
            with pytest.raises(sps.errors.SpecsolveError, match=re.escape(refusal)) as raised:
                getattr(sweep, read)(*args, **kwargs)
            assert 'did not solve' not in str(raised.value), 'every slice solved, and no refusal says otherwise'

        def test_a_sweep_that_solved_nothing_blames_the_solve_and_still_archives_its_records(self, tmp_path):
            """Every slice is infeasible: an absent table names that one cause, and the archive writes the record alone."""
            sources = scenario_sources()
            sources['load'] = sources['load'].with_columns(pl.col('value') + 1_000)
            runs = sps.solve_over(SOLVE_OVER_DISPATCH, sources, sps.EachLabel('scenario'))

            assert len(runs) == 3, 'an unsolvable slice is still a row of the record'
            assert runs.records['objective'].null_count() == 3, 'no slice reached one, and none is written as nan'
            with pytest.raises(sps.errors.SpecsolveError, match='holds no variable tables at all') as raised:
                runs.primal('p')
            assert 'infeasible' in str(raised.value), 'the message names what the slices actually did'
            with pytest.raises(sps.errors.SpecsolveError, match='holds no variable tables at all'):
                runs.to_dataset()

            sps.solve_over(SOLVE_OVER_DISPATCH, sources, sps.EachLabel('scenario'), archive=tmp_path / 'sweep')
            out = tmp_path / 'sweep' / 'answer'
            records = pl.read_parquet(sorted((out / 'record').glob('*.parquet')))
            assert records['termination_condition'].unique().to_list() == ['infeasible'], 'every slice, as recorded'
            assert not (out / 'primal').exists(), 'no tables are written, there being none'
            assert sps.read_archive(tmp_path / 'sweep').records.height == records.height, (
                'the archived study reads back'
            )

        def test_a_name_the_sweep_does_not_hold_says_what_it_does_hold(self, sweep):
            """Everything a slice produced is kept, so a miss is a name, not a flag."""
            with pytest.raises(sps.errors.SpecsolveError, match="no variable 'q' in this sweep"):
                sweep.primal('q')
            with pytest.raises(sps.errors.SpecsolveError, match="no constraint 'nope' in this sweep"):
                sweep.dual('nope')

        def test_a_bad_name_is_reported_without_the_optional_dependency(self, sweep):
            """`to_pandas` answers about the model before the environment, and a name it holds says what to install."""
            with mock.patch.dict(sys.modules, {'pandas': None}):
                with pytest.raises(sps.errors.SpecsolveError, match="no variable 'q' in this sweep"):
                    sweep.to_pandas('q')
                with pytest.raises(ModuleNotFoundError, match='pip install pandas'):
                    sweep.to_pandas('p')

        def test_a_serial_fold_builds_once_and_updates(self, builds):
            """Nothing after the first slice pays for the YAML, the program or a fresh solver, which only `build` shows."""
            built = builds(driver)

            runs = sps.solve_over(SOLVE_OVER_DISPATCH, scenario_sources(), sps.EachLabel('scenario'))

            assert len(runs) == 3, 'three slices'
            assert len(built) == 1, f'{len(built)} builds for three slices — the fold stopped updating'
            seen = built[0].metrics()
            assert (seen.solver_instances, seen.solves) == (1, 3), (
                'one solver load, the slices differing only in numbers'
            )

        @pytest.mark.parametrize(
            ('spec', 'sources', 'axis', 'given'),
            [
                pytest.param(SOLVE_OVER_DISPATCH, scenario_sources, sps.EachLabel('scenario'), {'load'}, id='a label'),
                pytest.param(WINDOW, span_sources, WINDOW_AXIS, {'snapshot', 'load'}, id='a window'),
                pytest.param(
                    WINDOW,
                    span_sources,
                    replace(WINDOW_AXIS, carry={'soc_initial': 'soc'}),
                    {'snapshot', 'load', 'soc_initial'},
                    id='a window that carries',
                ),
            ],
        )
        def test_a_slice_updates_the_model_with_what_its_axis_cut_and_what_it_was_handed(
            self, monkeypatch, spec, sources, axis, given
        ):
            """A source every slice shares is read at the build and by no update after it."""
            real = sps.types.Model.update
            passed: list[set[str]] = []
            monkeypatch.setattr(
                sps.types.Model, 'update', lambda model, sources: passed.append(set(sources)) or real(model, sources)
            )

            sps.solve_over(spec, sources(), axis)

            assert passed == [given, given], 'three slices, so two updates, each given the sources that differ'

        def test_a_label_sweep_whose_slices_differ_in_numbers_alone_builds_once(self, monkeypatch):
            """Each later slice gives `load` at the rows the first had, which the model takes without a build."""
            real = linear_update.LinearUpdate.put_on
            took: list[bool] = []
            monkeypatch.setattr(linear_update.LinearUpdate, 'put_on', lambda *args: took.append(True) or real(*args))

            sps.solve_over(SOLVE_OVER_DISPATCH, scenario_sources(), sps.EachLabel('scenario'))

            assert took == [True, True], 'a slice after the first ran a build'

        def test_a_pooled_fold_builds_per_slice(self, builds):
            """The exception: a built model cannot be pickled, so a pooled slice builds its own."""
            built = builds(driver)

            with ThreadPoolExecutor(2) as pool:
                runs = sps.solve_over(SOLVE_OVER_DISPATCH, scenario_sources(), sps.EachLabel('scenario'), executor=pool)

            assert len(runs) == 3, 'three slices'
            assert len(built) == 3, 'a slice that may run in another process builds its own model'

        def test_a_scenario_sweep_solves_each_slice_and_keys_the_answers(self, sweep):
            """The model never mentions `scenario`, so the driver filters on it and drops it."""
            runs = sweep

            assert len(runs) == 3, 'one slice per scenario'
            assert runs.keys == ['high', 'low', 'mid'], 'keys come back sorted, not in data order'
            assert runs.records.columns == [
                'scenario', 'status', 'termination_condition', 'objective', 'has_primal', 'dual_bound', 'optimality_gap',
                'solved_at', 'specsolve_run', 'slice_axis', 'slice', 'solver', 'solver_version', 'solver_options',
                'specsolve_version', 'mathspec_version',
            ], 'the record, keyed'  # fmt: skip
            assert set(runs.primal('p').columns) == {'scenario', 'snapshot', 'generator', 'value'}, (
                'the key column beside the dimensions of the variable'
            )
            assert runs.primal('p').height == 3 * 4 * 2, 'three scenarios, four snapshots, two generators'

            assert runs.records['solver'].to_list() == ['highs'] * 3, 'every slice names the solver that answered it'
            by_key = dict(zip(runs.records['scenario'], runs.records['objective'], strict=True))
            assert by_key['low'] < by_key['mid'] < by_key['high'], 'a bigger load is a costlier dispatch'

        def test_each_slice_matches_solving_that_slice_alone(self, sweep):
            """The fold must not change the answer — the oracle is `solve` itself."""
            folded = dict(zip(sweep.records['scenario'], sweep.records['objective'], strict=True))

            for scenario, expected in folded.items():
                one = scenario_sources()
                one['load'] = _draw(one, scenario)
                with sps.solve(SOLVE_OVER_DISPATCH, one) as result:
                    assert result.objective == pytest.approx(expected), f'slice {scenario!r} is that slice solved alone'

        def test_a_sweep_that_solved_nothing_blames_the_solve(self):
            """Every slice is infeasible, its load past total capacity, and an absent table names that one cause."""
            sources = scenario_sources()
            sources['load'] = sources['load'].with_columns(pl.col('value') + 1_000)
            runs = sps.solve_over(SOLVE_OVER_DISPATCH, sources, sps.EachLabel('scenario'))

            assert len(runs) == 3, 'an unsolvable slice is still a row of the record'
            assert runs.records['objective'].null_count() == 3, 'no slice reached one, and none is written as nan'
            with pytest.raises(sps.errors.SpecsolveError, match='holds no variable tables at all') as raised:
                runs.primal('p')
            assert 'infeasible' in str(raised.value), 'the message names what the slices actually did'

        def test_a_sweep_that_solved_and_holds_no_expression_does_not_blame_the_solve(self, sweep):
            """A kind the sweep holds no table of was read as a sweep that solved nothing, though every slice solved."""
            assert sweep.records['has_primal'].all()
            with pytest.raises(sps.errors.SpecsolveError, match='holds no named expression tables') as raised:
                sweep.evaluate('2 * p')
            assert 'did not solve' not in str(raised.value), (
                'every slice solved, and the refusal does not say otherwise'
            )
            assert '3 of its 3 slices left values' in str(raised.value), 'the refusal says what is true of them'

        def test_a_slice_that_reached_no_objective_does_not_poison_the_sweep(self):
            """An absent objective is null, since nan is a number to every aggregate and would make the sweep's mean nan."""
            sources = scenario_sources()
            sources['load'] = sources['load'].with_columns(
                pl.when(pl.col('scenario') == 'high').then(pl.col('value') + 1_000).otherwise(pl.col('value'))
            )
            runs = sps.solve_over(SOLVE_OVER_DISPATCH, sources, sps.EachLabel('scenario'))

            assert runs.records['objective'].null_count() == 1, 'the one slice that came back infeasible'
            assert runs.records['objective'].is_nan().sum() == 0, 'written as no value rather than as nan'
            assert runs.records['objective'].mean() == pytest.approx(
                runs.records.filter('has_primal')['objective'].mean()
            ), 'so the mean over the sweep is the mean over the slices that solved'

    class TestEachWindow:
        """The coupled case."""

        def test_overlapping_windows_advance_by_step_and_look_ahead_by_length(self, overlapping):
            runs = overlapping
            assert runs.keys == [0, 3, 6, 9], 'one window every three coordinates'
            assert runs.primal('soc', per_window=True).filter(pl.col('snapshot_start') == 9).height == 3, (
                'the tail window is short rather than padded: 9..11 is three rows, not six'
            )

        def test_stitch_drops_the_overlap_and_restores_the_global_coordinate(self, overlapping):
            """The answer a rolling horizon is for, without the caller doing arithmetic."""
            runs = overlapping
            stitched = runs.primal('soc')
            assert stitched.columns == ['snapshot', 'value'], 'the slice bookkeeping is gone'
            assert stitched['snapshot'].to_list() == list(range(12)), 'and every coordinate is present once'
            assert runs.primal('soc', per_window=True).height == 21, 'every window solved its lookahead too'

        def test_duals_stitch_the_same_way_primals_do(self, overlapping):
            """A price at a coordinate is the one of the window whose horizon holds it, not a blend."""
            runs = overlapping
            windows, answer = runs.dual('balance', per_window=True), runs.dual('balance')
            assert windows.columns == ['snapshot_start', 'snapshot', 'value'], (
                'the key, then the window in its own labels'
            )
            assert answer.columns == ['snapshot', 'value'], 'the answer carries no key'
            assert answer['snapshot'].to_list() == list(range(12)), 'one price per coordinate'
            assert windows.height > answer.height, 'the overlap is priced twice before the answer collapses it'

        def test_per_window_keeps_every_row_the_answer_drops(self, overlapping):
            """The answer drops the lookahead rows; `per_window=True` is where they are still read."""
            runs = overlapping
            assert runs.primal('soc').height == 12, "the answer holds only the rows of each window's horizon"
            assert runs.primal('soc', per_window=True).height == 21, 'per window keeps every row every window solved'
            assert runs.records.join(runs.primal('soc', per_window=True), on=runs.key_name).height == 21, (
                'per window is keyed by the same column as `objective`, so the two still join'
            )

        def test_a_rolling_horizon_carries_state_on_from_each_horizon_end(self):
            """Three contiguous windows, each opening on the `soc` the one before it ended on."""
            runs = sps.solve_over(WINDOW, span_sources(), replace(WINDOW_AXIS, carry={'soc_initial': 'soc'}))

            assert runs.keys == [0, 4, 8], 'three windows, keyed by where each starts'
            assert runs.primal('p', per_window=True).height == 3 * 4 * 2, (
                'three windows, four snapshots, two generators'
            )
            assert set(runs.primal('soc', per_window=True).columns) == {'snapshot_start', 'snapshot', 'value'}, (
                'per window the rows carry their own `snapshot`, so the key column cannot be called `snapshot`'
            )
            assert runs.records['objective'].to_list() == pytest.approx([2270.0, 2770.0, 2655.0]), (
                'each window opens on the state the one before left'
            )

        @pytest.mark.parametrize(
            'read',
            [
                pytest.param(lambda sweep, tmp_path: sweep.primal('p', per_window=True), id='a-coordinate-primal'),
                pytest.param(lambda sweep, tmp_path: sweep.dual('balance', per_window=True), id='a-coordinate-dual'),
                pytest.param(lambda sweep, tmp_path: sweep.to_dataset(per_window=True), id='a-coordinate-dataset'),
                pytest.param(
                    lambda sweep, tmp_path: _archived_by_label(tmp_path).scan('p', per_window=True),
                    id='an-archived-scan',
                ),
            ],
        )
        def test_per_window_is_refused_on_a_sweep_that_was_not_cut_into_windows(self, read, sweep, tmp_path):
            """`per_window=True` on a sweep whose answer already is one table per slice is refused rather than ignored."""
            with pytest.raises(
                sps.errors.SpecsolveError, match='not cut into windows: its answer already is one table per slice'
            ):
                read(sweep, tmp_path)

    class TestNamedExpressionsAcrossASweep:
        def test_an_expression_is_stitched_through_each_horizon_and_one_reduced_over_it_reads_per_window(self, priced):
            """The answer of an expression is its dispatch priced by hand, without the lookahead the windows count twice."""
            stitched = priced.evaluate('spend')
            assert stitched.columns == ['snapshot', 'value'], 'the coordinate and its value, as a primal'
            assert stitched['snapshot'].to_list() == list(range(12)), 'one value per coordinate, like a stitched primal'
            by_hand = (
                priced.primal('p')
                .join(STATIC['cost'].rename({'value': 'cost'}), on='generator')
                .group_by('snapshot')
                .agg((pl.col('value') * pl.col('cost')).sum())
                .sort('snapshot')
            )
            assert stitched['value'].to_list() == pytest.approx(by_hand['value'].to_list()), 'each hour priced once'
            assert priced.evaluate('spend', per_window=True)['value'].sum() > stitched['value'].sum(), (
                'the per-window tables still carry the lookahead rows, so their sum double-counts'
            )

            keyed = priced.evaluate('window_spend', per_window=True)
            assert keyed.columns == ['snapshot_start', 'value'], 'keyed by where each window started'
            assert keyed.height == len(priced), 'one total per window, keyed like objective'
            with pytest.raises(sps.errors.SpecsolveError, match=r'not over the windowed dimension.*per_window=True'):
                priced.evaluate('window_spend')
            with pytest.raises(sps.errors.SpecsolveError, match="no named expression 'nope' in this sweep"):
                priced.evaluate('nope')

            pytest.importorskip('xarray')
            price = priced.to_dataarray('balance', 'dual')
            assert (price.name, price.dims) == ('balance', ('snapshot',)), 'over the dimension the axis sliced'
            spent = priced.to_dataset(kind='expression', per_window=True)
            assert set(spent.data_vars) == {'spend', 'window_spend'}, 'every expression the slices evaluated'
            assert spent['spend'].dims == ('snapshot_start', 'snapshot'), (
                'per window, keyed by where each window started'
            )
            assert priced.to_dataset('spend', kind='expression')['spend'].dims == ('snapshot',), (
                'over the sliced dimension'
            )

        def test_each_slice_expression_matches_solving_that_slice_alone(self):
            """The fold must not change an expression's value — the oracle is `solve`."""
            spec = override(SOLVE_OVER_DISPATCH, [{'expressions': {'spend': 'sum(p * cost, over=generator)'}}])
            runs = sps.solve_over(spec, scenario_sources(), sps.EachLabel('scenario'))

            for scenario in runs.keys:
                one = scenario_sources()
                one['load'] = _draw(one, scenario)
                with sps.solve(spec, one) as result:
                    alone = result.evaluate('spend')
                    folded = runs.evaluate('spend').filter(pl.col('scenario') == scenario).drop('scenario')
                    assert folded['value'].to_list() == pytest.approx(alone['value'].to_list()), (
                        'a slice read out of the sweep is the slice solved alone'
                    )

        def test_an_expression_no_slice_could_evaluate_carries_its_reason(self):
            """`price` reads the duals of a model with an integer variable, so it fails in every slice and only on read."""
            spec = override(
                SPENDING, [{'variables': {'charge': {'domain': 'integer'}}, 'expressions': {'price': 'dual(balance)'}}]
            )
            runs = sps.solve_over(spec, span_sources(12), sps.EachWindow('snapshot', horizon=6, lookahead=0))

            assert runs.primal('p').height > 0, 'the failing expression must not fail the sweep'
            assert runs.evaluate('spend').height > 0, 'nor take the healthy expression with it'
            with pytest.raises(sps.errors.SpecsolveError, match='integer'):
                runs.evaluate('price')

    class TestTheCoordinatesAWindowCuts:
        @pytest.mark.parametrize(
            'coordinates',
            [
                pytest.param([0, 10, 20, 30, 40, 50], id='gapped-ints'),
                pytest.param(_in_unit('ns'), id='datetimes-in-nanoseconds'),
                pytest.param([f's{i}' for i in range(6)], id='strings'),
            ],
        )
        def test_a_window_spans_coordinates_whatever_they_are_and_the_stitch_recovers_them(self, coordinates):
            """`horizon` counts coordinates, so `snapshot_start + t` means nothing and the stitch is the only way back."""
            labels = list(coordinates)
            runs = sps.solve_over(
                windowed(labels), coordinate_sources(coordinates), sps.EachWindow('snapshot', horizon=2, lookahead=0)
            )
            assert len(runs) == 3, 'six coordinates, two to a window'
            assert runs.keys == labels[::2], 'a window is keyed by its first coordinate'
            soc = runs.primal('soc', per_window=True)
            assert soc.height == 6, 'three windows of two'
            assert soc['snapshot'].to_list() == labels, 'each window holds its own labels, and no local index'
            assert runs.primal('soc')['snapshot'].to_list() == labels, 'the stitch gives back every coordinate'

        def test_a_datetime_key_in_any_unit_keys_a_sweep_and_one_finer_than_a_microsecond_is_refused(self):
            """A key or a label read out as a python datetime dropped its nanoseconds and no longer matched its own rows."""
            for unit in ('ns', 'ms'):
                runs = sps.solve_over(
                    SOLVE_OVER_DISPATCH, _keyed_by_datetime(_in_unit(unit)), sps.EachLabel('scenario')
                )
                assert runs.keys == HOURS[:3], 'one slice per key, keyed by the instant'

            finer = _in_unit('ns', nanoseconds=1)
            with pytest.raises(sps.errors.DataError, match='finer than a microsecond'):
                sps.solve_over(WINDOW, coordinate_sources(finer), sps.EachWindow('snapshot', horizon=2, lookahead=0))
            with pytest.raises(sps.errors.DataError, match='finer than a microsecond'):
                sps.solve_over(SOLVE_OVER_DISPATCH, _keyed_by_datetime(finer), sps.EachLabel('scenario'))
            sources = {
                **coordinate_sources(_in_unit('ns')),
                'load': pl.DataFrame({'snapshot': finer, 'value': [10.0] * 6}),
            }
            with pytest.raises(sps.errors.DataError, match=r"parameter 'load' holds 'snapshot' label\(s\) finer than"):
                sps.solve_over(windowed(HOURS), sources, sps.EachWindow('snapshot', horizon=2, lookahead=0))

        def test_the_lookahead_the_model_needs_is_one_number_whatever_the_horizons(self):
            """A shift by -1 reads one label ahead, so a lookahead of zero is refused and one is enough at any horizon."""
            ahead = 'soc == shift(soc, along=snapshot, offset=-1) + charge * 0.9 - discharge'
            reaching = override(WINDOW, [{'constraints': {'soc_step': {'expression': ahead}}}])

            for horizon in (3, [1, 2, 3, 6]):
                with pytest.raises(
                    sps.errors.SpecsolveError, match=r'lookahead=0\) looks ahead by 0 label\(s\).*reads 1 ahead'
                ):
                    sps.solve_over(reaching, span_sources(12), sps.EachWindow('snapshot', horizon=horizon, lookahead=0))

                runs = sps.solve_over(
                    reaching, span_sources(12), sps.EachWindow('snapshot', horizon=horizon, lookahead=1)
                )
                assert runs.records['termination_condition'].to_list() == ['optimal'] * len(runs), (
                    'one label of lookahead is what the model reads, so every window is whole'
                )

        @pytest.mark.parametrize('coordinates', COORDINATE_TYPES)
        def test_a_window_spans_coordinates_whatever_they_are_numbered(self, coordinates):
            """`position(snapshot) == 0` counts within the window, so it is each window's first label, whatever its type."""
            runs = sps.solve_over(
                windowed(coordinates),
                coordinate_sources(coordinates, load=5.0),
                sps.EachWindow('snapshot', horizon=2, lookahead=0),
            )

            assert len(runs) == 3, 'six coordinates, two to a window'
            assert runs.keys == coordinates[::2], 'a window is keyed by its first coordinate'
            soc = runs.primal('soc', per_window=True)
            assert soc.height == 6, 'three windows of two'
            assert soc['snapshot'].to_list() == coordinates, 'each window holds its own labels, and no local index'

        @pytest.mark.parametrize('coordinates', COORDINATE_TYPES)
        def test_stitch_recovers_coordinates_no_arithmetic_could(self, coordinates):
            """`snapshot_start + t` means nothing on a datetime or a string axis, so the stitch is the only way back."""
            runs = sps.solve_over(
                windowed(coordinates),
                coordinate_sources(coordinates, load=10.0),
                sps.EachWindow('snapshot', horizon=2, lookahead=0),
            )
            assert runs.primal('soc')['snapshot'].to_list() == coordinates

        @pytest.mark.parametrize(
            ('unit', 'kind'),
            [
                pytest.param('ns', 'window', id='window-ns'),
                pytest.param('ms', 'window', id='window-ms'),
                pytest.param('ns', 'label', id='label-ns'),
                pytest.param('ms', 'label', id='label-ms'),
            ],
        )
        def test_a_sweep_over_a_datetime_axis_in_any_unit_solves(self, unit, kind):
            """The coordinates were read out as python datetimes, which are microseconds, and met a column in another."""
            keys = _in_unit(unit)
            if kind == 'window':
                runs = sps.solve_over(
                    windowed(HOURS),
                    coordinate_sources(keys, load=5.0),
                    sps.EachWindow('snapshot', horizon=2, lookahead=0),
                )
                assert runs.primal('soc')['snapshot'].to_list() == HOURS, 'the stitch gives back every hour'
            else:
                runs = sps.solve_over(SOLVE_OVER_DISPATCH, _keyed_by_datetime(keys), sps.EachLabel('scenario'))
                assert runs.keys == HOURS[:3], 'one slice per key, keyed by the instant'

        def test_a_window_key_column_never_shadows_the_dimension_it_cut(self, sweep):
            """`snapshot_start` holds window starts, beside the `snapshot` every row of a window carries."""
            runs = sps.solve_over(WINDOW, span_sources(), WINDOW_AXIS)
            soc = runs.primal('soc', per_window=True)
            assert soc.columns == ['snapshot_start', 'snapshot', 'value'], 'the key, then the window in its own labels'
            assert runs.records.columns[0] == 'snapshot_start', 'both tables key the same way'
            assert sorted(soc['snapshot_start'].unique().to_list()) == [0, 4, 8], 'one key per window start'

            assert sweep.records.columns[0] == 'scenario', (
                'EachLabel keeps the plain name: there the key really is a coordinate of it'
            )

        @pytest.mark.parametrize('horizons', HORIZONS)
        def test_windows_of_unequal_size_cover_every_coordinate_exactly_once(self, horizons):
            """`horizon` as a sequence keeps those numbers in order, one window each."""
            runs = sps.solve_over(
                WINDOW,
                span_sources(12),
                sps.EachWindow('snapshot', horizon=horizons, lookahead=2, carry={'soc_initial': 'soc'}),
            )
            stitched = runs.primal('soc')

            assert stitched['snapshot'].to_list() == list(range(12)), (
                'every coordinate, once, whatever the horizon sizes'
            )
            assert runs.keys == _starts(horizons, 12), 'one window per horizon, keyed by the coordinate it starts on'
            assert runs.records['termination_condition'].to_list() == ['optimal'] * len(runs), 'every window solved'

    class TestAnAxisIsAValue:
        @pytest.mark.parametrize(
            ('axis', 'written'),
            [
                pytest.param(
                    sps.EachLabel('period', key_name='year'),
                    {'each': 'label', 'dim': 'period', 'key_name': 'year'},
                    id='label-naming-its-key',
                ),
                pytest.param(
                    sps.EachWindow('snapshot', horizon=(2, 4), lookahead=1),
                    {'each': 'window', 'dim': 'snapshot', 'horizon': [2, 4], 'lookahead': 1},
                    id='window-of-listed-horizons',
                ),
                pytest.param(
                    CARRIED,
                    {
                        'each': 'window',
                        'dim': 'snapshot',
                        'horizon': 4,
                        'lookahead': 0,
                        'carry': {'soc_initial': 'soc'},
                    },
                    id='window-carrying',
                ),
            ],
        )
        def test_an_axis_is_a_hashable_value_whose_dict_reads_back_as_itself(self, axis, written):
            """``to_dict`` is plain data with no carry key where nothing is carried, and a carry stays out of the hash."""
            assert axis.to_dict() == written, 'the keys the axis was given, and no others'
            assert axis_from(json.loads(json.dumps(axis.to_dict()))) == axis, 'through JSON and back, the axis it was'
            assert hash(axis) == hash(replace(axis, carry={})), 'the carry, a mapping, is left out of the hash'
            assert (axis == replace(axis, carry={})) == (not axis.carry), 'and kept in the equality'

        @pytest.mark.parametrize(
            'axis',
            [
                pytest.param(sps.EachLabel('period'), id='label'),
                pytest.param(sps.EachLabel('period', carry={'existing': 'total'}), id='label-carrying'),
                pytest.param(sps.EachLabel('period', key_name='year'), id='label-naming-its-key'),
                pytest.param(replace(WINDOW_AXIS, key_name='window'), id='window-naming-its-key'),
                pytest.param(WINDOW_AXIS, id='window'),
                pytest.param(sps.EachWindow('snapshot', horizon=(2, 4), lookahead=1), id='window-of-listed-horizons'),
                pytest.param(replace(WINDOW_AXIS, carry={'soc_initial': 'soc'}), id='window-carrying'),
            ],
        )
        def test_an_axis_reads_back_from_the_json_of_its_dict(self, axis):
            """``to_dict`` is plain data: through JSON and back, it is the axis it was."""
            assert axes.axis_from(json.loads(json.dumps(axis.to_dict()))) == axis

        def test_an_axis_that_carries_nothing_writes_no_carry_key(self):
            """The ``axis.json`` of an archive whose sweep carried nothing holds no ``carry``, as ``INPUTS_LAYOUT`` says."""
            assert sps.EachLabel('period').to_dict() == {'each': 'label', 'dim': 'period'}, (
                'no carry key where nothing is carried'
            )

        def test_solve_over_takes_an_axis_as_its_dict(self):
            """The dict stands where the axis does, carry included."""
            axis = replace(WINDOW_AXIS, carry={'soc_initial': 'soc'})
            given = sps.solve_over(WINDOW, span_sources(), json.loads(json.dumps(axis.to_dict())))
            expected = sps.solve_over(WINDOW, span_sources(), axis)
            assert given.records['objective'].to_list() == expected.records['objective'].to_list()
            assert given.primal('soc').equals(expected.primal('soc')), 'each window started from the one before it'

        def test_an_archive_holds_the_dict_of_its_axis(self, tmp_path):
            """``axis.json`` is ``to_dict``, so the archive's file and the public form are one."""
            axis = replace(WINDOW_AXIS, carry={'soc_initial': 'soc'})
            sps.solve_over(WINDOW, span_sources(), axis, archive=tmp_path / 'roll')
            assert json.loads((tmp_path / 'roll' / 'axis.json').read_text()) == axis.to_dict()

    class TestWhatIsRefusedBeforeASliceIsCut:
        def test_a_labels_table_carrying_the_axis_is_refused_before_another_source_is_read(self, tmp_path):
            """A labels table that carries the axis is refused before a source the slices read, here a path to no file (#2369)."""
            sources = {
                **scenario_sources(),
                'generator': pl.DataFrame({'generator': SWEEP_GENERATORS, 'scenario': ['low', 'mid']}),
                'cost': str(tmp_path / 'missing.parquet'),
            }
            with pytest.raises(sps.errors.DataError) as refused:
                sps.solve_over(SOLVE_OVER_DISPATCH, sources, sps.EachLabel('scenario'))
            assert "the labels table of dimension 'generator'" in str(refused.value), 'not the path no file is at'

        def test_a_start_with_a_status_that_is_none_is_refused_before_a_slice_is_solved(self, tmp_path):
            """A status was read when its slice was solved, so a bad one in the second window left the first on disk."""
            sources = span_sources(8)
            basis = sps.solve(WINDOW, sources, outputs={'basis'}).variable_basis('soc')
            bogus = basis.with_columns(
                pl.when(pl.col('snapshot') >= 4)
                .then(pl.lit('bogus'))
                .otherwise(pl.col('value').cast(pl.String))
                .alias('value')
            )
            out = tmp_path / 'case'
            with pytest.raises(sps.errors.SpecsolveError, match="gives the basis status 'bogus'"):
                sps.solve_over(WINDOW, sources, WINDOW_AXIS, start={'variable_basis': {'soc': bogus}}, archive=out)
            assert not out.exists(), 'refused before the archive is opened, so before any slice is solved'

        @pytest.mark.filterwarnings('ignore:.* has no rows for draw')
        @pytest.mark.parametrize(
            ('in_load', 'in_cost', 'match'),
            [
                pytest.param(
                    float('nan'), float('nan'), "'nan' names more than one slice", id='two nan, unequal yet one text'
                ),
                pytest.param(
                    -1,
                    pl.Series([2**63 + 1], dtype=pl.UInt64),
                    'fit no one column type',
                    id='an int below what unsigned holds beside one above what signed does',
                ),
            ],
        )
        def test_keys_that_cannot_key_one_sweep_are_refused_before_a_slice_is_taken(
            self, tmp_path, in_load, in_cost, match
        ):
            """Two NaN keys read as one text, and integers wider than any one integer type have no type to be written as."""
            out = tmp_path / 'case'
            with pytest.raises(sps.errors.SpecsolveError, match=match):
                sps.solve_over(SOLVE_OVER_DISPATCH, _typed_apart(in_load, in_cost), sps.EachLabel('draw'), archive=out)
            assert not out.exists(), 'refused before the archive is opened, so before any slice is solved'

        def test_a_carry_is_refused_before_a_single_source_is_read(self, tmp_path):
            """A carry is checked before the data, and before a pool, which a carry, sequential by definition, cannot take."""
            sources = {**span_sources(), 'load': str(tmp_path / 'not-written-yet.parquet')}
            with pytest.raises(sps.errors.SpecsolveError, match='does not declare'):
                sps.solve_over(WINDOW, sources, replace(WINDOW_AXIS, carry={'soc_initial': 'nope'}))
            with pytest.raises(sps.errors.SpecsolveError, match='mutually exclusive'):
                sps.solve_over(WINDOW, span_sources(), CARRIED, executor=object())
            with pytest.raises(Exception, match='not-written-yet') as raised:
                sps.solve_over(WINDOW, sources, CARRIED)
            assert not isinstance(raised.value, sps.errors.SpecsolveError), 'the file, not the carry, is what failed'

        def test_an_axis_key_name_overrides_what_it_derived_and_refuses_a_collision(self):
            """The caller's word wins over the derived name, unless it is a declared dimension the tables already carry."""
            runs = sps.solve_over(SOLVE_OVER_DISPATCH, scenario_sources(), sps.EachLabel('scenario', key_name='case'))
            assert runs.records.columns[0] == 'case'
            assert set(runs.primal('p').columns) == {'case', 'snapshot', 'generator', 'value'}, (
                'the key column takes the name the caller gave'
            )

            with pytest.raises(
                sps.errors.SpecsolveError, match=r"key_name='generator' is a dimension the spec declares"
            ):
                sps.solve_over(SOLVE_OVER_DISPATCH, scenario_sources(), sps.EachLabel('scenario', key_name='generator'))

        def test_a_sweep_refuses_a_compiled_program_before_it_solves_a_slice(self):
            """A sweep refuses it in the same `as_program`, and before the first slice is taken."""
            sources = {**dispatch_table_inputs(), 'load': load_by_scenario(['low', 'high'])}
            with pytest.raises(sps.errors.SpecsolveError, match='was compiled from'):
                sps.solve_over(sps.check(DISPATCH_YAML), sources, sps.EachLabel('scenario'), archive='never.zip')

        @pytest.mark.parametrize(
            ('options', 'refusal'),
            [
                pytest.param({'solver_name': 'cplex'}, "unknown solver 'cplex'", id='a-solver-nothing-serves'),
                pytest.param(
                    {'solver_name': 'gurobi'}, 'not installed here', id='a-solver-this-environment-cannot-run'
                ),
                pytest.param(
                    {'also_record': 'TimeLimit'}, "also_record='TimeLimit' is one string", id='one-string-to-record'
                ),
            ],
        )
        def test_a_solve_option_no_slice_could_solve_with_is_refused_before_any_slice_is_cut(
            self, options, refusal, monkeypatch
        ):
            """Every slice solves with the same options, so a bad one is refused before the sweep cuts or builds a slice."""
            from specsolve._sinks import SOLVERS

            monkeypatch.setattr(SOLVERS['gurobi'], 'requires', ('a_package_no_environment_has',))
            monkeypatch.setattr(
                sps.EachLabel, '_slice', lambda *_a, **_k: pytest.fail('a slice was cut before the refusal')
            )
            monkeypatch.setattr(driver, 'build', lambda *_a, **_k: pytest.fail('a slice was built before the refusal'))
            with pytest.raises((sps.errors.SpecsolveError, ModuleNotFoundError), match=re.escape(refusal)):
                sps.solve_over(SOLVE_OVER_DISPATCH, scenario_sources(), sps.EachLabel('scenario'), **options)

    class TestTheModelIsAskedBeforeItIsSliced:
        def test_a_number_stands_for_its_table_and_crosses_a_process_as_itself(self):
            """A source that is not a table cannot carry the axis, so it passes through as itself."""
            as_plain = {**span_sources(), 'soc_initial': 0.0}
            runs = sps.solve_over(WINDOW, as_plain, WINDOW_AXIS)
            tabled = sps.solve_over(WINDOW, span_sources(), WINDOW_AXIS)
            assert runs.records['objective'].to_list() == tabled.records['objective'].to_list()
            with ProcessPoolExecutor(2, mp_context=multiprocessing.get_context('spawn')) as pool:
                pooled = sps.solve_over(WINDOW, as_plain, WINDOW_AXIS, executor=pool)
            assert answer_of(pooled).equals(answer_of(runs)), 'the number crosses a process as itself'

        def test_a_position_counts_within_each_window_and_nothing_warns(self):
            """`position(snapshot) == 0` is each window's first row, which is how an initial condition is written."""
            spec = _window_with({'dims': ['snapshot'], 'where': 'position(snapshot) == 0', 'expression': 'soc <= 50'})
            with warnings.catch_warnings():
                warnings.simplefilter('error')
                runs = sps.solve_over(spec, span_sources(8), WINDOW_AXIS)
            assert runs.dual('extra', per_window=True)['snapshot'].to_list() == [0, 4], (
                'one row at the start of each window'
            )

    class TestTheSourcesASweepTakes:
        @pytest.mark.parametrize(('spec', 'sources', 'axis', 'plain'), NOT_A_TABLE)
        def test_a_sweep_takes_every_source_shape_solve_takes(self, spec, sources, axis, plain):
            """A source that is not a table cannot carry the axis, so it passes through and crosses a process as itself."""
            with_tables = sources()
            as_plain = {**with_tables, **plain}
            runs = sps.solve_over(spec, as_plain, axis)
            assert (
                runs.records['objective'].to_list()
                == sps.solve_over(spec, with_tables, axis).records['objective'].to_list()
            ), 'a number, a sequence and a map attach exactly as the tables they stand for'
            with ProcessPoolExecutor(2, mp_context=multiprocessing.get_context('spawn')) as pool:
                pooled = sps.solve_over(spec, as_plain, axis, executor=pool)
            assert answer_of(pooled).equals(answer_of(runs)), 'the plain shapes cross a process as themselves'

        def test_an_offset_given_as_a_numpy_array_is_read_as_the_list_it_holds(self):
            """A windowed sweep reads a numpy array of offsets as the list it holds, where it used to refuse it unlabelled."""
            numpy = pytest.importorskip('numpy')
            spec = named_spec('solve_over_delayed')
            sources = {'t': list(range(8)), 'g': ['a', 'b']}
            axis = sps.EachWindow('t', horizon=4, lookahead=0)
            listed = sps.solve_over(spec, sources | {'delay': [1, 2]}, axis)
            arrayed = sps.solve_over(spec, sources | {'delay': numpy.array([1, 2])}, axis)
            assert answer_of(arrayed).equals(answer_of(listed)), 'an array of offsets sweeps as the list it holds'

    class TestTheCarry:
        """The row at the horizon end is handed to the next window as a parameter."""

        def test_a_carry_collapses_one_dimension_and_every_other_rides_along(self):
            """`soc` is over `(snapshot, storage)` and `soc_initial` over `(storage)`, so each store hands on its own."""
            runs = sps.solve_over(
                MULTI_STORE, multi_store_sources(), replace(WINDOW_AXIS, carry={'soc_initial': 'soc'})
            )

            assert runs.keys == [0, 4, 8], 'three windows, keyed by where each starts'
            assert set(runs.primal('soc', per_window=True).columns) == {
                'snapshot_start',
                'snapshot',
                'storage',
                'value',
            }, 'the key beside every dimension of the variable'

            def at(name: str, start: int, t: int, store: str) -> float:
                rows = runs.primal(name, per_window=True).filter(
                    (pl.col('snapshot_start') == start)
                    & (pl.col('snapshot') == start + t)
                    & (pl.col('storage') == store)
                )
                return rows['value'].item()

            efficiency = dict(zip(STORES, [0.9, 0.75], strict=True))
            for previous, start in ((0, 4), (4, 8)):
                for store in STORES:
                    opened = at('soc', start, 0, store)
                    expected = (
                        at('soc', previous, 3, store)
                        + at('charge', start, 0, store) * efficiency[store]
                        - at('discharge', start, 0, store)
                    )
                    assert opened == pytest.approx(expected, abs=1e-6), (
                        'the opening row is the previous window at its fourth row, for this same store'
                    )

            fresh = sps.solve_over(MULTI_STORE, multi_store_sources(), WINDOW_AXIS)
            assert not fresh.primal('soc', per_window=True).equals(runs.primal('soc', per_window=True)), (
                'the carry changed nothing'
            )

        def test_the_carried_row_is_the_horizon_end_and_not_the_last_one_solved(self):
            """Under a lookahead the store empties into rows the next window recomputes, so the horizon end is handed on."""
            runs = sps.solve_over(
                WINDOW,
                charging_at_each_horizon_end(),
                sps.EachWindow('snapshot', horizon=3, lookahead=3, carry={'soc_initial': 'soc'}),
            )

            def at(name: str, start: int, t: int) -> float:
                on = (pl.col('snapshot_start') == start) & (pl.col('snapshot') == start + t)
                table = runs.primal(name, per_window=True).filter(on)
                return table['value'].item()

            for start in (0, 3, 6):
                assert at('soc', start, 2) != pytest.approx(at('soc', start, 5), abs=1e-6), (
                    'the horizon end and the last solved row must differ, or this test cannot tell them apart'
                )

            for previous, start in ((0, 3), (3, 6), (6, 9)):
                opened = at('soc', start, 0) - at('charge', start, 0) * 0.9 + at('discharge', start, 0)
                assert opened == pytest.approx(at('soc', previous, 2), abs=1e-6), (
                    "the window opens on the previous one's horizon end"
                )
                assert opened != pytest.approx(at('soc', previous, 5), abs=1e-6), (
                    'and not on the last row it solved, which is lookahead the next window recomputes'
                )

    class TestTheSliceKey:
        """The column a slice is read under: one type, one name, and none the build reserves."""

        def test_a_window_key_name_names_the_column_each_window_is_read_under(self):
            """A window's key is where it started, called `<dim>_start` unless the axis names it."""
            named = sps.solve_over(WINDOW, span_sources(8), replace(WINDOW_AXIS, key_name='window'))
            assert named.primal('soc', per_window=True).columns == ['window', 'snapshot', 'value'], (
                'the key column takes the name the axis gives it'
            )
            assert named.primal('soc').columns == ['snapshot', 'value'], 'and the stitched answer carries no key'

        def test_an_archive_runs_again_under_the_key_name_the_sweep_ran_with(self, tmp_path):
            """The key name was an argument of the call, so the axis an archive stored ran again keyed by its default."""
            axis = sps.EachLabel('scenario', key_name='draw')
            sps.solve_over(SOLVE_OVER_DISPATCH, scenario_sources(), axis, archive=tmp_path / 'study')
            study = sps.read_archive(tmp_path / 'study')
            assert study.axis == axis, 'the axis reads back with the key name it was given'
            assert sps.solve_over(study.spec, study.sources, study.axis).key_name == 'draw'

    class TestExecutors:
        def test_a_path_crosses_to_any_executor_as_the_path(self, tmp_path, monkeypatch):
            """A path is never read here and shipped: the workers read it, whichever executor runs them."""
            monkeypatch.chdir(tmp_path)
            sources, _ = solve_over_p_max_as_a_path(tmp_path)
            crossed: list[object] = []
            original = driver._encode

            def spy(sliced, memo):
                """Record what `p_max` crossed as; the same helper also encodes answers back."""
                encoded = original(sliced, memo)
                if 'p_max' in encoded:
                    crossed.append(encoded['p_max'])
                return encoded

            monkeypatch.setattr(driver, '_encode', spy)
            with ProcessPoolExecutor(2, mp_context=multiprocessing.get_context('spawn')) as pool:
                pooled = sps.solve_over(SOLVE_OVER_DISPATCH, sources, sps.EachLabel('scenario'), executor=pool)
            inline = sps.solve_over(SOLVE_OVER_DISPATCH, sources, sps.EachLabel('scenario'), executor=Inline())

            assert len(crossed) == 6, 'p_max crosses once per slice, three slices under each executor'
            assert set(crossed) == {'p_max.parquet'}, 'a path was read here and shipped as bytes'
            assert answer_of(inline).equals(answer_of(pooled)), 'both executors read the same file'

        @pytest.mark.parametrize('make_executor', EXECUTORS[:2])
        def test_a_pooled_sweep_parses_the_spec_once(self, make_executor, monkeypatch):
            """A worker receives the document already read, so no slice reads the YAML again, counted at `to_spec`."""
            from mathspec import _validation as validation
            from mathspec.spec import Spec

            from specsolve import _inputs as inputs

            parsed: list[object] = []
            original = validation.to_spec

            def spy(spec):
                if not isinstance(spec, Spec):
                    parsed.append(spec)
                return original(spec)

            monkeypatch.setattr(validation, 'to_spec', spy)
            monkeypatch.setattr(inputs, 'to_spec', spy)
            with entered(make_executor()) as executor:
                sps.solve_over(
                    SOLVE_OVER_DISPATCH.to_yaml(), scenario_sources(), sps.EachLabel('scenario'), executor=executor
                )
            assert len(parsed) == 1, f'the model was parsed {len(parsed)} times for three slices'

        @pytest.mark.parametrize('make_executor', [pytest.param(None, id='serial'), *EXECUTORS[:2], EXECUTORS[2]])
        def test_a_failing_slice_is_named(self, make_executor):
            """Slice three of three fails to build, and the engine's own error carries a note that says so."""
            base = scenario_sources()
            short = pl.DataFrame({'scenario': ['top', 'top'], 'snapshot': [0, 1], 'value': [1.0, 2.0]})
            sources = {**base, 'load': pl.concat([base['load'].filter(pl.col('scenario') != 'high'), short])}
            with (
                entered(make_executor() if make_executor else None) as executor,
                pytest.raises(sps.errors.DataError) as raised,
            ):
                sps.solve_over(SOLVE_OVER_DISPATCH, sources, sps.EachLabel('scenario'), executor=executor)
            assert any("slice 'top'" in note and '3 of 3' in note for note in raised.value.__notes__), (
                'the note names the slice by key and by position'
            )

        def test_a_worker_that_cannot_read_a_path_says_to_pass_the_table(self, tmp_path, monkeypatch):
            """A worker in another directory does not see a relative path, and the refusal names the source and the fix."""
            monkeypatch.chdir(tmp_path)
            sources, table = solve_over_p_max_as_a_path(tmp_path)
            elsewhere = tmp_path / 'worker'
            elsewhere.mkdir()
            with pytest.raises(
                sps.errors.SpecsolveError, match=r"source 'p_max'.*cannot read 'p_max\.parquet'.*pl\.read_parquet"
            ):
                sps.solve_over(SOLVE_OVER_DISPATCH, sources, sps.EachLabel('scenario'), executor=Elsewhere(elsewhere))
            shipped = sps.solve_over(
                SOLVE_OVER_DISPATCH,
                {**sources, 'p_max': table},
                sps.EachLabel('scenario'),
                executor=Elsewhere(elsewhere),
            )
            assert shipped.keys == ['high', 'low', 'mid'], 'the table crosses as bytes and every slice solves'

        @pytest.mark.parametrize('make_executor', EXECUTORS)
        def test_every_executor_gives_the_same_answers_in_the_same_order(self, make_executor):
            """Futures complete out of order, so a sweep that read them by completion would reorder itself run to run."""
            sources = scenario_sources()
            sequential = sps.solve_over(SOLVE_OVER_DISPATCH, sources, sps.EachLabel('scenario'))

            with entered(make_executor()) as live:
                parallel = sps.solve_over(SOLVE_OVER_DISPATCH, sources, sps.EachLabel('scenario'), executor=live)

            assert parallel.keys == sequential.keys
            assert answer_of(parallel).equals(answer_of(sequential))
            assert parallel.primal('p').equals(sequential.primal('p'))

    class TestReadingASweepBack:
        """Result's readers, one dimension wider."""

        def test_the_readers_mirror_result_with_the_slice_key_as_one_more_dimension(self, sweep):
            pytest.importorskip('xarray')
            runs = sweep

            pandas_table = runs.to_pandas('p')
            assert list(pandas_table.columns) == ['scenario', 'generator', 'snapshot', 'value'], (
                'the slice key first, then the dimensions sorted by name'
            )
            assert len(pandas_table) == 3 * 2 * 4, 'three scenarios, two generators, four snapshots'

            array = runs.to_dataarray('p')
            assert array.name == 'p'
            assert array.dims == ('scenario', 'generator', 'snapshot'), (
                'the slice key first, then the dimensions sorted by name'
            )
            assert array.shape == (3, 2, 4), 'three scenarios, two generators, four snapshots'
            assert array.sel(scenario='low', generator='wind').shape == (4,), (
                'the slice key is an ordinary coordinate, which is the whole point'
            )

            dataset = runs.to_dataset()
            assert set(dataset.data_vars) == {'p'}, 'the one variable the sweep holds'
            assert dataset['p'].dims == ('scenario', 'generator', 'snapshot'), 'the same order the array has'

        def test_every_bridge_takes_a_kind_on_a_sweep(self, priced):
            """A stitched price comes back as an array over time, and every expression per window is one dataset."""
            pytest.importorskip('xarray')
            price = priced.to_dataarray('balance', 'dual')
            assert price.dims == ('snapshot',), 'the answer is over the dimension the axis sliced'
            assert price.name == 'balance'
            spent = priced.to_dataset(kind='expression', per_window=True)
            assert set(spent.data_vars) == {'spend', 'window_spend'}, 'every expression the slices evaluated'
            assert spent['spend'].dims == ('snapshot_start', 'snapshot'), (
                'per window, keyed by where each window started'
            )
            assert priced.to_dataset('spend', kind='expression')['spend'].dims == ('snapshot',), (
                'and the answer of one that keeps the windowed dimension is over the dimension the axis sliced'
            )
            with pytest.raises(sps.errors.SpecsolveError, match='primal, dual, expression'):
                priced.to_pandas('soc', 'objective')

        def test_a_reader_for_a_name_the_sweep_lacks_fails_the_way_primal_does(self, sweep):
            """One explanation, reached through every reader."""
            for read in (sweep.to_pandas, sweep.to_dataarray):
                with pytest.raises(sps.errors.SpecsolveError, match="no variable 'q' in this sweep"):
                    read('q')

        def test_duals_come_back_keyed_by_slice_and_are_never_combined(self, sweep):
            """A shadow price belongs to the slice that priced it; the reduction is the caller's."""
            runs = sweep

            prices = runs.dual('balance')
            assert prices.columns[0] == runs.key_name, 'the key comes first, as it does for a primal'
            assert set(prices[runs.key_name].unique()) == set(runs.keys), 'every slice priced its own rows'
            assert prices.height == runs.primal('p').height // 2, 'one price per row, not per column'

        def test_a_slice_without_duals_does_not_fail_the_sweep(self):
            """An integer variable leaves duals undefined, which the sweep says on read as a single solve does."""
            integral = override(SOLVE_OVER_DISPATCH, [{'variables': {'p': {'domain': 'integer'}}}])
            runs = sps.solve_over(integral, scenario_sources(), sps.EachLabel('scenario'))

            assert len(runs) == 3, 'every slice is still a row of the record'
            assert runs.primal('p').height > 0, 'primals are unaffected'
            with pytest.raises(
                sps.errors.SpecsolveError, match='duals are undefined for a mixed-integer model'
            ) as raised:
                runs.dual('balance')
            assert "'p' is not continuous" in str(raised.value), 'the sweep names the variable, as one solve does'

        @pytest.mark.parametrize('make_executor', [pytest.param(None, id='serial'), *EXECUTORS])
        def test_a_sweep_reports_what_each_slice_cost(self, make_executor):
            """`runs.metrics` is one row per slice: a serial sweep loads the solver once, a pooled one for every slice."""
            with entered(make_executor() if make_executor else None) as executor:
                runs = sps.solve_over(
                    SOLVE_OVER_DISPATCH, scenario_sources(), sps.EachLabel('scenario'), executor=executor
                )
            table = runs.metrics
            assert table.columns == ['scenario', *Metrics._fields], 'the key, then the columns a single solve writes'
            assert table['scenario'].to_list() == runs.keys
            assert table['slice'].to_list() == ['high', 'low', 'mid'], 'the key again, as text, in slice order'
            assert table['slice_axis'].unique().to_list() == ['scenario'], 'every row names the axis it is a slice of'
            assert table['columns'].unique().to_list() == [8], 'every slice is the same model over different numbers'
            assert (table.select(pl.col('attach_seconds', 'build_seconds', 'solve_seconds') >= 0).to_numpy()).all(), (
                'a clock is never negative'
            )
            assert table['solves'].to_list() == [1, 1, 1], (
                "each row is one slice's solve, not the model's running total"
            )
            assert table['solver_instances'].to_list() == ([1, 0, 0] if executor is None else [1] * 3), (
                'a serial sweep loads the solver once and pushes values after; a pooled one builds every slice cold'
            )
            assert table['write_seconds'].to_list() == [0.0] * 3, 'a sweep writes no model file'

    class TestAWindowIsCutAsASingleSolveReads:
        """A window takes, and refuses, the labels and the sources one solve does."""

        def test_a_window_refuses_a_label_finer_than_a_microsecond_as_a_single_solve_does(self):
            """A window cast every label to microseconds to match it, so a row a nanosecond past a label took its place."""
            hours = [datetime.datetime(2030, 1, 1, h) for h in range(8)]
            nanoseconds = pl.Series(hours).dt.cast_time_unit('ns').to_physical()
            a_nanosecond_past = (nanoseconds + pl.Series([0, 1, 0, 0, 0, 0, 0, 0])).cast(pl.Datetime('ns'))
            sources = _dated_sources(hours, a_nanosecond_past)
            finer = r"parameter 'load' holds 'snapshot' label\(s\) finer than a microsecond"
            with pytest.raises(sps.errors.DataError, match=finer):
                sps.solve(BY_THE_HOUR, sources)
            with pytest.raises(sps.errors.DataError, match=finer):
                sps.solve_over(BY_THE_HOUR, sources, WINDOW_AXIS)

        def test_a_window_takes_a_date_over_a_datetime_dimension_as_a_single_solve_does(self):
            """A date is the microsecond its day starts on, and a window compared it with a datetime as it came."""
            days = [datetime.datetime(2030, 1, d) for d in range(1, 9)]
            by_datetime = sps.solve_over(BY_THE_HOUR, _dated_sources(days, pl.Series(days)), WINDOW_AXIS)
            by_date = sps.solve_over(BY_THE_HOUR, _dated_sources(days, pl.Series(days).cast(pl.Date)), WINDOW_AXIS)
            assert by_date.records['objective'].to_list() == by_datetime.records['objective'].to_list()
            assert by_date.primal('soc').equals(by_datetime.primal('soc'))

        def test_one_window_over_the_whole_windowed_dimension_is_the_single_solve(self):
            """A window takes the spec and the sources a single solve takes, so one window of everything is that solve."""
            sources = span_sources(12)
            whole = sps.solve(WINDOW, sources)
            windowed = sps.solve_over(WINDOW, sources, sps.EachWindow('snapshot', horizon=12, lookahead=0))
            assert windowed.records['objective'].to_list() == pytest.approx([whole.objective]), (
                'one window, one objective'
            )
            assert windowed.primal('soc').equals(whole.primal('soc')), "the answer is the single solve's table"
            assert windowed.primal('p').columns == whole.primal('p').columns, 'with its dimensions in the same order'


class TestRefusals:
    class TestTheCoordinatesAWindowCuts:
        @pytest.mark.parametrize(
            ('geometry', 'expected'),
            [
                pytest.param({'horizon': 0, 'lookahead': 0}, 'at least one label', id='a-window-keeping-nothing'),
                pytest.param(
                    {'horizon': [4, 0], 'lookahead': 0}, r'at least one label.*\[0\]', id='a-horizon-keeping-nothing'
                ),
                pytest.param({'horizon': [], 'lookahead': 0}, 'horizon is empty', id='no-horizons-at-all'),
                pytest.param({'horizon': 4, 'lookahead': -1}, 'is negative', id='a-negative-lookahead'),
            ],
        )
        def test_the_window_geometry_is_checked_at_construction(self, geometry, expected):
            with pytest.raises(ValueError, match=expected):
                sps.EachWindow('snapshot', **geometry)


class TestEdgeCases:
    class TestEachLabel:
        def test_a_carried_fold_still_builds_once(self, builds):
            """A carry writes a parameter the first slice already attached, so no slice names new sources."""
            built = builds(driver)

            runs = sps.solve_over(WINDOW, span_sources(), replace(WINDOW_AXIS, carry={'soc_initial': 'soc'}))

            assert runs.keys == [0, 4, 8], 'three windows, keyed by where each starts'
            assert len(built) == 1, f'{len(built)} builds for three windows — the carry cost the fold its fast path'

        @pytest.mark.parametrize(
            'swept',
            [
                pytest.param(_by_scenario(SWEEP_SHAPES['in-memory']), id='serial'),
                pytest.param(_by_scenario(SWEEP_SHAPES['threaded']), id='pooled'),
                pytest.param(_rolling, id='rolling'),
                pytest.param(_by_scenario(SWEEP_SHAPES['scanned']), id='scanned-archive'),
                pytest.param(_by_scenario(SWEEP_SHAPES['archived']), id='read-zip'),
                pytest.param(_archived, id='archive-file'),
            ],
        )
        def test_every_slice_of_every_kind_of_sweep_names_what_produced_it(self, swept, tmp_path) -> None:
            """The provenance columns sit after the slice columns, and every path a sweep's record takes keeps them."""
            record = swept(tmp_path)
            produced = (
                'highs',
                importlib.metadata.version('highspy'),
                '{"presolve": "on", "time_limit": "inf"}',
                sps.__version__,
                importlib.metadata.version('mathspec'),
            )
            assert record.columns[-7:] == ['slice_axis', 'slice', *Provenance._fields], (
                'the slice columns, then the provenance columns'
            )
            assert set(record.select(Provenance._fields).rows()) == {produced}, (
                'every slice names the solver, its options and the versions that answered it'
            )

    class TestEachWindow:
        """The coupled case."""

        def test_stitch_keeps_the_whole_of_the_final_short_window(self):
            """12 coordinates kept 5 at a time leave a final window of two, whose horizon is all of it."""
            runs = sps.solve_over(
                WINDOW,
                span_sources(12),
                sps.EachWindow('snapshot', horizon=5, lookahead=1),
            )
            assert runs.keys == [0, 5, 10], 'three windows, the last of two coordinates'
            assert runs.primal('soc')['snapshot'].to_list() == list(range(12)), (
                'the short tail window is kept whole, not dropped for being short'
            )

    class TestTheCoordinatesAWindowCuts:
        @pytest.mark.parametrize(
            ('horizon', 'lengths'),
            [
                pytest.param([5, 7, 99], [5, 7], id='a-horizon-past-the-end-of-the-axis'),
                pytest.param(5, [5, 5, 2], id='an-int-that-does-not-divide'),
            ],
        )
        def test_the_horizons_partition_the_axis_and_each_window_is_solved_whole(self, horizon, lengths):
            """Only the last horizon can overshoot and it is trimmed to what is left, so the tail window is kept whole."""
            probe = sps.EachWindow('snapshot', horizon=horizon, lookahead=0)
            program = as_program(WINDOW)
            slices, stitch = probe._slice(program, as_sources(program, span_sources(12)), 'snapshot_start')
            recorded = stitch.horizon.group_by('snapshot_start', maintain_order=True).len()['len'].to_list()
            assert recorded == lengths, 'each horizon is trimmed to what the axis has left'
            for current in slices:
                assert current.horizon_end in current.sources['snapshot'], 'no horizon end is a label its window lacks'

            axis = sps.EachWindow('snapshot', horizon=horizon, lookahead=2, carry={'soc_initial': 'soc'})
            runs = sps.solve_over(WINDOW, span_sources(12), axis)
            assert runs.primal('soc')['snapshot'].to_list() == list(range(12)), 'every coordinate, once'
            assert runs.keys == [0, *accumulate(lengths[:-1])], 'one window per horizon, keyed by where it starts'
            assert runs.records['termination_condition'].to_list() == ['optimal'] * len(runs), 'every window solved'
            tail = runs.primal('soc', per_window=True).filter(pl.col('snapshot_start') == runs.keys[-1])
            assert tail.height == lengths[-1], 'the short tail is kept whole and carries off its own last row'

        @pytest.mark.parametrize(
            'carry', [pytest.param({}, id='no-carry'), pytest.param({'soc_initial': 'soc'}, id='carry')]
        )
        @pytest.mark.parametrize(('periods', 'horizon', 'lookahead'), GEOMETRIES)
        def test_every_window_geometry_covers_every_coordinate_once(self, periods, horizon, lookahead, carry):
            """A final window's horizon is whatever is left, which can be one, and a carry still finds its end."""
            axis = sps.EachWindow('snapshot', horizon=horizon, lookahead=lookahead, carry=carry)
            runs = sps.solve_over(WINDOW, span_sources(periods), axis)
            assert runs.primal('soc')['snapshot'].to_list() == list(range(periods)), (
                'the answer reproduces the coordinate list, whatever the tail'
            )
            assert runs.primal('soc', per_window=True)['snapshot_start'].n_unique() == len(
                range(0, periods, horizon)
            ), 'one slice per window start'

        @pytest.mark.parametrize(('horizon', 'periods', 'expected'), OVERSHOOTING)
        def test_the_horizons_partition_the_axis_and_never_claim_more_than_is_left(self, horizon, periods, expected):
            """A probe: only the last horizon can overshoot and its carry is never read, so no solved sweep shows it."""
            axis = sps.EachWindow('snapshot', horizon=horizon, lookahead=0)

            program = as_program(WINDOW)
            slices, stitch = axis._slice(program, as_sources(program, span_sources(periods)), 'snapshot_start')
            horizons = stitch.horizon.group_by('snapshot_start', maintain_order=True).len()['len'].to_list()
            assert horizons == expected, 'each horizon is trimmed to what the axis has left'
            assert sum(horizons) == periods, 'and together they cover it exactly once'
            for current in slices:
                assert current.horizon_end in current.sources['snapshot'], (
                    'no horizon end is a label its window does not hold'
                )

    class TestAnAxisIsAValue:
        @pytest.mark.parametrize(
            'axis',
            [
                pytest.param(sps.EachLabel('period', carry={'existing': 'total'}), id='label'),
                pytest.param(replace(WINDOW_AXIS, carry={'soc_initial': 'soc'}), id='window'),
            ],
        )
        def test_an_axis_that_carries_is_still_hashable(self, axis):
            """An axis is a frozen value, so a carry, which is a mapping, stays out of its hash."""
            assert hash(axis) == hash(replace(axis, carry={})), 'the carry is left out of the hash'
            assert axis != replace(axis, carry={}), 'and kept in the equality'

    class TestTheModelIsAskedBeforeItIsSliced:
        @pytest.mark.parametrize(
            'delay',
            [
                pytest.param(-3.0, id='one-number-for-every-generator'),
                pytest.param({'wind': -3, 'gas': -1}, id='a-map-from-label-to-value'),
                pytest.param([-3, -1], id='a-sequence-in-label-order'),
                pytest.param(pl.DataFrame({'generator': SWEEP_GENERATORS, 'value': [-3, -1]}), id='a-tidy-table'),
            ],
        )
        def test_an_offset_is_read_off_every_shape_a_source_may_arrive_in(self, delay):
            """The least value of a source does not depend on the labels it is spread over, so every shape reaches alike."""
            spec = _window_with(
                {
                    'dims': ['snapshot', 'generator'],
                    'expression': 'p >= shift(p, along=snapshot, offset=delay, edge=0) - 100',
                },
                delay={'dims': ['generator'], 'dtype': 'int'},
            )
            with pytest.raises(sps.errors.SpecsolveError, match='the model reads 3 ahead'):
                sps.solve_over(spec, {**span_sources(8), 'delay': delay}, WINDOW_AXIS)

        def test_a_labels_table_carrying_the_axis_is_cut_by_a_window_as_labels_and_refused_by_a_label_sweep(self):
            """A window cuts what the spec declares over its dimension; each label slice would be over other labels."""
            sources = {
                **span_sources(8),
                'generator': pl.DataFrame({'generator': SWEEP_GENERATORS, 'snapshot': [0, 1]}),
            }
            runs = sps.solve_over(WINDOW, sources, WINDOW_AXIS)
            assert runs.primal('p')['generator'].unique().sort().to_list() == sorted(SWEEP_GENERATORS), (
                'every window, both'
            )

            by_period = pl.DataFrame({'generator': ['wind', 'gas', 'wind', 'gas'], 'period': [1, 1, 2, 2]})
            sources = {**scenario_sources(), 'generator': by_period}
            refusal = "the labels table of dimension 'generator' carries a 'period' column, and EachLabel('period')"
            with (
                mock.patch.object(sps.EachLabel, '_slice', side_effect=AssertionError('the axis cut the sources')),
                pytest.raises(sps.errors.DataError, match=re.escape(refusal)) as refused,
            ):
                sps.solve_over(SOLVE_OVER_DISPATCH, sources, sps.EachLabel('period'))
            assert 'in a parameter over' in str(refused.value), 'the message names the rewrite'

    class TestTheCarry:
        """The row at the horizon end is handed to the next window as a parameter."""

        def test_a_short_tail_window_carries_off_its_own_last_row(self):
            """12 coordinates kept 5 at a time leave a final window of two, whose horizon end is its own last row."""
            runs = sps.solve_over(
                WINDOW,
                span_sources(12),
                sps.EachWindow('snapshot', horizon=5, lookahead=1, carry={'soc_initial': 'soc'}),
            )
            assert runs.keys == [0, 5, 10], 'three windows, the last of two coordinates'
            assert runs.records['termination_condition'].to_list() == ['optimal'] * 3, 'every window solved'
            assert runs.primal('soc', per_window=True).filter(pl.col('snapshot_start') == 10).height == 2, (
                'the tail window holds its two rows'
            )

    class TestExecutors:
        def test_a_thread_pool_does_not_encode_for_a_boundary_it_never_crosses(self, monkeypatch):
            """In-process, so a parquet round trip would be paid for nothing: 31% of a thread-pool sweep, measured."""
            seen: list[str] = []
            original = driver._encode

            def spy(sources, memo, **kwargs):
                seen.append('encoded')
                return original(sources, memo, **kwargs)

            monkeypatch.setattr(driver, '_encode', spy)
            with ThreadPoolExecutor(2) as pool:
                sps.solve_over(SOLVE_OVER_DISPATCH, scenario_sources(), sps.EachLabel('scenario'), executor=pool)
            assert seen == [], 'a thread pool encoded its sources'

            with ProcessPoolExecutor(2, mp_context=multiprocessing.get_context('spawn')) as pool:
                sps.solve_over(SOLVE_OVER_DISPATCH, scenario_sources(), sps.EachLabel('scenario'), executor=pool)
            assert seen, 'a process pool did not encode its sources'

        @pytest.mark.parametrize('make_executor', EXECUTORS)
        def test_every_executor_carries_expressions_the_same(self, make_executor):
            """A thread pool never encodes, so only the process pools take an expression table through `_encode`."""
            spec = override(SOLVE_OVER_DISPATCH, [{'expressions': {'spend': 'sum(p * cost, over=generator)'}}])
            sources = scenario_sources()
            sequential = sps.solve_over(spec, sources, sps.EachLabel('scenario'))

            with entered(make_executor()) as live:
                parallel = sps.solve_over(spec, sources, sps.EachLabel('scenario'), executor=live)

            assert parallel.evaluate('spend').equals(sequential.evaluate('spend')), (
                'a sweep reads the same named expression under any executor'
            )

        def test_the_model_and_its_plan_both_cross_a_process(self):
            """A worker is handed the `Spec` and the compiled program, so a slice reads no file."""
            spec = SOLVE_OVER_DISPATCH
            serial = sps.solve_over(spec, scenario_sources(), sps.EachLabel('scenario'))
            with ProcessPoolExecutor(2, mp_context=multiprocessing.get_context('spawn')) as pool:
                pooled = sps.solve_over(spec, scenario_sources(), sps.EachLabel('scenario'), executor=pool)
            assert answer_of(pooled).equals(answer_of(serial))
            assert pooled.primal('p').equals(serial.primal('p'))

        def test_a_failing_slice_reports_the_real_error_across_a_process_boundary(self):
            """An exception with its own ``__init__`` signature fails to unpickle, and the worker's complaint is lost."""
            broken = {**scenario_sources()}
            broken.pop('cost')
            with (
                ProcessPoolExecutor(2, mp_context=multiprocessing.get_context('spawn')) as pool,
                pytest.raises(sps.errors.DataError, match="no data provided for parameter 'cost'"),
            ):
                sps.solve_over(SOLVE_OVER_DISPATCH, broken, sps.EachLabel('scenario'), executor=pool)

        def test_a_parquet_path_slices_without_being_read_whole(self, tmp_path):
            """A path source is scanned, so the per-slice filter pushes into the file."""
            sources = scenario_sources()
            path = tmp_path / 'load.parquet'
            table = sources.pop('load')
            assert isinstance(table, pl.DataFrame)
            table.write_parquet(path)

            runs = sps.solve_over(SOLVE_OVER_DISPATCH, {**sources, 'load': str(path)}, sps.EachLabel('scenario'))
            assert runs.keys == ['high', 'low', 'mid'], 'every scenario the file holds, sorted'
            assert runs.primal('p').height == 3 * 4 * 2, 'three scenarios, four snapshots, two generators'

    class TestAWindowIsCutAsASingleSolveReads:
        """A window takes, and refuses, the labels and the sources one solve does."""

        @pytest.mark.filterwarnings('ignore:.*a partial start of values for an LP')
        def test_a_window_cuts_a_start_keyed_by_date_as_a_single_solve_reads_it(self):
            """A start table is cut as a source is, and one keyed by date stopped the sweep on the same comparison."""
            days = [datetime.datetime(2030, 1, d) for d in range(1, 9)]
            sources = _dated_sources(days, pl.Series(days))
            whole = sps.solve(BY_THE_HOUR, sources)
            by_date = {'primal': {'soc': whole.primal('soc').with_columns(pl.col('snapshot').cast(pl.Date))}}
            assert sps.solve(BY_THE_HOUR, sources, start=by_date).objective == pytest.approx(whole.objective), (
                'a single solve reads each date as the midnight it starts on'
            )
            swept = sps.solve_over(BY_THE_HOUR, sources, WINDOW_AXIS, start=by_date)
            assert swept.records['has_primal'].all(), 'every window solved from the rows of the start it covers'
