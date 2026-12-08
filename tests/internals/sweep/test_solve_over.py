"""The fold: one plan per slice, and the answers stitched back together, from the inside: these tests patch a function or read a private name."""

from __future__ import annotations

import json
import multiprocessing
import re
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from dataclasses import replace
from unittest import mock

import polars as pl
import pytest

import specsolve as sps
from specsolve._sources import as_program
from specsolve._sweep import solve_over as driver
from specsolve._sweep import sweep as sweep_module
from specsolve._sweep.axes import axis_from
from tests.conftest import EXECUTORS, Inline, answer_of, entered
from tests.models import (
    SOLVE_OVER_DISPATCH,
    SWEEP_GENERATORS,
    WINDOW,
    WINDOW_AXIS,
    scenario_sources,
    solve_over_p_max_as_a_path,
    span_sources,
)

#: A myopic pathway: what a period builds is what the next period already has.
MYOPIC = {
    'dimensions': {'generator': {'dtype': 'str'}},
    'parameters': {'existing': {'dims': ['generator']}, 'cost': {'dims': ['generator']}, 'demand': {'dims': []}},
    'variables': {
        'build': {'dims': ['generator'], 'bounds': {'lower': 0, 'upper': 50}},
        'total': {'dims': ['generator'], 'bounds': {'lower': 0, 'upper': 200}},
    },
    'constraints': {
        'accumulate': {'dims': ['generator'], 'expression': 'total == existing + build'},
        'meet': {'dims': [], 'expression': 'sum(total, over=generator) >= demand'},
    },
    'objective': {'sense': 'minimize', 'expression': 'sum(build * cost, over=generator)'},
}


def myopic_sources() -> dict[str, object]:
    """Three periods of rising demand — `demand` carries the slice key."""
    return {
        'generator': pl.DataFrame({'generator': SWEEP_GENERATORS}),
        'cost': pl.DataFrame({'generator': SWEEP_GENERATORS, 'value': [1.0, 50.0]}),
        'existing': pl.DataFrame({'generator': SWEEP_GENERATORS, 'value': [0.0, 0.0]}),
        'demand': pl.DataFrame({'period': [1, 2, 3], 'value': [10.0, 25.0, 40.0]}),
    }


@pytest.fixture(scope='module')
def overlapping() -> sweep_module.Sweep:
    """The overlapping-window sweep, solved once for every test that only reads it."""
    return sps.solve_over(
        WINDOW,
        span_sources(12),
        sps.EachWindow('snapshot', horizon=3, lookahead=3, carry={'soc_initial': 'soc'}),
    )


class TestEachLabel:
    """The independent case."""

    def test_a_serial_fold_builds_once_and_updates(self, builds):
        """Nothing after the first slice pays for the YAML, the program or a fresh solver, which only `build` shows."""
        built = builds(driver)

        runs = sps.solve_over(SOLVE_OVER_DISPATCH, scenario_sources(), sps.EachLabel('scenario'))

        assert len(runs) == 3, 'three slices'
        assert len(built) == 1, f'{len(built)} builds for three slices — the fold stopped updating'
        seen = built[0].metrics()
        assert (seen.solver_instances, seen.solves) == (1, 3), 'one solver load, the slices differing only in numbers'

    def test_a_carried_fold_still_builds_once(self, builds):
        """A carry writes a parameter the first slice already attached, so no slice names new sources."""
        built = builds(driver)

        runs = sps.solve_over(WINDOW, span_sources(), replace(WINDOW_AXIS, carry={'soc_initial': 'soc'}))

        assert runs.keys == [0, 4, 8]
        assert len(built) == 1, f'{len(built)} builds for three windows — the carry cost the fold its fast path'

    def test_a_pooled_fold_builds_per_slice(self, builds):
        """The exception: a built model cannot be pickled, so a pooled slice builds its own."""
        built = builds(driver)

        with ThreadPoolExecutor(2) as pool:
            runs = sps.solve_over(SOLVE_OVER_DISPATCH, scenario_sources(), sps.EachLabel('scenario'), executor=pool)

        assert len(runs) == 3
        assert len(built) == 3, 'a slice that may run in another process builds its own model'


class TestEachWindow:
    """The coupled case."""

    def test_overlapping_windows_advance_by_step_and_look_ahead_by_length(self, overlapping):
        runs = overlapping
        assert runs.keys == [0, 3, 6, 9]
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
        assert windows.columns == ['snapshot_start', 'snapshot', 'value']
        assert answer.columns == ['snapshot', 'value']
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


#: Horizon lists whose last element overshoots what the axis has left — an int that
#: does not divide, and a sequence whose tail reaches past the end.
OVERSHOOTING = [
    pytest.param(5, 12, [5, 5, 2], id='an-int-that-does-not-divide'),
    pytest.param(7, 12, [7, 5], id='an-int-larger-than-the-remainder'),
    pytest.param(20, 12, [12], id='an-int-larger-than-the-axis'),
    pytest.param([5, 7, 99], 12, [5, 7], id='a-sequence-reaching-past-the-end'),
    pytest.param([5, 20], 12, [5, 7], id='a-sequence-whose-last-horizon-overshoots'),
]


class TestTheCoordinatesAWindowCuts:
    """A window covers every coordinate once, whatever the coordinates are and however the horizons are sized."""

    @pytest.mark.parametrize(('horizon', 'periods', 'expected'), OVERSHOOTING)
    def test_the_horizons_partition_the_axis_and_never_claim_more_than_is_left(self, horizon, periods, expected):
        """A probe: only the last horizon can overshoot and its carry is never read, so no solved sweep shows it."""
        axis = sps.EachWindow('snapshot', horizon=horizon, lookahead=0)

        assert axis._horizon_lengths(periods) == expected, 'each horizon is trimmed to what the axis has left'
        assert sum(axis._horizon_lengths(periods)) == periods, 'and together they cover it exactly once'

        slices, stitch = axis._slice(as_program(WINDOW), span_sources(periods), 'snapshot_start')
        horizons = stitch.horizon.group_by('snapshot_start', maintain_order=True).len()['len'].to_list()
        assert horizons == expected, 'which is what each slice records as its horizon'
        for current in slices:
            assert current.horizon_end in current.sources['snapshot'], (
                'no horizon end is a label its window does not hold'
            )


class TestAnAxisIsAValue:
    """Frozen, hashable, and the dict it writes reads back as itself."""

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
        assert axis_from(json.loads(json.dumps(axis.to_dict()))) == axis


class TestWhatIsRefusedBeforeASliceIsCut:
    @pytest.mark.parametrize(
        ('options', 'refusal'),
        [
            pytest.param({'solver_name': 'cplex'}, "unknown solver 'cplex'", id='a-solver-nothing-serves'),
            pytest.param({'solver_name': 'gurobi'}, 'not installed here', id='a-solver-this-environment-cannot-run'),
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


class TestExecutors:
    """Every executor gives the same answers in the same order."""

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

        from specsolve import _sources as inputs

        parsed: list[object] = []
        original = validation.to_spec

        def spy(spec):
            if not isinstance(spec, Spec):
                parsed.append(spec)
            return original(spec)

        monkeypatch.setattr(validation, 'to_spec', spy)
        monkeypatch.setattr(inputs, 'to_spec', spy)
        with entered(make_executor()) as executor:
            sps.solve_over(SOLVE_OVER_DISPATCH, scenario_sources(), sps.EachLabel('scenario'), executor=executor)
        assert len(parsed) == 1, f'the model was parsed {len(parsed)} times for three slices'


#: The labels table of another dimension, carrying the axis column, under each axis.
CUT_LABELS = [
    pytest.param(
        MYOPIC,
        lambda: {
            **myopic_sources(),
            'generator': pl.DataFrame({'generator': ['wind', 'gas', 'wind', 'gas'], 'period': [1, 1, 2, 2]}),
        },
        sps.EachLabel('period'),
        "the labels table of dimension 'generator' carries a 'period' column, and EachLabel('period')",
        id='each-label',
    ),
]


class TestAWindowIsCutAsASingleSolveReads:
    """A window takes, and refuses, the labels and the sources one solve does."""

    @pytest.mark.parametrize(('spec', 'sources', 'axis', 'match'), CUT_LABELS)
    def test_the_labels_of_another_dimension_carrying_the_axis_are_refused_before_a_slice(
        self, spec, sources, axis, match
    ):
        """A labels table lists the labels every slice has, so cut by the axis each slice would be over other labels."""
        with (
            mock.patch.object(type(axis), '_slice', side_effect=AssertionError('the axis cut the sources')),
            pytest.raises(sps.errors.DataError, match=re.escape(match)) as refused,
        ):
            sps.solve_over(spec, sources(), axis)
        assert 'in a parameter or a relation over' in str(refused.value), 'the message names the rewrite'
