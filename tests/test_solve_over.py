"""The fold: one plan per slice, and the answers stitched back together.

Every claim here is about slicing, coupling and folding, not the language: the
windowed model ``WINDOW`` uses only constructs that ship.
"""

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
from unittest import mock

import polars as pl
import pytest
from mathspec import to_spec

import specsolve as sps
from specsolve._answer.records import Metrics, Provenance
from specsolve._inputs import as_program
from specsolve._sweep import solve_over as driver
from specsolve._sweep import sweep as sweep_module
from specsolve._sweep.axes import axis_from
from tests.conftest import DISPATCH_SPEC, EXECUTORS, Inline, answer_of, entered, override
from tests.models import (
    SPENDING,
    STATIC,
    SWEEP_GENERATORS,
    WINDOW,
    WINDOW_AXIS,
    charging_at_each_horizon_end,
    scenario_sources,
    span_sources,
)

# ---------------------------------------------------------------------------
# models
# ---------------------------------------------------------------------------

STORES = ['battery', 'pumped']

#: Dispatch, declaring no scenario: the slice column never appears
#: in the model.
DISPATCH = DISPATCH_SPEC

#: The same storage, but two of them — so `soc` is over `(t, storage)` and the
#: carried `soc_initial` over `(storage)`. The carry drops `t` and `storage`
#: rides along.
#:
#: `charge` and `discharge` are capped well below a window's worth so a store
#: cannot empty itself before its horizon end; otherwise every window ends at zero and
#: carrying the state is indistinguishable from not carrying it.
MULTI_STORE = {
    'dimensions': {
        'snapshot': {'dtype': 'int', 'ordered': True},
        'generator': {'dtype': 'str'},
        'storage': {'dtype': 'str'},
    },
    'parameters': {
        'p_max': {'dims': ['generator']},
        'cost': {'dims': ['generator']},
        'load': {'dims': ['snapshot']},
        'soc_initial': {'dims': ['storage']},
        'efficiency': {'dims': ['storage']},
    },
    'variables': {
        'p': {'dims': ['snapshot', 'generator'], 'bounds': {'lower': 0, 'upper': 'p_max'}},
        'charge': {'dims': ['snapshot', 'storage'], 'bounds': {'lower': 0, 'upper': 5}},
        'discharge': {'dims': ['snapshot', 'storage'], 'bounds': {'lower': 0, 'upper': 5}},
        'soc': {'dims': ['snapshot', 'storage'], 'bounds': {'lower': 0, 'upper': 100}},
    },
    'constraints': {
        'balance': {
            'dims': ['snapshot'],
            'expression': 'sum(p, over=generator) + sum(discharge, over=storage) - sum(charge, over=storage) == load',
        },
        'soc_open': {
            'dims': ['snapshot', 'storage'],
            'where': 'position(snapshot) == 0',
            'expression': 'soc == soc_initial + charge * efficiency - discharge',
        },
        'soc_step': {
            'dims': ['snapshot', 'storage'],
            'where': 'position(snapshot) > 0',
            'expression': 'soc == shift(soc, along=snapshot, offset=1) + charge * efficiency - discharge',
        },
    },
    'objective': {'sense': 'minimize', 'expression': 'sum(p * cost)'},
}

#: A myopic pathway: what a period builds is what the next period already has.
#: `total` and `existing` are both over `(generator)`, so the carry drops
#: nothing and the whole vector moves.
MYOPIC = {
    'dimensions': {'generator': {'dtype': 'str'}},
    'parameters': {
        'existing': {'dims': ['generator']},
        'cost': {'dims': ['generator']},
        'demand': {'dims': []},
    },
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


def myopic_sources() -> dict[str, object]:
    """Three periods of rising demand — `demand` carries the slice key."""
    return {
        'generator': pl.DataFrame({'generator': SWEEP_GENERATORS}),
        'cost': pl.DataFrame({'generator': SWEEP_GENERATORS, 'value': [1.0, 50.0]}),
        'existing': pl.DataFrame({'generator': SWEEP_GENERATORS, 'value': [0.0, 0.0]}),
        'demand': pl.DataFrame({'period': [1, 2, 3], 'value': [10.0, 25.0, 40.0]}),
    }


def coordinate_sources(coordinates: list, load: float = 5.0) -> dict[str, object]:
    """Six coordinates of flat load, whatever the coordinates are."""
    return {
        **STATIC,
        'snapshot': pl.DataFrame({'snapshot': coordinates}),
        'load': pl.DataFrame({'snapshot': coordinates, 'value': [load] * 6}),
        'soc_initial': pl.DataFrame({'value': [0.0]}),
    }


#: Window geometries whose *tail* differs: a final window of one, a final
#: window of ``horizon``, a windowed dimension shorter than a single window, and a tail that
#: divides exactly.
GEOMETRIES = [
    pytest.param(periods, horizon, lookahead, id=f'n{periods}-h{horizon}-la{lookahead}')
    for periods in (1, 2, 5, 7, 12)
    for horizon in (1, 2, 3, 6)
    for lookahead in range(7 - horizon)
]


@pytest.fixture(scope='module')
def overlapping() -> sweep_module.Sweep:
    """The overlapping-window sweep, solved once for every test that only reads it."""
    return sps.solve_over(
        WINDOW,
        span_sources(12),
        sps.EachWindow('snapshot', horizon=3, lookahead=3, carry={'soc_initial': 'soc'}),
    )


_OPTIONS = {'time_limit': math.inf, 'presolve': 'on'}


def _serial(tmp_path) -> pl.DataFrame:
    return sps.solve_over(DISPATCH, scenario_sources(), sps.EachLabel('scenario'), solver_options=_OPTIONS).records


def _pooled(tmp_path) -> pl.DataFrame:
    with ThreadPoolExecutor(2) as pool:
        axis = sps.EachLabel('scenario')
        return sps.solve_over(DISPATCH, scenario_sources(), axis, executor=pool, solver_options=_OPTIONS).records


def _rolling(tmp_path) -> pl.DataFrame:
    carry = {'soc_initial': 'soc'}
    return sps.solve_over(WINDOW, span_sources(), replace(WINDOW_AXIS, carry=carry), solver_options=_OPTIONS).records


def _scanned(tmp_path) -> pl.DataFrame:
    axis = sps.EachLabel('scenario')
    sps.solve_over(DISPATCH, scenario_sources(), axis, archive=tmp_path / 'case', solver_options=_OPTIONS)
    return sps.scan_archive(tmp_path / 'case').records


def _read(tmp_path) -> pl.DataFrame:
    axis = sps.EachLabel('scenario')
    sps.solve_over(DISPATCH, scenario_sources(), axis, archive=tmp_path / 'case.zip', solver_options=_OPTIONS)
    return sps.read_archive(tmp_path / 'case.zip').records


def _archived(tmp_path) -> pl.DataFrame:
    axis = sps.EachLabel('scenario')
    sps.solve_over(DISPATCH, scenario_sources(), axis, archive=tmp_path / 'case', solver_options=_OPTIONS)
    return pl.read_parquet(sorted((tmp_path / 'case' / 'answer' / 'record').glob('*.parquet')))


class TestEachLabel:
    """The independent case."""

    def test_a_scenario_sweep_solves_each_slice_and_keys_the_answers(self, sweep):
        """The model never mentions `scenario`; the driver filters and drops it."""
        runs = sweep

        assert len(runs) == 3
        assert runs.keys == ['high', 'low', 'mid'], 'keys come back sorted, not in data order'
        assert runs.records.columns == [
            'scenario',
            'status',
            'termination_condition',
            'objective',
            'has_primal',
            'dual_bound',
            'optimality_gap',
            'solved_at',
            'specsolve_run',
            'slice_axis',
            'slice',
            'solver',
            'solver_version',
            'solver_options',
            'specsolve_version',
            'mathspec_version',
        ], 'the record, keyed'
        assert set(runs.primal('p').columns) == {'scenario', 'snapshot', 'generator', 'value'}
        assert runs.primal('p').height == 3 * 4 * 2

        assert runs.records['solver'].to_list() == ['highs'] * 3, 'every slice names the solver that answered it'
        by_key = dict(zip(runs.records['scenario'], runs.records['objective'], strict=True))
        assert by_key['low'] < by_key['mid'] < by_key['high'], 'a bigger load is a costlier dispatch'

    @pytest.mark.parametrize(
        'swept',
        [
            pytest.param(_serial, id='serial'),
            pytest.param(_pooled, id='pooled'),
            pytest.param(_rolling, id='rolling'),
            pytest.param(_scanned, id='scanned-archive'),
            pytest.param(_read, id='read-zip'),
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

    def test_a_serial_fold_builds_once_and_updates(self, builds):
        """The fold is an update loop: nothing after the first slice pays for the YAML, the program or a fresh solver.

        The difference is invisible in the answer, so it is counted at `build`.
        """
        built = builds(driver)

        runs = sps.solve_over(DISPATCH, scenario_sources(), sps.EachLabel('scenario'))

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
            runs = sps.solve_over(DISPATCH, scenario_sources(), sps.EachLabel('scenario'), executor=pool)

        assert len(runs) == 3
        assert len(built) == 3, 'a slice that may run in another process builds its own model'

    def test_each_slice_matches_solving_that_slice_alone(self, sweep):
        """The fold must not change the answer — the oracle is `solve` itself."""
        folded = dict(zip(sweep.records['scenario'], sweep.records['objective'], strict=True))

        for scenario, expected in folded.items():
            one = scenario_sources()
            one['load'] = _draw(one, scenario)
            with sps.solve(DISPATCH, one) as result:
                assert result.objective == pytest.approx(expected)

    def test_an_axis_naming_a_column_no_source_carries_says_so(self):
        with pytest.raises(sps.errors.DataError, match="no source carries a 'draw' column"):
            sps.solve_over(DISPATCH, scenario_sources(), sps.EachLabel('draw'))

    def test_a_name_the_sweep_does_not_hold_says_what_it_does_hold(self, sweep):
        """Everything a slice produced is kept, so a miss is a name, not a flag."""
        with pytest.raises(sps.errors.SpecsolveError, match="no variable 'q' in this sweep"):
            sweep.primal('q')
        with pytest.raises(sps.errors.SpecsolveError, match="no constraint 'nope' in this sweep"):
            sweep.dual('nope')

    def test_a_sweep_that_solved_nothing_blames_the_solve(self):
        """An absent table has one cause, and the message says which.

        The load is pushed past total capacity, so every slice is infeasible.
        """
        sources = scenario_sources()
        sources['load'] = sources['load'].with_columns(pl.col('value') + 1_000)
        runs = sps.solve_over(DISPATCH, sources, sps.EachLabel('scenario'))

        assert len(runs) == 3, 'an unsolvable slice is still a row of the record'
        assert runs.records['objective'].null_count() == 3, 'no slice reached one, and none is written as nan'
        with pytest.raises(sps.errors.SpecsolveError, match='holds no variable tables at all') as raised:
            runs.primal('p')
        assert 'infeasible' in str(raised.value), 'the message names what the slices actually did'

    def test_a_sweep_that_solved_and_holds_no_expression_does_not_blame_the_solve(self, sweep):
        """A kind the sweep holds no table of was read as a sweep that solved nothing.

        The dispatch spec declares no expression, so every slice is optimal and
        the sweep holds none. The refusal said the slices terminated optimal and
        that the models did not solve, in one breath.
        """
        assert sweep.records['has_primal'].all()
        with pytest.raises(sps.errors.SpecsolveError, match='holds no named expression tables') as raised:
            sweep.evaluate('2 * p')
        assert 'did not solve' not in str(raised.value), 'every slice solved, and the refusal does not say otherwise'
        assert '3 of its 3 slices left values' in str(raised.value), 'the refusal says what is true of them'

    def test_a_slice_that_reached_no_objective_does_not_poison_the_sweep(self):
        """`objective` is a table, and in a table an absent number is null.

        nan is a *number* to every aggregate that meets it, so one infeasible
        slice makes the mean over the sweep nan.
        """
        sources = scenario_sources()
        sources['load'] = sources['load'].with_columns(
            pl.when(pl.col('scenario') == 'high').then(pl.col('value') + 1_000).otherwise(pl.col('value'))
        )
        runs = sps.solve_over(DISPATCH, sources, sps.EachLabel('scenario'))

        assert runs.records['objective'].null_count() == 1, 'the one slice that came back infeasible'
        assert runs.records['objective'].is_nan().sum() == 0, 'written as no value rather than as nan'
        assert runs.records['objective'].mean() == pytest.approx(
            runs.records.filter('has_primal')['objective'].mean()
        ), 'so the mean over the sweep is the mean over the slices that solved'


def _archived_by_label(tmp_path):
    return sps.solve_over(DISPATCH, scenario_sources(), sps.EachLabel('scenario'), archive=tmp_path / 'runs')


class TestEachWindow:
    """The coupled case."""

    def test_a_rolling_horizon_carries_state_on_from_each_horizon_end(self):
        """Three contiguous windows, the store's level handed forward.

        `soc_initial` is updated per window from the previous window's last `soc`,
        which is the carry doing its one job — a copy, at a named index.
        """
        runs = sps.solve_over(WINDOW, span_sources(), replace(WINDOW_AXIS, carry={'soc_initial': 'soc'}))

        assert runs.keys == [0, 4, 8]
        assert runs.primal('p', per_window=True).height == 3 * 4 * 2
        assert set(runs.primal('soc', per_window=True).columns) == {'snapshot_start', 'snapshot', 'value'}, (
            'per window the rows carry their own `snapshot`, so the key column cannot be called `snapshot`'
        )
        assert runs.records['objective'].to_list() == pytest.approx([2270.0, 2770.0, 2655.0])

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

    @pytest.mark.parametrize(('periods', 'horizon', 'lookahead'), GEOMETRIES)
    def test_a_window_geometry_covers_every_coordinate_exactly_once(self, periods, horizon, lookahead):
        """A stitched sweep reproduces the coordinate list, whatever the tail."""
        runs = sps.solve_over(
            WINDOW,
            span_sources(periods),
            sps.EachWindow('snapshot', horizon=horizon, lookahead=lookahead),
        )
        assert runs.primal('soc')['snapshot'].to_list() == list(range(periods)), (
            'the answer must reproduce the coordinate list, whatever the tail'
        )
        assert runs.primal('soc', per_window=True)['snapshot_start'].n_unique() == len(range(0, periods, horizon)), (
            'one slice per window start'
        )

    @pytest.mark.parametrize(('periods', 'horizon', 'lookahead'), GEOMETRIES)
    def test_a_carry_finds_the_horizon_end_in_every_geometry(self, periods, horizon, lookahead):
        """The coordinate a carry hands on is the window's horizon end.

        A non-final window's horizon is exactly ``horizon=`` labels; a final one's is
        whatever is left, which can be one. Both are in range by construction,
        because a window's horizon is rows it solved.
        """
        runs = sps.solve_over(
            WINDOW,
            span_sources(periods),
            sps.EachWindow('snapshot', horizon=horizon, lookahead=lookahead, carry={'soc_initial': 'soc'}),
        )
        assert runs.primal('soc')['snapshot'].to_list() == list(range(periods)), (
            'the horizon end is in range for every geometry, so the sweep completes'
        )

    def test_stitch_keeps_the_whole_of_the_final_short_window(self):
        """A tail window holds at most `horizon`, so its horizon is all of it.

        12 coordinates kept 5 at a time leaves a final window of two.
        """
        runs = sps.solve_over(
            WINDOW,
            span_sources(12),
            sps.EachWindow('snapshot', horizon=5, lookahead=1),
        )
        assert runs.keys == [0, 5, 10], 'three windows, the last of two coordinates'
        assert runs.primal('soc')['snapshot'].to_list() == list(range(12)), (
            'the short tail window is kept whole, not dropped for being short'
        )

    @pytest.mark.parametrize(
        'read',
        [
            pytest.param(lambda sweep, tmp_path: sweep.primal('p', per_window=True), id='a-coordinate-primal'),
            pytest.param(lambda sweep, tmp_path: sweep.dual('balance', per_window=True), id='a-coordinate-dual'),
            pytest.param(lambda sweep, tmp_path: sweep.to_dataset(per_window=True), id='a-coordinate-dataset'),
            pytest.param(
                lambda sweep, tmp_path: _archived_by_label(tmp_path).scan('p', per_window=True), id='an-archived-scan'
            ),
        ],
    )
    def test_per_window_is_refused_on_a_sweep_that_was_not_cut_into_windows(self, read, sweep, tmp_path):
        """`per_window=True` on a sweep whose answer already is one table per slice is refused rather than ignored."""
        with pytest.raises(
            sps.errors.SpecsolveError, match='not cut into windows: its answer already is one table per slice'
        ):
            read(sweep, tmp_path)

    def test_duals_stitch_the_same_way_primals_do(self, overlapping):
        """A price at a coordinate is the one of the window whose horizon holds it, not a blend.

        What has to be undone is a property of the *axis*, so a dual stitches as a
        primal does.
        """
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


class TestNamedExpressionsAcrossASweep:
    def test_a_stitched_expression_prices_only_the_rows_of_each_horizon(self, priced):
        """The answer of an expression drops the lookahead double-count.

        The oracle is the answer's dispatch priced by hand. The per-window sum
        exceeds it, since the per-window tables carry the overlap.
        """
        stitched = priced.evaluate('spend')
        assert stitched.columns == ['snapshot', 'value']
        assert stitched['snapshot'].to_list() == list(range(12)), 'one value per coordinate, like a stitched primal'

        by_hand = (
            priced.primal('p')
            .join(STATIC['cost'].rename({'value': 'cost'}), on='generator')
            .group_by('snapshot')
            .agg((pl.col('value') * pl.col('cost')).sum())
            .sort('snapshot')
        )
        assert stitched['value'].to_list() == pytest.approx(by_hand['value'].to_list())
        assert priced.evaluate('spend', per_window=True)['value'].sum() > stitched['value'].sum(), (
            'the per-window tables still carry the lookahead rows, so their sum double-counts'
        )

    def test_a_quantity_reduced_over_the_sliced_dimension_has_no_way_back(self, priced):
        """Per window it reads; as an answer the refusal says why not, and names the read that works."""
        keyed = priced.evaluate('window_spend', per_window=True)
        assert keyed.columns == ['snapshot_start', 'value']
        assert keyed.height == len(priced), 'one total per window, keyed like objective'
        with pytest.raises(sps.errors.SpecsolveError, match=r'not over the windowed dimension.*per_window=True'):
            priced.evaluate('window_spend')

    def test_each_slice_expression_matches_solving_that_slice_alone(self):
        """The fold must not change an expression's value — the oracle is `solve`."""
        spec = override(DISPATCH, **{'expressions.spend': 'sum(p * cost, over=generator)'})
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

    def test_an_expression_the_sweep_does_not_hold_says_what_it_does_hold(self, priced):
        with pytest.raises(sps.errors.SpecsolveError, match="no named expression 'nope' in this sweep"):
            priced.evaluate('nope')

    def test_an_expression_no_slice_could_evaluate_carries_its_reason(self):
        """A failing evaluation is carried per name, never raised mid-fold.

        `price` reads the duals of a model with an integer variable, so every
        slice's evaluation fails — and the sweep must still complete, hold every
        other table, and hand the caller the reason on read.
        """
        spec = override(SPENDING, **{'variables.charge.domain': 'integer', 'expressions.price': 'dual(balance)'})
        runs = sps.solve_over(spec, span_sources(12), sps.EachWindow('snapshot', horizon=6, lookahead=0))

        assert runs.primal('p').height > 0, 'the failing expression must not fail the sweep'
        assert runs.evaluate('spend').height > 0, 'nor take the healthy expression with it'
        with pytest.raises(sps.errors.SpecsolveError, match='integer'):
            runs.evaluate('price')


#: Six coordinates, three windows of two, whatever the coordinates *are*:
#: `horizon` and `lookahead` count coordinates rather than coordinate values.
COORDINATE_TYPES = [
    pytest.param(list(range(6)), id='dense-ints'),
    pytest.param([0, 10, 20, 30, 40, 50], id='gapped-ints'),
    pytest.param(list(range(100, 106)), id='ints-not-from-zero'),
    pytest.param([datetime.datetime(2030, 1, 1, h) for h in range(6)], id='datetimes'),
    pytest.param([f's{i}' for i in range(6)], id='strings'),
]


def windowed(coordinates) -> dict:
    """``WINDOW`` with ``snapshot`` declared the dtype its *coordinates* are."""
    first = coordinates[0]
    dtype = 'datetime' if isinstance(first, datetime.datetime) else 'str' if isinstance(first, str) else 'int'
    return {**WINDOW, 'dimensions': {**WINDOW['dimensions'], 'snapshot': {'dtype': dtype, 'ordered': True}}}


HOURS = [datetime.datetime(2030, 1, 1, h) for h in range(6)]


def _in_unit(unit: str, *, nanoseconds: int = 0) -> pl.Series:
    """``HOURS`` held in *unit*, the first *nanoseconds* past the hour."""
    return (
        pl.Series(HOURS).cast(pl.Datetime('ns')) + pl.Series([nanoseconds, *[0] * 5]).cast(pl.Duration('ns'))
    ).dt.cast_time_unit(unit)


def _keyed_by_datetime(keys: pl.Series) -> dict[str, object]:
    """``scenario_sources`` with its first three keys keyed by *keys* rather than by name."""
    sources = scenario_sources()
    named = pl.DataFrame({'scenario': ['low', 'mid', 'high'], 'key': keys[:3]})
    load = pl.DataFrame(sources['load']).join(named, on='scenario').drop('scenario').rename({'key': 'scenario'})
    return {**sources, 'load': load}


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


class TestTheCoordinatesAWindowCuts:
    """A window covers every coordinate once, whatever the coordinates are and however the horizons are sized."""

    @pytest.mark.parametrize('coordinates', COORDINATE_TYPES)
    def test_a_window_spans_coordinates_whatever_they_are_numbered(self, coordinates):
        """The only requirement on a windowed dimension is that it is orderable.

        The initial condition's `where: "position(snapshot) == 0"` counts within the window, so
        it matches each window's first label whatever the labels are.
        """
        runs = sps.solve_over(
            windowed(coordinates), coordinate_sources(coordinates), sps.EachWindow('snapshot', horizon=2, lookahead=0)
        )

        assert len(runs) == 3
        assert runs.keys == coordinates[::2], 'a window is keyed by its first coordinate'
        soc = runs.primal('soc', per_window=True)
        assert soc.height == 6
        assert soc['snapshot'].to_list() == coordinates, 'each window holds its own labels, and no local index'

    @pytest.mark.parametrize('coordinates', COORDINATE_TYPES)
    def test_stitch_recovers_coordinates_no_arithmetic_could(self, coordinates):
        """`snapshot_start + t` is meaningless for a datetime or a string axis.

        The window→coordinate mapping is the axis's to keep, and stitching is the
        only way back to it: nothing the caller holds could reconstruct these.
        """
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
        """A window over a nanosecond or millisecond axis crashed in its first slice.

        The coordinates were read out as python datetimes, which are microseconds,
        and met a column in another unit.
        """
        keys = _in_unit(unit)
        if kind == 'window':
            runs = sps.solve_over(
                windowed(HOURS), coordinate_sources(keys), sps.EachWindow('snapshot', horizon=2, lookahead=0)
            )
            assert runs.primal('soc')['snapshot'].to_list() == HOURS, 'the stitch gives back every hour'
        else:
            runs = sps.solve_over(DISPATCH, _keyed_by_datetime(keys), sps.EachLabel('scenario'))
            assert runs.keys == HOURS[:3], 'one slice per key, keyed by the instant'

    @pytest.mark.parametrize('kind', ['window', 'label'])
    def test_a_sweep_over_a_datetime_axis_finer_than_a_microsecond_is_refused(self, kind):
        """A key read out as a python datetime dropped its nanoseconds and no longer matched its own rows.

        A window crashed, and a label sweep built that slice empty.
        """
        keys = _in_unit('ns', nanoseconds=1)
        with pytest.raises(sps.errors.DataError, match='finer than a microsecond'):
            if kind == 'window':
                sps.solve_over(WINDOW, coordinate_sources(keys), sps.EachWindow('snapshot', horizon=2, lookahead=0))
            else:
                sps.solve_over(DISPATCH, _keyed_by_datetime(keys), sps.EachLabel('scenario'))

    def test_a_window_key_column_never_shadows_the_dimension_it_cut(self, sweep):
        """`snapshot_start` holds window starts, beside the `snapshot` every row of a window carries.

        A key column called `snapshot` would collide with the dimension itself.
        """
        runs = sps.solve_over(WINDOW, span_sources(), WINDOW_AXIS)
        soc = runs.primal('soc', per_window=True)
        assert soc.columns == ['snapshot_start', 'snapshot', 'value'], 'the key, then the window in its own labels'
        assert runs.records.columns[0] == 'snapshot_start', 'both tables key the same way'
        assert sorted(soc['snapshot_start'].unique().to_list()) == [0, 4, 8]

        assert sweep.records.columns[0] == 'scenario', (
            'EachLabel keeps the plain name: there the key really is a coordinate of it'
        )

    @pytest.mark.parametrize(
        ('geometry', 'expected'),
        [
            pytest.param({'horizon': 0, 'lookahead': 0}, 'at least one label', id='a-window-keeping-nothing'),
            pytest.param(
                {'horizon': [4, 0], 'lookahead': 0},
                r'at least one label.*\[0\]',
                id='a-horizon-keeping-nothing',
            ),
            pytest.param({'horizon': [], 'lookahead': 0}, 'horizon is empty', id='no-horizons-at-all'),
            pytest.param({'horizon': 4, 'lookahead': -1}, 'is negative', id='a-negative-lookahead'),
        ],
    )
    def test_the_window_geometry_is_checked_at_construction(self, geometry, expected):
        """A bad geometry is refused when the axis is constructed."""
        with pytest.raises(ValueError, match=expected):
            sps.EachWindow('snapshot', **geometry)

    @pytest.mark.parametrize('horizons', HORIZONS)
    def test_windows_of_unequal_size_cover_every_coordinate_exactly_once(self, horizons):
        """`horizon` as a sequence keeps those numbers in order, one window each."""
        runs = sps.solve_over(
            WINDOW,
            span_sources(12),
            sps.EachWindow('snapshot', horizon=horizons, lookahead=2, carry={'soc_initial': 'soc'}),
        )
        stitched = runs.primal('soc')

        assert stitched['snapshot'].to_list() == list(range(12)), 'every coordinate, once, whatever the horizon sizes'
        assert runs.keys == _starts(horizons, 12), 'one window per horizon, keyed by the coordinate it starts on'
        assert runs.records['termination_condition'].to_list() == ['optimal'] * len(runs), 'every window solved'

    @pytest.mark.parametrize(('horizon', 'periods', 'expected'), OVERSHOOTING)
    def test_the_horizons_partition_the_axis_and_never_claim_more_than_is_left(self, horizon, periods, expected):
        """A probe, because no solved sweep can tell `min(horizon, left)` from `horizon`.

        Only the *last* horizon can overshoot, and its carry is never read, so
        trimming it changes no answer. It keeps each window's horizon true, which the
        stitch and the carry both read.
        """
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

    def test_a_horizon_list_that_stops_short_of_the_axis_is_refused(self):
        """The coordinates past the last horizon would be solved by no window.

        Trimming them silently is the one outcome a sweep must not have: the stitch
        would come back short and read as a complete schedule.
        """
        with pytest.raises(sps.errors.DataError, match=r'keeps 7 label\(s\) across 2 window\(s\).*has 12'):
            sps.solve_over(
                WINDOW,
                span_sources(12),
                sps.EachWindow('snapshot', horizon=[3, 4], lookahead=0),
            )

    def test_the_lookahead_the_model_needs_is_one_number_whatever_the_horizons(self):
        """`Separability.ahead` is one integer for the dimension, so the gate is one check.

        `shift(soc, along=snapshot, offset=-1)` reads one label ahead, so a lookahead
        of zero is refused and one is enough — for uniform horizons and unequal ones
        alike, since no horizon size enters the arithmetic.
        """
        ahead = 'soc == shift(soc, along=snapshot, offset=-1) + charge * 0.9 - discharge'
        reaching = override(WINDOW, **{'constraints.soc_step.expression': ahead})

        for horizon in (3, [1, 2, 3, 6]):
            with pytest.raises(
                sps.errors.SpecsolveError, match=r'lookahead=0\) looks ahead by 0 label\(s\).*reads 1 ahead'
            ):
                sps.solve_over(reaching, span_sources(12), sps.EachWindow('snapshot', horizon=horizon, lookahead=0))

            runs = sps.solve_over(reaching, span_sources(12), sps.EachWindow('snapshot', horizon=horizon, lookahead=1))
            assert runs.records['termination_condition'].to_list() == ['optimal'] * len(runs), (
                'one label of lookahead is what the model reads, so every window is whole'
            )


#: The five ways a carry cannot line up.
_PERIOD_AXIS = sps.EachLabel('period')
#: The stores with a size to choose, which is over no snapshot, and a budget for it.
BUILDING_STORES = override(
    MULTI_STORE,
    **{
        'parameters.budget': {'dims': []},
        'variables.built': {'dims': ['storage'], 'bounds': {'lower': 0, 'upper': 100}},
    },
)

UNSOUND_CARRIES = [
    pytest.param(
        WINDOW, span_sources, WINDOW_AXIS, {'soc_initial': 'p'},
        r'would collapse .*at once', "['generator', 'snapshot']",
        id='collapses-two-dimensions',
    ),
    pytest.param(
        WINDOW, span_sources, WINDOW_AXIS, {'p_max': 'soc'},
        'cannot line up', None,
        id='parameter-over-more-than-the-variable',
    ),
    pytest.param(
        WINDOW, span_sources, WINDOW_AXIS, {'soc_initial': 'nope'},
        'does not declare', None,
        id='a-name-neither-side-declares',
    ),
    pytest.param(
        WINDOW, span_sources, WINDOW_AXIS, {'load': 'soc'},
        r"carry 'load' <- 'soc' keeps 'snapshot'", 'no two windows hold the same labels',
        id='a-window-carrying-a-whole-table-over-the-dimension-it-windows',
    ),
    pytest.param(
        WINDOW, span_sources, sps.EachLabel('scenario'), {'soc_initial': 'soc'},
        r"collapses 'snapshot', and this axis advances along none", 'Reduce',
        id='a-label-sweep-collapsing-a-dimension-it-does-not-advance-along',
    ),
    pytest.param(
        BUILDING_STORES, lambda: {**multi_store_sources(), 'budget': pl.DataFrame({'value': [1.0]})},
        WINDOW_AXIS, {'budget': 'built'},
        r"collapses 'storage', and this axis advances along 'snapshot'", 'Reduce',
        id='a-window-collapsing-a-dimension-that-is-not-its-own',
    ),
]  # fmt: skip


#: The window model over hours, a datetime dimension.
BY_THE_HOUR = override(WINDOW, **{'dimensions.snapshot': {'dtype': 'datetime', 'ordered': True}})


def _dated_sources(labels: list[datetime.datetime], load_labels: pl.Series) -> dict[str, object]:
    """The full span over *labels*, its load keyed by *load_labels*."""
    sources = span_sources(len(labels))
    return {
        **sources,
        'snapshot': pl.DataFrame({'snapshot': labels}),
        'load': sources['load'].with_columns(load_labels.alias('snapshot')),
    }


class TestAnAxisIsAValue:
    """Frozen, hashable, and the dict it writes reads back as itself."""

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

    def test_an_axis_that_carries_nothing_writes_no_carry_key(self):
        """The ``axis.json`` of an archive whose sweep carried nothing holds no ``carry``, as ``INPUTS_LAYOUT`` has it."""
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

    @pytest.mark.parametrize(
        ('given', 'expected'),
        [
            pytest.param(
                {'dim': 'snapshot'}, "under 'each', one of \\['label', 'window'\\] \\(got None\\)", id='no-each'
            ),
            pytest.param({'each': 'slice', 'dim': 'snapshot'}, "\\(got 'slice'\\)", id='an-each-that-names-no-axis'),
            pytest.param(
                {'each': 'label', 'dim': 'period', 'carries': {}},
                "takes 'each' and \\['dim', 'carry', 'key_name'\\].*\\['carries'\\] is not one of them",
                id='a-key-the-axis-does-not-take',
            ),
            pytest.param(
                {'each': 'window', 'dim': 'snapshot', 'horizon': 4},
                "\\['dim', 'horizon', 'lookahead'\\] are required: \\['lookahead'\\] is missing",
                id='a-key-the-axis-needs',
            ),
        ],
    )
    def test_an_axis_dict_that_names_no_axis_is_refused_with_the_keys_it_takes(self, given, expected):
        with pytest.raises(sps.errors.SpecsolveError, match=expected):
            sps.solve_over(WINDOW, span_sources(), given)


def _p_max_as_a_path(directory) -> tuple[dict[str, object], pl.DataFrame]:
    """The scenario sources with `p_max` written under *directory* and given as its file name, beside the table."""
    sources = scenario_sources()
    table = sources.pop('p_max')
    assert isinstance(table, pl.DataFrame)
    table.write_parquet(directory / 'p_max.parquet')
    return {**sources, 'p_max': 'p_max.parquet'}, table


class Elsewhere(Inline):
    """An executor whose worker runs in another directory, as a cluster's worker does on another machine."""

    def __init__(self, directory):
        self.directory = directory

    def submit(self, fn, /, *args, **kwargs):
        with contextlib.chdir(self.directory):
            return super().submit(fn, *args, **kwargs)


def _typed_apart(in_load: object, in_cost: object) -> dict[str, object]:
    """Dispatch sources whose `load` and `cost` each carry one `draw`, typed as the two labels are.

    A label given as a one-row series keeps that series' type.
    """
    load = pl.DataFrame({'draw': [in_load] * 4, 'snapshot': range(4), 'value': [5.0, 6.0, 7.0, 8.0]})
    drawn = in_cost.extend_constant(in_cost[0], 1) if isinstance(in_cost, pl.Series) else [in_cost] * 2
    cost = pl.DataFrame({'draw': drawn, 'generator': SWEEP_GENERATORS, 'value': [1.0, 50.0]})
    return {**STATIC, 'snapshot': range(4), 'load': load, 'cost': cost}


AWARE = datetime.datetime(2020, 1, 1, tzinfo=datetime.UTC)


class TestWhatIsRefusedBeforeASliceIsCut:
    def test_a_start_with_a_status_that_is_none_is_refused_before_a_slice_is_solved(self, tmp_path):
        """A basis status was read when its slice was solved, so a bad one in the second window left the first on disk."""
        sources = span_sources(8)
        basis = (
            sps.solve(WINDOW, sources, outputs={'basis'})
            .variable_basis('soc')
            .with_columns(pl.col('value').cast(pl.String))
        )
        bogus = basis.with_columns(
            pl.when(pl.col('snapshot') >= 4).then(pl.lit('bogus')).otherwise(pl.col('value')).alias('value')
        )
        out = tmp_path / 'case'
        with pytest.raises(sps.errors.SpecsolveError, match="gives the basis status 'bogus'"):
            sps.solve_over(WINDOW, sources, WINDOW_AXIS, start={'variable_basis': {'soc': bogus}}, archive=out)
        assert not out.exists(), 'refused before the archive is opened, so before any slice is solved'

    @pytest.mark.parametrize(
        'over',
        [
            pytest.param([('low', {}), ('high', {})], id='a-list-of-pairs'),
            pytest.param('scenario', id='the-name-of-a-dimension'),
        ],
    )
    def test_an_over_that_is_no_axis_is_refused_before_anything_is_read(self, over):
        """Anything else reached the first attribute an axis has, and raised an `AttributeError` from inside."""
        with pytest.raises(sps.errors.SpecsolveError, match=r'over= takes EachLabel or EachWindow') as raised:
            sps.solve_over(DISPATCH, scenario_sources(), over)
        assert f'(got {type(over).__name__})' in str(raised.value), 'the refusal names what it was given'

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
        """Every slice solves with the same options, so a bad one is refused before the sweep spends anything.

        The options were checked only by the first slice's solve, after every slice was cut and one was built.
        """
        from specsolve._sinks import SOLVERS

        monkeypatch.setattr(SOLVERS['gurobi'], 'requires', ('a_package_no_environment_has',))
        monkeypatch.setattr(
            sps.EachLabel, '_slice', lambda *_a, **_k: pytest.fail('a slice was cut before the refusal')
        )
        monkeypatch.setattr(driver, 'build', lambda *_a, **_k: pytest.fail('a slice was built before the refusal'))
        with pytest.raises((sps.errors.SpecsolveError, ModuleNotFoundError), match=re.escape(refusal)):
            sps.solve_over(DISPATCH, scenario_sources(), sps.EachLabel('scenario'), **options)


# ---------------------------------------------------------------------------
# the model is asked before it is sliced
# ---------------------------------------------------------------------------


def _window_with(constraint: dict, **parameters: dict) -> dict:
    """`WINDOW` with one more constraint over `snapshot`, and any parameter it reads."""
    return override(
        WINDOW,
        parameters={**WINDOW['parameters'], **parameters},
        constraints={**WINDOW['constraints'], 'extra': constraint},
    )


class TestTheModelIsAskedBeforeItIsSliced:
    def test_a_budget_over_the_whole_windowed_dimension_is_refused_with_the_change_that_would_lift_it(self):
        spec = _window_with({'dims': [], 'expression': 'sum(discharge, over=snapshot) <= 100'})
        with pytest.raises(sps.errors.SpecsolveError, match=r"constraint 'extra': sums over snapshot") as refused:
            sps.solve_over(spec, span_sources(8), WINDOW_AXIS)
        assert 'sum_back(window=n)' in str(refused.value), 'the refusal names the rolling form that windows'

    def test_a_window_must_look_ahead_as_far_as_the_rows_read(self):
        """`shift(load, along=snapshot, offset=-2)` reads two rows ahead; a contiguous
        window would read past its end, an overlap of two covers it."""
        spec = _window_with(
            {
                'dims': ['snapshot'],
                'expression': 'sum(p, over=generator) >= shift(load, along=snapshot, offset=-2, edge=0)',
            }
        )
        with pytest.raises(
            sps.errors.SpecsolveError, match=r'looks ahead by 0 label\(s\), and the model reads 2 ahead'
        ):
            sps.solve_over(spec, span_sources(8), sps.EachWindow('snapshot', horizon=4, lookahead=0))
        runs = sps.solve_over(spec, span_sources(8), sps.EachWindow('snapshot', horizon=4, lookahead=2))
        assert runs.keys == [0, 4], 'with the lookahead covered, every window solves'

    @pytest.mark.parametrize(
        ('delays', 'axis', 'refused'),
        [
            pytest.param(
                [1, 2],
                sps.EachWindow('snapshot', horizon=4, lookahead=0),
                False,
                id='a-delay-behind-needs-no-overlap',
            ),
            pytest.param(
                [-1, -3],
                sps.EachWindow('snapshot', horizon=4, lookahead=0),
                True,
                id='a-delay-ahead-needs-the-overlap',
            ),
            pytest.param(
                [-1, -3],
                sps.EachWindow('snapshot', horizon=4, lookahead=3),
                False,
                id='and-an-overlap-of-three-covers-it',
            ),
        ],
    )
    def test_an_offset_the_data_decides_is_read_off_the_data(self, delays, axis, refused):
        """`shift(..., offset=delay)` names a parameter, so the language cannot say
        how far a row reads; the driver reads the values, whose sign says which way."""
        spec = _window_with(
            {
                'dims': ['snapshot', 'generator'],
                'expression': 'p >= shift(p, along=snapshot, offset=delay, edge=0) - 100',
            },
            delay={'dims': ['generator'], 'dtype': 'int'},
        )
        sources = {**span_sources(8), 'delay': pl.DataFrame({'generator': SWEEP_GENERATORS, 'value': delays})}
        if refused:
            with pytest.raises(sps.errors.SpecsolveError, match='the model reads 3 ahead'):
                sps.solve_over(spec, sources, axis)
        else:
            assert len(sps.solve_over(spec, sources, axis)) == 2, 'every window solved'

    def test_a_reach_a_relation_decides_is_refused_with_the_relation_named(self):
        """`shift(..., within=day_of[day])` reaches within the groups the relation makes, and
        whether a window cuts a group is nothing the driver computes."""
        spec = _window_with(
            {
                'dims': ['snapshot', 'generator'],
                'expression': 'p >= shift(p, along=snapshot, offset=1, within=day_of[day], edge=0) - at(day_cap, by=day_of[day])',
            },
            day_cap={'dims': ['day']},
        )
        spec['dimensions'] = {**spec['dimensions'], 'day': {'dtype': 'int', 'ordered': True}}
        spec['relations'] = {'day_of': {'key': 'snapshot', 'values': 'day'}}
        with pytest.raises(sps.errors.SpecsolveError, match=r"constraint 'extra': through the relation 'day_of'"):
            sps.solve_over(spec, span_sources(8), WINDOW_AXIS)

    def test_a_position_counts_within_each_window_and_nothing_warns(self):
        """`position(snapshot) == 0` is each window's first row, which is how an initial condition is written."""
        spec = _window_with({'dims': ['snapshot'], 'where': 'position(snapshot) == 0', 'expression': 'soc <= 50'})
        with warnings.catch_warnings():
            warnings.simplefilter('error')
            runs = sps.solve_over(spec, span_sources(8), WINDOW_AXIS)
        assert runs.dual('extra', per_window=True)['snapshot'].to_list() == [0, 4], (
            'one row at the start of each window'
        )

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
        """The reach is the same whatever the caller wrote, because the least value
        of a source does not depend on the labels it is spread over."""
        spec = _window_with(
            {
                'dims': ['snapshot', 'generator'],
                'expression': 'p >= shift(p, along=snapshot, offset=delay, edge=0) - 100',
            },
            delay={'dims': ['generator'], 'dtype': 'int'},
        )
        with pytest.raises(sps.errors.SpecsolveError, match='the model reads 3 ahead'):
            sps.solve_over(spec, {**span_sources(8), 'delay': delay}, WINDOW_AXIS)

    def test_a_window_over_a_dimension_the_spec_does_not_declare_is_refused_by_name(self):
        with pytest.raises(
            sps.errors.SpecsolveError, match=r"EachWindow\('snapshots'\).*Did you mean 'snapshot'"
        ) as refused:
            sps.solve_over(WINDOW, span_sources(8), sps.EachWindow('snapshots', horizon=4, lookahead=0))
        assert 'is sliced with EachLabel' in str(refused.value), (
            'the refusal names the axis for a dimension the spec does not declare'
        )

    def test_a_window_over_a_dimension_not_declared_ordered_is_refused(self):
        """A window is a run of consecutive labels, and only an ordered dimension says which labels are consecutive.

        Nothing in the dispatch model steps along `snapshot`, so the coupling
        check passes it, and the windows would follow the row order of its labels.
        """
        unordered = override(DISPATCH, **{'dimensions.snapshot': {'dtype': 'int'}})
        sources = {
            **STATIC,
            'snapshot': range(4),
            'load': pl.DataFrame({'snapshot': range(4), 'value': [5.0, 6.0, 7.0, 8.0]}),
        }
        with pytest.raises(
            sps.errors.SpecsolveError,
            match=r"EachWindow\('snapshot'\) reads the order of 'snapshot', which is not declared ordered",
        ) as refused:
            sps.solve_over(unordered, sources, sps.EachWindow('snapshot', horizon=2, lookahead=0))
        assert "'snapshot: {ordered: true}'" in str(refused.value), 'the refusal names the rewrite'

    def test_a_label_sweep_over_a_dimension_the_spec_declares_is_refused(self):
        """`EachLabel` squeezes its dimension out of every source, so a declared dimension would be left with no data.

        The key an `EachLabel` derives is that dimension, so a key-name collision
        was refused first, about a `key_name` the caller never wrote.
        """
        with pytest.raises(sps.errors.SpecsolveError, match=r"EachLabel\('generator'\) squeezes 'generator'"):
            sps.solve_over(WINDOW, span_sources(8), sps.EachLabel('generator'))


#: Every shape `build` takes for a source that does not carry the axis: a
#: number for a scalar parameter, a bare sequence for a dimension's labels, a
#: `{label: value}` map. None of them is a table: the axis has nothing to filter
#: in them.
NOT_A_TABLE = [
    pytest.param(WINDOW, span_sources, WINDOW_AXIS, {'soc_initial': 0.0}, id='a-number'),
    pytest.param(DISPATCH, scenario_sources, sps.EachLabel('scenario'), {'snapshot': range(4)}, id='bare-labels'),
    pytest.param(DISPATCH, scenario_sources, sps.EachLabel('scenario'), {'cost': {'wind': 1.0, 'gas': 50.0}}, id='a-map'),
]  # fmt: skip


class TestTheSourcesASweepTakes:
    @pytest.mark.parametrize(('spec', 'sources', 'axis', 'plain'), NOT_A_TABLE)
    def test_a_sweep_takes_every_source_shape_solve_takes(self, spec, sources, axis, plain):
        """The same `sources` dict moves from `solve` to `solve_over` unchanged.

        A source that is not a table cannot carry the axis, so it passes through
        untouched — and under a process pool it crosses as itself, since a number
        pickles.
        """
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

    def test_a_source_short_of_a_coordinate_of_the_axis_is_reported(self):
        """`cost`, declared `missing: 0`, stops at period 2 while `demand` runs to 3, so period 3 builds with no cost at all.

        The warning comes before a slice is taken, naming the source, the
        coordinate it lacks, and a source that has it.
        """
        sources = myopic_sources()
        sources['cost'] = pl.DataFrame(
            {'period': [1, 1, 2, 2], 'generator': SWEEP_GENERATORS * 2, 'value': [1.0, 50.0] * 2}
        )
        with pytest.warns(sps.errors.SpecsolveWarning, match=r"'cost' has no rows for period 3, which 'demand' has"):
            runs = sps.solve_over(
                override(MYOPIC, **{'parameters.cost.missing': 0}),
                sources,
                sps.EachLabel('period', carry={'existing': 'total'}),
            )
        assert runs.records['objective'].to_list()[-1] == 0.0, 'the sweep still runs, and period 3 is free'


class TestTheCarry:
    """The row at the horizon end is handed to the next window as a parameter."""

    def test_a_short_tail_window_carries_off_its_own_last_row(self):
        """A final window's horizon is shorter than ``horizon``, and its horizon end is its own last row.

        12 coordinates kept 5 at a time leaves a final window of two, which
        holds no fifth row. Nothing reads the last slice's carry, so the value is
        never computed — but a window short of ``horizon`` in the *middle* of a sweep
        cannot happen, which is what keeps every horizon end in range.
        """
        runs = sps.solve_over(
            WINDOW,
            span_sources(12),
            sps.EachWindow('snapshot', horizon=5, lookahead=1, carry={'soc_initial': 'soc'}),
        )
        assert runs.keys == [0, 5, 10]
        assert runs.records['termination_condition'].to_list() == ['optimal'] * 3
        assert runs.primal('soc', per_window=True).filter(pl.col('snapshot_start') == 10).height == 2

    def test_a_carry_collapses_one_dimension_and_every_other_rides_along(self):
        """`soc` is over `(snapshot, storage)` and `soc_initial` over `(storage)`.

        The two entries say what is copied: `snapshot` is what the parameter
        lacks, so it is the one the carry collapses, and `storage` passes through —
        both stores are handed forward, each its own level.
        """
        runs = sps.solve_over(MULTI_STORE, multi_store_sources(), replace(WINDOW_AXIS, carry={'soc_initial': 'soc'}))

        assert runs.keys == [0, 4, 8]
        assert set(runs.primal('soc', per_window=True).columns) == {'snapshot_start', 'snapshot', 'storage', 'value'}

        def at(name: str, start: int, t: int, store: str) -> float:
            rows = runs.primal(name, per_window=True).filter(
                (pl.col('snapshot_start') == start) & (pl.col('snapshot') == start + t) & (pl.col('storage') == store)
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
        """Under overlap the two differ, and only the horizon end holds the state to hand on.

        At `length=6, step=3` a window solves six rows, 0..5 from its start, and its horizon is 0..2. The lookahead
        rows 3..5 are solved against a window that ends at 5, so the store empties
        into them; the next window recomputes those coordinates as its own
        horizon. Handing row 5 forward would seed it with a level that was never
        going to happen.

        The first assertion is what makes the rest discriminating: where the two
        rows hold the same level, reading either passes. The load at each window's
        horizon end is low, so the store is charging there and not empty.
        """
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

    def test_a_myopic_pathway_carries_a_whole_vector(self):
        """Capacity per generator, handed forward as a table rather than a number.

        `total` and `existing` are both over `(generator)`, so nothing is dropped
        and the table *is* the carry.
        """
        runs = sps.solve_over(
            MYOPIC,
            myopic_sources(),
            sps.EachLabel('period', carry={'existing': 'total'}),
        )

        assert runs.keys == [1, 2, 3]
        built = runs.primal('build').filter(pl.col('generator') == 'wind').sort('period')['value'].to_list()
        total = runs.primal('total').filter(pl.col('generator') == 'wind').sort('period')['value'].to_list()
        assert built == pytest.approx([10.0, 15.0, 15.0]), (
            'each period builds only the increment: what the last one built came back as `existing`'
        )
        assert total == pytest.approx([10.0, 25.0, 40.0]), 'demand 10 -> 25 -> 40 is met exactly'

    @pytest.mark.parametrize(('spec', 'sources', 'axis', 'carry', 'expected', 'names'), UNSOUND_CARRIES)
    def test_a_carry_that_cannot_line_up_says_so_before_anything_solves(
        self, spec, sources, axis, carry, expected, names
    ):
        """Every one of these is answerable from the two entries and the axis alone.

        The axis decides the last two: the coordinate handed on is a slice's
        horizon end, so only the dimension the axis advances along can be the one a
        carry collapses. Any other and there is no coordinate to choose without
        doing the model's arithmetic here.
        """
        with pytest.raises(sps.errors.SpecsolveError, match=expected) as raised:
            sps.solve_over(spec, sources(), replace(axis, carry=carry))
        if names is not None:
            assert names in str(raised.value), 'the message names the dimensions it could not choose between'

    def test_a_carry_is_refused_before_a_single_source_is_read(self, tmp_path):
        """ "Early" has to mean before the data, not merely before the solve.

        The unreadable path is the assertion: reaching it at all means the check
        ran after the data was read.
        """
        missing = tmp_path / 'not-written-yet.parquet'
        sources = {**span_sources(), 'load': str(missing)}

        with pytest.raises(sps.errors.SpecsolveError, match='does not declare'):
            sps.solve_over(WINDOW, sources, replace(WINDOW_AXIS, carry={'soc_initial': 'nope'}))

        with pytest.raises(Exception, match='not-written-yet') as raised:
            sps.solve_over(WINDOW, sources, replace(WINDOW_AXIS, carry={'soc_initial': 'soc'}))
        assert not isinstance(raised.value, sps.errors.SpecsolveError), 'the file, not the carry, is what failed'

    def test_a_carry_with_no_seed_says_the_first_slice_needs_one(self):
        """`carry` supplies `soc_initial` from the second slice on; the first has
        nothing to start from, and the error says so rather than reporting a
        parameter with no data as if the carry did not exist.
        """
        sources = span_sources(12)
        del sources['soc_initial']
        with pytest.raises(sps.errors.SpecsolveError, match=r"carry writes 'soc_initial' from the second slice on"):
            sps.solve_over(WINDOW, sources, replace(WINDOW_AXIS, carry={'soc_initial': 'soc'}))

    def test_a_slice_that_leaves_nothing_to_carry_stops_the_sweep_by_name(self):
        """One infeasible window under a carry: the next window has no level to
        start from, so the sweep cannot go on — and the error names the slice
        that terminated, how, and the slice left waiting.
        """
        sources = span_sources(12)
        sources['load'] = sources['load'].with_columns(
            pl.when(pl.col('snapshot') == 5).then(10_000.0).otherwise(pl.col('value')).alias('value')
        )
        with pytest.raises(sps.errors.SpecsolveError, match=r'slice 4 .*infeasible') as raised:
            sps.solve_over(WINDOW, sources, replace(WINDOW_AXIS, carry={'soc_initial': 'soc'}))
        assert 'slice 8' in str(raised.value), 'the message names the slice that had nothing to start from'


def _with_a_short_last_scenario() -> tuple[dict[str, object], dict[str, object]]:
    """Scenario sources whose last scenario in key order is `top`, whole and then short of two snapshots."""
    base = scenario_sources()
    whole = base['load'].with_columns(pl.col('scenario').replace('high', 'top'))
    rest = whole.filter(pl.col('scenario') != 'top')
    short = pl.DataFrame({'scenario': ['top', 'top'], 'snapshot': [0, 1], 'value': [1.0, 2.0]})
    return {**base, 'load': whole}, {**base, 'load': pl.concat([rest, short])}


class TestTheSliceKey:
    """The column a slice is read under: one type, one name, and none the build reserves."""

    def test_a_row_with_no_label_in_the_sliced_column_is_refused_by_name(self):
        """A null among the labels reached the sort that orders the keys, which raised a bare `TypeError`."""
        sources = scenario_sources()
        unlabelled = sources['load'].with_columns(
            pl.when(pl.col('scenario') == 'mid').then(None).otherwise(pl.col('scenario')).alias('scenario')
        )
        with pytest.raises(sps.errors.DataError, match="source 'load' holds a null 'scenario'") as refused:
            sps.solve_over(DISPATCH, {**sources, 'load': unlabelled}, sps.EachLabel('scenario'))
        assert "drop_nulls('scenario')" in str(refused.value), 'the refusal names the rewrite'

    @pytest.mark.parametrize(
        ('in_load', 'in_cost', 'kinds'),
        [
            pytest.param(1, 'a', 'as str and int', id='an-int-and-a-str'),
            pytest.param(AWARE, datetime.datetime(2021, 1, 1), 'as datetime and datetime in UTC', id='aware-and-naive'),
            pytest.param(datetime.date(2020, 1, 1), datetime.datetime(2021, 1, 1), 'as datetime and Date', id='a-date'),
            pytest.param(1, 2.5, 'as float and int', id='an-int-and-a-float'),
            pytest.param(0, True, 'as bool and int', id='an-int-and-a-bool'),
        ],
    )
    def test_two_sources_that_type_the_axis_apart_are_refused_by_name(self, in_load, in_cost, kinds):
        """Two sources carried the sliced column as two types, and the sweep failed wherever the pair first clashed.

        An int beside a str, a naive datetime beside an aware one and a date
        beside a datetime raised a bare `TypeError` from sorting the labels. An
        int beside a float or a bool reached a refusal about keys that named
        neither source. The schemas say it before a label is read.
        """
        with pytest.raises(sps.errors.DataError, match=rf"sources 'cost' and 'load' carry 'draw' {kinds}") as refused:
            sps.solve_over(DISPATCH, _typed_apart(in_load, in_cost), sps.EachLabel('draw'))
        assert "Cast 'draw' in one of them" in str(refused.value), 'the refusal names the rewrite'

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
        """The record and metrics name a slice by its key's text, and every file writes the key as one type.

        Two sources that each carry a NaN give two keys of one text, which failed
        in polars' ``replace_strict`` when the fold ended — after every slice had
        solved — and again on every read of the archive. Integers that
        span more than any one integer type holds have no type to be written as.
        """
        out = tmp_path / 'case'
        with pytest.raises(sps.errors.SpecsolveError, match=match):
            sps.solve_over(DISPATCH, _typed_apart(in_load, in_cost), sps.EachLabel('draw'), archive=out)
        assert not out.exists(), 'refused before the archive is opened, so before any slice is solved'

    def test_an_axis_key_name_overrides_what_it_derived_and_refuses_a_collision(self):
        """The derived name is right by default and the caller's word wins.

        A key that is a declared dimension would collide with a column the tables
        carry.
        """
        runs = sps.solve_over(DISPATCH, scenario_sources(), sps.EachLabel('scenario', key_name='case'))
        assert runs.records.columns[0] == 'case'
        assert set(runs.primal('p').columns) == {'case', 'snapshot', 'generator', 'value'}

        with pytest.raises(sps.errors.SpecsolveError, match=r"key_name='generator' is a dimension the spec declares"):
            sps.solve_over(DISPATCH, scenario_sources(), sps.EachLabel('scenario', key_name='generator'))

    def test_a_window_key_name_names_the_column_each_window_is_read_under(self):
        """A window's key is where it started, called `<dim>_start` unless the axis names it."""
        named = sps.solve_over(WINDOW, span_sources(8), replace(WINDOW_AXIS, key_name='window'))
        assert named.primal('soc', per_window=True).columns == ['window', 'snapshot', 'value'], (
            'the key column takes the name the axis gives it'
        )
        assert named.primal('soc').columns == ['snapshot', 'value'], 'and the stitched answer carries no key'

    def test_an_archive_runs_again_under_the_key_name_the_sweep_ran_with(self, tmp_path):
        """The key name was an argument of the call, so the axis an archive held ran again keyed by its default."""
        axis = sps.EachLabel('scenario', key_name='draw')
        sps.solve_over(DISPATCH, scenario_sources(), axis, archive=tmp_path / 'study')
        study = sps.read_archive(tmp_path / 'study')
        assert study.axis == axis, 'the axis reads back with the key name it was given'
        assert sps.solve_over(study.spec, study.sources, study.axis).key_name == 'draw'

    @pytest.mark.parametrize('key_name', ['specsolve_case', 'Specsolve_case', 'SPECSOLVE_CASE'], ids=str)
    def test_a_slice_key_with_the_reserved_prefix_is_refused_in_any_letter_case(self, key_name):
        """A capital passed the reserved prefix, though a query engine reads `Specsolve_run` as `specsolve_run`."""
        with pytest.raises(sps.errors.SpecsolveError, match=rf"key_name='{key_name}' starts with 'specsolve_'"):
            sps.solve_over(DISPATCH, scenario_sources(), sps.EachLabel('scenario', key_name=key_name))

    @pytest.mark.parametrize('key_name', ['value', 'status', 'termination_condition', 'objective'])
    def test_a_key_that_collides_with_a_fixed_column_is_refused(self, key_name):
        """`value` collides in every table a reader returns, and the other three
        in `objective` — where the key would silently replace the column rather
        than join it."""
        with pytest.raises(sps.errors.SpecsolveError, match=f'key_name={key_name!r} .* column'):
            sps.solve_over(DISPATCH, scenario_sources(), sps.EachLabel('scenario', key_name=key_name))

    @pytest.mark.parametrize('key_name', ['columns', 'rows', 'solves', 'solver_instances', 'build_seconds'], ids=str)
    def test_a_key_named_like_a_metrics_column_is_refused_before_a_slice_is_solved(self, key_name):
        """`Sweep.metrics` carries the key beside every `Metrics` column.

        The guard named only the `Record` columns, so a key named like a metric
        passed it: every slice solved, then polars refused the table with a
        `DuplicateError`, and again on every read of an archived sweep.
        """
        with pytest.raises(sps.errors.SpecsolveError, match=f'key_name={key_name!r} .* column'):
            sps.solve_over(DISPATCH, scenario_sources(), sps.EachLabel('scenario', key_name=key_name))


class TestExecutors:
    """Every executor gives the same answers in the same order."""

    def test_carry_and_executor_are_refused_together(self):
        """Sequential by definition, so the combination is a call-time error rather
        than something discovered at slice two."""
        with pytest.raises(sps.errors.SpecsolveError, match='mutually exclusive'):
            sps.solve_over(
                WINDOW,
                span_sources(),
                replace(WINDOW_AXIS, carry={'soc_initial': 'soc'}),
                executor=object(),
            )

    @pytest.mark.parametrize('make_executor', EXECUTORS)
    def test_every_executor_gives_the_same_answers_in_the_same_order(self, make_executor):
        """One fold, four pools, one answer — and the sequential run is the oracle.

        Same numbers *and* the same order. Futures complete out of order, so a
        sweep that read them by completion would reorder itself run to run.
        """
        sources = scenario_sources()
        sequential = sps.solve_over(DISPATCH, sources, sps.EachLabel('scenario'))

        with entered(make_executor()) as live:
            parallel = sps.solve_over(DISPATCH, sources, sps.EachLabel('scenario'), executor=live)

        assert parallel.keys == sequential.keys
        assert answer_of(parallel).equals(answer_of(sequential))
        assert parallel.primal('p').equals(sequential.primal('p'))

    @pytest.mark.parametrize('make_executor', EXECUTORS)
    def test_every_executor_carries_expressions_the_same(self, make_executor):
        """Expression tables cross the wire the way primals do — encoded and back.

        The process pools are the point: a thread pool never encodes, so only they
        exercise `_encode`/`_decode` on the expression tables a worker returns.
        """
        spec = override(DISPATCH, **{'expressions.spend': 'sum(p * cost, over=generator)'})
        sources = scenario_sources()
        sequential = sps.solve_over(spec, sources, sps.EachLabel('scenario'))

        with entered(make_executor()) as live:
            parallel = sps.solve_over(spec, sources, sps.EachLabel('scenario'), executor=live)

        assert parallel.evaluate('spend').equals(sequential.evaluate('spend')), (
            'a sweep reads the same named expression under any executor'
        )

    def test_a_thread_pool_does_not_encode_for_a_boundary_it_never_crosses(self, monkeypatch):
        """In-process, so a parquet round trip would be paid for nothing: 31% of a thread-pool sweep, measured.

        Every other executor is assumed to cross, because none of them can be asked.
        """
        seen: list[str] = []
        original = driver._encode

        def spy(sources, memo, **kwargs):
            seen.append('encoded')
            return original(sources, memo, **kwargs)

        monkeypatch.setattr(driver, '_encode', spy)
        with ThreadPoolExecutor(2) as pool:
            sps.solve_over(DISPATCH, scenario_sources(), sps.EachLabel('scenario'), executor=pool)
        assert seen == [], 'a thread pool encoded its sources'

        with ProcessPoolExecutor(2, mp_context=multiprocessing.get_context('spawn')) as pool:
            sps.solve_over(DISPATCH, scenario_sources(), sps.EachLabel('scenario'), executor=pool)
        assert seen, 'a process pool did not encode its sources'

    def test_the_model_and_its_plan_both_cross_a_process(self):
        """A worker is handed the document and the compiled program, under every executor.

        A slice reads no file: it is handed the `Spec`.
        """
        spec = to_spec(DISPATCH)
        serial = sps.solve_over(spec, scenario_sources(), sps.EachLabel('scenario'))
        with ProcessPoolExecutor(2, mp_context=multiprocessing.get_context('spawn')) as pool:
            pooled = sps.solve_over(spec, scenario_sources(), sps.EachLabel('scenario'), executor=pool)
        assert answer_of(pooled).equals(answer_of(serial))
        assert pooled.primal('p').equals(serial.primal('p'))

    def test_a_failing_slice_reports_the_real_error_across_a_process_boundary(self):
        """An exception has to survive pickling or the cause is lost.

        A custom ``__init__`` signature is the classic way this breaks, and it
        shows up as an unrelated ``TypeError`` raised while *unpickling* — so the
        worker's real complaint never arrives.
        """
        broken = {**scenario_sources()}
        broken.pop('cost')
        with (
            ProcessPoolExecutor(2, mp_context=multiprocessing.get_context('spawn')) as pool,
            pytest.raises(sps.errors.DataError, match="no data provided for parameter 'cost'"),
        ):
            sps.solve_over(DISPATCH, broken, sps.EachLabel('scenario'), executor=pool)

    def test_a_parquet_path_slices_without_being_read_whole(self, tmp_path):
        """A path source is scanned, so the per-slice filter pushes into the file."""
        sources = scenario_sources()
        path = tmp_path / 'load.parquet'
        table = sources.pop('load')
        assert isinstance(table, pl.DataFrame)
        table.write_parquet(path)

        runs = sps.solve_over(DISPATCH, {**sources, 'load': str(path)}, sps.EachLabel('scenario'))
        assert runs.keys == ['high', 'low', 'mid']
        assert runs.primal('p').height == 3 * 4 * 2

    def test_a_path_crosses_to_any_executor_as_the_path(self, tmp_path, monkeypatch):
        """A path is never read here and shipped: the workers read it, whichever executor runs them."""
        monkeypatch.chdir(tmp_path)
        sources, _ = _p_max_as_a_path(tmp_path)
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
            pooled = sps.solve_over(DISPATCH, sources, sps.EachLabel('scenario'), executor=pool)
        inline = sps.solve_over(DISPATCH, sources, sps.EachLabel('scenario'), executor=Inline())

        assert len(crossed) == 6, 'p_max crosses once per slice, three slices under each executor'
        assert set(crossed) == {'p_max.parquet'}, 'a path was read here and shipped as bytes'
        assert answer_of(inline).equals(answer_of(pooled)), 'both executors read the same file'

    def test_a_worker_that_cannot_read_a_path_says_to_pass_the_table(self, tmp_path, monkeypatch):
        """A worker in another directory does not see a relative path, and the refusal names the source and the fix.

        Without the refusal the worker raises polars' own `FileNotFoundError`,
        which names the file but not that a table would have crossed.
        """
        monkeypatch.chdir(tmp_path)
        sources, table = _p_max_as_a_path(tmp_path)
        elsewhere = tmp_path / 'worker'
        elsewhere.mkdir()

        with pytest.raises(
            sps.errors.SpecsolveError, match=r"source 'p_max'.*cannot read 'p_max\.parquet'.*pl\.read_parquet"
        ):
            sps.solve_over(DISPATCH, sources, sps.EachLabel('scenario'), executor=Elsewhere(elsewhere))

        shipped = sps.solve_over(
            DISPATCH, {**sources, 'p_max': table}, sps.EachLabel('scenario'), executor=Elsewhere(elsewhere)
        )
        assert shipped.keys == ['high', 'low', 'mid'], 'the table crosses as bytes and every slice solves'

    @pytest.mark.parametrize('make_executor', [pytest.param(None, id='serial'), *EXECUTORS[:2]])
    def test_a_failing_slice_is_named(self, make_executor):
        """Slice three of three fails to build, and the traceback says so.

        The error is the engine's own, with a note added, so a caller matching on
        the message still matches.
        """
        with (
            entered(make_executor() if make_executor else None) as executor,
            pytest.raises(sps.errors.DataError) as raised,
        ):
            sps.solve_over(DISPATCH, _with_a_short_last_scenario()[1], sps.EachLabel('scenario'), executor=executor)
        assert any("slice 'top'" in note and '3 of 3' in note for note in raised.value.__notes__), (
            'the note names the slice by key and by position'
        )

    @pytest.mark.parametrize('make_executor', EXECUTORS[:2])
    def test_a_pooled_sweep_parses_the_spec_once(self, make_executor, monkeypatch):
        """The spec is parsed once per call, whichever executor runs the slices.

        What a worker receives is the document already read, so no slice reads
        the YAML again. Counted at `to_spec`, where the language reads a file.
        """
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
            sps.solve_over(DISPATCH, scenario_sources(), sps.EachLabel('scenario'), executor=executor)
        assert len(parsed) == 1, f'the model was parsed {len(parsed)} times for three slices'


class TestReadingASweepBack:
    """Result's readers, one dimension wider."""

    def test_the_readers_mirror_result_with_the_slice_key_as_one_more_dimension(self, sweep):
        """Every reader here is `Result`'s under the same name, with the slice key as one more dimension."""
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
        assert set(dataset.data_vars) == {'p'}
        assert dataset['p'].dims == ('scenario', 'generator', 'snapshot'), 'the same order the array has'

    def test_every_bridge_takes_a_kind_on_a_sweep(self, priced):
        """The same `kind=` on a sweep's bridges, `per_window` included: a
        stitched price comes back as an array over time, and a dataset of every
        expression per window is one call."""
        pytest.importorskip('xarray')
        price = priced.to_dataarray('balance', 'dual')
        assert price.dims == ('snapshot',), 'the answer is over the dimension the axis sliced'
        assert price.name == 'balance'
        spent = priced.to_dataset(kind='expression', per_window=True)
        assert set(spent.data_vars) == {'spend', 'window_spend'}, 'every expression the slices evaluated'
        assert spent['spend'].dims == ('snapshot_start', 'snapshot'), 'per window, keyed by where each window started'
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
        assert set(prices[runs.key_name].unique()) == set(runs.keys)
        assert prices.height == runs.primal('p').height // 2, 'one price per row, not per column'

    def test_a_slice_without_duals_does_not_fail_the_sweep(self):
        """An integer variable leaves duals undefined, and that is one slice's news.

        The sweep still returns, and asked for a price it says what a single solve
        says: which variable is not continuous.
        """
        integral = override(DISPATCH, **{'variables.p.domain': 'integer'})
        runs = sps.solve_over(integral, scenario_sources(), sps.EachLabel('scenario'))

        assert len(runs) == 3, 'every slice is still a row of the record'
        assert runs.primal('p').height > 0, 'primals are unaffected'
        with pytest.raises(sps.errors.SpecsolveError, match='duals are undefined for a mixed-integer model') as raised:
            runs.dual('balance')
        assert "'p' is not continuous" in str(raised.value), 'the sweep names the variable, as one solve does'

    def test_a_bad_name_is_reported_without_the_optional_dependency(self, sweep):
        """`to_pandas` answers about the model before it asks about the environment.

        A bad name reads the same on every install; a name the sweep does hold
        still needs the dependency, and says which package to install.
        """
        with mock.patch.dict(sys.modules, {'pandas': None}):
            with pytest.raises(sps.errors.SpecsolveError, match="no variable 'q' in this sweep"):
                sweep.to_pandas('q')
            with pytest.raises(ModuleNotFoundError, match='pip install pandas'):
                sweep.to_pandas('p')

    @pytest.mark.parametrize('make_executor', [pytest.param(None, id='serial'), *EXECUTORS])
    def test_a_sweep_reports_what_each_slice_cost(self, make_executor):
        """`runs.metrics` is one row per slice: the model's size, whether the
        solver was loaded from scratch, and the seconds each phase took —
        `Model.diagnostics()` one dimension wider, the same way the readers are.

        A serial sweep updates one model, so after the first slice the solver is
        pushed values rather than loaded; a pooled sweep builds each slice alone,
        so every one loads.
        """
        with entered(make_executor() if make_executor else None) as executor:
            runs = sps.solve_over(DISPATCH, scenario_sources(), sps.EachLabel('scenario'), executor=executor)
        table = runs.metrics
        assert table.columns == ['scenario', *Metrics._fields], 'the key, then the columns a single solve writes'
        assert table['scenario'].to_list() == runs.keys
        assert table['slice'].to_list() == ['high', 'low', 'mid'], 'the key again, as text, in slice order'
        assert table['slice_axis'].unique().to_list() == ['scenario'], 'every row names the axis it is a slice of'
        assert table['columns'].unique().to_list() == [8], 'every slice is the same model over different numbers'
        assert (table.select(pl.col('attach_seconds', 'build_seconds', 'solve_seconds') >= 0).to_numpy()).all(), (
            'a clock is never negative'
        )
        assert table['solves'].to_list() == [1, 1, 1], "each row is one slice's solve, not the model's running total"
        assert table['solver_instances'].to_list() == ([1, 0, 0] if executor is None else [1] * 3), (
            'a serial sweep loads the solver once and pushes values after; a pooled one builds every slice cold'
        )
        assert table['write_seconds'].to_list() == [0.0] * 3, 'a sweep writes no model file'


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

    def test_a_window_refuses_a_label_finer_than_a_microsecond_as_a_single_solve_does(self):
        """A window cast every label to microseconds before matching it, so a row a nanosecond past a label took that label's place.

        A single solve refuses the row. The window read its value at the label
        beside it.
        """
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
        """A date is the microsecond its day starts on, and a window compared it with a datetime as it came.

        polars refused the comparison, so a table a single solve attaches stopped
        the sweep.
        """
        days = [datetime.datetime(2030, 1, d) for d in range(1, 9)]
        by_datetime = sps.solve_over(BY_THE_HOUR, _dated_sources(days, pl.Series(days)), WINDOW_AXIS)
        by_date = sps.solve_over(BY_THE_HOUR, _dated_sources(days, pl.Series(days).cast(pl.Date)), WINDOW_AXIS)
        assert by_date.records['objective'].to_list() == by_datetime.records['objective'].to_list()
        assert by_date.primal('soc').equals(by_datetime.primal('soc'))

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

    def test_a_window_refuses_labels_that_carry_a_relation_as_a_single_solve_does(self):
        """A window replaced the labels table with its own labels, so a column `tidy_sources` refuses there went unseen."""
        spec = override(
            WINDOW,
            **{'dimensions.season': {'dtype': 'str'}, 'relations.season_of': {'key': 'snapshot', 'values': 'season'}},
        )
        seasons = ['winter'] * 4 + ['summer'] * 4
        sources = {
            **span_sources(8),
            'season': ['winter', 'summer'],
            'season_of': pl.DataFrame({'snapshot': range(8), 'season': seasons}),
            'snapshot': pl.DataFrame({'snapshot': range(8), 'season_of': seasons}),
        }
        carried = "the labels table of dimension 'snapshot' carries a 'season_of' column"
        with pytest.raises(sps.errors.DataError, match=carried):
            sps.solve(spec, sources)
        with pytest.raises(sps.errors.DataError, match=carried):
            sps.solve_over(spec, sources, WINDOW_AXIS)

    @pytest.mark.parametrize(('spec', 'sources', 'axis', 'match'), CUT_LABELS)
    def test_the_labels_of_another_dimension_carrying_the_axis_are_refused_before_a_slice(
        self, spec, sources, axis, match
    ):
        """A labels table lists the labels every slice has; which of them a slice has is a parameter or a relation.

        Cut by the axis, the labels table would make each slice a model over other labels.
        """
        with (
            mock.patch.object(type(axis), '_slice', side_effect=AssertionError('the axis cut the sources')),
            pytest.raises(sps.errors.DataError, match=re.escape(match)) as refused,
        ):
            sps.solve_over(spec, sources(), axis)
        assert 'in a parameter or a relation over' in str(refused.value), 'the message names the rewrite'

    def test_a_window_cuts_what_the_spec_declares_over_the_dimension_and_nothing_else(self):
        """A window cuts what the spec declares, so the labels table of another dimension that happens to carry a column
        of the windowed name is read as the labels table it is."""
        sources = {**span_sources(8), 'generator': pl.DataFrame({'generator': SWEEP_GENERATORS, 'snapshot': [0, 1]})}
        runs = sps.solve_over(WINDOW, sources, WINDOW_AXIS)
        assert runs.primal('p')['generator'].unique().sort().to_list() == sorted(SWEEP_GENERATORS), (
            'every window has both'
        )

    def test_one_window_over_the_whole_windowed_dimension_is_the_single_solve(self):
        """A window takes the spec and the sources a single solve takes, so one window of everything is that solve."""
        sources = span_sources(12)
        whole = sps.solve(WINDOW, sources)
        windowed = sps.solve_over(WINDOW, sources, sps.EachWindow('snapshot', horizon=12, lookahead=0))
        assert windowed.records['objective'].to_list() == pytest.approx([whole.objective]), 'one window, one objective'
        assert windowed.primal('soc').equals(whole.primal('soc')), "the answer is the single solve's table"
        assert windowed.primal('p').columns == whole.primal('p').columns, 'with its dimensions in the same order'

    def test_a_label_the_dimension_does_not_have_is_refused_under_windows_as_for_a_single_solve(self):
        """A row whose label the dimension does not have falls in no window, so cutting alone would drop it without a word.

        Every window keeps such rows, and `tidy_sources` refuses them as it does for a
        single solve.
        """
        sources = span_sources(8)
        sources['load'] = pl.concat([sources['load'], pl.DataFrame({'snapshot': [99], 'value': [1.0]})])
        with pytest.raises(sps.errors.DataError, match=r"label\(s\) in dimension 'snapshot' that are not labels"):
            sps.solve_over(WINDOW, sources, WINDOW_AXIS)

    def test_a_window_needs_the_labels_a_single_solve_needs(self):
        """The labels a window cuts are the dimension's own, in label order, so they have to be there."""
        sources = span_sources(8)
        del sources['snapshot']
        with pytest.raises(sps.errors.DataError, match="dimension 'snapshot' has no labels"):
            sps.solve_over(WINDOW, sources, WINDOW_AXIS)
