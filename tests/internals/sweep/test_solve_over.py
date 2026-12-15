"""The fold: one plan per slice; what a sweep refuses and what a carry hands on are in ``frozen/solve_over.yaml``."""

from __future__ import annotations

import contextlib
import datetime
import json
import multiprocessing
import re
import sys
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from dataclasses import replace
from itertools import accumulate
from unittest import mock

import polars as pl
import pytest

import specsolve as sps
from specsolve._inputs import as_program
from specsolve._sweep import solve_over as driver
from specsolve._sweep.axes import axis_from
from tests.conftest import EXECUTORS, Inline, answer_of, entered, load_by_scenario, override
from tests.models import (
    SOLVE_OVER_DISPATCH,
    STATIC,
    SWEEP_GENERATORS,
    WINDOW,
    WINDOW_AXIS,
    scenario_sources,
    solve_over_p_max_as_a_path,
    span_sources,
)

#: Every slice carries its own state into the next window.
CARRIED = replace(WINDOW_AXIS, carry={'soc_initial': 'soc'})

#: A window refuses a reader asked `per_window=True` of a sweep that was not cut into windows.
NOT_CUT = 'not cut into windows: its answer already is one table per slice'


class TestEachLabel:
    @pytest.mark.parametrize(
        ('read', 'args', 'kwargs', 'refusal'),
        [
            pytest.param('primal', ('q',), {}, "no variable 'q' in this sweep", id='primal'),
            pytest.param('scan', ('p', 'objective'), {}, 'primal, dual, expression', id='scan-a-kind-that-is-no-table'),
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
        assert sps.read_archive(tmp_path / 'sweep').records.height == records.height, 'the archived study reads back'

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
        assert spent['spend'].dims == ('snapshot_start', 'snapshot'), 'per window, keyed by where each window started'
        assert priced.to_dataset('spend', kind='expression')['spend'].dims == ('snapshot',), 'over the sliced dimension'


HOURS = [datetime.datetime(2030, 1, 1, h) for h in range(6)]


def _in_unit(unit, *, nanoseconds=0):
    """``HOURS`` stored in *unit*, the first *nanoseconds* past the hour."""
    return (
        pl.Series(HOURS).cast(pl.Datetime('ns')) + pl.Series([nanoseconds, *[0] * 5]).cast(pl.Duration('ns'))
    ).dt.cast_time_unit(unit)


def windowed(coordinates):
    """``WINDOW`` with ``snapshot`` declared the dtype its *coordinates* are."""
    first = coordinates[0]
    dtype = 'datetime' if isinstance(first, datetime.datetime) else 'str' if isinstance(first, str) else 'int'
    return override(WINDOW, **{'dimensions.snapshot': {'dtype': dtype, 'ordered': True}})


def coordinate_sources(coordinates):
    """Six coordinates of flat load, whatever the coordinates are."""
    return {
        **STATIC,
        'snapshot': pl.DataFrame({'snapshot': coordinates}),
        'load': pl.DataFrame({'snapshot': coordinates, 'value': [10.0] * 6}),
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
            runs = sps.solve_over(SOLVE_OVER_DISPATCH, _keyed_by_datetime(_in_unit(unit)), sps.EachLabel('scenario'))
            assert runs.keys == HOURS[:3], 'one slice per key, keyed by the instant'

        finer = _in_unit('ns', nanoseconds=1)
        with pytest.raises(sps.errors.DataError, match='finer than a microsecond'):
            sps.solve_over(WINDOW, coordinate_sources(finer), sps.EachWindow('snapshot', horizon=2, lookahead=0))
        with pytest.raises(sps.errors.DataError, match='finer than a microsecond'):
            sps.solve_over(SOLVE_OVER_DISPATCH, _keyed_by_datetime(finer), sps.EachLabel('scenario'))
        sources = {**coordinate_sources(_in_unit('ns')), 'load': pl.DataFrame({'snapshot': finer, 'value': [10.0] * 6})}
        with pytest.raises(sps.errors.DataError, match=r"parameter 'load' holds 'snapshot' label\(s\) finer than"):
            sps.solve_over(windowed(HOURS), sources, sps.EachWindow('snapshot', horizon=2, lookahead=0))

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
        slices, stitch = probe._slice(as_program(WINDOW), span_sources(12), 'snapshot_start')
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
        assert runs.primal('soc', per_window=True)['snapshot_start'].n_unique() == len(range(0, periods, horizon)), (
            'one slice per window start'
        )

    def test_the_lookahead_the_model_needs_is_one_number_whatever_the_horizons(self):
        """A shift by -1 reads one label ahead, so a lookahead of zero is refused and one is enough at any horizon."""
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
                {'each': 'window', 'dim': 'snapshot', 'horizon': 4, 'lookahead': 0, 'carry': {'soc_initial': 'soc'}},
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


def _typed_apart(in_load, in_cost):
    """Dispatch sources whose `load` and `cost` each carry one `draw`; a label given as a series keeps its type."""
    load = pl.DataFrame({'draw': [in_load] * 4, 'snapshot': range(4), 'value': [5.0, 6.0, 7.0, 8.0]})
    drawn = in_cost.extend_constant(in_cost[0], 1) if isinstance(in_cost, pl.Series) else [in_cost] * 2
    cost = pl.DataFrame({'draw': drawn, 'generator': SWEEP_GENERATORS, 'value': [1.0, 50.0]})
    return {**STATIC, 'snapshot': range(4), 'load': load, 'cost': cost}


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

        with pytest.raises(sps.errors.SpecsolveError, match=r"key_name='generator' is a dimension the spec declares"):
            sps.solve_over(SOLVE_OVER_DISPATCH, scenario_sources(), sps.EachLabel('scenario', key_name='generator'))

    def test_a_sweep_refuses_a_compiled_program_before_it_solves_a_slice(self, dispatch_yaml, dispatch_table_inputs):
        """A sweep refuses it in the same `as_program`, and before the first slice is taken."""
        sources = {**dispatch_table_inputs, 'load': load_by_scenario(['low', 'high'])}
        with pytest.raises(sps.errors.SpecsolveError, match='was compiled from'):
            sps.solve_over(sps.check(dispatch_yaml), sources, sps.EachLabel('scenario'), archive='never.zip')


def _window_with(constraint, **parameters):
    """`WINDOW` with one more constraint over `snapshot`, and any parameter it reads."""
    return override(
        WINDOW,
        parameters={**WINDOW['parameters'], **parameters},
        constraints={**WINDOW['constraints'], 'extra': constraint},
    )


class TestTheModelIsAskedBeforeItIsSliced:
    @pytest.mark.parametrize(
        'delay',
        [
            pytest.param(-3.0, id='one-number-for-every-generator'),
            pytest.param([-3, -1], id='a-sequence-in-label-order'),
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

    def test_a_number_stands_for_its_table_and_crosses_a_process_as_itself(self):
        """A source that is not a table cannot carry the axis, so it passes through as itself."""
        as_plain = {**span_sources(), 'soc_initial': 0.0}
        runs = sps.solve_over(WINDOW, as_plain, WINDOW_AXIS)
        tabled = sps.solve_over(WINDOW, span_sources(), WINDOW_AXIS)
        assert runs.records['objective'].to_list() == tabled.records['objective'].to_list()
        with ProcessPoolExecutor(2, mp_context=multiprocessing.get_context('spawn')) as pool:
            pooled = sps.solve_over(WINDOW, as_plain, WINDOW_AXIS, executor=pool)
        assert answer_of(pooled).equals(answer_of(runs)), 'the number crosses a process as itself'

    def test_a_labels_table_carrying_the_axis_is_cut_by_a_window_as_labels_and_refused_by_a_label_sweep(self):
        """A window cuts what the spec declares over its dimension; each label slice would be over other labels."""
        sources = {**span_sources(8), 'generator': pl.DataFrame({'generator': SWEEP_GENERATORS, 'snapshot': [0, 1]})}
        runs = sps.solve_over(WINDOW, sources, WINDOW_AXIS)
        assert runs.primal('p')['generator'].unique().sort().to_list() == sorted(SWEEP_GENERATORS), 'every window, both'

        by_period = pl.DataFrame({'generator': ['wind', 'gas', 'wind', 'gas'], 'period': [1, 1, 2, 2]})
        sources = {**scenario_sources(), 'generator': by_period}
        refusal = "the labels table of dimension 'generator' carries a 'period' column, and EachLabel('period')"
        with (
            mock.patch.object(sps.EachLabel, '_slice', side_effect=AssertionError('the axis cut the sources')),
            pytest.raises(sps.errors.DataError, match=re.escape(refusal)) as refused,
        ):
            sps.solve_over(SOLVE_OVER_DISPATCH, sources, sps.EachLabel('period'))
        assert 'in a parameter or a relation over' in str(refused.value), 'the message names the rewrite'


class Elsewhere(Inline):
    """An executor whose worker runs in another directory, as a cluster's worker does on another machine."""

    def __init__(self, directory):
        self.directory = directory

    def submit(self, fn, /, *args, **kwargs):
        with contextlib.chdir(self.directory):
            return super().submit(fn, *args, **kwargs)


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
            sps.solve_over(SOLVE_OVER_DISPATCH, scenario_sources(), sps.EachLabel('scenario'), executor=executor)
        assert len(parsed) == 1, f'the model was parsed {len(parsed)} times for three slices'

    @pytest.mark.parametrize('make_executor', [pytest.param(None, id='serial'), EXECUTORS[2]])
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
            SOLVE_OVER_DISPATCH, {**sources, 'p_max': table}, sps.EachLabel('scenario'), executor=Elsewhere(elsewhere)
        )
        assert shipped.keys == ['high', 'low', 'mid'], 'the table crosses as bytes and every slice solves'
