"""``solve_over(reuse=)``: which slices of an earlier archive are read back, and what the sweep that reads them holds."""

from __future__ import annotations

import json
import re
import shutil
import zoneinfo
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from datetime import datetime
from typing import TYPE_CHECKING

import polars as pl
import pytest
from mathspec import override

import specsolve as sps
from tests.helpers import answer_of, named_spec, process_pool, with_dimension
from tests.models import (
    CARRIED_AXIS,
    DISPATCH_SPEC,
    ROLLING_AXIS,
    SCENARIO_DISPATCH,
    SPENDING,
    STATIC,
    SWEEP_GENERATORS,
    WINDOW,
    scenario_sources,
    span_sources,
)

if TYPE_CHECKING:
    from collections.abc import Mapping

    from specsolve.types import Sweep

SCENARIO = sps.EachLabel('scenario')

#: [`WINDOW`][tests.models.WINDOW] with a price on the energy its store keeps, which leaves it one optimum: without
#: it a slice solved beside ones read back, and so started from elsewhere, may reach another than in a whole sweep.
PRICED = override(WINDOW, [{'objective': {'expression': 'sum(p * cost) + sum(soc) * 0.01'}}])

#: [`PRICED`][]'s snapshots three at a time, each window handing its state of charge to the next.
#: It sees one label ahead, so on `span_sources` the second window ends charged and the third ends empty.
CHAINED = sps.EachWindow('snapshot', horizon=3, lookahead=1, carry={'soc_initial': 'soc'})

#: One integer variable per draw, which leaves the duals undefined.
DRAWN = with_dimension(named_spec('archive_integer'), 'draw', 'load', dtype='int')


def _loads(**by_scenario: list[float]) -> dict[str, object]:
    """`scenario_sources` with the load of each scenario given, in the order they are given."""
    rows = [
        {'scenario': scenario, 'snapshot': t, 'value': value}
        for scenario, values in by_scenario.items()
        for t, value in enumerate(values)
    ]
    return {**scenario_sources(), 'scenario': [*by_scenario], 'load': pl.DataFrame(rows)}


LOW, MID, HIGH = ([5.0 * scale + t for t in range(4)] for scale in (1.0, 2.0, 3.0))

#: `scenario_sources` with one number of `high` changed.
HIGH_CHANGED = _loads(low=LOW, mid=MID, high=[*HIGH[:3], 40.0])


def _load_at(sources: dict[str, object], **changed: float) -> dict[str, object]:
    """*sources* with the load at each snapshot ``t<n>=`` names set to its value."""
    load = pl.col('value')
    for name, value in changed.items():
        load = pl.when(pl.col('snapshot') == int(name.removeprefix('t'))).then(value).otherwise(load)
    return {**sources, 'load': sources['load'].with_columns(load.alias('value'))}


def _solved(sweep: Sweep) -> list[object]:
    """The keys of the slices *sweep* solved, the others being read back."""
    return sweep.metrics.filter(pl.col('solves') > 0)[sweep.key_name].to_list()


def _drawn(**loads: float) -> Mapping[str, object]:
    """[`DRAWN`][]'s data, a load per draw ``d<n>=``."""
    draws = [int(name.removeprefix('d')) for name in loads]
    load = pl.DataFrame({'draw': draws, 't': [0] * len(draws), 'value': [*loads.values()]})
    return {'draw': draws, 't': [0], 'load': load}


class TestContract:
    class TestWhatIsSolvedAgain:
        @pytest.mark.parametrize(
            ('changed', 'solved'),
            [
                pytest.param(scenario_sources(), [], id='nothing'),
                pytest.param(HIGH_CHANGED, ['high'], id='one-number-of-one-scenario'),
                pytest.param(_loads(low=LOW, mid=MID, high=HIGH, peak=[9.0] * 4), ['peak'], id='a-new-label'),
                pytest.param(_loads(low=LOW, high=HIGH), [], id='a-label-gone'),
                pytest.param(_loads(high=HIGH, low=LOW, mid=MID), [], id='the-labels-in-another-order'),
                pytest.param({**scenario_sources(), 'cost': {'wind': 1, 'gas': 50}}, [], id='a-source-in-another-shape'),
                pytest.param(
                    {**scenario_sources(), 'cost': {'wind': 1, 'gas': 60}}, ['low', 'mid', 'high'],
                    id='a-source-every-slice-reads',
                ),
                pytest.param(
                    {**scenario_sources(), 'generator': SWEEP_GENERATORS[::-1]}, ['low', 'mid', 'high'],
                    id='the-order-of-another-dimension',
                ),
            ],
        )  # fmt: skip
        def test_a_slice_is_solved_again_only_where_its_data_changed(self, changed, solved, tmp_path) -> None:
            """The sweep has the answer of one solved from nothing, and solves only the slices whose data differ."""
            sps.solve_over(SCENARIO_DISPATCH, scenario_sources(), SCENARIO, archive=tmp_path / 'before')
            after = sps.solve_over(SCENARIO_DISPATCH, changed, SCENARIO, reuse=tmp_path / 'before')
            whole = sps.solve_over(SCENARIO_DISPATCH, changed, SCENARIO)
            assert _solved(after) == solved, 'only a slice whose data changed is solved'
            assert answer_of(after).equals(answer_of(whole)), 'the records are those of a sweep that solved them all'
            assert after.primal('p').equals(whole.primal('p'))
            assert after.dual('balance').equals(whole.dual('balance'))

        @pytest.mark.parametrize(
            ('changed', 'solved'),
            [
                pytest.param(_load_at(span_sources(12), t6=36.0), [4], id='in-one-window'),
                pytest.param(_load_at(span_sources(12), t5=9.0), [0, 4], id='in-the-lookahead-of-the-one-before'),
                pytest.param(span_sources(16), [8, 12], id='the-dimension-grows'),
            ],
        )
        def test_a_window_is_solved_again_where_a_label_it_sees_changed(self, changed, solved, tmp_path) -> None:
            """A window's data has its lookahead, so a change there solves it again too."""
            sps.solve_over(PRICED, span_sources(12), ROLLING_AXIS, archive=tmp_path / 'before')
            after = sps.solve_over(PRICED, changed, ROLLING_AXIS, reuse=tmp_path / 'before')
            whole = sps.solve_over(PRICED, changed, ROLLING_AXIS)
            assert _solved(after) == solved, 'every window that sees a changed label, and no other'
            assert after.primal('p').equals(whole.primal('p'))
            assert after.primal('p', per_window=True).equals(whole.primal('p', per_window=True)), 'lookahead included'

        @pytest.mark.parametrize(
            ('changed', 'solved'),
            [
                pytest.param(_load_at(span_sources(12), t7=46.0), [6], id='the-window-hands-on-the-same'),
                pytest.param(_load_at(span_sources(12), t4=5.0), [3, 6], id='the-window-hands-on-something-else'),
                pytest.param(span_sources(12) | {'soc_initial': 20.0}, [0, 3], id='the-seed'),
            ],
        )
        def test_a_carried_sweep_solves_the_next_slice_only_where_it_is_handed_something_else(
            self, changed, solved, tmp_path
        ) -> None:
            """What a slice carries is its data too, so a chain is solved again as far as the state differs."""
            sps.solve_over(PRICED, span_sources(12), CHAINED, archive=tmp_path / 'before')
            after = sps.solve_over(PRICED, changed, CHAINED, reuse=tmp_path / 'before')
            whole = sps.solve_over(PRICED, changed, CHAINED)
            assert _solved(after) == solved, (
                'a window whose load or first state differs, and none after the chain is back to the same state'
            )
            assert after.primal('soc')['value'].to_list() == pytest.approx(whole.primal('soc')['value'].to_list()), (
                'the state of charge is the one of a sweep that solved them all'
            )
            assert after.records['objective'].to_list() == pytest.approx(whole.records['objective'].to_list()), (
                'each window reaches the objective of a sweep that solved them all'
            )

        @pytest.mark.parametrize(
            ('before', 'after', 'solved'),
            [
                pytest.param({}, {'mip_rel_gap': 0.1}, 3, id='an-option-more'),
                pytest.param({'time_limit': 60.0}, {'time_limit': 90.0}, 3, id='another-value'),
                pytest.param({'time_limit': 60.0}, {'time_limit': 60.0}, 0, id='the-same'),
                pytest.param({'log_to_console': False}, {'log_to_console': True}, 0, id='a-value-no-record-keeps'),
            ],
        )
        def test_another_option_solves_every_slice_again(self, before, after, solved, tmp_path) -> None:
            """The record of a slice names the options it was solved with, and a slice of others is another answer."""
            given = (SCENARIO_DISPATCH, scenario_sources(), SCENARIO)
            sps.solve_over(*given, archive=tmp_path / 'before', solver_options=before)
            again = sps.solve_over(*given, reuse=tmp_path / 'before', solver_options=after)
            assert len(_solved(again)) == solved, 'every slice, or none'

        def test_another_solver_solves_every_slice_again(self, tmp_path) -> None:
            """A slice another solver answered may be at another of several optima."""
            pytest.importorskip('gurobipy')
            given = (SCENARIO_DISPATCH, scenario_sources(), SCENARIO)
            sps.solve_over(*given, archive=tmp_path / 'before', solver_name='gurobi')
            again = sps.solve_over(*given, reuse=tmp_path / 'before')
            assert _solved(again) == ['low', 'mid', 'high'], 'none of them is an answer HiGHS gave'

        def test_a_slice_without_a_solution_is_read_back_as_it_ended(self, tmp_path) -> None:
            """The same model ends the same way, so a slice that is infeasible is not tried again."""
            sources = _loads(low=LOW, mid=[1000.0] * 4)
            sps.solve_over(SCENARIO_DISPATCH, sources, SCENARIO, archive=tmp_path / 'before')
            after = sps.solve_over(SCENARIO_DISPATCH, sources, SCENARIO, reuse=tmp_path / 'before')
            assert _solved(after) == [], 'neither slice changed'
            assert after.records['termination_condition'].to_list() == ['optimal', 'infeasible'], 'each ended as it had'

        def test_a_slice_the_earlier_sweep_did_not_finish_is_solved(self, tmp_path) -> None:
            """An interrupted archive has the slices it finished, and those are read back."""
            sps.solve_over(SCENARIO_DISPATCH, scenario_sources(), SCENARIO, archive=tmp_path / 'before')
            (tmp_path / 'before' / 'answer' / 'record' / '000001.parquet').unlink()
            after = sps.solve_over(SCENARIO_DISPATCH, scenario_sources(), SCENARIO, reuse=tmp_path / 'before')
            assert _solved(after) == ['mid'], 'the one slice without a record'

    class TestTheSweepThatComesBack:
        @pytest.mark.parametrize(
            ('earlier', 'archive', 'pool'),
            [
                pytest.param('before', None, None, id='in-memory'),
                pytest.param('before.zip', None, None, id='in-memory-off-a-zip'),
                pytest.param('before', 'after', None, id='a-directory'),
                pytest.param('before.zip', 'after.zip', None, id='a-zip-off-a-zip'),
                pytest.param('before', None, lambda: ThreadPoolExecutor(2), id='in-memory-in-threads'),
                pytest.param('before', 'after', lambda: process_pool('spawn'), id='a-directory-in-processes'),
            ],
        )
        def test_it_is_whole_and_does_not_need_the_earlier_archive(self, pool, archive, earlier, tmp_path) -> None:
            """Every reader answers once the earlier archive is gone, however the sweep ran and wherever it is stored."""
            asked = {'outputs': {'activity', 'reduced_cost'}}
            before = sps.solve_over(
                SCENARIO_DISPATCH, scenario_sources(), SCENARIO, archive=tmp_path / earlier, **asked
            )
            out = {} if archive is None else {'archive': tmp_path / archive}
            executor = None if pool is None else pool()
            after = sps.solve_over(
                SCENARIO_DISPATCH, HIGH_CHANGED, SCENARIO, reuse=tmp_path / earlier, executor=executor, **out, **asked
            )
            if executor is not None:
                executor.shutdown()
            solved_at = dict(before.records.select('scenario', 'solved_at').rows())
            if earlier.endswith('.zip'):
                (tmp_path / earlier).unlink()
            else:
                shutil.rmtree(tmp_path / earlier)

            whole = sps.solve_over(SCENARIO_DISPATCH, HIGH_CHANGED, SCENARIO, **asked)
            for sweep in (after, *([sps.read_archive(tmp_path / archive)] if archive else [])):
                assert _solved(sweep) == ['high'], 'the one scenario that changed'
                assert answer_of(sweep).equals(answer_of(whole))
                for name, kind in (
                    ('p', 'primal'),
                    ('balance', 'dual'),
                    ('balance', 'activity'),
                    ('p', 'reduced_cost'),
                ):
                    assert sweep.scan(name, kind).collect().equals(whole.scan(name, kind).collect()), kind
                kept = dict(sweep.records.select('scenario', 'solved_at').rows())
                assert {key: kept[key] == solved_at[key] for key in kept} == {
                    'low': True,
                    'mid': True,
                    'high': False,
                }, 'a slice read back keeps the time it was solved at'

        def test_a_slice_read_back_took_no_solve_and_no_time(self, tmp_path) -> None:
            """The metrics are what this sweep took, so a slice read back has the size of its model and zero besides."""
            before = sps.solve_over(SCENARIO_DISPATCH, scenario_sources(), SCENARIO, archive=tmp_path / 'before')
            after = sps.solve_over(SCENARIO_DISPATCH, HIGH_CHANGED, SCENARIO, reuse=tmp_path / 'before')
            size = ['scenario', 'columns', 'rows', 'nonzeros']
            assert after.metrics.select(size).equals(before.metrics.select(size))
            took = after.metrics.drop(*size, 'slice_axis', 'slice').rows()
            assert set(took[0]) == set(took[1]) == {0}, 'no solve, no solver and no clock of the two read back'
            assert min(took[2][:2]) == 1, 'and the slice that is solved loads a solver, no slice before it having one'

        def test_a_sweep_that_reused_slices_is_reused_and_resumed_itself(self, tmp_path) -> None:
            """The archive of such a sweep is one like any other: the same call reads it back, and the next one reuses it."""
            sps.solve_over(SCENARIO_DISPATCH, scenario_sources(), SCENARIO, archive=tmp_path / 'one')
            call = {'archive': tmp_path / 'two', 'reuse': tmp_path / 'one'}
            two = sps.solve_over(SCENARIO_DISPATCH, HIGH_CHANGED, SCENARIO, **call)
            shutil.rmtree(tmp_path / 'two' / 'answer' / 'record')
            again = sps.solve_over(SCENARIO_DISPATCH, HIGH_CHANGED, SCENARIO, **call)
            three = sps.solve_over(SCENARIO_DISPATCH, HIGH_CHANGED, SCENARIO, reuse=tmp_path / 'two')
            assert _solved(two) == _solved(again) == ['high'], 'a resume reads the earlier slices back too'
            assert _solved(three) == [], 'and all of them are read back off the second archive'
            assert answer_of(three).equals(answer_of(two))

        def test_the_archive_in_use_is_named_by_the_refusal_of_changed_data(self, tmp_path) -> None:
            """A directory holds one sweep, so changed data is refused there with the keyword that reuses it."""
            sps.solve_over(SCENARIO_DISPATCH, scenario_sources(), SCENARIO, archive=tmp_path)
            for changed in (HIGH_CHANGED, _loads(low=LOW)):
                with pytest.raises(sps.errors.SpecsolveError, match='reuse= at this one reads back each slice'):
                    sps.solve_over(SCENARIO_DISPATCH, changed, SCENARIO, archive=tmp_path)

    class TestWhatIsRefused:
        @pytest.mark.parametrize(
            ('call', 'named'),
            [
                pytest.param(
                    {'spec': override(SPENDING, [{'objective': {'expression': 'sum(p * cost) * 2'}}])}, 'spec.yaml',
                    id='another-spec',
                ),
                pytest.param({'over': replace(CARRIED_AXIS, lookahead=1)}, 'axis.json', id='another-lookahead'),
                pytest.param({'over': ROLLING_AXIS}, 'axis.json', id='without-the-carry'),
                pytest.param({'outputs': {'activity'}}, "outputs (holding [], and this call asks for ['activity'])", id='another-output'),
            ],
        )  # fmt: skip
        def test_an_earlier_archive_of_another_sweep_is_refused(self, call, named, tmp_path) -> None:
            """A slice of another spec, axis or outputs is another answer, whatever its data, and nothing is written."""
            given = {'spec': SPENDING, 'sources': span_sources(12), 'over': CARRIED_AXIS}
            sps.solve_over(**given, archive=tmp_path / 'before')
            with pytest.raises(sps.errors.SpecsolveError, match=re.escape(named)):
                sps.solve_over(**given | call, archive=tmp_path / 'after', reuse=tmp_path / 'before')
            assert not (tmp_path / 'after').exists(), 'the refusal comes before the new archive is begun'

        def test_the_archive_of_one_solve_is_refused(self, tmp_path) -> None:
            """One solve has no slices."""
            sps.solve(SCENARIO_DISPATCH, scenario_sources(), archive=tmp_path / 'before').close()
            with pytest.raises(sps.errors.LayoutError, match='holds no sweep'):
                sps.solve_over(SCENARIO_DISPATCH, scenario_sources(), SCENARIO, reuse=tmp_path / 'before')


class TestRefusals:
    class TestWhatIsRefused:
        @pytest.mark.parametrize('stamped', ['format.json', 'answer/format.json'])
        def test_an_earlier_archive_in_another_layout_is_refused(self, stamped, tmp_path) -> None:
            """Neither the inputs nor the answer of another layout is compared or read."""
            sps.solve_over(SCENARIO_DISPATCH, scenario_sources(), SCENARIO, archive=tmp_path)
            (tmp_path / stamped).write_text(json.dumps({'layout': 99}))
            with pytest.raises(sps.errors.LayoutError, match='in layout 99'):
                sps.solve_over(SCENARIO_DISPATCH, scenario_sources(), SCENARIO, reuse=tmp_path)


class TestEdgeCases:
    class TestWhatIsSolvedAgain:
        def test_a_label_in_a_time_zone_is_the_one_its_archive_holds_in_utc(self, tmp_path) -> None:
            """An archive holds every datetime in UTC, so the sources given are compared as it would hold them."""
            paris = zoneinfo.ZoneInfo('Europe/Paris')
            days = [datetime(2025, 1, day, tzinfo=paris) for day in (1, 2)]
            spec = with_dimension(DISPATCH_SPEC, 'scenario', 'load', dtype='datetime')
            by_day = pl.DataFrame(
                {
                    'scenario': pl.Series([days[0]] * 4 + [days[1]] * 4, dtype=pl.Datetime('us', 'Europe/Paris')),
                    'snapshot': [*range(4)] * 2,
                    'value': LOW + MID,
                }
            )
            sources = {**STATIC, 'snapshot': range(4), 'scenario': by_day['scenario'].unique().sort(), 'load': by_day}
            sps.solve_over(spec, sources, SCENARIO, archive=tmp_path / 'before')
            after = sps.solve_over(spec, sources, SCENARIO, reuse=tmp_path / 'before')
            assert _solved(after) == [], 'the same instants, whichever zone each is written in'

        def test_a_carried_slice_whose_predecessor_is_gone_is_solved_again(self, tmp_path) -> None:
            """What the earlier slice was handed is unknown then, so it is not known to be the same."""
            sps.solve_over(PRICED, span_sources(12), CHAINED, archive=tmp_path / 'before')
            (tmp_path / 'before' / 'answer' / 'record' / '000001.parquet').unlink()
            after = sps.solve_over(PRICED, span_sources(12), CHAINED, reuse=tmp_path / 'before')
            assert _solved(after) == [3, 6], 'the window without a record, and the one after it'

        def test_the_first_slice_of_a_carry_takes_the_seed_it_is_given(self, tmp_path) -> None:
            """A window that was second started from a state, and as the first it starts from the seed."""
            sps.solve_over(PRICED, span_sources(9) | {'soc_initial': 20.0}, CHAINED, archive=tmp_path / 'before')
            later = {
                **span_sources(9), 'snapshot': range(3, 9),
                'load': span_sources(9)['load'].filter(pl.col('snapshot') >= 3),
            }  # fmt: skip
            state = sps.read_archive(tmp_path / 'before').primal('soc').filter(pl.col('snapshot') == 2)['value'][0]
            for seed, solved in ((state, []), (state + 5.0, [3, 6])):
                after = sps.solve_over(PRICED, later | {'soc_initial': seed}, CHAINED, reuse=tmp_path / 'before')
                assert _solved(after) == solved, f'from {seed}, where the earlier window started from {state}'

    class TestTheSweepThatComesBack:
        @pytest.mark.parametrize('archive', [None, 'after'], ids=['in-memory', 'a-directory'])
        @pytest.mark.parametrize('dtype', [pl.Int32, pl.UInt32], ids=str)
        def test_labels_an_archive_types_another_way_are_read_beside_those_solved_now(
            self, dtype, archive, tmp_path
        ) -> None:
            """An archive holds an unsigned label as a signed one, so the slices solved now are brought to its types."""
            snapshots = pl.Series('snapshot', range(4), dtype=dtype)
            typed = {'snapshot': snapshots}
            sps.solve_over(SCENARIO_DISPATCH, scenario_sources() | typed, SCENARIO, archive=tmp_path / 'before')
            out = {} if archive is None else {'archive': tmp_path / archive}
            after = sps.solve_over(SCENARIO_DISPATCH, HIGH_CHANGED | typed, SCENARIO, reuse=tmp_path / 'before', **out)
            whole = sps.solve_over(SCENARIO_DISPATCH, HIGH_CHANGED, SCENARIO)
            assert _solved(after) == ['high'], 'two slices off the archive, and one solved now'
            assert after.primal('p').equals(whole.primal('p'))

        def test_the_reason_a_table_is_absent_comes_with_the_slice(self, tmp_path) -> None:
            """A slice read back gives no reason of its own, so the earlier sweep's is kept."""
            sps.solve_over(DRAWN, _drawn(d1=5.5, d2=7.5), sps.EachLabel('draw'), archive=tmp_path / 'before')
            after = sps.solve_over(
                DRAWN, _drawn(d2=7.5), sps.EachLabel('draw'), archive=tmp_path / 'after', reuse=tmp_path / 'before'
            )
            for read in (after, sps.scan_archive(tmp_path / 'after')):
                with pytest.raises(sps.errors.SpecsolveError, match='duals are undefined for a mixed-integer model'):
                    read.dual('meet')
