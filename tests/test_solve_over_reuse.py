"""``solve_over(reuse=)``: which slices of an earlier archive are copied, and what the sweep that reads them back holds."""

from __future__ import annotations

import contextlib
import json
import re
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
    PEER_SOURCES,
    PEERS,
    PEERS_WITHOUT_DATA,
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


def _solved(sweep: Sweep, before: Sweep) -> list[object]:
    """The keys of the slices *sweep* solved, the others having the time at which *before* solved them."""
    copied = pl.col('solved_at').is_in(before.records['solved_at'].implode())
    return sweep.records.filter(~copied)[sweep.key_name].to_list()


def _drawn(**loads: float) -> Mapping[str, object]:
    """[`DRAWN`][]'s data, a load per draw ``d<n>=``."""
    draws = [int(name.removeprefix('d')) for name in loads]
    load = pl.DataFrame({'draw': draws, 't': [0] * len(draws), 'value': [*loads.values()]})
    return {'draw': draws, 't': [0], 'load': load}


def _from_the_second_window() -> dict[str, object]:
    """`span_sources` without the first window of [`CHAINED`][], and the state it hands on as the seed."""
    sources = span_sources(12)
    return {**sources, 'snapshot': range(3, 12), 'load': sources['load'].filter(pl.col('snapshot') >= 3)}


def _peers(**need: float) -> dict[str, object]:
    """Data for [`PEERS_WITHOUT_DATA`][tests.models.PEERS_WITHOUT_DATA], a need per bus, with every bus in one zone."""
    return {
        **{name: PEER_SOURCES[name] for name in ('zone', 'link')},
        'bus': [*need],
        'bus.zone': pl.DataFrame({'bus': [*need], 'zone': 'n'}),
        'need': need,
    }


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
                pytest.param({**scenario_sources(), 'cost': {'wind': 1.0, 'gas': 50.0}}, [], id='a-source-in-another-shape'),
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
            """The sweep has the answer of one solved from nothing, and solves only the slices whose data differ (#2559)."""
            given = {'archive': tmp_path / 'after', 'reuse': tmp_path / 'before'}
            before = sps.solve_over(SCENARIO_DISPATCH, scenario_sources(), SCENARIO, archive=tmp_path / 'before')
            after = sps.solve_over(SCENARIO_DISPATCH, changed, SCENARIO, **given)
            whole = sps.solve_over(SCENARIO_DISPATCH, changed, SCENARIO)
            assert _solved(after, before) == solved, 'only a slice whose data changed is solved'
            assert answer_of(after).equals(answer_of(whole)), 'the records are those of a sweep that solved them all'
            assert after.primal('p').equals(whole.primal('p'))
            assert after.dual('balance').equals(whole.dual('balance'))

        @pytest.mark.parametrize(
            ('axis', 'changed', 'solved'),
            [
                pytest.param(ROLLING_AXIS, _load_at(span_sources(12), t6=36.0), [4], id='in-one-window'),
                pytest.param(ROLLING_AXIS, _load_at(span_sources(12), t5=9.0), [0, 4], id='in-the-lookahead-too'),
                pytest.param(ROLLING_AXIS, span_sources(16), [8, 12], id='the-dimension-grows'),
                pytest.param(CHAINED, _load_at(span_sources(12), t7=46.0), [6, 9], id='in-a-chain'),
                pytest.param(CHAINED, span_sources(12) | {'soc_initial': 20.0}, [0, 3, 6, 9], id='the-seed-of-a-chain'),
                pytest.param(CHAINED, _from_the_second_window(), [3, 6, 9], id='the-start-of-a-chain-gone'),
            ],
        )
        def test_a_window_is_solved_again_where_it_or_its_chain_changed(self, axis, changed, solved, tmp_path) -> None:
            """A window's data has its lookahead, and under a carry the windows before it (#2559)."""
            before = sps.solve_over(PRICED, span_sources(12), axis, archive=tmp_path / 'before')
            after = sps.solve_over(PRICED, changed, axis, archive=tmp_path / 'after', reuse=tmp_path / 'before')
            whole = sps.solve_over(PRICED, changed, axis)
            assert _solved(after, before) == solved, (
                'every window that sees a change, and in a chain every one after it'
            )
            assert after.records['objective'].to_list() == pytest.approx(whole.records['objective'].to_list()), (
                'each window reaches the objective of a sweep that solved them all'
            )
            assert after.primal('soc')['value'].to_list() == pytest.approx(whole.primal('soc')['value'].to_list()), (
                'the state of charge is the one of a sweep that solved them all'
            )

        @pytest.mark.parametrize(
            ('spec', 'sources', 'changed'),
            [
                pytest.param(
                    PEERS_WITHOUT_DATA, _peers(a=6.0, b=9.0, c=1.0), _peers(a=6.0, b=9.0, c=1.0, d=2.0),
                    id='another-label',
                ),
                pytest.param(
                    PEERS, PEER_SOURCES,
                    PEER_SOURCES | {'bus.zone': pl.DataFrame({'bus': ['a', 'b', 'c'], 'zone': ['n', 's', 's']})},
                    id='the-zone-of-another-label',
                ),
            ],
        )  # fmt: skip
        def test_every_slice_is_solved_again_where_what_an_alias_reads_changed(
            self, spec, sources, changed, tmp_path
        ) -> None:
            """An alias of the swept dimension has every label in each slice, so a change at one label reaches them all (#2559)."""
            axis = sps.EachLabel('bus')
            before = sps.solve_over(spec, sources, axis, archive=tmp_path / 'before')
            after = sps.solve_over(spec, changed, axis, archive=tmp_path / 'after', reuse=tmp_path / 'before')
            whole = sps.solve_over(spec, changed, axis)
            assert after.records['objective'].to_list() == pytest.approx(whole.records['objective'].to_list()), (
                'each bus reaches the objective of a sweep that solved them all'
            )
            assert _solved(after, before) == whole.records['bus'].to_list()

        def test_a_slice_is_copied_as_it_ended_and_one_not_finished_is_solved(self, tmp_path) -> None:
            """A resume reads back an infeasible slice, and solves one that has no record (#2559)."""
            sources = _loads(low=LOW, mid=[1000.0] * 4, high=HIGH)
            before = sps.solve_over(SCENARIO_DISPATCH, sources, SCENARIO, archive=tmp_path / 'before')
            (tmp_path / 'before' / 'answer' / 'record' / '000002.parquet').unlink()
            after = sps.solve_over(
                SCENARIO_DISPATCH, sources, SCENARIO, archive=tmp_path / 'after', reuse=tmp_path / 'before'
            )
            assert _solved(after, before) == ['high'], 'the one slice without a record'
            assert after.records['termination_condition'].to_list() == ['optimal', 'infeasible', 'optimal'], (
                'the infeasible slice is not tried again'
            )

    class TestTheSweepThatComesBack:
        @pytest.mark.parametrize(
            ('earlier', 'archive', 'pool'),
            [
                pytest.param('before', 'after', None, id='a-directory'),
                pytest.param('before.zip', 'after.zip', None, id='a-zip-off-a-zip'),
                pytest.param('before', 'after', lambda: process_pool('spawn'), id='a-directory-in-processes'),
            ],
        )
        def test_it_is_whole_and_does_not_need_the_earlier_archive(self, pool, archive, earlier, tmp_path) -> None:
            """Every reader answers once the earlier archive is gone, however the sweep ran and wherever it is stored (#2559)."""
            asked = {'outputs': {'activity', 'reduced_cost'}}
            before = sps.solve_over(
                SCENARIO_DISPATCH, scenario_sources(), SCENARIO, archive=tmp_path / earlier, **asked
            )
            with contextlib.nullcontext() if pool is None else pool() as executor:
                after = sps.solve_over(
                    SCENARIO_DISPATCH, HIGH_CHANGED, SCENARIO, archive=tmp_path / archive, reuse=tmp_path / earlier,
                    executor=executor, **asked,
                )  # fmt: skip
            (tmp_path / earlier).rename(tmp_path / 'gone')

            whole = sps.solve_over(SCENARIO_DISPATCH, HIGH_CHANGED, SCENARIO, **asked)
            read_as = (('p', 'primal'), ('balance', 'dual'), ('balance', 'activity'), ('p', 'reduced_cost'))
            for sweep in (after, sps.read_archive(tmp_path / archive)):
                assert _solved(sweep, before) == ['high'], 'the one scenario that changed'
                assert answer_of(sweep).equals(answer_of(whole))
                for name, kind in read_as:
                    assert sweep.scan(name, kind).collect().equals(whole.scan(name, kind).collect()), kind

        def test_its_archive_is_resumed_and_reused_as_any_other(self, tmp_path) -> None:
            """The same call at an archive that has a slice resumes it, and copies nothing over what it has (#2559)."""
            sps.solve_over(SCENARIO_DISPATCH, scenario_sources(), SCENARIO, archive=tmp_path / 'one')
            two = sps.solve_over(SCENARIO_DISPATCH, scenario_sources(), SCENARIO, archive=tmp_path / 'two')
            (tmp_path / 'two' / 'answer' / 'record' / '000001.parquet').unlink()
            given = (SCENARIO_DISPATCH, scenario_sources(), SCENARIO)
            again = sps.solve_over(*given, archive=tmp_path / 'two', reuse=tmp_path / 'one')
            three = sps.solve_over(*given, archive=tmp_path / 'three', reuse=tmp_path / 'two')
            assert _solved(again, two) == ['mid'], 'the slice it had not finished is solved, rather than copied'
            assert _solved(three, again) == [], 'every slice is copied off the archive that was resumed'

        def test_a_slice_of_another_solver_option_is_named_by_a_warning(self, tmp_path) -> None:
            """It is read back, as a resume reads one (#2559)."""
            given = (SCENARIO_DISPATCH, scenario_sources(), SCENARIO)
            before = sps.solve_over(*given, archive=tmp_path / 'before', solver_options={'time_limit': 60.0})
            with pytest.warns(sps.errors.SpecsolveWarning, match=r'time_limit=60.0(.|\n)*pass no reuse='):
                after = sps.solve_over(*given, archive=tmp_path / 'after', reuse=tmp_path / 'before')
            assert _solved(after, before) == [], 'no slice changed'


class TestRefusals:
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
            """A slice of another spec, axis or outputs is another answer, whatever its data, and nothing is written (#2559)."""
            given = {'spec': SPENDING, 'sources': span_sources(12), 'over': CARRIED_AXIS}
            sps.solve_over(**given, archive=tmp_path / 'before')
            with pytest.raises(sps.errors.SpecsolveError, match=re.escape(named)):
                sps.solve_over(**given | call, archive=tmp_path / 'after', reuse=tmp_path / 'before')
            assert not (tmp_path / 'after').exists(), 'the refusal comes before the new archive is begun'

        def test_the_archive_of_one_solve_is_refused(self, tmp_path) -> None:
            """One solve has no axis, so it has no slices (#2559)."""
            sps.solve(SCENARIO_DISPATCH, scenario_sources(), archive=tmp_path / 'one').close()
            given = {'archive': tmp_path / 'after', 'reuse': tmp_path / 'one'}
            with pytest.raises(sps.errors.SpecsolveError, match=re.escape('axis.json (holding None')):
                sps.solve_over(SCENARIO_DISPATCH, scenario_sources(), SCENARIO, **given)

        @pytest.mark.parametrize('stamped', ['format.json', 'answer/format.json'])
        def test_an_earlier_archive_in_another_layout_is_refused(self, stamped, tmp_path) -> None:
            """Neither the inputs nor the answer of another layout is compared or read (#2559)."""
            sps.solve_over(SCENARIO_DISPATCH, scenario_sources(), SCENARIO, archive=tmp_path / 'before')
            (tmp_path / 'before' / stamped).write_text(json.dumps({'layout': 99}))
            given = {'archive': tmp_path / 'after', 'reuse': tmp_path / 'before'}
            with pytest.raises(sps.errors.LayoutError, match='in layout 99'):
                sps.solve_over(SCENARIO_DISPATCH, scenario_sources(), SCENARIO, **given)

        def test_a_sweep_without_an_archive_is_refused(self, tmp_path) -> None:
            """The slices are copied into the archive of the new sweep (#2559)."""
            with pytest.raises(sps.errors.SpecsolveError, match='pass archive='):
                sps.solve_over(SCENARIO_DISPATCH, scenario_sources(), SCENARIO, reuse=tmp_path)

        @pytest.mark.parametrize('changed', [HIGH_CHANGED, _loads(low=LOW)], ids=['a-number', 'the-labels'])
        def test_changed_data_at_the_same_archive_is_refused_by_naming_reuse(self, changed, tmp_path) -> None:
            """A directory holds one sweep, so the refusal gives the keyword that takes its slices to another (#2559)."""
            sps.solve_over(SCENARIO_DISPATCH, scenario_sources(), SCENARIO, archive=tmp_path)
            with pytest.raises(sps.errors.SpecsolveError, match='pass this one as reuse='):
                sps.solve_over(SCENARIO_DISPATCH, changed, SCENARIO, archive=tmp_path)


class TestEdgeCases:
    class TestWhatIsSolvedAgain:
        @pytest.mark.parametrize(
            ('zone', 'count'), [pytest.param('Europe/Paris', 0, id='the-same'), pytest.param('UTC', 2, id='another')]
        )
        def test_a_label_in_a_time_zone_is_compared_as_it_is_written(self, zone, count, tmp_path) -> None:
            """The files of a slice name its key as text, so the same instants in another zone are other labels (#2559)."""
            spec = with_dimension(DISPATCH_SPEC, 'scenario', 'load', dtype='datetime')
            days = pl.Series([datetime(2025, 1, 1), datetime(2025, 1, 2)]).dt.replace_time_zone('Europe/Paris')

            def sources(zone: str) -> dict[str, object]:
                label = days.dt.convert_time_zone(zone).alias('scenario')
                load = pl.DataFrame({'snapshot': range(4), 'value': LOW})
                return {
                    **STATIC,
                    'snapshot': range(4),
                    'scenario': label,
                    'load': label.to_frame().join(load, how='cross'),
                }

            before = sps.solve_over(spec, sources('Europe/Paris'), SCENARIO, archive=tmp_path / 'before')
            given = {'archive': tmp_path / 'after', 'reuse': tmp_path / 'before'}
            after = sps.solve_over(spec, sources(zone), SCENARIO, **given)
            assert len(_solved(after, before)) == count, 'none in the zone of the earlier sweep, and both in another'

    class TestTheSweepThatComesBack:
        @pytest.mark.parametrize(
            ('dtype', 'solved'),
            [
                pytest.param(pl.UInt32, ['high'], id='one-an-archive-writes-the-same'),
                pytest.param(pl.Int32, ['low', 'mid', 'high'], id='one-it-writes-as-another'),
            ],
        )
        def test_labels_of_another_integer_type_are_read_beside_those_solved_now(self, dtype, solved, tmp_path) -> None:
            """A copied slice and a solved one are read as one table, so a slice of another type is solved again (#2559)."""
            typed = {'snapshot': pl.Series('snapshot', range(4), dtype=dtype)}
            before = sps.solve_over(
                SCENARIO_DISPATCH, scenario_sources() | typed, SCENARIO, archive=tmp_path / 'before'
            )
            given = {'archive': tmp_path / 'after', 'reuse': tmp_path / 'before'}
            after = sps.solve_over(SCENARIO_DISPATCH, HIGH_CHANGED, SCENARIO, **given)
            whole = sps.solve_over(SCENARIO_DISPATCH, HIGH_CHANGED, SCENARIO)
            assert _solved(after, before) == solved, 'a slice is copied only in the types this sweep writes'
            assert after.primal('p').equals(whole.primal('p'))

        def test_the_reason_a_table_is_absent_comes_with_the_slice(self, tmp_path) -> None:
            """A slice read back gives no reason of its own, so the earlier sweep's is copied (#2559)."""
            sps.solve_over(DRAWN, _drawn(d1=5.5, d2=7.5), sps.EachLabel('draw'), archive=tmp_path / 'before')
            after = sps.solve_over(
                DRAWN, _drawn(d2=7.5), sps.EachLabel('draw'), archive=tmp_path / 'after', reuse=tmp_path / 'before'
            )
            with pytest.raises(sps.errors.SpecsolveError, match='duals are undefined for a mixed-integer model'):
                after.dual('meet')
