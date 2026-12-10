"""The phases a solve is clocked in, the metrics row that carries them, and what each answer takes of them."""

from __future__ import annotations

import time
from typing import TYPE_CHECKING, get_args

import pytest

import specsolve as sps
from specsolve import _clock
from specsolve._answer.records import PHASES
from specsolve._clock import Phase

if TYPE_CHECKING:
    from pathlib import Path

    import polars as pl

    from specsolve.types import Metrics


def _clocks(metrics: Metrics) -> dict[str, float]:
    return {phase: getattr(metrics, f'{phase}_seconds') for phase in PHASES}


class TestThePhasesAddUpToTheCall:
    def test_the_phases_are_the_metrics_clocks_in_order_and_an_archive_reads_back_what_it_took(
        self, dispatch_yaml: Path, dispatch_table_inputs: dict[str, pl.DataFrame], tmp_path: Path
    ) -> None:
        """One clock per phase, from the spec as given to the archive on disk."""
        assert PHASES == ('load', 'tidy', 'attach', 'build', 'handoff', 'solve', 'readback', 'write', 'archive'), (
            'one clock per phase, in the order the phases run'
        )
        assert get_args(Phase) == PHASES, 'a phase no Metrics column carries would be dropped from every archive'
        result = sps.solve(dispatch_yaml, dispatch_table_inputs, archive=tmp_path / 'case')
        taken = sps.read_archive(tmp_path / 'case').metrics
        assert taken == result.metrics._replace(specsolve_run='case'), 'read_archive reads the row back, with its run'
        assert taken.phases['phase'].to_list() == list(PHASES), 'the table a report pastes: one row per phase, in order'
        assert taken.phases['seconds'].to_list() == list(_clocks(taken).values()), "a row's seconds are its column"

    def test_the_phases_tile_the_calls_and_two_answers_split_them(
        self,
        dispatch_yaml: Path,
        dispatch_table_inputs: dict[str, pl.DataFrame],
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Over a write, an update and a second solve every CPU second is in one phase, and each answer has its share."""
        monkeypatch.setattr(_clock, 'perf_counter', time.process_time)
        load = dispatch_table_inputs['load']
        started = time.process_time()
        with sps.build(dispatch_yaml, dispatch_table_inputs) as model:
            model.write(tmp_path / 'model.lp')
            first = model.solve().metrics
            model.update({'load': load.with_columns(value=load['value'] * 0.5)})
            second = model.solve(archive=tmp_path / 'case.zip').metrics
            wall = time.process_time() - started
            kept = _clocks(model.metrics())

        assert 0 <= wall - sum(kept.values()) < 0.001, f'the phases tile the call (#2230): {kept}, {wall}'
        assert all(spent > 0 for spent in kept.values()), f'this model entered every phase: {kept}'
        assert (first.solves, second.solves) == (1, 1), 'a row per answer, one solve each'
        assert first.load_seconds > 0, 'the first answer carries the load'
        assert second.load_seconds == 0, 'and the second does not carry it again'
        assert first.write_seconds > 0, 'a write before a solve is in that answer'
        assert second.write_seconds == 0, 'and in no later one'
        shared = {phase: _clocks(first)[phase] + _clocks(second)[phase] for phase in PHASES}
        assert {p: s for p, s in shared.items() if p != 'archive'} == pytest.approx(
            {p: s for p, s in kept.items() if p != 'archive'}
        ), 'every second outside the archive is in exactly one answer'
        assert shared['archive'] <= kept['archive'], 'the landing comes after the row, so only the model holds it'
        assert second == sps.read_archive(tmp_path / 'case.zip').metrics._replace(specsolve_run=None), (
            'the answer carries its archived row'
        )

    def test_a_pause_off_the_cpu_leaves_no_step_unclocked(
        self,
        dispatch_yaml: Path,
        dispatch_table_inputs: dict[str, pl.DataFrame],
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """A runner that takes the CPU away after the last lap, as #2227 found on CI, is no step the laps missed."""
        monkeypatch.setattr(_clock, 'perf_counter', time.process_time)
        real = _clock.Clock.next_run

        def paused(self: _clock.Clock) -> None:
            time.sleep(0.004)
            real(self)

        monkeypatch.setattr(_clock.Clock, 'next_run', paused)
        started = time.process_time()
        with sps.build(dispatch_yaml, dispatch_table_inputs) as model:
            model.solve(archive=tmp_path / 'case.zip')
            wall = time.process_time() - started
            kept = _clocks(model.metrics())
        assert 0 <= wall - sum(kept.values()) < 0.001, f'a pause four times the slack is in no phase: {kept}, {wall}'

    def test_time_between_calls_is_in_no_phase(
        self, dispatch_yaml: Path, dispatch_table_inputs: dict[str, pl.DataFrame]
    ) -> None:
        """Each call starts the clock, so a caller who waits between two calls is not billed for the wait."""
        with sps.build(dispatch_yaml, dispatch_table_inputs) as model:
            before = sum(_clocks(model.metrics()).values())
            time.sleep(0.1)
            started = time.perf_counter()
            model.update({'load': dispatch_table_inputs['load']})
            wall = time.perf_counter() - started
            grown = sum(_clocks(model.metrics()).values()) - before
        assert grown <= wall, f'the wait before the call is in a phase: {grown} past the call, {wall}'
