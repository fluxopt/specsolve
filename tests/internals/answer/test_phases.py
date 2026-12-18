"""The phases a solve is clocked in, the metrics row that carries them, and what each answer takes of them."""

from __future__ import annotations

import time
from typing import TYPE_CHECKING, NamedTuple, get_args

import pytest
import yaml

import specsolve as sps
from specsolve import _api, _archive_layout, _clock
from specsolve._answer.records import PHASES
from specsolve._clock import Phase
from specsolve._engine import assembly, attaching, readback
from specsolve._sinks.solver import Solver
from specsolve.types import Result

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping
    from pathlib import Path

    import polars as pl

    from specsolve.types import Metrics


def _clocks(metrics: Metrics) -> dict[str, float]:
    return {phase: getattr(metrics, f'{phase}_seconds') for phase in PHASES}


#: What one slowed step adds to the clock: far above what any phase takes on a
#: busy runner, and no real time at all. A step no phase clocks loses all of it.
DELAY = 10.0

#: How long a caller waits between two calls, for real.
WAIT = 0.1


#: CPU time no phase holds. The laps tile each call, so what is left is the
#: return from one call and the entry into the next: 0.11 to 0.25 ms (#2230).
SLACK = 0.001


def _with_assumption(dispatch_yaml: Path) -> dict[str, object]:
    """The dispatch spec with an assumption, so the assumptions attach the sources and the engine does not."""
    spec = yaml.safe_load(dispatch_yaml.read_text())
    return {**spec, 'assumptions': {'capacity_is_not_negative': {'holds': 'p_max >= 0'}}}


class Timed(NamedTuple):
    """One call, timed from outside and from inside."""

    #: The CPU time of the call.
    wall: float
    #: Seconds per phase as the model kept them, the archive's landing included.
    kept: dict[str, float]
    #: Seconds per phase as the archive's metrics row recorded them.
    recorded: dict[str, float]

    def check(self) -> None:
        """The model's phases tile the call, and the row never holds more than the model kept."""
        kept = sum(self.kept.values())
        assert kept <= self.wall, f'no step is clocked twice: {self.kept} sum past the CPU time {self.wall}'
        assert self.wall - kept < SLACK, f'no step is left unclocked: {self.kept} sum short of {self.wall}'
        assert all(self.recorded[phase] <= self.kept[phase] for phase in PHASES), (
            f'the row is taken before the archive lands, so it holds no more than the model: {self.recorded}'
        )


class Clock:
    """``process_time`` plus what the slowed steps added, read by the engine and the test alike.

    A step slowed on this clock costs no real time, so a phase the runner
    slows for its own reasons cannot reach a slowed step's delay. A pause off
    the CPU adds nothing.
    """

    def __init__(self) -> None:
        self.added = 0.0

    def __call__(self) -> float:
        return time.process_time() + self.added


@pytest.fixture
def clock(monkeypatch: pytest.MonkeyPatch) -> Clock:
    """The clock the engine laps on for this test."""
    on = Clock()
    monkeypatch.setattr(_clock, 'perf_counter', on)
    return on


def _timed(call: Callable[[], sps.types.Model], out: Path, clock: Clock) -> Timed:
    """*call* timed from outside on *clock*, and the seconds per phase the model kept and the archive at *out* recorded.

    The model *call* returns is closed after the clock stops: releasing it
    comes after the archive is written, so no archive can record it.
    """
    started = clock()
    model = call()
    wall = clock() - started
    kept = model.metrics()
    model.close()
    return Timed(wall, _clocks(kept), _clocks(sps.read_archive(out).metrics))


def _archived(spec: object, sources: Mapping[str, object], out: Path, **solve: object) -> Callable[[], sps.types.Model]:
    """A build and a solve into the archive *out*."""

    def call() -> sps.types.Model:
        model = sps.build(spec, sources)
        model.solve(archive=out, **solve)
        return model

    return call


def _slowed(real: Callable[..., object], clock: Clock) -> Callable[..., object]:
    """*real*, [`DELAY`][] slower on *clock*."""

    def slow(*args: object, **kwargs: object) -> object:
        clock.added += DELAY
        return real(*args, **kwargs)

    return slow


#: Each step a solve into an archive takes: where it lives, its name there, and
#: the phase it is clocked in. A step reached through two names is slowed
#: under both.
STEPS = [
    pytest.param([(_api, 'as_spec')], 'load', id='the spec read'),
    pytest.param([(_api, 'as_program')], 'load', id='the program compiled'),
    pytest.param([(_api, 'tidy_sources')], 'tidy', id='the sources read'),
    pytest.param([(_api, 'encoded')], 'attach', id='the sources encoded'),
    pytest.param([(attaching, 'check_assumptions')], 'attach', id='the assumptions checked'),
    pytest.param([(_api, 'attach')], 'attach', id='the sources attached'),
    pytest.param([(assembly.Assembly, '__init__')], 'build', id='the sparse parameters counted'),
    pytest.param([(assembly.Assembly, 'run')], 'build', id='the entries assembled'),
    pytest.param([(_api, 'read_start')], 'handoff', id='the start read'),
    pytest.param([(readback, 'matched_start')], 'handoff', id='the start matched'),
    pytest.param([(_api.sinks, 'loaded')], 'handoff', id='the solver loaded'),
    pytest.param([(Solver, 'start')], 'handoff', id='the start given to the solver'),
    pytest.param([(Solver, 'run')], 'solve', id='the solver run'),
    pytest.param([(readback, 'result')], 'readback', id='the vectors by coordinate'),
    pytest.param([(_api.Model, '_with_record_fields')], 'readback', id='the record filled'),
    pytest.param([(Result, '_save')], 'archive', id='the answer written'),
    pytest.param([(_archive_layout, '_write_catalog')], 'archive', id='the catalog written'),
    pytest.param([(_archive_layout, '_pack')], 'archive', id='the zip packed'),
]


class TestContract:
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
            assert taken == result.metrics._replace(specsolve_run='case'), (
                'read_archive reads the row back, with its run'
            )
            assert taken.phases['phase'].to_list() == list(PHASES), (
                'the table a report pastes: one row per phase, in order'
            )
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

        @pytest.mark.parametrize('suffix', [pytest.param('.zip', id='a zip'), pytest.param('', id='a directory')])
        @pytest.mark.parametrize('with_assumption', [False, True], ids=['the build attaches', 'the assumptions attach'])
        def test_the_phases_add_up_to_a_build_solved_into_an_archive(
            self, dispatch_yaml, dispatch_table_inputs, tmp_path, clock, suffix, with_assumption
        ):
            """From the spec as given to the archive on disk, every second is in one phase."""
            spec = _with_assumption(dispatch_yaml) if with_assumption else dispatch_yaml
            out = tmp_path / f'case{suffix}'
            timed = _timed(_archived(spec, dispatch_table_inputs, out), out, clock)

            entered = {phase for phase, spent in timed.recorded.items() if spent > 0}
            assert entered == set(PHASES) - {'write'}, (
                'a solve into an archive enters every phase but writing a model file'
            )
            timed.check()

        def test_the_phases_add_up_across_a_write_an_update_and_a_second_solve(
            self, dispatch_yaml, dispatch_table_inputs, tmp_path, clock
        ):
            """The model's clocks accumulate over its life, and still account for all of it."""
            load = dispatch_table_inputs['load']
            halved = {'load': load.with_columns(value=load['value'] * 0.5)}
            out = tmp_path / 'case.zip'

            def call() -> sps.types.Model:
                model = sps.build(dispatch_yaml, dispatch_table_inputs)
                model.write(tmp_path / 'model.lp')
                model.solve()
                model.update(halved)
                model.solve(archive=out)
                return model

            timed = _timed(call, out, clock)

            assert all(spent > 0 for spent in timed.kept.values()), f'this model entered every phase: {timed.kept}'
            entered = {phase for phase, spent in timed.recorded.items() if spent > 0}
            assert entered == set(PHASES) - {'load', 'write'}, (
                f"the second answer reads its update, its solve and its archive, and the load and the write are the first's: "
                f'{timed.recorded}'
            )
            timed.check()

        def test_each_answer_carries_its_share_and_the_shares_add_up_to_the_model(
            self, dispatch_yaml, dispatch_table_inputs, tmp_path
        ):
            """Two answers of one model split its clocks between them, and every phase adds back up."""
            load = dispatch_table_inputs['load']
            with sps.build(dispatch_yaml, dispatch_table_inputs) as model:
                model.write(tmp_path / 'model.lp')
                first = model.solve()
                model.update({'load': load.with_columns(value=load['value'] * 0.5)})
                second = model.solve(archive=tmp_path / 'case.zip')
                kept = model.metrics()
            assert first.metrics is not None and second.metrics is not None, 'a solve hands back what it took'
            assert (first.metrics.solves, second.metrics.solves, kept.solves) == (1, 1, 2), (
                'a row per answer, one solve each'
            )
            assert first.metrics.load_seconds > 0, 'the first answer carries the load'
            assert second.metrics.load_seconds == 0, 'and the second does not carry it again'
            assert first.metrics.write_seconds > 0, 'a write before a solve is in that answer'
            assert second.metrics.write_seconds == 0, 'and in no later one'
            shared = {phase: _clocks(first.metrics)[phase] + _clocks(second.metrics)[phase] for phase in PHASES}
            whole = _clocks(kept)
            assert {phase: shared[phase] for phase in PHASES if phase != 'archive'} == pytest.approx(
                {phase: whole[phase] for phase in PHASES if phase != 'archive'}
            ), 'every second outside the archive is in exactly one answer'
            assert shared['archive'] <= whole['archive'], 'the landing comes after the row, so only the model holds it'
            assert second.metrics == sps.read_archive(tmp_path / 'case.zip').metrics._replace(specsolve_run=None), (
                'the answer handed back carries the row its archive recorded'
            )

        def test_the_model_keeps_the_archive_clock_its_row_recorded(
            self, dispatch_yaml, dispatch_table_inputs, tmp_path
        ):
            """The row adds the archive's time so far itself, so the model's own clocks are checked apart from it."""
            with sps.build(dispatch_yaml, dispatch_table_inputs) as model:
                model.solve(archive=tmp_path / 'case.zip')
                kept = model.metrics().archive_seconds
            recorded = sps.read_archive(tmp_path / 'case.zip').metrics.archive_seconds
            assert kept >= recorded > 0, (
                f'the model keeps the {recorded} s its archive row recorded, and the rest: {kept}'
            )

    class TestEachStepIsClockedInThePhaseThatNamesIt:
        @pytest.mark.parametrize(('steps', 'phase'), STEPS)
        def test_a_slow_step_shows_in_its_own_phase(
            self, dispatch_yaml, dispatch_table_inputs, tmp_path, monkeypatch, clock, steps, phase
        ):
            """A step that takes longer is found in the phase that names it, and the phases still add up."""
            earlier = sps.solve(dispatch_yaml, dispatch_table_inputs)
            start: sps.types.Start = {'primal': {'p': earlier.primal('p')}}
            for owner, name in steps:
                monkeypatch.setattr(owner, name, _slowed(getattr(owner, name), clock))
            out = tmp_path / 'case.zip'
            timed = _timed(_archived(dispatch_yaml, dispatch_table_inputs, out, start=start), out, clock)

            assert timed.recorded[phase] >= DELAY, f'the slowed step is recorded in {phase!r}: {timed.recorded}'
            others = {other: spent for other, spent in timed.kept.items() if other != phase}
            assert all(spent < DELAY for spent in others.values()), f'and in no other phase: {others}'
            timed.check()

        def test_a_slow_step_after_the_archive_lands_shows_in_the_models_archive_clock(
            self, dispatch_yaml, dispatch_table_inputs, tmp_path, monkeypatch, clock
        ):
            """The answer is handed the sources its archive carries after the archive lands, and that is the archive's too."""
            monkeypatch.setattr(_api, 'carried_sources', _slowed(_api.carried_sources, clock))
            out = tmp_path / 'case.zip'
            timed = _timed(_archived(dispatch_yaml, dispatch_table_inputs, out), out, clock)

            assert timed.kept['archive'] >= DELAY, f"the slowed step is in the model's archive clock: {timed.kept}"
            assert timed.recorded['archive'] < DELAY, f'and not in the row, written before it: {timed.recorded}'
            timed.check()

        def test_the_digest_a_held_solver_reads_at_an_update_is_in_the_handoff(
            self, dispatch_yaml, dispatch_table_inputs, tmp_path, monkeypatch, clock
        ):
            """An update makes the loaded solver read its model's digest before the build lets the tables go."""
            load = dispatch_table_inputs['load']
            halved = {'load': load.with_columns(value=load['value'] * 0.5)}
            out = tmp_path / 'case.zip'
            monkeypatch.setattr(Solver, 'structure', _slowed(Solver.structure, clock))

            def call() -> sps.types.Model:
                model = sps.build(dispatch_yaml, dispatch_table_inputs)
                model.solve()
                model.update(halved)
                model.solve(archive=out)
                return model

            timed = _timed(call, out, clock)

            assert timed.recorded['handoff'] >= DELAY, f'the slowed digest is clocked in the handoff: {timed.recorded}'
            others = {other: spent for other, spent in timed.kept.items() if other != 'handoff'}
            assert all(spent < DELAY for spent in others.values()), f'and in no other phase: {others}'
            timed.check()


class TestEdgeCases:
    class TestThePhasesAddUpToTheCall:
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
            assert 0 <= wall - sum(kept.values()) < 0.001, (
                f'a pause four times the slack is in no phase: {kept}, {wall}'
            )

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

        @pytest.mark.parametrize(
            'call',
            [
                pytest.param(lambda model, tmp_path, load: model.solve(archive=tmp_path / 'case.zip'), id='a solve'),
                pytest.param(lambda model, tmp_path, load: model.update({'load': load}), id='an update'),
                pytest.param(lambda model, tmp_path, load: model.write(tmp_path / 'model.lp'), id='a write'),
            ],
        )
        def test_time_before_a_solve_an_update_or_a_write_is_in_no_phase(
            self, dispatch_yaml, dispatch_table_inputs, tmp_path, call
        ):
            """Each call starts the clock, so a caller who waits between two calls is not billed for the wait."""
            with sps.build(dispatch_yaml, dispatch_table_inputs) as model:
                before = _clocks(model.metrics())
                time.sleep(WAIT)
                started = time.perf_counter()
                call(model, tmp_path, dispatch_table_inputs['load'])
                wall = time.perf_counter() - started
                after = _clocks(model.metrics())
            grown = {phase: after[phase] - before[phase] for phase in PHASES}
            assert sum(grown.values()) <= wall, (
                f'the wait before the call is in a phase: {grown} sum past the call, {wall}'
            )
