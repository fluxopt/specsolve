"""The phases a solve is clocked in add up to the call, and each step is clocked in the phase that names it.

[`Metrics`][specsolve._answer.records.Metrics] defines the phases. The model's own clocks are checked against the
process's CPU time over a whole call; the archived row, written before the archive lands, to at most what the model kept.
"""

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
from specsolve.types import Metrics, Result

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping
    from pathlib import Path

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


def _clocks(metrics: Metrics) -> dict[str, float]:
    return {phase: getattr(metrics, f'{phase}_seconds') for phase in PHASES}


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


#: Each step a solve into an archive takes: where it lives, its name there, the
#: phase it is clocked in, and whether it comes before the answer's row is taken.
STEPS = [
    pytest.param(_api, 'as_spec', 'load', True, id='the spec read'),
    pytest.param(_api, 'as_program', 'load', True, id='the program compiled'),
    pytest.param(_api, 'tidy_sources', 'tidy', True, id='the sources read'),
    pytest.param(_api, 'encoded', 'attach', True, id='the sources encoded'),
    pytest.param(attaching, 'check_assumptions', 'attach', True, id='the assumptions checked'),
    pytest.param(_api, 'attach', 'attach', True, id='the sources attached'),
    pytest.param(assembly, 'sparse_parameters', 'build', True, id='the sparse parameters counted'),
    pytest.param(assembly.Assembly, 'run', 'build', True, id='the entries assembled'),
    pytest.param(_api.Model, '_read_start', 'handoff', True, id='the start read'),
    pytest.param(readback, 'matched_start', 'handoff', True, id='the start matched'),
    pytest.param(_api.sinks, 'loaded', 'handoff', True, id='the solver loaded'),
    pytest.param(Solver, 'start_from_values', 'handoff', True, id='the start given to the solver'),
    pytest.param(Solver, 'run', 'solve', True, id='the solver run'),
    pytest.param(readback, 'result', 'readback', True, id='the vectors by coordinate'),
    pytest.param(_api.Model, '_with_record_fields', 'readback', True, id='the record filled'),
    pytest.param(Result, '_save', 'archive', True, id='the answer written'),
    pytest.param(_archive_layout, '_write_catalogs', 'archive', True, id='the catalog written'),
    pytest.param(_archive_layout, '_pack', 'archive', True, id='the zip packed'),
    pytest.param(_api, 'carried_sources', 'archive', False, id='the carried sources, after the archive lands'),
]


class TestThePhasesAddUpToTheCall:
    def test_the_phases_are_the_metrics_clocks_in_order_and_an_archive_reads_back_what_it_took(
        self, dispatch_yaml, dispatch_table_inputs, tmp_path
    ):
        """One clock per phase, from the spec as given to the archive on disk, and a lap takes no other phase."""
        assert PHASES == ('load', 'tidy', 'attach', 'build', 'handoff', 'solve', 'readback', 'write', 'archive'), (
            'one clock per phase, in the order the phases run'
        )
        assert get_args(Phase) == PHASES, 'a phase no Metrics column carries would be dropped from every archive'
        result = sps.solve(dispatch_yaml, dispatch_table_inputs, archive=tmp_path / 'case')
        taken = sps.read_archive(tmp_path / 'case').metrics
        assert taken == result.metrics._replace(specsolve_run='case'), 'read_archive reads the row back, with its run'
        assert taken.phases['phase'].to_list() == list(PHASES), 'the table a report pastes: one row per phase, in order'
        assert taken.phases['seconds'].to_list() == [getattr(taken, f'{phase}_seconds') for phase in PHASES], (
            "each row's seconds are its Metrics column"
        )

    @pytest.mark.parametrize('suffix', [pytest.param('.zip', id='a zip'), pytest.param('', id='a directory')])
    @pytest.mark.parametrize('with_assumption', [False, True], ids=['the build attaches', 'the assumptions attach'])
    def test_the_phases_add_up_to_a_build_solved_into_an_archive(
        self, dispatch_yaml, dispatch_table_inputs, tmp_path, monkeypatch, clock, suffix, with_assumption
    ):
        """Every second is in one phase, even where the runner takes the CPU away after the last lap, as #2227 found."""
        real = _clock.Clock.next_run

        def paused(self: _clock.Clock) -> None:
            time.sleep(4 * SLACK)
            real(self)

        monkeypatch.setattr(_clock.Clock, 'next_run', paused)
        spec = _with_assumption(dispatch_yaml) if with_assumption else dispatch_yaml
        out = tmp_path / f'case{suffix}'
        timed = _timed(_archived(spec, dispatch_table_inputs, out), out, clock)

        entered = {phase for phase, spent in timed.recorded.items() if spent > 0}
        assert entered == set(PHASES) - {'write'}, 'a solve into an archive enters every phase but writing a model file'
        timed.check()

    def test_the_phases_add_up_across_a_write_an_update_and_a_second_solve_and_each_answer_carries_its_share(
        self, dispatch_yaml, dispatch_table_inputs, tmp_path, clock
    ):
        """The model's clocks accumulate over its life; two answers split them, and every phase adds back up."""
        load = dispatch_table_inputs['load']
        out = tmp_path / 'case.zip'
        answers = []

        def call() -> sps.types.Model:
            model = sps.build(dispatch_yaml, dispatch_table_inputs)
            model.write(tmp_path / 'model.lp')
            answers.append(model.solve())
            model.update({'load': load.with_columns(value=load['value'] * 0.5)})
            answers.append(model.solve(archive=out))
            return model

        timed = _timed(call, out, clock)
        assert all(spent > 0 for spent in timed.kept.values()), f'this model entered every phase: {timed.kept}'
        entered = {phase for phase, spent in timed.recorded.items() if spent > 0}
        assert entered == set(PHASES) - {'load', 'write'}, (
            f"the second answer reads its update, its solve and its archive, and the load and the write are the first's: "
            f'{timed.recorded}'
        )
        timed.check()

        first, second = (answer.metrics for answer in answers)
        assert (first.solves, second.solves) == (1, 1), 'a row per answer, one solve each'
        assert first.load_seconds > 0, 'the first answer carries the load'
        assert second.load_seconds == 0, 'and the second does not carry it again'
        assert first.write_seconds > 0, 'a write before a solve is in that answer'
        assert second.write_seconds == 0, 'and in no later one'
        shared = {phase: _clocks(first)[phase] + _clocks(second)[phase] for phase in PHASES}
        assert {phase: shared[phase] for phase in PHASES if phase != 'archive'} == pytest.approx(
            {phase: timed.kept[phase] for phase in PHASES if phase != 'archive'}
        ), 'every second outside the archive is in exactly one answer'
        assert shared['archive'] <= timed.kept['archive'], 'the landing comes after the row, so only the model holds it'
        assert second == sps.read_archive(out).metrics._replace(specsolve_run=None), (
            'the answer handed back carries the row its archive recorded'
        )

    @pytest.mark.parametrize(
        'call',
        [
            pytest.param(lambda model, tmp_path, load: model.solve(archive=tmp_path / 'case.zip'), id='a solve'),
            pytest.param(lambda model, tmp_path, load: model.update({'load': load}), id='an update'),
            pytest.param(lambda model, tmp_path, load: model.write(tmp_path / 'model.lp'), id='a write'),
        ],
    )
    def test_time_between_calls_is_in_no_phase(self, dispatch_yaml, dispatch_table_inputs, tmp_path, call):
        """Each call starts the clock, so a caller who waits between two calls is not billed for the wait."""
        with sps.build(dispatch_yaml, dispatch_table_inputs) as model:
            before = _clocks(model.metrics())
            time.sleep(WAIT)
            started = time.perf_counter()
            call(model, tmp_path, dispatch_table_inputs['load'])
            wall = time.perf_counter() - started
            after = _clocks(model.metrics())
        grown = {phase: after[phase] - before[phase] for phase in PHASES}
        assert sum(grown.values()) <= wall, f'the wait before the call is in a phase: {grown} sum past the call, {wall}'


class TestEachStepIsClockedInThePhaseThatNamesIt:
    @pytest.mark.parametrize(('owner', 'name', 'phase', 'in_the_row'), STEPS)
    def test_a_slow_step_shows_in_its_own_phase(
        self, dispatch_yaml, dispatch_table_inputs, tmp_path, monkeypatch, clock, owner, name, phase, in_the_row
    ):
        """A step that takes longer is found in the phase that names it, in the answer's row unless it comes after."""
        earlier = sps.solve(dispatch_yaml, dispatch_table_inputs)
        start: sps.types.Start = {'primal': {'p': earlier.primal('p')}}
        monkeypatch.setattr(owner, name, _slowed(getattr(owner, name), clock))
        out = tmp_path / 'case.zip'
        timed = _timed(_archived(dispatch_yaml, dispatch_table_inputs, out, start=start), out, clock)

        assert timed.kept[phase] >= DELAY, f"the slowed step is in the model's {phase!r} clock: {timed.kept}"
        assert (timed.recorded[phase] >= DELAY) is in_the_row, f'and in the row only if before it: {timed.recorded}'
        others = {other: spent for other, spent in timed.kept.items() if other != phase}
        assert all(spent < DELAY for spent in others.values()), f'and in no other phase: {others}'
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
