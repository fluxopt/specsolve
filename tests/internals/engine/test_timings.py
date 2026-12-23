"""Every lap of a model's life, one row each, in `Model.timings`."""

from __future__ import annotations

import importlib
import time

import polars as pl
import pytest
from mathspec import override

import specsolve as sps
from specsolve import _clock, _encoding, _sources
from specsolve._answer.records import PHASES
from specsolve._engine import assembly, attaching, readback
from specsolve._sinks import highs
from specsolve._sinks.highs import Highs
from specsolve.types import Model
from tests.helpers import named_spec
from tests.models import INFEASIBLE, TIMINGS_GROUPED

#: The solver lifecycle module, which ``specsolve._sinks.solver``, the function, shadows as an attribute.
solver = importlib.import_module('specsolve._sinks.solver')

TIMINGS_SPEC = named_spec('timings')

TIMINGS_DATA = {'t': [0, 1, 2], 'load': pl.DataFrame({'t': [0, 1, 2], 'value': [5.0, 4.0, 6.0]})}

TIMINGS_GROWN = {'t': [0, 1, 2, 3], 'load': pl.DataFrame({'t': [0, 1, 2, 3], 'value': [5.0, 4.0, 6.0, 1.0]})}

TIMINGS_BUILD = [
    ('variables', 'p'),
    ('variables', 'q'),
    ('constraints', 'balance'),
    ('constraints', 'cap'),
    ('objective', None),
    ('matrix', None),
    ('sink_tables', None),
]

TIMINGS_GROUPED_DATA = {
    'bus': ['north', 'south'],
    'generator': ['g1', 'g2'],
    'generator.bus': pl.DataFrame({'generator': ['g1', 'g2'], 'bus': ['north', 'south']}),
    'p_max': pl.DataFrame({'generator': ['g1', 'g2'], 'value': [10.0, 10.0]}),
    'load': pl.DataFrame({'bus': ['north', 'south'], 'value': [4.0, 6.0]}),
}
NUMBERS = {'load': pl.DataFrame({'t': [0, 1, 2], 'value': [7.0, 2.0, 3.0]})}

#: What a numbers-only update logs in the build: the splice, the one entry the numbers feed, then the sink tables.
SPLICED = [('splice', None), ('constraints', 'balance'), ('sink_tables', None)]


def _by_phase(laps: pl.DataFrame) -> dict[str, float]:
    """*laps* summed by phase, every phase present, in the order the phases run."""
    summed = dict(laps.group_by('phase').agg(pl.col('seconds').sum()).iter_rows())
    return {phase: summed.get(phase, 0.0) for phase in PHASES}


def _clocks(metrics: sps.types.Metrics) -> dict[str, float]:
    return {phase: getattr(metrics, f'{phase}_seconds') for phase in PHASES}


def _steps(model: sps.types.Model, phase: str) -> list[tuple[str, str | None]]:
    return model.timings().filter(phase=phase).select('step', 'entry').rows()


def _slowed_clocks(monkeypatch: pytest.MonkeyPatch) -> list[float]:
    """Seconds added to the clock and to the solver's proxy alike; the test adds to the one number this returns."""
    added = [0.0]
    monkeypatch.setattr(_clock, 'perf_counter', lambda: time.perf_counter() + added[0])
    monkeypatch.setattr(solver, 'perf_counter', lambda: time.perf_counter() + added[0])
    return added


def _slow_highs(added: list[float], method: str) -> type:
    """``highspy.Highs`` with ten seconds added to each call of *method*."""
    import highspy

    real = highspy.Highs

    def slow(self, *args, **kwargs):
        added[0] += 10.0
        return getattr(real, method)(self, *args, **kwargs)

    return type('SlowHighs', (real,), {method: slow})


def _slow_vector(added: list[float]) -> type:
    """``highspy.Highs`` with ten seconds added to each read of its solution's ``col_value``."""
    import highspy

    class Slow:
        def __init__(self, solution):
            self._solution = solution

        def __getattr__(self, name):
            if name == 'col_value':
                added[0] += 10.0
            return getattr(self._solution, name)

    real = highspy.Highs
    return type('SlowHighs', (real,), {'getSolution': lambda self: Slow(real.getSolution(self))})


class TestContract:
    class TestTheLapsOfABuildAndItsRuns:
        @pytest.mark.parametrize(
            'objective', [pytest.param(True, id='with-an-objective'), pytest.param(False, id='with-no-objective')]
        )
        def test_a_build_logs_each_entry_and_its_stacking_in_build_order(self, objective: bool) -> None:
            """Each entry, then the two stacking steps; nothing for an objective the spec does not declare."""
            spec = TIMINGS_SPEC if objective else override(TIMINGS_SPEC, [{'objective': None}])
            with sps.build(spec, TIMINGS_DATA) as model:
                build = model.timings().filter(phase='build')
            expected = [row for row in TIMINGS_BUILD if objective or row[0] != 'objective']
            assert build.select('step', 'entry').rows() == expected, (
                'every step once, in the order the build takes them'
            )
            assert build.get_column('seconds').min() > 0, 'every step took some time'

        def test_each_run_is_the_laps_between_two_results_and_the_whole_log_is_the_metrics(self) -> None:
            """A push and a reload: each run sums to its result's row, and the whole log to the metrics, to the last bits."""
            with sps.build(TIMINGS_SPEC, TIMINGS_DATA) as model:
                results = [model.solve()]
                model.update(NUMBERS)
                pending = model.timings().filter(run=1)
                results.append(model.solve())
                model.update(TIMINGS_GROWN)
                model.update(TIMINGS_DATA)
                model.update(TIMINGS_GROWN)
                results.append(model.solve())
                timings, metrics = model.timings(), model.metrics()

            assert set(pending.get_column('phase')) >= {'tidy', 'attach', 'build'}, 'an update opens the next run'
            assert pending.filter(phase='build').select('step', 'entry').rows() == SPLICED, (
                'balance again, and no matrix'
            )
            assert timings.get_column('run').unique().sort().to_list() == [0, 1, 2], 'one run per result handed back'
            for run, result in enumerate(results):
                assert _by_phase(timings.filter(run=run)) == pytest.approx(_clocks(result.metrics), rel=1e-12), (
                    f'run {run}'
                )
            assert _by_phase(timings) == pytest.approx(_clocks(metrics), rel=1e-12), 'the metrics are the log summed'
            assert timings.filter(run=2, phase='build', step='matrix').height == 3, 'three builds, every one logged'
            assert timings.filter(step='solver_instance').height == metrics.solver_instances == 2, 'the load and reload'
            solve = timings.filter(phase='solve')
            assert solve.filter(pl.col('step').is_null()).height == 3, 'one lap per solve'
            assert set(solve.get_column('step').to_list()) == {None, 'solver'}, (
                'its library time in rows after it, and no other step'
            )

        def test_an_archive_landing_is_in_its_run_and_not_in_the_result(self, tmp_path):
            """The result's row is written into the archive, so it is frozen before the archive lands; its run is not."""
            with sps.build(TIMINGS_SPEC, TIMINGS_DATA) as model:
                result = model.solve(archive=tmp_path / 'one.zip')
                run = _by_phase(model.timings().filter(run=0))
                whole = _clocks(model.metrics())
            assert run['archive'] > result.metrics.archive_seconds, 'the landing comes after the row it carries'
            assert run == pytest.approx(whole, rel=1e-12), (
                'and the run, with its landing, is the whole life of a model solved once'
            )
            others = {k: v for k, v in _clocks(result.metrics).items() if k != 'archive'}
            assert {k: v for k, v in run.items() if k != 'archive'} == pytest.approx(others, rel=1e-12), (
                'every other phase is the result'
            )

        def test_a_slow_entry_shows_in_its_own_row(self, monkeypatch):
            """Ten seconds added to one constraint's build land in that constraint's row and in no other."""
            added = [0.0]
            monkeypatch.setattr(_clock, 'perf_counter', lambda: time.perf_counter() + added[0])
            real = assembly.Assembly._build_constraint

            def slow(self, name, c):
                if name == 'cap':
                    added[0] += 10.0
                return real(self, name, c)

            monkeypatch.setattr(assembly.Assembly, '_build_constraint', slow)
            with sps.build(TIMINGS_SPEC, TIMINGS_DATA) as model:
                took = dict(
                    model.timings().filter(phase='build').select(pl.coalesce('entry', 'step'), 'seconds').iter_rows()
                )
            assert took['cap'] >= 10.0, 'the slowed constraint carries its delay'
            assert max(s for entry, s in took.items() if entry != 'cap') < 10.0, 'and no other entry does'

        def test_a_slow_entry_read_again_shows_in_its_own_row(self, monkeypatch):
            """Ten seconds added to `balance`'s constant, read again on the old indices, land in its row alone."""
            with sps.build(TIMINGS_SPEC, TIMINGS_DATA) as model:
                added = [0.0]
                monkeypatch.setattr(_clock, 'perf_counter', lambda: time.perf_counter() + added[0])
                real = assembly.Assembly._constant_and_coefficients

                def slow(self, name, *args):
                    if name == 'balance':
                        added[0] += 10.0
                    return real(self, name, *args)

                monkeypatch.setattr(assembly.Assembly, '_constant_and_coefficients', slow)
                model.update(NUMBERS)
                took = model.timings().filter(phase='build', run=0).tail(3)
            rows = dict(took.select(pl.coalesce('entry', 'step'), 'seconds').iter_rows())
            assert rows['balance'] >= 10.0, 'the slowed constraint carries its delay'
            assert max(s for entry, s in rows.items() if entry != 'balance') < 10.0, (
                'and neither the splice nor the sink tables do'
            )

        def test_a_coefficient_read_again_lands_in_its_constraint_row(self, monkeypatch):
            """Ten seconds added to re-reading `balance`'s coefficients land in its row, not in a `matrix` row of their own."""
            spec = override(
                TIMINGS_SPEC,
                [
                    {
                        'parameters': {'eff': {'dims': ['t']}},
                        'constraints': {'balance': {'expression': 'eff * p + q == load'}},
                    }
                ],
            )
            eff = pl.DataFrame({'t': [0, 1, 2], 'value': [1.0, 0.9, 0.8]})
            with sps.build(spec, TIMINGS_DATA | {'eff': eff}) as model:
                added = [0.0]
                monkeypatch.setattr(_clock, 'perf_counter', lambda: time.perf_counter() + added[0])
                real = assembly.Assembly._linear_query

                def slow(self, *args, **kwargs):
                    added[0] += 10.0
                    return real(self, *args, **kwargs)

                monkeypatch.setattr(assembly.Assembly, '_linear_query', slow)
                model.update({'eff': eff.with_columns(pl.col('value') * 0.5)})
                took = model.timings().filter(phase='build', run=0).tail(3)
            assert took.select('step', 'entry').rows() == [
                ('splice', None),
                ('constraints', 'balance'),
                ('sink_tables', None),
            ], 'the coefficients are read again within the one constraint they scale'
            rows = dict(took.select(pl.coalesce('entry', 'step'), 'seconds').iter_rows())
            assert rows['balance'] >= 10.0, 'the slowed coefficients carry their delay in their constraint row'

        @pytest.mark.parametrize(
            ('module', 'slowed', 'row'),
            [
                pytest.param('assembly', '_row_starts', 'matrix', id='matrix'),
                pytest.param('assembly', '_stack', 'sink_tables', id='sink-tables-stacking-the-columns'),
                pytest.param('assembly', 'BuiltModel', 'sink_tables', id='sink-tables-making-the-built-model'),
            ],
        )
        def test_a_slow_step_outside_any_entry_shows_in_its_model_row(self, monkeypatch, module, slowed, row):
            """What the build does around its entries is timed too: ten seconds added to a step land in its row."""
            owner = {'assembly': assembly}[module]
            added = [0.0]
            monkeypatch.setattr(_clock, 'perf_counter', lambda: time.perf_counter() + added[0])
            real = getattr(owner, slowed)

            def slow(*args, **kwargs):
                if slowed != '_stack' or args[1] == 'cols':
                    added[0] += 10.0
                return real(*args, **kwargs)

            monkeypatch.setattr(owner, slowed, slow)
            with sps.build(TIMINGS_SPEC, TIMINGS_DATA) as model:
                took = dict(
                    model.timings().filter(phase='build').select(pl.coalesce('entry', 'step'), 'seconds').iter_rows()
                )
            assert took[row] >= 10.0, f'the slowed step lands in the {row} row'
            assert max(s for entry, s in took.items() if entry != row) < 10.0, 'and in no other row'

    class TestTheStepsOfEachPhase:
        @pytest.mark.parametrize(
            ('update', 'expected'),
            [
                pytest.param(None, ['match', 'capability', 'solver_instance', 'solver', 'start'], id='a-first-load'),
                pytest.param(
                    NUMBERS, ['digest', 'match', 'capability', 'push', 'solver', 'start'], id='new-numbers-pushed'
                ),
                pytest.param(
                    TIMINGS_GROWN,
                    ['digest', 'match', 'capability', 'solver_instance', 'solver', 'start'],
                    id='a-reload',
                ),
            ],
        )
        def test_a_handoff_logs_the_same_steps_on_every_solver(
            self, solver_name: str, update: dict | None, expected: list[str]
        ) -> None:
            """A handoff that loads logs one new ``solver_instance``; one that keeps the solver pushes. Every solver alike."""
            with sps.build(TIMINGS_SPEC, TIMINGS_DATA) as model:
                model.solve(solver_name=solver_name)
                if update is not None:
                    model.update(update)
                    model.solve(solver_name=solver_name)
                steps = model.timings().filter(phase='handoff', run=0 if update is None else 1).get_column('step')
                handoff = model.timings().filter(phase='handoff').get_column('seconds').sum()
                whole = model.metrics().handoff_seconds
            in_order = steps.filter(steps.ne_missing(steps.shift()) | steps.ne_missing('solver')).to_list()
            assert in_order == expected, 'every step of the handoff in order, a row per library function after its lap'
            assert handoff == pytest.approx(whole, rel=1e-12), 'and the handoff still adds up'

        def test_a_tidy_and_an_attach_log_each_source_they_read_again_and_keep_the_laps_a_refusal_reached(self) -> None:
            """The paths read, each entry shaped, encoded and checked, then the fill, the specializing and the assumptions."""
            with sps.build(TIMINGS_GROUPED, TIMINGS_GROUPED_DATA) as model:
                tidy, attach = _steps(model, 'tidy'), _steps(model, 'attach')
                sums = _by_phase(model.timings())
                whole = _clocks(model.metrics())
                model.update({'load': TIMINGS_GROUPED_DATA['load']})
                again = _steps(model, 'tidy')[len(tidy) :], _steps(model, 'attach')[len(attach) :]
                stray = pl.DataFrame({'generator': ['g1', 'g3'], 'value': [10.0, 10.0]})
                with pytest.raises(sps.errors.DataError):
                    model.update({'p_max': stray})
                refused = _steps(model, 'attach')[len(attach) + len(again[1]) :]

            assert (sums['tidy'], sums['attach']) == pytest.approx((whole['tidy'], whole['attach']), rel=1e-12), (
                'tidy and attach add up'
            )
            read = [
                ('read', None),
                ('shape', 'bus'),
                ('shape', 'generator'),
                ('shape', 'generator.bus'),
                ('shape', 'load'),
            ]
            checked = [('encode', 'generator'), ('content', 'generator'), ('encode', 'load'), ('content', 'load')]
            settled = [('fill', None), ('specialize', None), ('assumptions', None)]
            assert tidy == [*read, ('shape', 'p_max'), ('shape', None)], 'every tidy step once, in order'
            assert attach == [*checked, ('encode', 'p_max'), ('content', 'p_max'), *settled], (
                'attach: once each, in order'
            )
            assert again == ([*read, ('shape', None)], [*checked, *settled]), (
                'a kept parameter, p_max, is not read again'
            )
            assert refused == [('encode', 'generator'), ('content', 'generator'), ('encode', 'p_max')], (
                'the rows up to the refused content check, none for it or after it, and none for the kept load'
            )

        @pytest.mark.parametrize(
            ('owner', 'slowed', 'step'),
            [
                pytest.param(readback, 'matched_start', 'match', id='matching-a-start'),
                pytest.param(Model, 'check_sink', 'capability', id='checking-the-solver'),
                pytest.param(Highs, '_load', 'solver_instance', id='loading-a-new-solver'),
            ],
        )
        def test_a_slow_step_of_a_handoff_lands_in_its_own_row(self, monkeypatch, owner, slowed, step):
            """Ten seconds added to one step of a handoff land in that step's row and in no other."""
            added = [0.0]
            monkeypatch.setattr(_clock, 'perf_counter', lambda: time.perf_counter() + added[0])
            real = getattr(owner, slowed)

            def slow(*args, **kwargs):
                added[0] += 10.0
                return real(*args, **kwargs)

            monkeypatch.setattr(owner, slowed, slow)
            with sps.build(TIMINGS_SPEC, TIMINGS_DATA) as model:
                model.solve(start=model.solve() if step == 'match' else 'previous')
                took = model.timings().filter(phase='handoff').group_by('step').agg(pl.col('seconds').sum())
            took = dict(took.iter_rows())
            assert took[step] >= 10.0, f'the slowed step lands in {step}'
            assert max(s for name, s in took.items() if name != step) < 10.0, 'and in no other step'

    class TestTheSolversLibrary:
        def test_every_solver_logs_its_library_time_in_the_handoff_and_the_solve(self, solver_name: str) -> None:
            """A load, a push and a reload each log a ``solver`` row, inside its phase, which still adds up."""
            with sps.build(TIMINGS_SPEC, TIMINGS_DATA) as model:
                model.solve(solver_name=solver_name)
                model.update(NUMBERS)
                model.solve(solver_name=solver_name)
                model.update(TIMINGS_GROWN)
                model.solve(solver_name=solver_name)
                timings, metrics = model.timings(), model.metrics()
            inside = timings.filter(step='solver')
            assert inside.select('run', 'phase').unique(maintain_order=True).rows() == [
                (run, phase) for run in range(3) for phase in ('handoff', 'solve')
            ], 'solver rows in each handoff and each solve, none in a readback'
            assert inside.get_column('entry').null_count() == 0, 'every one names the function it timed'
            assert timings.get_column('seconds').min() >= 0.0, 'a lap with its library time taken out is never negative'
            phases = _by_phase(timings)
            for phase, seconds in inside.group_by('phase').agg(pl.col('seconds').sum()).iter_rows():
                assert 0.0 < seconds <= phases[phase], f'the library spends some of the {phase}, and no more than it'
            assert phases == pytest.approx(_clocks(metrics), rel=1e-12), 'the metrics are the log summed'

        @pytest.mark.parametrize(
            ('slowed', 'row'),
            [
                pytest.param('import', ('handoff', 'solver', 'import_module'), id='the-library-imported'),
                pytest.param('passModel', ('handoff', 'solver', 'passModel'), id='the-library-loading'),
                pytest.param('run', ('solve', 'solver', 'run'), id='the-library-solving'),
                pytest.param(
                    'getSolution', ('solve', 'solver', 'getSolution'), id='the-library-handing-back-the-vectors'
                ),
                pytest.param('col_value', ('solve', 'solver', 'getSolution'), id='a-vector-turned-into-a-list'),
                pytest.param(highs._refuse_quadratic_rows, ('handoff', 'solver_instance', None), id='our-own-load'),
                pytest.param(solver._solver_vector, ('solve', None, None), id='our-own-vectors'),
            ],
        )
        def test_a_slow_call_lands_in_the_library_row_or_in_its_lap_s_own(self, monkeypatch, slowed, row):
            """Ten seconds inside highspy, its import included, land in the ``solver`` row of their phase, ten in our code in the lap's own."""
            added = _slowed_clocks(monkeypatch)
            if slowed == 'import':
                real = importlib.import_module

                def slow_import(name, *args, **kwargs):
                    if name == 'highspy':
                        added[0] += 10.0
                    return real(name, *args, **kwargs)

                monkeypatch.setattr(importlib, 'import_module', slow_import)
            elif slowed == 'col_value':
                import highspy

                monkeypatch.setattr(highspy, 'Highs', _slow_vector(added))
            elif isinstance(slowed, str):
                import highspy

                monkeypatch.setattr(highspy, 'Highs', _slow_highs(added, slowed))
            else:

                def slow(*args, **kwargs):
                    added[0] += 10.0
                    return slowed(*args, **kwargs)

                monkeypatch.setattr(highs if slowed is highs._refuse_quadratic_rows else solver, slowed.__name__, slow)
            with sps.build(TIMINGS_SPEC, TIMINGS_DATA) as model:
                model.solve()
                took = model.timings().filter(pl.col('phase').is_in(['handoff', 'solve']))
                metrics = model.metrics()
            slow_rows = took.filter(pl.col('seconds') >= 10.0).select('phase', 'step', 'entry').rows()
            assert slow_rows == [row], f'ten seconds land in {row} and in no other row'
            assert took.get_column('seconds').min() >= 0.0, 'and take nothing from another row'
            phases = _by_phase(took)
            assert (phases['handoff'], phases['solve']) == pytest.approx(
                (metrics.handoff_seconds, metrics.solve_seconds), rel=1e-12
            ), 'the phases still add up'

        @pytest.mark.parametrize('slowed', ['Env', 'loadModel'])
        def test_gurobi_s_environment_and_load_land_in_the_library_row(self, monkeypatch, slowed):
            """Ten seconds in gurobipy's ``Env`` or ``loadModel``, module functions rather than the model's, land in ``solver``."""
            gurobipy = pytest.importorskip('gurobipy', reason='the gurobi sink needs gurobipy')
            added = _slowed_clocks(monkeypatch)
            real = getattr(gurobipy, slowed)

            def slow(*args, **kwargs):
                added[0] += 10.0
                return real(*args, **kwargs)

            monkeypatch.setattr(gurobipy, slowed, slow)
            with sps.build(TIMINGS_SPEC, TIMINGS_DATA) as model:
                model.solve(solver_name='gurobi')
                took = model.timings().filter(phase='handoff')
            slow_rows = took.filter(pl.col('seconds') >= 10.0).select('phase', 'step', 'entry').rows()
            assert slow_rows == [('handoff', 'solver', slowed)], (
                'ten seconds land in the handoff solver row and in no other'
            )

    class TestTheStepsOfATidy:
        @pytest.mark.parametrize(
            ('owner', 'slowed', 'row'),
            [
                pytest.param(_sources, '_read_paths_at_once', ('tidy', 'read', None), id='reading-the-paths'),
                pytest.param(_sources, '_labels_table', ('tidy', 'shape', 'bus'), id='a-dimension-s-labels'),
                pytest.param(_sources, '_read_rows', ('tidy', 'shape', 'generator.bus'), id='a-mapping'),
                pytest.param(_sources, 'checked_parameter', ('tidy', 'shape', 'load'), id='a-parameter-s-shape'),
                pytest.param(
                    _encoding, '_in_dimension_types', ('attach', 'encode', 'generator'), id='encoding-a-table'
                ),
                pytest.param(
                    _encoding,
                    '_refuse_unknown_or_repeated_coordinates',
                    ('attach', 'content', 'load'),
                    id='a-parameter-s-content',
                ),
                pytest.param(attaching, 'filled_parameters', ('attach', 'fill', None), id='the-fill'),
                pytest.param(attaching, 'settle', ('attach', 'specialize', None), id='the-conditions-settled'),
                pytest.param(attaching, 'specialized', ('attach', 'specialize', None), id='the-program-rewritten'),
                pytest.param(attaching, 'check_assumptions', ('attach', 'assumptions', None), id='the-assumptions'),
            ],
        )
        def test_a_slow_step_of_a_tidy_or_an_attach_lands_in_its_own_row(self, monkeypatch, owner, slowed, row):
            """Ten seconds added to one step of a tidy or an attach land in that step's row and in no other."""
            added = [0.0]
            monkeypatch.setattr(_clock, 'perf_counter', lambda: time.perf_counter() + added[0])
            real = getattr(owner, slowed)
            seen = []

            def slow(*args, **kwargs):
                seen.append(slowed)
                if len(seen) == 1:
                    added[0] += 10.0
                return real(*args, **kwargs)

            monkeypatch.setattr(owner, slowed, slow)
            with sps.build(TIMINGS_GROUPED, TIMINGS_GROUPED_DATA) as model:
                took = model.timings().select('phase', 'step', 'entry', 'seconds').rows()
            slowest = [(phase, step, entry) for phase, step, entry, seconds in took if seconds >= 10.0]
            assert slowest == [row], 'the slowed step, the first of its kind, holds the ten seconds alone'


class TestEdgeCases:
    class TestTheLapsOfABuildAndItsRuns:
        def test_a_build_that_raises_keeps_the_laps_it_reached(self, monkeypatch):
            """The entry that raised has its row; nothing after it does."""
            real = assembly.Assembly._build_constraint

            def fails(self, name, c):
                if name == 'cap':
                    raise RuntimeError('the build fails here')
                return real(self, name, c)

            with sps.build(TIMINGS_SPEC, TIMINGS_DATA) as model:
                monkeypatch.setattr(assembly.Assembly, '_build_constraint', fails)
                with pytest.raises(RuntimeError, match='the build fails here'):
                    model.update(TIMINGS_DATA)
                rebuilt = (
                    model.timings().filter(phase='build', run=0).select('step', 'entry').rows()[len(TIMINGS_BUILD) :]
                )
            assert rebuilt == TIMINGS_BUILD[:4], (
                'the second build logs up to the entry that raised, it included, and nothing after'
            )

        @pytest.mark.parametrize(
            'laps',
            [
                pytest.param({0: (0.3, 0.2, 0.1)}, id='one run'),
                pytest.param({0: (0.3, 0.2, 0.1), 1: (0.1, 0.2, 0.3)}, id='two runs'),
            ],
        )
        def test_a_runs_clocks_never_exceed_the_whole_life(self, monkeypatch, laps):
            """A result's row is its run's laps summed; its clocks never pass the model's, which are every run's."""
            now = [0.0]
            monkeypatch.setattr(_clock, 'perf_counter', lambda: now[0])
            clock = _clock.Clock()
            for seconds in laps.values():
                for took in seconds:
                    now[0] = 0.0
                    clock.start()
                    now[0] = took
                    clock.lap('build', 'constraints')
                clock.next_run()
            whole = clock.metrics(0, 0, 0).build_seconds
            assert all(clock.metrics(0, 0, 0, run).build_seconds <= whole for run in laps), (
                "each run's share is no more than the whole"
            )

    class TestTheSolversLibrary:
        @pytest.mark.parametrize(
            ('slowed', 'row'),
            [
                pytest.param('resetGlobalScheduler', ('solve', 'resetGlobalScheduler'), id='the-scheduler-reset'),
                pytest.param('HighsBasis', ('handoff', 'setBasis'), id='the-basis-created'),
            ],
        )
        def test_a_highspy_call_not_made_on_the_model_counts_as_the_library(self, monkeypatch, slowed, row):
            """``threads`` resets a scheduler every model shares and a given basis is an object of its own; neither is specsolve's time (#2472)."""
            import highspy

            added = _slowed_clocks(monkeypatch)
            holder = highspy.Highs if slowed == 'resetGlobalScheduler' else highspy
            real = getattr(holder, slowed)

            def slow(*args):
                added[0] += 10.0
                return real(*args)

            with sps.build(TIMINGS_SPEC, TIMINGS_DATA) as model:
                basis = model.solve(outputs={'basis'})
                monkeypatch.setattr(holder, slowed, staticmethod(slow) if holder is highspy.Highs else slow)
                model.solve(solver_options={'threads': 1}, start=basis)
                took = model.timings().filter(pl.col('run') == 1, pl.col('seconds') >= 10.0)
            assert took.select('phase', 'step', 'entry').rows() == [(row[0], 'solver', row[1])], (
                "the ten seconds land in the library's row and in no other"
            )

        def test_a_library_call_that_raises_still_counts(self, monkeypatch):
            """Gurobi refuses an attribute it does not hold, ``VBasis`` with no basis, by raising; the time is still the library's."""
            added = _slowed_clocks(monkeypatch)

            class Refusing:
                def refuse(self):
                    added[0] += 10.0
                    raise AttributeError('no basis')

            library = _clock.LibrarySeconds()
            with pytest.raises(AttributeError):
                solver.TimedLibrary(Refusing(), library).refuse()
            assert library.seconds['refuse'] >= 10.0, 'the refusing call counts'

        def test_library_time_between_two_calls_lands_in_no_lap(self, monkeypatch):
            """An infeasible subsystem asked between two solves runs in no lap, so the next call starts with none of it."""
            added = _slowed_clocks(monkeypatch)
            import highspy

            monkeypatch.setattr(highspy, 'Highs', _slow_highs(added, 'getIis'))
            with sps.build(*INFEASIBLE.inputs) as model:
                model.solve()
                model.infeasible_subsystem()
                model.solve()
                again = model.timings().filter(run=1)
            assert again.get_column('seconds').max() < 10.0, 'the ten seconds of the search are in no lap'
            assert again.get_column('seconds').min() >= 0.0, 'and are taken from none'
