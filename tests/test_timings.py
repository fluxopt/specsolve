"""Every lap of a model's life, one row each, in `Model.timings`.

The laps tile each call, so a phase's rows add up to its clock in the metrics,
and a run's rows to what the model took between handing back two results.
"""

from __future__ import annotations

import polars as pl
import pytest

import specsolve as sps
from tests.models import TIMINGS_BUILD, TIMINGS_DATA, TIMINGS_GROUPED, TIMINGS_GROUPED_DATA, TIMINGS_GROWN, TIMINGS_SPEC

NUMBERS = {'load': pl.DataFrame({'t': [0, 1, 2], 'value': [1.0, 2.0, 3.0]})}


def _handoff_steps(model: sps.types.Model, run: int) -> list[str]:
    return model.timings().filter(phase='handoff', run=run).get_column('step').to_list()


class TestTheLapsOfABuildAndItsRuns:
    def test_a_build_logs_each_step_in_build_order(self):
        """The build phase's rows name the step: the variables, the constraints, then the two stacking steps."""
        with sps.build(TIMINGS_SPEC, TIMINGS_DATA) as model:
            build = model.timings().filter(phase='build')
        assert build.select('step', 'entry').rows() == TIMINGS_BUILD, (
            'every step once, in the order the build takes them'
        )
        assert build.get_column('seconds').min() > 0, 'every step took some time'

    def test_laps_after_the_last_result_are_the_next_run(self):
        """An update after the last solve is no result's yet: it opens the next run."""
        with sps.build(TIMINGS_SPEC, TIMINGS_DATA) as model:
            model.solve()
            model.update(TIMINGS_GROWN)
            pending = model.timings().filter(run=1)
        assert set(pending.get_column('phase')) >= {'tidy', 'attach', 'build'}, 'the update, logged under run 1'

    def test_an_update_of_numbers_alone_logs_each_entry_it_reads_again(self):
        """New numbers at the old coordinates read `balance` again and nothing else, so the build logs no other entry and no `matrix`."""
        with sps.build(TIMINGS_SPEC, TIMINGS_DATA) as model:
            model.solve()
            model.update(NUMBERS)
            build = model.timings().filter(phase='build', run=1)
        assert build.select('step', 'entry').rows() == [
            ('splice', None),
            ('constraints', 'balance'),
            ('sink_tables', None),
        ], 'the splice, the one entry the load feeds, then the sink tables'

    def test_a_model_with_no_constraints_logs_no_constraints_row(self):
        """A step that built nothing is not a row (#2308)."""
        spec = {name: entries for name, entries in TIMINGS_SPEC.items() if name != 'constraints'}
        with sps.build(spec, TIMINGS_DATA) as model:
            steps = model.timings().filter(phase='build').get_column('step').to_list()
        assert steps == ['variables', 'objective', 'matrix', 'sink_tables'], 'every step but the constraints'

    def test_a_model_with_no_objective_logs_no_objective_row(self):
        """Nothing was built for an objective the spec does not declare."""
        spec = {k: v for k, v in TIMINGS_SPEC.items() if k != 'objective'}
        with sps.build(spec, TIMINGS_DATA) as model:
            steps = model.timings().filter(phase='build').get_column('step').to_list()
        assert 'objective' not in steps, 'no row for an objective that was never built'

    def test_a_lap_outside_a_step_names_none(self):
        """A phase that has no steps logs its laps with ``step`` and ``entry`` null."""
        with sps.build(TIMINGS_SPEC, TIMINGS_DATA) as model:
            model.solve()
            solve = model.timings().filter(phase='solve')
        assert solve.height == 1, 'one solve, one lap'
        assert solve.select(pl.col('step', 'entry').is_null().all()).row(0) == (True, True), 'no step inside the solve'


def _tidy_steps(model: sps.types.Model) -> list[tuple[str, str | None]]:
    return model.timings().filter(phase='tidy').select('step', 'entry').rows()


def _attach_steps(model: sps.types.Model) -> list[tuple[str, str | None]]:
    return model.timings().filter(phase='attach').select('step', 'entry').rows()


class TestTheStepsOfAHandoff:
    @pytest.mark.parametrize(
        ('update', 'expected'),
        [
            pytest.param(None, ['match', 'capability', 'solver_instance', 'start'], id='a-first-load'),
            pytest.param(NUMBERS, ['digest', 'match', 'capability', 'push', 'start'], id='new-numbers-pushed'),
            pytest.param(TIMINGS_GROWN, ['digest', 'match', 'capability', 'solver_instance', 'start'], id='a-reload'),
        ],
    )
    def test_a_handoff_logs_the_same_steps_on_every_solver(self, solver_name, update, expected):
        """A handoff that loads logs one new ``solver_instance``; one that keeps the solver pushes. Every solver alike."""
        with sps.build(TIMINGS_SPEC, TIMINGS_DATA) as model:
            model.solve(solver_name=solver_name)
            run = 0
            if update is not None:
                model.update(update)
                model.solve(solver_name=solver_name)
                run = 1
            steps = _handoff_steps(model, run)
            handoff = model.timings().filter(phase='handoff').get_column('seconds').sum()
            whole = model.metrics().handoff_seconds
        assert steps == expected, 'every step of the handoff, in the order it took them'
        assert handoff == pytest.approx(whole, rel=1e-12), 'and the handoff still adds up'

    def test_there_are_as_many_solver_instance_rows_as_the_metrics_count_solver_instances(self):
        """A first load, a push and a reload: the step's rows and the counter are one count."""
        with sps.build(TIMINGS_SPEC, TIMINGS_DATA) as model:
            model.solve()
            model.update(NUMBERS).solve()
            model.update(TIMINGS_GROWN).solve()
            rows = model.timings().filter(step='solver_instance').height
            counted = model.metrics().solver_instances
        assert rows == counted == 2, 'the first load and the reload, and not the push between them'


class TestTheStepsOfATidy:
    def test_a_tidy_logs_the_read_and_each_source_held_to_its_shape_in_order(self):
        """The paths read at once, each dimension, relation and parameter shaped, then the check over them all."""
        with sps.build(TIMINGS_GROUPED, TIMINGS_GROUPED_DATA) as model:
            steps = _tidy_steps(model)
            tidy = model.timings().filter(phase='tidy').get_column('seconds').sum()
            whole = model.metrics().tidy_seconds
        assert steps == [
            ('read', None),
            ('shape', 'bus'),
            ('shape', 'generator'),
            ('shape', 'gen_bus'),
            ('shape', 'load'),
            ('shape', 'p_max'),
            ('shape', None),
        ], 'every step once, in the order the tidy takes them: each entry by name'
        assert tidy == pytest.approx(whole, rel=1e-12), 'and the tidy still adds up'

    def test_an_attach_logs_each_table_encoded_and_checked_then_what_the_model_makes_of_it(self):
        """Each relation and parameter encoded and checked for its content, then the fill, the specializing and the assumptions."""
        with sps.build(TIMINGS_GROUPED, TIMINGS_GROUPED_DATA) as model:
            steps = _attach_steps(model)
            attach = model.timings().filter(phase='attach').get_column('seconds').sum()
            whole = model.metrics().attach_seconds
        assert steps == [
            ('encode', 'gen_bus'),
            ('content', 'gen_bus'),
            ('encode', 'load'),
            ('content', 'load'),
            ('encode', 'p_max'),
            ('content', 'p_max'),
            ('fill', None),
            ('specialize', None),
            ('assumptions', None),
        ], 'every step once, in the order the attach takes them: each entry by name'
        assert attach == pytest.approx(whole, rel=1e-12), 'and the attach adds up'

    def test_an_update_logs_only_the_parameters_it_reads_again(self):
        """A parameter an update keeps from the last build is neither shaped, encoded nor checked, so it has no row."""
        with sps.build(TIMINGS_GROUPED, TIMINGS_GROUPED_DATA) as model:
            tidied, attached = len(_tidy_steps(model)), len(_attach_steps(model))
            model.update({'load': TIMINGS_GROUPED_DATA['load']})
            tidy, attach = _tidy_steps(model)[tidied:], _attach_steps(model)[attached:]
        assert tidy == [
            ('read', None),
            ('shape', 'bus'),
            ('shape', 'generator'),
            ('shape', 'gen_bus'),
            ('shape', 'load'),
            ('shape', None),
        ], 'every tidy step but the kept p_max, in order'
        assert attach == [
            ('encode', 'gen_bus'),
            ('content', 'gen_bus'),
            ('encode', 'load'),
            ('content', 'load'),
            ('fill', None),
            ('specialize', None),
            ('assumptions', None),
        ], 'every attach step but the kept p_max, in order'

    def test_a_refused_source_keeps_the_laps_it_reached(self):
        """A parameter refused at its content keeps the rows of the steps before it, and the kept `load` has none."""
        with sps.build(TIMINGS_GROUPED, TIMINGS_GROUPED_DATA) as model:
            first = len(_attach_steps(model))
            stray = pl.DataFrame({'generator': ['g1', 'g3'], 'value': [10.0, 10.0]})
            with pytest.raises(sps.errors.DataError):
                model.update({'p_max': stray})
            second = _attach_steps(model)[first:]
        assert second == [
            ('encode', 'gen_bus'),
            ('content', 'gen_bus'),
            ('encode', 'p_max'),
        ], 'the rows up to the refused content check, none for it or after it, and none for the kept load'
