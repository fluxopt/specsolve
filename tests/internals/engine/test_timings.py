"""Every lap of a model's life, one row each, in `Model.timings`, from the inside: these tests patch a function or read a private name."""

from __future__ import annotations

import time

import polars as pl
import pytest

import specsolve as sps
from specsolve import _clock, _collect, _encoding, _sources
from specsolve._answer.records import PHASES
from specsolve._engine import assembly, attaching, readback
from specsolve._sinks.highs import Highs
from specsolve.types import Model
from tests.models import TIMINGS_BUILD, TIMINGS_DATA, TIMINGS_GROUPED, TIMINGS_GROUPED_DATA, TIMINGS_GROWN, TIMINGS_SPEC


def _by_phase(laps: pl.DataFrame) -> dict[str, float]:
    """*laps* summed by phase, every phase present, in the order the phases run."""
    summed = dict(laps.group_by('phase').agg(pl.col('seconds').sum()).iter_rows())
    return {phase: summed.get(phase, 0.0) for phase in PHASES}


def _clocks(metrics: sps.types.Metrics) -> dict[str, float]:
    return {phase: getattr(metrics, f'{phase}_seconds') for phase in PHASES}


NUMBERS = {'load': pl.DataFrame({'t': [0, 1, 2], 'value': [7.0, 2.0, 3.0]})}


class TestTheLapsOfABuildAndItsRuns:
    def test_the_laps_add_up_to_the_metrics_exactly(self):
        """The whole log, summed by phase, is the model's whole-life metrics, to the last bits."""
        with sps.build(TIMINGS_SPEC, TIMINGS_DATA) as model:
            model.solve()
            model.update(TIMINGS_GROWN)
            model.solve()
            assert _by_phase(model.timings()) == pytest.approx(_clocks(model.metrics()), rel=1e-12), (
                'the metrics are the log summed'
            )

    def test_the_laps_of_an_update_of_numbers_alone_add_up_to_the_metrics(self):
        """An update that reads again only the entries its numbers feed tiles its build as a full one does."""
        with sps.build(TIMINGS_SPEC, TIMINGS_DATA) as model:
            model.solve()
            model.update(NUMBERS)
            model.solve()
            assert _by_phase(model.timings()) == pytest.approx(_clocks(model.metrics()), rel=1e-12), (
                'the metrics are the log summed, the splice included'
            )

    def test_each_run_adds_up_to_the_result_it_handed_back(self):
        """A run is what the model took between handing back two results: that result's row."""
        with sps.build(TIMINGS_SPEC, TIMINGS_DATA) as model:
            results = [model.solve()]
            model.update(TIMINGS_GROWN)
            results.append(model.solve())
            model.update(TIMINGS_DATA)
            model.update(TIMINGS_GROWN)
            results.append(model.solve())
            timings = model.timings()
        assert timings.get_column('run').unique().sort().to_list() == [0, 1, 2], 'one run per result handed back'
        for run, result in enumerate(results):
            assert _by_phase(timings.filter(run=run)) == pytest.approx(_clocks(result.metrics), rel=1e-12), (
                f'run {run} is its result'
            )
        assert timings.filter(run=2, phase='build', step='matrix').height == 2, (
            'two builds before the third solve, both logged'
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

    def test_a_slow_constraint_shows_in_the_constraints_row(self, monkeypatch):
        """Ten seconds added to one constraint's own work land in the row of the constraints built at once, and in no other."""
        real, added = assembly.Assembly._constant_and_coefficients, [0.0]

        def slow(self, name, *entry):
            if name == 'cap':
                added[0] += 10.0
            return (yield from real(self, name, *entry))

        monkeypatch.setattr(_clock, 'perf_counter', lambda: time.perf_counter() + added[0])
        monkeypatch.setattr(assembly.Assembly, '_constant_and_coefficients', slow)
        with sps.build(TIMINGS_SPEC, TIMINGS_DATA) as model:
            took = dict(
                model.timings().filter(phase='build').select(pl.coalesce('entry', 'step'), 'seconds').iter_rows()
            )
        assert took['constraints'] >= 10.0, 'the constraints carry the delay'
        assert max(s for step, s in took.items() if step != 'constraints') < 5.0, 'and no other row does'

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
        spec = {
            **TIMINGS_SPEC,
            'parameters': {**TIMINGS_SPEC['parameters'], 'eff': {'dims': ['t']}},
            'constraints': {
                **TIMINGS_SPEC['constraints'],
                'balance': {'dims': ['t'], 'expression': 'eff * p + q == load'},
            },
        }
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
            if slowed != '_stack' or args[1] is assembly._COLS:
                added[0] += 10.0
            return real(*args, **kwargs)

        monkeypatch.setattr(owner, slowed, slow)
        with sps.build(TIMINGS_SPEC, TIMINGS_DATA) as model:
            took = dict(
                model.timings().filter(phase='build').select(pl.coalesce('entry', 'step'), 'seconds').iter_rows()
            )
        assert took[row] >= 10.0, f'the slowed step lands in the {row} row'
        assert max(s for entry, s in took.items() if entry != row) < 10.0, 'and in no other row'

    def test_a_build_that_raises_keeps_the_laps_it_reached(self, monkeypatch):
        """The step that raised has its row; nothing after it does."""
        real = assembly.Assembly._constant_and_coefficients

        def fails(self, name, *entry):
            if name == 'cap':
                raise RuntimeError('the build fails here')
            return (yield from real(self, name, *entry))

        with sps.build(TIMINGS_SPEC, TIMINGS_DATA) as model:
            monkeypatch.setattr(assembly.Assembly, '_constant_and_coefficients', fails)
            with pytest.raises(RuntimeError, match='the build fails here'):
                model.update(TIMINGS_DATA)
            rebuilt = model.timings().filter(phase='build', run=0).select('step', 'entry').rows()[len(TIMINGS_BUILD) :]
        assert rebuilt == TIMINGS_BUILD[:2], (
            'the second build logs up to the constraints, which raised, and nothing after'
        )

    @pytest.mark.parametrize(
        'reach', [pytest.param(250_000, id='read-in-one-collect'), pytest.param(3, id='read-in-a-collect-each')]
    )
    def test_an_entry_after_the_one_that_raised_is_not_built(self, monkeypatch, reach):
        """Entries build at once, yet one after a raise is not built and none of its numbers is measured (#2308)."""
        monkeypatch.setattr(assembly, 'IN_MEMORY_REACH', reach)
        real, finished = assembly.Assembly._constant_and_coefficients, []

        def fails(self, name, *entry):
            if name == 'balance':
                raise RuntimeError('the build fails here')
            share = yield from real(self, name, *entry)
            finished.append(name)
            return share

        with sps.build(TIMINGS_SPEC, TIMINGS_DATA) as model:
            monkeypatch.setattr(assembly.Assembly, '_constant_and_coefficients', fails)
            with pytest.raises(RuntimeError, match='the build fails here'):
                model.update(TIMINGS_DATA)
            measured = model.diagnostics()
        assert not finished, f'{finished} built after `balance` raised'
        assert measured.coefficient_range.is_empty(), 'nothing is measured after `balance` raised'

    @pytest.mark.parametrize(
        ('entries', 'index', 'fill', 'first', 'second'),
        [
            pytest.param('variables', '_column_index', '_bounds', 'p', 'q', id='variables'),
            pytest.param('constraints', '_row_index', '_constant_and_coefficients', 'balance', 'cap', id='constraints'),
        ],
    )
    def test_an_entry_that_fails_to_index_is_raised_after_the_entries_before_it_are_filled(
        self, monkeypatch, entries, index, fill, first, second
    ):
        """The second entry cannot be indexed and the first cannot be filled: the first is raised, as building them in turn raises (#2308)."""
        real_index, real_fill = getattr(assembly.Assembly, index), getattr(assembly.Assembly, fill)
        filled, fails_to_fill = [], [True]

        def unindexed(self, *entry):
            if entry[-1] is getattr(self.program, entries)[second]:
                raise RuntimeError(f'{second} is not indexed')
            return (yield from real_index(self, *entry))

        def unfilled(self, name, *entry):
            filled.append(name)
            if fails_to_fill[0]:
                raise RuntimeError(f'{name} is not filled')
            return (yield from real_fill(self, name, *entry))

        monkeypatch.setattr(assembly.Assembly, index, unindexed)
        monkeypatch.setattr(assembly.Assembly, fill, unfilled)
        with pytest.raises(RuntimeError, match=f'{first} is not filled'):
            sps.build(TIMINGS_SPEC, TIMINGS_DATA)
        fails_to_fill[0] = False
        filled.clear()
        with pytest.raises(RuntimeError, match=f'{second} is not indexed'):
            sps.build(TIMINGS_SPEC, TIMINGS_DATA)
        assert filled == [first], 'the entry before the one that failed is filled before the failure is raised'

    def test_a_polars_error_in_a_shared_collect_reaches_the_entry_that_asked(self, monkeypatch):
        """`cap` finishes first, yet a table `balance` asks for and polars cannot collect raises from `balance` (#2308)."""
        real, raised = assembly.Assembly._constant_and_coefficients, []

        def fails(self, name, *entry):
            share = yield from real(self, name, *entry)
            if name == 'balance':
                try:
                    yield from _collect.ask(pl.LazyFrame({'a': [1]}).select(pl.col('missing')))
                except pl.exceptions.ColumnNotFoundError:
                    raised.append(name)
                    raise
            return share

        with sps.build(TIMINGS_SPEC, TIMINGS_DATA) as model:
            monkeypatch.setattr(assembly.Assembly, '_constant_and_coefficients', fails)
            with pytest.raises(pl.exceptions.ColumnNotFoundError):
                model.update(TIMINGS_DATA)
            rebuilt = model.timings().filter(phase='build', run=0).select('step', 'entry').rows()[len(TIMINGS_BUILD) :]
        assert raised == ['balance'], 'the error is thrown into the entry that asked for the table'
        assert rebuilt == TIMINGS_BUILD[:2], 'the build logs up to the constraints, which raised, and nothing after'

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


class TestTheStepsOfAHandoff:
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


class TestTheStepsOfATidy:
    @pytest.mark.parametrize(
        ('owner', 'slowed', 'row'),
        [
            pytest.param(_sources, '_read_paths_at_once', ('tidy', 'read', None), id='reading-the-paths'),
            pytest.param(_sources, '_labels_table', ('tidy', 'shape', 'bus'), id='a-dimension-s-labels'),
            pytest.param(_sources, '_read_relation', ('tidy', 'shape', 'gen_bus'), id='a-relation'),
            pytest.param(_sources, 'checked_parameter', ('tidy', 'shape', 'load'), id='a-parameter-s-shape'),
            pytest.param(_encoding, '_in_dimension_types', ('attach', 'encode', 'gen_bus'), id='encoding-a-table'),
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
