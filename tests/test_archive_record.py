"""What an archive records of each solve: its cost, the solver and packages that answered, and the settings to solve it again.

``test_archive.py`` holds what an archive is and how it is read. Every claim
here is about the record and the metrics beside an answer.
"""

from __future__ import annotations

import json
import math
from dataclasses import replace
from datetime import UTC, datetime
from importlib.metadata import version
from typing import TYPE_CHECKING

import numpy as np
import polars as pl
import pytest

import specsolve as sps
from specsolve._answer.layout import ANSWER_LAYOUT, METRICS_FILE
from specsolve._answer.records import Metrics, Provenance, Record
from specsolve._api import _provenance
from specsolve._archive_layout import ANSWER_DIR
from specsolve._names import RUN
from specsolve._sinks import SOLVERS
from tests.conftest import load_by_scenario

if TYPE_CHECKING:
    from pathlib import Path


class TestWhatAnArchiveRecordsOfEachSolve:
    """The record and the metrics: one row per solve, in the same columns whatever kind of run wrote it."""

    def test_an_archive_records_what_reaching_its_answer_cost(
        self, dispatch_yaml: Path, dispatch_table_inputs, tmp_path: Path
    ) -> None:
        """The clocks: the one part of an archive that re-solving cannot recover."""
        sps.solve(dispatch_yaml, dispatch_table_inputs, archive=tmp_path / 'case')
        taken = sps.read_archive(tmp_path / 'case').metrics

        assert isinstance(taken, Metrics), 'the row comes back as the value its columns declare, not a table of one'
        assert Metrics._fields == (
            'columns',
            'rows',
            'nonzeros',
            'solves',
            'solver_instances',
            'load_seconds',
            'tidy_seconds',
            'attach_seconds',
            'build_seconds',
            'handoff_seconds',
            'solve_seconds',
            'readback_seconds',
            'write_seconds',
            'archive_seconds',
            RUN,
            'slice_axis',
            'slice',
        ), (
            'the sizes, the counters, one clock per phase in the order the phases run, the run that took them, '
            'then the sweep slice, null here'
        )
        written = pl.read_parquet(tmp_path / 'case' / ANSWER_DIR / METRICS_FILE)
        assert written.columns == list(Metrics._fields), "and the file carries the type's columns, in its order"
        assert written.height == 1, 'one solve writes one row'
        assert (taken.solves, taken.solver_instances) == (1, 1), (
            'sps.solve builds the model it solves, so the row covers that one solve and its one load'
        )
        assert taken.build_seconds > 0.0, 'the build ran, so its clock is not the zero that says a phase did not'

    def test_the_cost_row_says_how_many_solves_its_clocks_cover(
        self, dispatch_yaml: Path, dispatch_table_inputs, tmp_path: Path
    ) -> None:
        """A row off a model that solved before covers its own solve alone, and `solves` says so."""
        with sps.build(dispatch_yaml, dispatch_table_inputs) as model:
            model.solve()
            model.solve(archive=tmp_path / 'second')

        taken = sps.read_archive(tmp_path / 'second').metrics
        assert (taken.solves, taken.build_seconds) == (1, 0.0), (
            "an archive of a later solve records that answer's share: one solve, the build being the first answer's"
        )

    def test_an_archive_whose_metrics_are_short_of_a_column_is_refused_by_name(
        self, dispatch_yaml: Path, dispatch_table_inputs, tmp_path: Path
    ) -> None:
        """A member short of a column is refused by name; the layout stamp does not catch it."""
        sps.solve(dispatch_yaml, dispatch_table_inputs, archive=tmp_path / 'case')
        metrics = tmp_path / 'case' / ANSWER_DIR / METRICS_FILE
        pl.read_parquet(metrics).drop('write_seconds').write_parquet(metrics)

        with pytest.raises(
            sps.errors.LayoutError, match=r"Metrics row that is short of \['write_seconds'\]"
        ) as excinfo:
            sps.read_archive(tmp_path / 'case')
        assert 'solve the model again' in str(excinfo.value), 'and the message names the way out'

    @pytest.mark.parametrize('sweep', [False, True], ids=['one solve', 'a sweep'])
    def test_every_archive_records_each_solve_in_the_same_columns(
        self, sweep: bool, dispatch_yaml: Path, dispatch_table_inputs, tmp_path: Path
    ) -> None:
        """A solve writes one record and a sweep one per slice, and a glob over either reads one schema."""
        out = tmp_path / 'run'
        if sweep:
            sources = {**dispatch_table_inputs, 'load': load_by_scenario(['low', 'high', 'mid'])}
            sps.solve_over(dispatch_yaml, sources, sps.EachLabel('scenario'), archive=out)
        else:
            with sps.solve(dispatch_yaml, dispatch_table_inputs, archive=out):
                pass

        answer = out / 'answer'
        for table, row_type in (('record', Record), ('metrics', Metrics)):
            files = sorted((answer / table).glob('*.parquet')) if sweep else [answer / f'{table}.parquet']
            assert len(files) == (3 if sweep else 1), f'{table}: one file per solve'
            assert pl.read_parquet(files).columns == list(row_type._fields), f'{table}: the columns the type declares'

    def test_an_archive_stamps_its_own_name_and_when_the_solve_returned(
        self, dispatch_yaml: Path, dispatch_table_inputs, tmp_path: Path
    ) -> None:
        """The two columns a warehouse of runs is keyed and ordered by."""
        before = datetime.now(UTC)
        with sps.solve(dispatch_yaml, dispatch_table_inputs, archive=tmp_path / 'nightly-2026-09-10.zip') as solved:
            reached = solved.solved_at
        sps.read_archive(tmp_path / 'nightly-2026-09-10.zip', tmp_path / 'out')
        record = pl.read_parquet(tmp_path / 'out' / 'answer' / 'record.parquet')

        assert record[RUN].to_list() == ['nightly-2026-09-10'], "the archive's own name, suffix dropped"
        answer = sps.read_archive(tmp_path / 'nightly-2026-09-10.zip')
        assert answer.record.specsolve_run == 'nightly-2026-09-10', (
            'the answer read back carries the name its record was stamped with'
        )
        assert record['solved_at'].item() == reached, 'and when the solver returned, as the result reports it'
        assert before <= record['solved_at'].item() <= datetime.now(UTC), 'which is a real clock, not a placeholder'

    @pytest.mark.parametrize('sweep', [False, True], ids=['one solve', 'a sweep'])
    def test_every_table_an_archive_holds_says_which_run_it_came_from(
        self, sweep: bool, dispatch_yaml: Path, dispatch_table_inputs, tmp_path: Path
    ) -> None:
        """A reader that combines files and drops their paths still gets the run, and reading back drops it again."""
        out = tmp_path / 'nightly-2026-09-10.zip'
        if sweep:
            sources = {**dispatch_table_inputs, 'load': load_by_scenario(['low', 'high'])}
            live = sps.solve_over(dispatch_yaml, sources, sps.EachLabel('scenario'), archive=out).primal('p')
        else:
            with sps.solve(dispatch_yaml, dispatch_table_inputs, archive=out) as solved:
                live = solved.primal('p')
        case = sps.read_archive(out, tmp_path / 'out')
        tables = sorted((tmp_path / 'out').rglob('*.parquet'))

        assert {
            table.relative_to(tmp_path / 'out').as_posix(): pl.read_parquet(table)[RUN].unique().to_list()
            for table in tables
        } == {table.relative_to(tmp_path / 'out').as_posix(): ['nightly-2026-09-10'] for table in tables}, (
            'every table carries the archive name, sources and answer tables alike'
        )
        assert case.primal('p').equals(live), 'a table read back is the table the solve returned'
        assert all(RUN not in source.columns for source in case.sources.values()), (
            'and a source read back is the table given'
        )


def _known_to_highs(name: str) -> bool:
    import highspy

    status, _ = highspy.Highs().getOptionValue(name)
    return status == highspy.HighsStatus.kOk


def _known_to_gurobi(name: str) -> bool:
    import gurobipy

    return name in {parameter.casefold() for parameter in dir(gurobipy.GRB.Param)}


def _known_to_xpress(name: str) -> bool:
    import xpress

    try:
        xpress.problem().getControl(name)
    except (xpress.InterfaceError, xpress.ModelError):
        return False
    return True


class TestTheProvenanceARecordCarries:
    """The solver, the packages and the options that produced an answer are in its record."""

    def test_an_archived_answer_is_stamped_with_its_layout_and_the_specsolve_that_wrote_it(
        self, dispatch_yaml: Path, dispatch_table_inputs, tmp_path: Path
    ) -> None:
        """The version is what a later reader names when it refuses a layout it no longer reads."""
        sps.solve(dispatch_yaml, dispatch_table_inputs, archive=tmp_path / 'solution')
        out = tmp_path / 'solution' / ANSWER_DIR

        assert json.loads((out / 'format.json').read_text()) == {
            'layout': ANSWER_LAYOUT,
            'specsolve': sps.__version__,
            'outputs': [],
        }, (
            'the layout this package writes, beside the version that wrote it and the outputs it carries, none by default'
        )

    @pytest.mark.parametrize('scale', [pytest.param(1.0, id='with-values'), pytest.param(100.0, id='infeasible')])
    def test_a_record_names_the_solver_and_the_packages_that_produced_it(
        self, dispatch_yaml: Path, dispatch_table_inputs, tmp_path: Path, scale: float
    ) -> None:
        """An answer kept for months outlives the environment that solved it.

        Before, the record named no solver, no solver option and no mathspec, so an
        archive could not say what would have to be installed to solve it again.
        An answer with no values is read back on a path of its own, so it is a case.
        """
        inputs = {**dispatch_table_inputs, 'load': dispatch_table_inputs['load'].with_columns(pl.col('value') * scale)}
        with sps.solve(
            dispatch_yaml, inputs, solver_options={'time_limit': 60.0, 'presolve': 'on'}, archive=tmp_path / 'case'
        ) as solved:
            provenance = solved.provenance
            assert solved.has_primal == (scale == 1.0), 'the case is the one its id names'

        row = pl.read_parquet(tmp_path / 'case' / 'answer' / 'record.parquet').row(0, named=True)
        assert {name: row[name] for name in Provenance._fields} == {
            'solver': 'highs',
            'solver_version': version('highspy'),
            'solver_options': '{"presolve": "on", "time_limit": 60.0}',
            'specsolve_version': sps.__version__,
            'mathspec_version': version('mathspec'),
        }, 'the solver, its options as one JSON string with sorted keys, and the three installed versions'
        assert sps.read_archive(tmp_path / 'case').provenance == provenance, 'and it reads back as it was written'

    def test_a_solve_with_no_options_records_an_empty_object(self) -> None:
        """No options is a fact about the solve, so it is written, not left null."""
        assert _provenance('highs', None).solver_options == '{}', 'null is kept for a record no solve wrote'

    @pytest.mark.parametrize(
        ('value', 'decoded'),
        [
            pytest.param(math.inf, 'inf', id='inf'),
            pytest.param(-math.inf, '-inf', id='minus-inf'),
            pytest.param(math.nan, 'nan', id='nan'),
            pytest.param(np.int64(4), 4, id='numpy-int'),
            pytest.param(np.float64(0.5), 0.5, id='numpy-float'),
        ],
    )
    def test_the_recorded_options_are_json_every_reader_decodes(self, value: object, decoded: object) -> None:
        """A recorded option is read back by tools that take strict JSON only.

        Before, ``time_limit=math.inf``, which is HiGHS's own default, was written
        as ``Infinity``, which is not JSON, so polars' ``str.json_decode`` raised.
        A ``numpy.int64`` was written as the string ``"4"`` rather than the number.
        """
        written = _provenance('highs', {'time_limit': value}).solver_options
        assert pl.Series([written]).str.json_decode().to_list() == [{'time_limit': decoded}], (
            'a non-finite number is its name as a string, and a numpy scalar is the number it holds'
        )

    @pytest.mark.parametrize(
        'option',
        [
            pytest.param('WLSAccessID', id='wls-access-id'),
            pytest.param('WLSSecret', id='wls-secret'),
            pytest.param('LicenseID', id='license-id'),
            pytest.param('CSAPIAccessID', id='compute-server-access-id'),
            pytest.param('CSAPISecret', id='compute-server-secret'),
            pytest.param('ServerPassword', id='server-password'),
            pytest.param('CloudAccessID', id='cloud-access-id'),
            pytest.param('CloudSecretKey', id='cloud-secret-key'),
            pytest.param('SomeParameterAFutureGurobiAdds', id='unknown-to-specsolve'),
        ],
    )
    def test_an_option_off_the_solvers_list_is_recorded_by_name_alone(self, option: str) -> None:
        """Gurobi takes its licence credentials as options, and an archive goes to shared storage.

        Only an option on the solver's list keeps its value, so a name nobody
        listed cannot leak. The name stays, so the record still says it was set.
        `TimeLimit` is on the list in another letter case, as Gurobi reads it.
        """
        pytest.importorskip('gurobipy')
        written = json.loads(_provenance('gurobi', {option: 'hunter2', 'TimeLimit': 60}).solver_options or '')
        assert written == {option: '<not recorded>', 'TimeLimit': 60}, (
            'the value is gone, the key and the listed option stay'
        )

    @pytest.mark.parametrize(
        ('name', 'package', 'known'),
        [
            pytest.param('highs', 'highspy', _known_to_highs, id='highs'),
            pytest.param('gurobi', 'gurobipy', _known_to_gurobi, id='gurobi'),
            pytest.param('xpress', 'xpress', _known_to_xpress, id='xpress'),
        ],
    )
    def test_every_recorded_option_is_one_the_solver_knows(self, name: str, package: str, known) -> None:
        """A misspelt name on the list records nothing, and no test would see that otherwise."""
        pytest.importorskip(package)
        listed = SOLVERS[name].recorded_options
        assert [option for option in sorted(listed) if not known(option)] == [], (
            f'every option {name} records is one {name} takes'
        )

    @pytest.mark.parametrize('name', sorted(SOLVERS))
    def test_every_recorded_option_is_written_casefolded(self, name: str) -> None:
        """A caller's option is casefolded before the lookup, so a list element with a capital never matches.

        Xpress takes a control in all upper case too, so the check against the solver passes `TIMELIMIT`.
        """
        listed = SOLVERS[name].recorded_options
        assert [option for option in sorted(listed) if option != option.casefold()] == [], (
            f'every option {name} records is written casefolded'
        )

    def test_the_record_ends_with_the_provenance_columns(self) -> None:
        """`Record` repeats `Provenance`'s fields so that each is a column of its own."""
        assert Record._fields[-len(Provenance._fields) :] == Provenance._fields, (
            'Record spreads Provenance into its last columns, in the same order'
        )

    @pytest.mark.parametrize(
        ('also_record', 'written'),
        [
            pytest.param(None, '<not recorded>', id='not-named'),
            pytest.param(['mip_max_nodes'], 1000, id='named'),
            pytest.param(['MIP_MAX_NODES'], 1000, id='named-in-another-letter-case'),
        ],
    )
    def test_a_caller_names_an_option_to_record_beside_the_solvers_list(
        self, dispatch_yaml: Path, dispatch_table_inputs, tmp_path: Path, also_record: list[str] | None, written: object
    ) -> None:
        """`mip_max_nodes` is on no list, so only the caller's naming it keeps its value."""
        sps.solve(
            dispatch_yaml,
            dispatch_table_inputs,
            solver_options={'time_limit': 60.0, 'mip_max_nodes': 1000},
            also_record=also_record,
            archive=tmp_path / 'case',
        ).close()

        row = pl.read_parquet(tmp_path / 'case' / 'answer' / 'record.parquet').row(0, named=True)
        assert json.loads(row['solver_options']) == {'mip_max_nodes': written, 'time_limit': 60.0}, (
            'a listed option keeps its value either way; the named one keeps it only when named'
        )

    def test_every_slice_of_a_sweep_records_the_options_its_caller_named(
        self, dispatch_yaml: Path, dispatch_table_inputs
    ) -> None:
        """The sweep forwards the names to each slice's solve, as it forwards the options."""
        sources = {**dispatch_table_inputs, 'load': load_by_scenario(['low', 'high'])}
        sweep = sps.solve_over(
            dispatch_yaml,
            sources,
            sps.EachLabel('scenario'),
            solver_options={'mip_max_nodes': 1000},
            also_record=['mip_max_nodes'],
        )

        assert sweep.records['solver_options'].to_list() == ['{"mip_max_nodes": 1000}'] * 2, (
            'both slices keep the value the caller named'
        )

    def test_a_bare_string_of_options_to_record_is_refused(self, dispatch_yaml: Path, dispatch_table_inputs) -> None:
        """A string is a sequence of letters, so `also_record='Seed'` would name `S`, `e` and `d`."""
        with pytest.raises(sps.errors.SpecsolveError, match=r"also_record=\['mip_max_nodes'\]"):
            sps.solve(dispatch_yaml, dispatch_table_inputs, also_record='mip_max_nodes')


def _solve_with(verb: str, dispatch_yaml: Path, sources, solver_options: dict[str, object]) -> None:
    """Solve through *verb*, each of the three calls that take solver options."""
    if verb == 'solve':
        sps.solve(dispatch_yaml, sources, solver_options=solver_options).close()
    elif verb == 'solve_over':
        swept = {**sources, 'load': load_by_scenario(['low', 'high'])}
        sps.solve_over(dispatch_yaml, swept, sps.EachLabel('scenario'), solver_options=solver_options)
    else:
        with sps.build(dispatch_yaml, sources) as model:
            model.solve(solver_options=solver_options).close()


class TestSolvingAgainWithTheRecordedSettings:
    def test_an_archived_answer_solves_again_with_the_settings_it_recorded(
        self, dispatch_yaml: Path, dispatch_table_inputs, tmp_path: Path
    ) -> None:
        """The spec, the sources and the settings are everything a solve takes, so an archive asks its question again whole."""
        sps.solve(
            dispatch_yaml, dispatch_table_inputs, solver_options={'time_limit': 60.0}, archive=tmp_path / 'case'
        ).close()
        archived = sps.read_archive(tmp_path / 'case')

        assert archived.solver_settings == {'solver_name': 'highs', 'solver_options': {'time_limit': 60.0}}, (
            'the solver and every option it recorded, in the keywords a solve takes'
        )
        with sps.solve(archived.spec, archived.sources, **archived.solver_settings) as again:
            assert again.objective == archived.objective
            assert again.provenance.solver_options == archived.provenance.solver_options

    def test_the_settings_are_the_record_with_nothing_converted(self) -> None:
        """The record writes `time_limit=inf` and a file name `inf` alike, so reading either back as a number would guess.

        HiGHS reads the string `'inf'` as the number. Gurobi and Xpress refuse it, loudly, and the caller passes
        the number again.
        """
        from specsolve._answer.records import settings_of

        written = _provenance('highs', {'log_file': 'inf', 'time_limit': math.inf}, also_record=['log_file'])

        assert settings_of(written, 'this answer')['solver_options'] == {'log_file': 'inf', 'time_limit': 'inf'}, (
            'every value as the record holds it'
        )

    def test_highs_solves_again_with_an_infinite_option_read_back_as_the_string(
        self, dispatch_yaml: Path, dispatch_table_inputs, tmp_path: Path
    ) -> None:
        sps.solve(
            dispatch_yaml, dispatch_table_inputs, solver_options={'time_limit': math.inf}, archive=tmp_path / 'case'
        ).close()
        archived = sps.read_archive(tmp_path / 'case')
        with sps.solve(archived.spec, archived.sources, **archived.solver_settings) as again:
            assert again.objective == archived.objective

    def test_an_answer_no_solve_wrote_has_no_settings_to_solve_with(self) -> None:
        from specsolve._answer.records import NO_PROVENANCE, settings_of

        with pytest.raises(sps.errors.SpecsolveError, match='records no solver'):
            settings_of(NO_PROVENANCE, 'this answer')

    @pytest.mark.parametrize('verb', ['solve', 'solve_over', 'Model.solve'])
    def test_a_value_an_archive_did_not_keep_is_refused_by_name(
        self, verb: str, dispatch_yaml: Path, dispatch_table_inputs
    ) -> None:
        """`<not recorded>` stands where an archive kept no value, so a solve handed it would run on a setting nobody chose."""
        options = {'time_limit': 60.0, 'mip_max_nodes': '<not recorded>'}

        with pytest.raises(sps.errors.SpecsolveError, match=r"'mip_max_nodes'.*also_record"):
            _solve_with(verb, dispatch_yaml, dispatch_table_inputs, options)

    def test_an_answer_whose_value_was_not_kept_solves_again_once_the_value_is_given(
        self, dispatch_yaml: Path, dispatch_table_inputs, tmp_path: Path
    ) -> None:
        sps.solve(
            dispatch_yaml, dispatch_table_inputs, solver_options={'mip_max_nodes': 1000}, archive=tmp_path / 'case'
        ).close()
        archived = sps.read_archive(tmp_path / 'case')
        settings = archived.solver_settings

        assert settings['solver_options'] == {'mip_max_nodes': '<not recorded>'}, (
            'an option off every list keeps its name'
        )
        options = {**settings['solver_options'], 'mip_max_nodes': 1000}
        with sps.solve(
            archived.spec, archived.sources, solver_name=settings['solver_name'], solver_options=options
        ) as again:
            assert again.objective == archived.objective

    def test_a_sweep_solves_again_with_the_settings_every_slice_recorded(
        self, dispatch_yaml: Path, dispatch_table_inputs
    ) -> None:
        sources = {**dispatch_table_inputs, 'load': load_by_scenario(['low', 'high'])}
        sweep = sps.solve_over(dispatch_yaml, sources, sps.EachLabel('scenario'), solver_options={'time_limit': 60.0})

        assert sweep.solver_settings == {'solver_name': 'highs', 'solver_options': {'time_limit': 60.0}}, (
            'the one setting every slice recorded'
        )
        again = sps.solve_over(sweep.spec, sources, sweep.axis, **sweep.solver_settings)
        assert again.records['objective'].to_list() == sweep.records['objective'].to_list()

    def test_a_sweep_whose_slices_were_solved_apart_names_no_one_setting(
        self, dispatch_yaml: Path, dispatch_table_inputs
    ) -> None:
        """A directory archive resumes slices under whatever options the second run passed, so the slices can differ."""
        sources = {**dispatch_table_inputs, 'load': load_by_scenario(['low', 'high'])}
        sweep = sps.solve_over(dispatch_yaml, sources, sps.EachLabel('scenario'))
        mixed = sweep.records.with_columns(
            pl.when(pl.int_range(pl.len()) == 0)
            .then(pl.lit('{"time_limit": 60.0}'))
            .otherwise(pl.col('solver_options'))
            .alias('solver_options')
        )

        with pytest.raises(sps.errors.SpecsolveError, match='2 different solver settings'):
            _ = replace(sweep, records=mixed).solver_settings
