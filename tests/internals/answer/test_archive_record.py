"""What an archive records of each solve: its cost, the solver and packages that answered, and the settings to redo it."""

from __future__ import annotations

import json
import math
from dataclasses import replace
from datetime import UTC, datetime
from importlib.metadata import version

import numpy as np
import polars as pl
import pytest

import specsolve as sps
from specsolve._answer.layout import ANSWER_LAYOUT
from specsolve._answer.records import NO_PROVENANCE, settings_of
from specsolve._api import _provenance
from specsolve._names import RUN
from specsolve._sinks import SOLVERS
from specsolve.types import Metrics, Provenance, Record
from tests.conftest import load_by_scenario


class TestWhatAnArchiveRecordsOfEachSolve:
    def test_an_archive_records_what_reaching_its_answer_cost(self, dispatch_yaml, dispatch_table_inputs, tmp_path):
        """The clocks are the one part of an archive that re-solving cannot recover, and a row covers its own solve."""
        sps.solve(dispatch_yaml, dispatch_table_inputs, archive=tmp_path / 'case')
        with sps.build(dispatch_yaml, dispatch_table_inputs) as model:
            model.solve()
            model.write(tmp_path / 'model.lp')
            model.solve(archive=tmp_path / 'written')
        taken, later = (sps.read_archive(tmp_path / case).metrics for case in ('case', 'written'))

        assert isinstance(taken, Metrics), 'the row comes back as the value its columns declare, not a table of one'
        assert Metrics._fields == (
            'columns', 'rows', 'nonzeros', 'solves', 'solver_instances', 'load_seconds', 'tidy_seconds',
            'attach_seconds', 'build_seconds', 'handoff_seconds', 'solve_seconds', 'readback_seconds',
            'write_seconds', 'archive_seconds', RUN, 'slice_axis', 'slice',
        ), (
            'the sizes, the counters, one clock per phase in the order the phases run, the run that took them, '
            'then the sweep slice, null here'
        )  # fmt: skip
        assert (taken.solves, taken.solver_instances) == (1, 1), 'sps.solve builds the model it solves, and loads once'
        assert taken.build_seconds > 0.0, 'the build ran, so its clock is not the zero that says a phase did not'
        assert (later.solves, later.build_seconds) == (1, 0.0), "a later solve records that answer's share"
        assert [row.write_seconds == 0.0 for row in (taken, later)] == [True, False], (
            'the first case never wrote a file and the second did, or the two schemas were never in question'
        )
        files = pl.concat(
            pl.read_parquet(tmp_path / case / 'answer' / 'metrics.parquet') for case in ('case', 'written')
        )
        assert files.columns == list(Metrics._fields), "the file carries the type's columns, in its order"
        assert files.height == 2, 'one row per solve, and the two files a warehouse globs are one table'

    @pytest.mark.parametrize('sweep', [False, True], ids=['one solve', 'a sweep'])
    def test_every_archive_records_each_solve_in_the_same_columns(
        self, sweep, dispatch_yaml, dispatch_table_inputs, tmp_path
    ):
        """A solve writes one record and a sweep one per slice, and a glob over either reads one schema."""
        out = tmp_path / 'run'
        if sweep:
            sources = {**dispatch_table_inputs, 'load': load_by_scenario(['low', 'high', 'mid'])}
            sps.solve_over(dispatch_yaml, sources, sps.EachLabel('scenario'), archive=out)
        else:
            sps.solve(dispatch_yaml, dispatch_table_inputs, archive=out).close()

        assert Record._fields[-len(Provenance._fields) :] == Provenance._fields, 'Record ends in Provenance, in order'
        for table, row_type in (('record', Record), ('metrics', Metrics)):
            files = (
                sorted((out / 'answer' / table).glob('*.parquet')) if sweep else [out / 'answer' / f'{table}.parquet']
            )
            assert len(files) == (3 if sweep else 1), f'{table}: one file per solve'
            assert pl.read_parquet(files).columns == list(row_type._fields), f'{table}: the columns the type declares'

    def test_an_archive_stamps_its_name_its_layout_and_when_the_solve_returned(
        self, dispatch_yaml, dispatch_table_inputs, tmp_path
    ):
        """A warehouse of runs is keyed by the run and ordered by the time, and a reader drops the run again."""
        before = datetime.now(UTC)
        out = tmp_path / 'nightly-2026-09-10.zip'
        with sps.solve(dispatch_yaml, dispatch_table_inputs, archive=out) as solved:
            reached, live = solved.solved_at, solved.primal('p')
        case = sps.read_archive(out, tmp_path / 'out')
        record = pl.read_parquet(tmp_path / 'out' / 'answer' / 'record.parquet')
        tables = sorted((tmp_path / 'out').rglob('*.parquet'))

        assert record[RUN].to_list() == ['nightly-2026-09-10'], "the archive's own name, suffix dropped"
        assert sps.read_archive(out).record.specsolve_run == 'nightly-2026-09-10', 'and the answer read back says it'
        assert record['solved_at'].item() == reached, 'and when the solver returned, as the result reports it'
        assert before <= record['solved_at'].item() <= datetime.now(UTC), 'which is a real clock, not a placeholder'
        assert {
            table.relative_to(tmp_path / 'out').as_posix(): pl.read_parquet(table)[RUN].unique().to_list()
            for table in tables
        } == {table.relative_to(tmp_path / 'out').as_posix(): ['nightly-2026-09-10'] for table in tables}, (
            'every table carries the archive name, sources and answer tables alike'
        )
        assert case.primal('p').equals(live), 'a table read back is the table the solve returned'
        assert all(RUN not in source.columns for source in case.sources.values()), 'a source read back is the one given'
        assert json.loads((tmp_path / 'out' / 'answer' / 'format.json').read_text()) == {
            'layout': ANSWER_LAYOUT,
            'specsolve': sps.__version__,
            'outputs': [],
        }, 'the layout this package writes, the version that wrote it and the outputs it carries, none by default'


def _known_to_highs(name):
    import highspy

    status, _ = highspy.Highs().getOptionValue(name)
    return status == highspy.HighsStatus.kOk


def _known_to_gurobi(name):
    import gurobipy

    return name in {parameter.casefold() for parameter in dir(gurobipy.GRB.Param)}


def _known_to_xpress(name):
    import xpress

    try:
        xpress.problem().getControl(name)
    except (xpress.InterfaceError, xpress.ModelError):
        return False
    return True


class TestTheProvenanceARecordCarries:
    @pytest.mark.parametrize('scale', [pytest.param(1.0, id='with-values'), pytest.param(100.0, id='infeasible')])
    def test_a_record_names_the_solver_and_the_packages_that_produced_it(
        self, dispatch_yaml, dispatch_table_inputs, tmp_path, scale
    ):
        """An archive says what to install to solve it again, and an answer with no values reads back on its own."""
        inputs = {**dispatch_table_inputs, 'load': dispatch_table_inputs['load'].with_columns(pl.col('value') * scale)}
        options = {'time_limit': 60.0, 'presolve': 'on'}
        with sps.solve(dispatch_yaml, inputs, solver_options=options, archive=tmp_path / 'case') as solved:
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

    @pytest.mark.parametrize(
        ('name', 'package', 'known'),
        [
            pytest.param('highs', 'highspy', _known_to_highs, id='highs'),
            pytest.param('gurobi', 'gurobipy', _known_to_gurobi, id='gurobi'),
            pytest.param('xpress', 'xpress', _known_to_xpress, id='xpress'),
        ],
    )
    def test_every_recorded_option_is_written_casefolded_and_is_one_the_solver_knows(self, name, package, known):
        """A caller's option is casefolded before the lookup, and a misspelt name on the list records nothing."""
        listed = sorted(SOLVERS[name].recorded_options)
        assert [option for option in listed if option != option.casefold()] == [], f'{name} records casefolded names'
        pytest.importorskip(package)
        assert [option for option in listed if not known(option)] == [], f'every option {name} records it takes'

    @pytest.mark.parametrize(
        ('solver', 'options', 'also_record', 'written'),
        [
            pytest.param('highs', None, (), '{}', id='no-options-is-an-empty-object-not-null'),
            pytest.param('highs', {'time_limit': math.inf}, (), '{"time_limit": "inf"}', id='inf'),
            pytest.param('highs', {'time_limit': -math.inf}, (), '{"time_limit": "-inf"}', id='minus-inf'),
            pytest.param('highs', {'time_limit': math.nan}, (), '{"time_limit": "nan"}', id='nan'),
            pytest.param('highs', {'time_limit': np.int64(4)}, (), '{"time_limit": 4}', id='numpy-int'),
            pytest.param('highs', {'time_limit': np.float64(0.5)}, (), '{"time_limit": 0.5}', id='numpy-float'),
            pytest.param(
                'highs',
                {'log_file': 'inf', 'time_limit': math.inf},
                ['log_file'],
                '{"log_file": "inf", "time_limit": "inf"}',
                id='a-file-named-inf-beside-an-infinite-limit',
            ),
            *(
                pytest.param(
                    'gurobi',
                    {option: 'hunter2', 'TimeLimit': 60},
                    (),
                    json.dumps(dict(sorted({option: '<not recorded>', 'TimeLimit': 60}.items()))),
                    id=option,
                )
                for option in (
                    'WLSAccessID', 'WLSSecret', 'LicenseID', 'CSAPIAccessID', 'CSAPISecret', 'ServerPassword',
                    'CloudAccessID', 'CloudSecretKey', 'SomeParameterAFutureGurobiAdds',
                )
            ),
        ],
    )  # fmt: skip
    def test_the_recorded_options_are_json_every_reader_decodes_and_settings_hand_back_unconverted(
        self, solver, options, also_record, written
    ):
        """``math.inf`` was written ``Infinity``, a ``numpy.int64`` ``"4"``, and a Gurobi licence kept its value."""
        if solver == 'gurobi':
            pytest.importorskip('gurobipy')
        recorded = _provenance(solver, options, also_record=also_record)
        assert recorded.solver_options == written, 'one JSON object, non-finite by name, off-list gone'
        assert pl.Series([written]).str.json_decode().to_list() == [json.loads(written)], 'polars decodes it too'
        assert settings_of(recorded, 'this answer')['solver_options'] == json.loads(written), 'every value as recorded'

    @pytest.mark.parametrize(
        ('also_record', 'written'),
        [
            pytest.param(None, '<not recorded>', id='not-named'),
            pytest.param(['mip_max_nodes'], 1000, id='named'),
            pytest.param(['MIP_MAX_NODES'], 1000, id='named-in-another-letter-case'),
        ],
    )
    def test_a_caller_names_an_option_to_record_beside_the_solvers_list(
        self, dispatch_yaml, dispatch_table_inputs, tmp_path, also_record, written
    ):
        """`mip_max_nodes` is on no list, so only the caller's naming it keeps its value."""
        options = {'time_limit': 60.0, 'mip_max_nodes': 1000}
        case = tmp_path / 'case'
        sps.solve(dispatch_yaml, dispatch_table_inputs, solver_options=options, also_record=also_record, archive=case)
        row = pl.read_parquet(case / 'answer' / 'record.parquet').row(0, named=True)
        assert json.loads(row['solver_options']) == {'mip_max_nodes': written, 'time_limit': 60.0}, (
            'a listed option keeps its value either way; the named one keeps it only when named'
        )


class TestSolvingAgainWithTheRecordedSettings:
    def test_an_archived_answer_solves_again_once_a_value_it_did_not_keep_is_given(
        self, dispatch_yaml, dispatch_table_inputs, tmp_path
    ):
        """The spec, the sources and the settings are all a solve takes, and `<not recorded>` stands where no value was."""
        options = {'time_limit': math.inf, 'mip_max_nodes': 1000}
        sps.solve(dispatch_yaml, dispatch_table_inputs, solver_options=options, archive=tmp_path / 'case').close()
        archived = sps.read_archive(tmp_path / 'case')
        settings = archived.solver_settings

        assert settings == {
            'solver_name': 'highs',
            'solver_options': {'mip_max_nodes': '<not recorded>', 'time_limit': 'inf'},
        }, 'the solver and every option it recorded, an option off every list by its name alone'
        with pytest.raises(sps.errors.SpecsolveError, match=r"'mip_max_nodes'.*also_record"):
            sps.solve(archived.spec, archived.sources, **settings)
        given = {**settings['solver_options'], 'mip_max_nodes': 1000}
        with sps.solve(archived.spec, archived.sources, solver_name='highs', solver_options=given) as again:
            assert again.objective == archived.objective
            assert again.provenance.solver_options == archived.provenance.solver_options
        with pytest.raises(sps.errors.SpecsolveError, match='records no solver'):
            settings_of(NO_PROVENANCE, 'this answer')

    @pytest.mark.parametrize(
        ('verb', 'options', 'also_record', 'refusal'),
        [
            *(
                pytest.param(
                    verb,
                    {'time_limit': 60.0, 'mip_max_nodes': '<not recorded>'},
                    None,
                    r"'mip_max_nodes'.*also_record",
                    id=f'{verb}-handed-a-value-not-recorded',
                )
                for verb in ('solve', 'solve_over', 'Model.solve')
            ),
            pytest.param(
                'solve', {}, 'mip_max_nodes', r"also_record=\['mip_max_nodes'\]", id='a-bare-string-to-record'
            ),
        ],
    )
    def test_options_no_solve_should_run_on_are_refused_by_name(
        self, verb, options, also_record, refusal, dispatch_yaml, dispatch_table_inputs
    ):
        """A value nobody chose, or a string that would name each of its letters, is refused at every verb."""
        with pytest.raises(sps.errors.SpecsolveError, match=refusal):
            if verb == 'solve':
                sps.solve(dispatch_yaml, dispatch_table_inputs, solver_options=options, also_record=also_record)
            elif verb == 'solve_over':
                swept = {**dispatch_table_inputs, 'load': load_by_scenario(['low', 'high'])}
                sps.solve_over(dispatch_yaml, swept, sps.EachLabel('scenario'), solver_options=options)
            else:
                with sps.build(dispatch_yaml, dispatch_table_inputs) as model:
                    model.solve(solver_options=options)

    def test_a_sweep_solves_again_with_the_settings_every_slice_recorded_and_no_other(
        self, dispatch_yaml, dispatch_table_inputs
    ):
        """The sweep forwards options and names to each slice, and slices solved apart can disagree."""
        sources = {**dispatch_table_inputs, 'load': load_by_scenario(['low', 'high'])}
        options = {'time_limit': 60.0, 'mip_max_nodes': 1000}
        axis = sps.EachLabel('scenario')
        sweep = sps.solve_over(dispatch_yaml, sources, axis, solver_options=options, also_record=['mip_max_nodes'])

        assert sweep.records['solver_options'].to_list() == ['{"mip_max_nodes": 1000, "time_limit": 60.0}'] * 2, (
            'both slices keep the value the caller named'
        )
        assert sweep.solver_settings == {'solver_name': 'highs', 'solver_options': options}, (
            'the one setting every slice recorded'
        )
        again = sps.solve_over(sweep.spec, sources, sweep.axis, **sweep.solver_settings)
        assert again.records['objective'].to_list() == sweep.records['objective'].to_list()

        mixed = sweep.records.with_columns(
            pl.when(pl.int_range(pl.len()) == 0)
            .then(pl.lit('{"time_limit": 60.0}'))
            .otherwise(pl.col('solver_options'))
            .alias('solver_options')
        )
        with pytest.raises(sps.errors.SpecsolveError, match='2 different solver settings'):
            _ = replace(sweep, records=mixed).solver_settings
