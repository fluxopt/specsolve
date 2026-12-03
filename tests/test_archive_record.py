"""What an archive records of each solve: its cost, the solver and packages that answered, and the settings to redo it.

Every claim is about the record and the metrics beside an answer; ``test_archive.py`` holds what an archive is.
"""

from __future__ import annotations

import json
import math
from dataclasses import replace
from importlib.metadata import version
from typing import TYPE_CHECKING

import polars as pl
import pytest

import specsolve as sps
from specsolve._sinks import SOLVERS
from specsolve.types import Metrics, Provenance, Record
from tests.conftest import load_by_scenario

if TYPE_CHECKING:
    from pathlib import Path


class TestWhatAnArchiveRecordsOfEachSolve:
    """The record and the metrics: one row per solve, in the same columns whatever kind of run wrote it."""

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

    @pytest.mark.parametrize('scale', [pytest.param(1.0, id='with-values'), pytest.param(100.0, id='infeasible')])
    def test_a_record_names_the_solver_and_the_packages_that_produced_it(
        self, dispatch_yaml: Path, dispatch_table_inputs, tmp_path: Path, scale: float
    ) -> None:
        """An archive says what to install to solve it again, and an answer with no values reads back on its own."""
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
        """A caller's option is casefolded before the lookup, so a list element with a capital never matches."""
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
        """The spec, the sources and the settings are all a solve takes, so an archive asks its question again whole."""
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

    def test_highs_solves_again_with_an_infinite_option_read_back_as_the_string(
        self, dispatch_yaml: Path, dispatch_table_inputs, tmp_path: Path
    ) -> None:
        sps.solve(
            dispatch_yaml, dispatch_table_inputs, solver_options={'time_limit': math.inf}, archive=tmp_path / 'case'
        ).close()
        archived = sps.read_archive(tmp_path / 'case')
        with sps.solve(archived.spec, archived.sources, **archived.solver_settings) as again:
            assert again.objective == archived.objective

    @pytest.mark.parametrize('verb', ['solve', 'solve_over', 'Model.solve'])
    def test_a_value_an_archive_did_not_keep_is_refused_by_name(
        self, verb: str, dispatch_yaml: Path, dispatch_table_inputs
    ) -> None:
        """`<not recorded>` stands where no value was kept; a solve handed it would run on a setting nobody chose."""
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
