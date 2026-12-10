"""What an archive records of each solve: its cost, the solver and packages that answered, and the settings to redo it, from the inside: these tests patch a function or read a private name."""

from __future__ import annotations

import json
import math
from datetime import UTC, datetime
from typing import TYPE_CHECKING

import numpy as np
import polars as pl
import pytest

import specsolve as sps
from specsolve._answer import Answer
from specsolve._answer.layout import ANSWER_LAYOUT
from specsolve._answer.records import Provenance, Record, settings_of
from specsolve._answer.result import Result
from specsolve._names import InternalColumn
from specsolve.types import Metrics, Model
from tests.conftest import load_by_scenario

if TYPE_CHECKING:
    from pathlib import Path


@pytest.fixture
def model(dispatch_yaml: Path, dispatch_table_inputs) -> Model:
    return sps.build(dispatch_yaml, dispatch_table_inputs)


def _provenance(
    model: Model, solver_name: str, solver_options: dict[str, object] | None, also_record: tuple[str, ...] = ()
) -> Provenance:
    """What a solve on *solver_name* with *solver_options* records, without the solve."""
    answer = Result(Answer(Record.of('optimal', 0.0, has_primal=True, solved_at=None)))
    return model._with_record_fields(answer, solver_name, solver_options, also_record).provenance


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
            InternalColumn.RUN,
            'slice_axis',
            'slice',
        ), (
            'the sizes, the counters, one clock per phase in the order the phases run, the run that took them, '
            'then the sweep slice, null here'
        )
        written = pl.read_parquet(tmp_path / 'case' / 'answer' / 'metrics.parquet')
        assert written.columns == list(Metrics._fields), "and the file carries the type's columns, in its order"
        assert written.height == 1, 'one solve writes one row'
        assert (taken.solves, taken.solver_instances) == (1, 1), (
            'sps.solve builds the model it solves, so the row covers that one solve and its one load'
        )
        assert taken.build_seconds > 0.0, 'the build ran, so its clock is not the zero that says a phase did not'

    def test_an_archive_whose_metrics_are_short_of_a_column_is_refused_by_name(
        self, dispatch_yaml: Path, dispatch_table_inputs, tmp_path: Path
    ) -> None:
        """A member short of a column is refused by name; the layout stamp does not catch it."""
        sps.solve(dispatch_yaml, dispatch_table_inputs, archive=tmp_path / 'case')
        metrics = tmp_path / 'case' / 'answer' / 'metrics.parquet'
        pl.read_parquet(metrics).drop('write_seconds').write_parquet(metrics)

        with pytest.raises(
            sps.errors.LayoutError, match=r"Metrics row that is short of \['write_seconds'\]"
        ) as excinfo:
            sps.read_archive(tmp_path / 'case')
        assert 'solve the model again' in str(excinfo.value), 'and the message names the way out'

    def test_an_archive_stamps_its_own_name_and_when_the_solve_returned(
        self, dispatch_yaml: Path, dispatch_table_inputs, tmp_path: Path
    ) -> None:
        """The two columns a warehouse of runs is keyed and ordered by."""
        before = datetime.now(UTC)
        with sps.solve(dispatch_yaml, dispatch_table_inputs, archive=tmp_path / 'nightly-2026-09-10.zip') as solved:
            reached = solved.solved_at
        sps.read_archive(tmp_path / 'nightly-2026-09-10.zip', tmp_path / 'out')
        record = pl.read_parquet(tmp_path / 'out' / 'answer' / 'record.parquet')

        assert record[InternalColumn.RUN].to_list() == ['nightly-2026-09-10'], "the archive's own name, suffix dropped"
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
            table.relative_to(tmp_path / 'out').as_posix(): pl.read_parquet(table)[InternalColumn.RUN]
            .unique()
            .to_list()
            for table in tables
        } == {table.relative_to(tmp_path / 'out').as_posix(): ['nightly-2026-09-10'] for table in tables}, (
            'every table carries the archive name, sources and answer tables alike'
        )
        assert case.primal('p').equals(live), 'a table read back is the table the solve returned'
        assert all(InternalColumn.RUN not in source.columns for source in case.sources.values()), (
            'and a source read back is the table given'
        )


class TestTheProvenanceARecordCarries:
    """The solver, the packages and the options that produced an answer are in its record."""

    def test_an_archived_answer_is_stamped_with_its_layout_and_the_specsolve_that_wrote_it(
        self, dispatch_yaml: Path, dispatch_table_inputs, tmp_path: Path
    ) -> None:
        """The version is what a later reader names when it refuses a layout it no longer reads."""
        sps.solve(dispatch_yaml, dispatch_table_inputs, archive=tmp_path / 'solution')
        out = tmp_path / 'solution' / 'answer'

        assert json.loads((out / 'format.json').read_text()) == {
            'layout': ANSWER_LAYOUT,
            'specsolve': sps.__version__,
            'outputs': [],
        }, (
            'the layout this package writes, beside the version that wrote it and the outputs it carries, '
            'none by default'
        )

    def test_a_solve_with_no_options_records_an_empty_object(self, model: Model) -> None:
        """No options is a fact about the solve, so it is written, not left null."""
        assert _provenance(model, 'highs', None).solver_options == '{}', 'null is kept for a record no solve wrote'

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
    def test_the_recorded_options_are_json_every_reader_decodes(
        self, model: Model, value: object, decoded: object
    ) -> None:
        """``math.inf``, HiGHS's default, was written as ``Infinity``, not JSON, and a ``numpy.int64`` as ``"4"``."""
        written = _provenance(model, 'highs', {'time_limit': value}).solver_options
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
    def test_an_option_off_the_solvers_list_is_recorded_by_name_alone(self, model: Model, option: str) -> None:
        """Gurobi takes licence credentials as options, so only a listed option keeps its value, in any letter case."""
        pytest.importorskip('gurobipy')
        written = json.loads(_provenance(model, 'gurobi', {option: 'hunter2', 'TimeLimit': 60}).solver_options or '')
        assert written == {option: '<not recorded>', 'TimeLimit': 60}, (
            'the value is gone, the key and the listed option stay'
        )


class TestSolvingAgainWithTheRecordedSettings:
    def test_the_settings_are_the_record_with_nothing_converted(self, model: Model) -> None:
        """The record writes `time_limit=inf` and a file name `inf` alike, so reading one back as a number guesses."""
        written = _provenance(model, 'highs', {'log_file': 'inf', 'time_limit': math.inf}, also_record=('log_file',))

        assert settings_of(written, 'this answer')['solver_options'] == {'log_file': 'inf', 'time_limit': 'inf'}, (
            'every value as the record holds it'
        )

    def test_an_answer_no_solve_wrote_has_no_settings_to_solve_with(self) -> None:
        with pytest.raises(sps.errors.SpecsolveError, match='records no solver'):
            settings_of(Provenance(), 'this answer')
