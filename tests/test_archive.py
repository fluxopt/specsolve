"""``archive=``: a spec, its data and its answer as one file, and back.

What attaches from the archive is what attached from the caller's own tables, over every ported instance.
"""

from __future__ import annotations

import shutil
import zipfile
from typing import TYPE_CHECKING

import polars as pl
import pytest
from mathspec import to_spec

import specsolve as sps
from tests.conftest import (
    DISPATCH_GENERATORS,
    expanded,
    load_by_scenario,
    override,
    port_sources,
    port_spec,
    raw_of,
    rolling_archive,
)
from tests.models import (
    ARCHIVE_CATALOGED,
    ARCHIVE_IN_ANOTHER_LAYOUT,
    CARRIED_AXIS,
    INFEASIBLE,
    WINDOW,
    archive_cataloged_sources,
    archive_columns_of,
    archive_question,
    archive_restamped,
    archive_written,
    span_sources,
)

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path


#: An integer variable, which leaves the duals undefined, and an expression that reads one, which cannot be evaluated.
INTEGER = {
    'dimensions': {'t': {'dtype': 'int', 'ordered': True}},
    'parameters': {'load': {'dims': ['t']}},
    'variables': {'p': {'dims': ['t'], 'bounds': {'lower': 0}, 'domain': 'integer'}},
    'constraints': {'meet': {'dims': ['t'], 'expression': 'p >= load'}},
    'expressions': {'twice': '2 * p', 'price': 'dual(meet)'},
    'objective': {'sense': 'minimize', 'expression': 'sum(p)'},
}
INTEGER_SOURCES = {'t': range(2), 'load': [1.5, 2.5]}


@pytest.fixture
def dispatch_archived(dispatch_yaml, dispatch_table_inputs, tmp_path):
    """The dispatch model solved with its archive at ``solution/``, closed after the test."""
    with sps.solve(dispatch_yaml, dispatch_table_inputs, archive=tmp_path / 'solution') as result:
        yield result, tmp_path / 'solution'


class TestAnArchivedSolution:
    """An answer written to disk reads back as the result it was."""

    def test_an_archived_solution_holds_every_kind_it_answered_with(self, dispatch_archived, dispatch_yaml):
        """Every kind the solve answered with, tidy, as `answer/<kind>/<name>.parquet`."""
        dispatch_result, archive = dispatch_archived
        assert dispatch_result.is_ok
        out = archive / 'answer'
        table = pl.read_parquet(out / 'primal' / 'p.parquet')
        assert set(table.columns) == {'snapshot', 'generator', 'value', 'specsolve_run'}, (
            'the tidy columns, and the run every archived table carries'
        )
        assert table.height == dispatch_result.primal('p').height
        assert {p.stem for p in (out / 'dual').iterdir()} == set(sps.check(dispatch_yaml).constraints), (
            'one dual file per constraint'
        )

    def test_an_archived_solution_says_how_it_terminated(self, dispatch_archived):
        """The record beside the tables, as the row a sweep writes per slice."""
        dispatch_result, archive = dispatch_archived
        record = pl.read_parquet(archive / 'answer' / 'record.parquet')
        assert record.columns == [
            'status',
            'termination_condition',
            'objective',
            'has_primal',
            'dual_bound',
            'optimality_gap',
            'solved_at',
            'specsolve_run',
            'slice_axis',
            'slice',
            'solver',
            'solver_version',
            'solver_options',
            'specsolve_version',
            'mathspec_version',
        ], 'the columns a sweep writes per slice, the slice null'
        assert record.height == 1, 'one solve, one row'
        assert record.row(0, named=True) == {
            'status': dispatch_result.status,
            'termination_condition': dispatch_result.termination_condition,
            'objective': dispatch_result.objective,
            'has_primal': dispatch_result.has_primal,
            'dual_bound': None,
            'optimality_gap': None,
            'solved_at': dispatch_result.solved_at,
            'specsolve_run': 'solution',
            'slice_axis': None,
            'slice': None,
            **dispatch_result.provenance._asdict(),
        }, 'the row carries what the result itself reports, not a second reading of the solve'

    def test_an_export_writes_the_kinds_the_solve_answered_with(self, tmp_path):
        """An integer variable leaves no duals, and an expression that reads one no value, so the export has neither (#2386)."""
        with sps.solve(INTEGER, INTEGER_SOURCES, archive=tmp_path / 'case') as result:
            out = tmp_path / 'case' / 'answer'
            with pytest.raises(sps.errors.SpecsolveError):
                result.evaluate('price')
            with pytest.raises(sps.errors.SpecsolveError, match='integer'):
                result.to_dataset(kind='dual')
        assert sorted(p.name for p in out.iterdir()) == [
            'expression',
            'format.json',
            'metrics.parquet',
            'primal',
            'reasons.parquet',
            'record.parquet',
        ], (
            'no dual/ — there are none to write, and reasons.parquet says so; no activity/, which was not asked for; '
            'no spec.yaml, which the archive holds once, beside answer/'
        )
        assert [p.name for p in (out / 'expression').iterdir()] == ['twice.parquet'], 'the one that evaluated'
        assert pl.read_parquet(out / 'expression' / 'twice.parquet')['value'].to_list() == [4.0, 6.0], (
            'twice the integer dispatch that meets 1.5 and 2.5'
        )

    def test_an_archived_solution_carries_the_activities_it_was_asked_for(
        self, dispatch_yaml, dispatch_table_inputs, tmp_path
    ):
        """An answer asked for its activities archives the value of each row's terms, and reads it back."""
        with sps.solve(dispatch_yaml, dispatch_table_inputs, outputs={'activity'}, archive=tmp_path / 'case') as result:
            out = tmp_path / 'case' / 'answer'
            constraints = set(sps.check(dispatch_yaml).constraints)
            assert {p.stem for p in (out / 'activity').iterdir()} == constraints, 'one activity file per constraint'
            loaded = sps.read_archive(tmp_path / 'case')
            for name in constraints:
                written = pl.read_parquet(out / 'activity' / f'{name}.parquet').drop('specsolve_run')
                assert written.equals(result.activity(name))
                assert loaded.activity(name).equals(result.activity(name))

    def test_an_archived_solution_says_why_a_kind_is_absent(self, tmp_path):
        """An absence is a fact about the answer, so it is written down with its reason."""
        with sps.solve(INTEGER, INTEGER_SOURCES, archive=tmp_path / 'case') as result:
            with pytest.raises(sps.errors.SpecsolveError) as no_dual:
                result.dual('meet')
            with pytest.raises(sps.errors.SpecsolveError) as no_price:
                result.evaluate('price')

        absent = pl.read_parquet(tmp_path / 'case' / 'answer' / 'reasons.parquet').drop('specsolve_run')
        assert absent.columns == ['kind', 'name', 'reason'], 'the kind, what is missing under it, and why'
        assert absent.sort('kind', 'name').rows() == [
            ('dual', '', str(no_dual.value)),
            ('expression', 'price', str(no_price.value)),
        ], 'the whole kind for the duals, one name for the expression, each with the sentence the reader gives'

    def test_an_archived_expression_with_no_value_refuses_with_its_reason(self, tmp_path):
        """A declared expression the solve could not value reads back as the same refusal, alone and in a dataset."""
        pytest.importorskip('xarray')
        with (
            sps.solve(INTEGER, INTEGER_SOURCES, archive=tmp_path / 'case') as result,
            pytest.raises(sps.errors.SpecsolveError) as no_price,
        ):
            result.evaluate('price')
        loaded = sps.read_archive(tmp_path / 'case')

        with pytest.raises(sps.errors.SpecsolveError) as read_back:
            loaded.evaluate('price')
        assert str(read_back.value) == str(no_price.value), 'the reason the solve gave, read off the archive'
        with pytest.raises(sps.errors.SpecsolveError) as in_a_dataset:
            loaded.to_dataset(kind='expression')
        assert str(in_a_dataset.value) == str(no_price.value), 'a dataset of every expression asks for it too'

    def test_an_archived_solution_reads_back_as_the_result_it_was(self, dispatch_archived, dispatch_yaml):
        """Every reader answers what it answered, off the directory rather than a session."""
        dispatch_result, archive = dispatch_archived
        loaded = sps.read_archive(archive)

        assert (loaded.status, loaded.termination_condition) == (
            dispatch_result.status,
            dispatch_result.termination_condition,
        ), 'the outcome as recorded, on both axes'
        assert loaded.objective == dispatch_result.objective
        assert loaded.has_primal
        program = sps.check(dispatch_yaml)
        for name in program.variables:
            assert loaded.primal(name).equals(dispatch_result.primal(name))
        for name in program.constraints:
            assert loaded.dual(name).equals(dispatch_result.dual(name))

    def test_a_result_read_back_gives_the_reason_the_solve_gave(self, tmp_path):
        """An absence reads back as the sentence, not as an unknown name."""
        with sps.solve(INTEGER, INTEGER_SOURCES, archive=tmp_path / 'case') as result:
            loaded = sps.read_archive(tmp_path / 'case')
            with pytest.raises(sps.errors.SpecsolveError) as no_dual:
                result.dual('meet')
            with pytest.raises(sps.errors.SpecsolveError) as no_price:
                result.evaluate('price')

        assert loaded.evaluate('twice').equals(pl.DataFrame({'t': [0, 1], 'value': [4.0, 6.0]}))
        with pytest.raises(sps.errors.SpecsolveError) as loaded_no_dual:
            loaded.dual('meet')
        with pytest.raises(sps.errors.SpecsolveError) as loaded_no_price:
            loaded.evaluate('price')
        assert 'integer' in str(no_dual.value), 'the solve left no dual because the model is integer'
        assert str(loaded_no_dual.value) == str(no_dual.value), (
            'the dual refuses for the reason it refused in the process that solved'
        )
        assert str(loaded_no_price.value) == str(no_price.value), (
            'the expression names the same reason it named in the process that solved'
        )

    def test_a_solve_that_left_no_values_reads_back_and_still_has_none(self, tmp_path):
        """A run that did not solve is an answer, and reads back as that answer."""
        sps.solve(*INFEASIBLE.inputs, archive=tmp_path / 'infeasible')
        loaded = sps.read_archive(tmp_path / 'infeasible')
        assert loaded.termination_condition == 'infeasible'
        assert not loaded.has_primal, 'the record says the solve produced none, so no reader is offered any'
        assert loaded.objective != loaded.objective, 'nan, as the solve reported it'
        with pytest.raises(sps.errors.NoSolutionError, match='infeasible'):
            loaded.primal('p')

    def test_an_archive_whose_answer_has_no_record_is_refused(self, dispatch_archived):
        _, archive = dispatch_archived
        (archive / 'answer' / 'record.parquet').unlink()
        with pytest.raises(sps.errors.LayoutError, match=r'record\.parquet'):
            sps.read_archive(archive)

    def test_an_answer_read_whole_outlives_the_directory_and_a_scanned_one_does_not(self, dispatch_archived):
        """`read_archive` holds the values when it returns; `scan_archive` reads each table when asked."""
        dispatch_result, saved = dispatch_archived
        loaded = sps.read_archive(saved)
        scanned = sps.scan_archive(saved)
        expected = dispatch_result.primal('p')
        assert scanned.primal('p').equals(expected), 'both read the same answer while the directory is there'
        shutil.rmtree(saved)

        assert loaded.primal('p').equals(expected), 'the answer read whole was in memory before the files went'
        with pytest.raises(FileNotFoundError):
            scanned.primal('p')

    def test_a_scanned_answer_reads_its_tables_at_the_call_that_asks(self, dispatch_archived):
        """A scan returns what the file holds at the read; a read, what it had at the read."""
        dispatch_result, saved = dispatch_archived
        loaded = sps.read_archive(saved)
        scanned = sps.scan_archive(saved)
        was = dispatch_result.primal('p')
        was.with_columns(pl.col('value') * 2).write_parquet(saved / 'answer' / 'primal' / 'p.parquet')

        assert scanned.primal('p')['value'].to_list() == (was['value'] * 2).to_list(), (
            'the scan reads the file it finds'
        )
        assert loaded.primal('p').equals(was), 'and the answer read whole is what the file had at the read'

    def test_read_back_is_in_index_order_and_stays_there(self, dispatch_yaml, dispatch_table_inputs, tmp_path):
        """A read states its order: row-major over the dimensions sorted by name, each in its data's label order."""
        sources = dispatch_table_inputs
        generators = list(sources['p_max']['generator'])
        with sps.solve(dispatch_yaml, sources) as result:
            first = result.primal('p')
            assert first.equals(result.primal('p')), 'a second read agrees, to the row'

            by_declaration = first.with_columns(
                pl.col('generator').replace_strict(generators, range(len(generators))).alias('ord')
            )
            assert by_declaration.equals(by_declaration.sort('ord', 'snapshot'))

        for i in range(3):
            sps.solve(dispatch_yaml, sources, archive=tmp_path / str(i) / 'solution')
        written = [(tmp_path / str(i) / 'solution' / 'answer' / 'primal' / 'p.parquet').read_bytes() for i in range(3)]
        assert len(set(written)) == 1, 'the same model and data archive the same bytes'


class TestAnArchiveHoldsTheSpecAndTheDataThatSolved:
    """What an archive writes of its sources is what the solve read, and it solves again to the same answer."""

    def test_the_round_trip_solves_to_the_same_objective(
        self, dispatch_yaml: Path, dispatch_table_inputs, tmp_path: Path
    ) -> None:
        archive = archive_written(dispatch_yaml, dispatch_table_inputs, tmp_path / 'dispatch.zip')
        with (
            sps.solve(dispatch_yaml, dispatch_table_inputs) as direct,
            sps.solve(*archive_question(sps.read_archive(archive, tmp_path / 'out'))) as unpacked,
        ):
            assert unpacked.objective == pytest.approx(direct.objective, rel=1e-9), (
                'the archive builds the model the tables did'
            )

    def test_labels_given_as_an_iterator_are_archived_as_the_solve_read_them(
        self, dispatch_yaml: Path, dispatch_table_inputs, tmp_path: Path
    ) -> None:
        """The archive read the sources a second time after the solve, so a one-shot iterator came back empty."""
        sources = {**dispatch_table_inputs, 'generator': iter(DISPATCH_GENERATORS)}
        archive = archive_written(dispatch_yaml, sources, tmp_path / 'dispatch')

        held = pl.read_parquet(archive / 'sources' / 'generator.parquet')
        assert held['generator'].to_list() == list(DISPATCH_GENERATORS), 'the labels the build read, in label order'

    def test_a_path_rewritten_after_the_build_is_archived_as_the_table_the_solve_read(
        self, dispatch_yaml: Path, dispatch_table_inputs, tmp_path: Path
    ) -> None:
        """The archive read a path again after the solve, so a file rewritten meanwhile was archived as rewritten."""
        path = tmp_path / 'load.parquet'
        dispatch_table_inputs['load'].write_parquet(path)
        with sps.build(dispatch_yaml, {**dispatch_table_inputs, 'load': str(path)}) as model:
            dispatch_table_inputs['load'].with_columns(pl.col('value') * 0.5).write_parquet(path)
            with model.solve(archive=tmp_path / 'dispatch'):
                pass

        held = pl.read_parquet(tmp_path / 'dispatch' / 'sources' / 'load.parquet')
        assert held['value'].to_list() == dispatch_table_inputs['load']['value'].to_list(), (
            'the values the build read, not the ones the file holds now'
        )

    def test_an_updated_model_archives_the_data_it_actually_answered(
        self, dispatch_yaml: Path, dispatch_table_inputs, tmp_path: Path
    ) -> None:
        """An update moves the question, and the archive holds the merged data."""
        halved = dispatch_table_inputs['load'].with_columns(pl.col('value') * 0.5)
        with sps.build(dispatch_yaml, dispatch_table_inputs) as model:
            before = model.solve().objective
            after = model.update({'load': halved}).solve(archive=tmp_path / 'updated.zip')
            assert after.objective != pytest.approx(before, rel=1e-9), (
                'the update moved the answer, or this proves nothing'
            )

        loaded = sps.read_archive(tmp_path / 'updated.zip', tmp_path / 'updated')
        with sps.solve(*archive_question(loaded)) as resolved:
            assert resolved.objective == pytest.approx(after.objective, rel=1e-9), (
                'the archived question is the updated one, so it re-solves to the answer it carries'
            )


class TestAZipAndADirectory:
    """An archive is a zip or a directory, and reads the same from either."""

    def test_unpack_lays_the_archive_out_in_the_directory(
        self, dispatch_yaml: Path, dispatch_table_inputs, tmp_path: Path
    ) -> None:
        archive = archive_written(dispatch_yaml, dispatch_table_inputs, tmp_path / 'dispatch.zip')
        spec, sources = archive_question(sps.scan_archive(archive, tmp_path / 'out'))

        assert sources == {k: tmp_path / 'out' / 'sources' / f'{k}.parquet' for k in dispatch_table_inputs}, (
            'every source comes back as the path it was extracted to, one per key'
        )
        assert all(p.is_file() for p in sources.values()), 'and each path is a file on disk'
        assert (tmp_path / 'out' / 'spec.yaml').is_file(), 'the file lands beside them, as the archive holds it'
        assert to_spec(tmp_path / 'out' / 'spec.yaml') == spec, 'and is the spec handed back'

    @pytest.mark.parametrize(
        ('members', 'says'),
        [
            pytest.param({'sources/load.parquet': b''}, "has no 'spec.yaml'", id='no-spec'),
            pytest.param(
                {'spec.yaml': b'', 'load.parquet': b''}, "holds ['load.parquet']", id='member-outside-sources'
            ),
            pytest.param({'spec.yaml': b'', 'sources/load.csv': b''}, "holds ['sources/load.csv']", id='not-parquet'),
        ],
    )
    def test_a_zip_outside_the_layout_is_refused(self, members: dict[str, bytes], says: str, tmp_path: Path) -> None:
        path = tmp_path / 'other.zip'
        with zipfile.ZipFile(path, 'w') as zipped:
            for name, data in members.items():
                zipped.writestr(name, data)
        with pytest.raises(sps.errors.LayoutError) as excinfo:
            archive_question(sps.read_archive(path, tmp_path / 'out'))
        assert says in str(excinfo.value), 'the message names what was found, and the layout archive= writes'
        assert not (tmp_path / 'out').exists(), 'nothing is extracted from a zip that is not an archive'

    def test_a_directory_archive_holds_what_the_zip_holds_and_is_read_where_it_lies(
        self, dispatch_yaml: Path, dispatch_table_inputs, tmp_path: Path
    ) -> None:
        """The suffix picks the container, and the container is all that differs."""
        sps.solve(dispatch_yaml, dispatch_table_inputs, archive=tmp_path / 'case.zip')
        sps.solve(dispatch_yaml, dispatch_table_inputs, archive=tmp_path / 'case')

        with zipfile.ZipFile(tmp_path / 'case.zip') as zipped:
            packed = sorted(zipped.namelist())
        spread = sorted(
            f.relative_to(tmp_path / 'case').as_posix() for f in (tmp_path / 'case').rglob('*') if f.is_file()
        )
        assert spread == packed, 'the same members, as files instead of packed'

        loose = sps.read_archive(tmp_path / 'case')
        unpacked = sps.read_archive(tmp_path / 'case.zip', tmp_path / 'out')
        assert loose.objective == unpacked.objective
        assert sps.scan_archive(tmp_path / 'case').sources['load'].parent.parent == tmp_path / 'case', (
            'a directory archive is scanned where it lies, so there is no second copy to keep alive'
        )

    @pytest.mark.parametrize(
        ('read', 'suffix', 'into', 'says'),
        [
            pytest.param(sps.scan_archive, '.zip', None, 'needs somewhere to unpack', id='scan-a-zip-with-no-into'),
            pytest.param(sps.scan_archive, '', 'anywhere', 'read where it lies', id='scan-a-directory-with-an-into'),
            pytest.param(sps.read_archive, '', 'anywhere', 'read where it lies', id='read-a-directory-with-an-into'),
        ],
    )
    def test_into_is_asked_for_exactly_where_something_must_be_unpacked_and_kept(
        self,
        read: Callable[..., sps.types.Result | sps.types.Sweep],
        suffix: str,
        into: str | None,
        says: str,
        dispatch_yaml: Path,
        dispatch_table_inputs,
        tmp_path: Path,
    ) -> None:
        """A scanned zip needs an `into` to unpack to; a directory has nothing to unpack."""
        out = tmp_path / f'case{suffix}'
        sps.solve(dispatch_yaml, dispatch_table_inputs, archive=out)
        with pytest.raises(sps.errors.LayoutError, match=says):
            read(out, None if into is None else tmp_path / into)

    def test_reading_a_zip_needs_nowhere_to_unpack_and_leaves_nothing_behind(
        self, dispatch_yaml: Path, dispatch_table_inputs, tmp_path: Path
    ) -> None:
        """What `read_archive` reads whole it does not read again, so the members are scratch."""
        sps.solve(dispatch_yaml, dispatch_table_inputs, archive=tmp_path / 'case.zip')
        beside_it = sorted(path.name for path in tmp_path.iterdir())

        case = sps.read_archive(tmp_path / 'case.zip')

        assert case.primal('p').height > 0, 'the answer came back with no directory named to read it off'
        assert sorted(path.name for path in tmp_path.iterdir()) == beside_it, (
            'and the unpacked members are gone, the zip beside them the only thing left'
        )

    def test_a_directory_that_already_holds_something_is_refused(
        self, dispatch_yaml: Path, dispatch_table_inputs, tmp_path: Path
    ) -> None:
        """An archive is written whole, so it never merges into what is there."""
        out = tmp_path / 'case'
        out.mkdir()
        (out / 'mine.txt').write_text('not an archive')
        with pytest.raises(sps.errors.LayoutError, match='already holds something'):
            sps.solve(dispatch_yaml, dispatch_table_inputs, archive=out)
        assert sorted(f.name for f in out.iterdir()) == ['mine.txt'], 'and what was there is untouched'


def _labels_of(held: Path) -> set[str]:
    """The columns of a table's file that hold labels: neither the value nor one specsolve adds."""
    return {column for column in archive_columns_of(held) if column != 'value' and not column.startswith('specsolve_')}


def _unpacked(packed: Path, into: Path) -> Path:
    with zipfile.ZipFile(packed) as archive:
        archive.extractall(into)
    return into


class TestAnArchiveLandsWhole:
    """A reader never meets an archive that is half written."""

    def test_a_refused_model_writes_nothing(self, dispatch_yaml: Path, dispatch_table_inputs, tmp_path: Path) -> None:
        out = tmp_path / 'dispatch.zip'
        with pytest.raises(sps.errors.DataError, match="no data provided for parameter 'cost'"):
            sps.solve(dispatch_yaml, {k: v for k, v in dispatch_table_inputs.items() if k != 'cost'}, archive=out)
        assert not out.exists(), 'a model that cannot be built writes no archive'

    def test_a_written_archive_leaves_no_staging_beside_it(
        self, dispatch_yaml: Path, dispatch_table_inputs, tmp_path
    ) -> None:
        """What a writer stages is its own to remove, in both containers."""
        for name in ('case', 'case.zip'):
            archive_written(dispatch_yaml, dispatch_table_inputs, tmp_path / name)
        assert sorted(path.name for path in tmp_path.iterdir()) == ['case', 'case.zip'], (
            'the staging each write allocated is gone, leaving the two archives alone'
        )


class TestACompiledProgramIsNotAModel:
    @pytest.mark.parametrize(
        'verb',
        [
            pytest.param(lambda spec, sources: sps.build(spec, sources), id='build'),
            pytest.param(lambda spec, sources: sps.solve(spec, sources), id='solve'),
            pytest.param(
                lambda spec, sources: sps.solve_over(spec, sources, sps.EachLabel('generator')), id='solve_over'
            ),
        ],
    )
    def test_a_compiled_program_is_not_a_model_any_verb_takes(
        self, verb, dispatch_yaml: Path, dispatch_table_inputs
    ) -> None:
        """Compiling has no inverse, so a Program is refused by `as_program`, before anything is built."""
        with pytest.raises(sps.errors.SpecsolveError, match='compiled Program is not a spec this takes'):
            verb(sps.check(dispatch_yaml), dispatch_table_inputs)

    def test_a_sweep_refuses_a_compiled_program_before_it_solves_a_slice(
        self, dispatch_yaml: Path, dispatch_table_inputs
    ) -> None:
        """A sweep refuses it in the same `as_program`, and before the first slice is taken."""
        sources = {**dispatch_table_inputs, 'load': load_by_scenario(['low', 'high'])}
        with pytest.raises(sps.errors.SpecsolveError, match='was compiled from'):
            sps.solve_over(sps.check(dispatch_yaml), sources, sps.EachLabel('scenario'), archive='never.zip')


class TestTheAnswerBesideTheQuestion:
    """An answer read back carries the spec, the sources and the axis it was solved with."""

    def test_an_archive_carries_the_answer_beside_the_question(
        self, dispatch_yaml: Path, dispatch_table_inputs, tmp_path: Path
    ) -> None:
        """The whole archive: what was asked, the data it was asked of, and what came back."""
        with sps.solve(dispatch_yaml, dispatch_table_inputs, archive=tmp_path / 'case.zip') as solved:
            loaded = sps.read_archive(tmp_path / 'case.zip', tmp_path / 'case')

            assert loaded.objective == solved.objective
            for name in to_spec(dispatch_yaml).program.variables:
                assert loaded.primal(name).equals(solved.primal(name))

        with sps.solve(*archive_question(loaded)) as resolved:
            assert resolved.objective == pytest.approx(loaded.objective, rel=1e-9), (
                'the question in the archive is the one its answer answered'
            )

    @pytest.mark.parametrize(
        'archive',
        [
            pytest.param(None, id='a regular sweep'),
            pytest.param('runs', id='a sweep into a directory'),
            pytest.param('runs.zip', id='a sweep into a zip'),
        ],
    )
    def test_a_sweep_carries_its_axis_and_its_sources_where_an_archive_holds_it(
        self, archive: str | None, dispatch_yaml: Path, dispatch_table_inputs, tmp_path: Path
    ) -> None:
        """`solve_over` always knows its axis; its sources are the archive's, so a regular sweep holds none."""
        axis = sps.EachLabel('scenario')
        sources = {**dispatch_table_inputs, 'load': load_by_scenario(['low', 'high'])}
        sweep = sps.solve_over(dispatch_yaml, sources, axis, archive=None if archive is None else tmp_path / archive)
        assert sweep.axis == axis, 'the axis the sweep was cut by'
        if archive is None:
            assert sweep.sources is None, 'no archive holds this sweep, so it holds no sources'
            return
        assert sweep.sources is not None, 'an archive holds this sweep, so it carries the sources'
        if archive == 'runs':
            assert all(
                path == tmp_path / 'runs' / 'sources' / f'{name}.parquet' for name, path in sweep.sources.items()
            ), "each source is the path to the archive's member"
            assert all(path.is_file() for path in sweep.sources.values()), 'and each path is there'
        else:
            assert all(isinstance(table, (pl.DataFrame, pl.LazyFrame)) for table in sweep.sources.values()), (
                'each source is a table in memory'
            )
        again = sps.solve_over(sweep.spec, sweep.sources, sweep.axis)
        assert again.records['objective'].to_list() == pytest.approx(sweep.records['objective'].to_list(), rel=1e-9), (
            'the sources and the axis run the sweep again'
        )

    def test_two_archives_of_one_spec_over_different_numbers_are_told_apart(
        self, dispatch_yaml: Path, dispatch_table_inputs, tmp_path: Path
    ) -> None:
        """Two runs of one document hold the same spec, and comparing their sources names the input that moved."""
        halved = dispatch_table_inputs['load'].with_columns(pl.col('value') * 0.5)
        sps.solve(dispatch_yaml, dispatch_table_inputs, archive=tmp_path / 'base').close()
        sps.solve(dispatch_yaml, {**dispatch_table_inputs, 'load': halved}, archive=tmp_path / 'halved').close()
        base, other = sps.read_archive(tmp_path / 'base'), sps.read_archive(tmp_path / 'halved')

        assert base.spec == other.spec == base.spec, 'one document, so the spec cannot separate them'
        moved = [name for name in sorted(base.sources) if not base.sources[name].equals(other.sources[name])]
        assert moved == ['load'], (
            'and comparing the sources names the one input that moved, not merely that something did'
        )

    def test_a_sweep_over_labels_given_as_an_iterator_reads_them_once(
        self, dispatch_yaml: Path, dispatch_table_inputs, tmp_path: Path
    ) -> None:
        """Every slice and the archive read each source again, so a one-shot iterator was empty after the first read."""
        sources = {
            **dispatch_table_inputs,
            'load': load_by_scenario(['low', 'high']),
            'generator': iter(DISPATCH_GENERATORS),
        }
        sps.solve_over(dispatch_yaml, sources, sps.EachLabel('scenario'), archive=tmp_path / 'study')

        held = pl.read_parquet(tmp_path / 'study' / 'sources' / 'generator.parquet')
        assert held['generator'].to_list() == list(DISPATCH_GENERATORS), 'the labels every slice read, in label order'


class TestTheCatalog:
    """The catalog names every file an archive holds and the column each dimension is in."""

    def test_the_catalog_says_what_each_file_holds_and_which_column_holds_each_dimension(self, tmp_path: Path) -> None:
        """``name`` was the only key, so a constraint named as a parameter was a second ``load``, no path or run."""
        archive_written(
            to_spec(ARCHIVE_CATALOGED), archive_cataloged_sources(50.0), tmp_path / 'base', frozenset({'activity'})
        )

        assert pl.read_parquet(tmp_path / 'base' / 'catalog.parquet').rows() == [
            ('base', 'answer/activity/load.parquet', 'load', 'constraint', None, None, 'bus', 'bus'),
            ('base', 'answer/dual/load.parquet', 'load', 'constraint', None, None, 'bus', 'bus'),
            (
                'base',
                'answer/expression/spend.parquet',
                'spend',
                'expression',
                'what the dispatch costs',
                None,
                None,
                None,
            ),
            ('base', 'answer/primal/p.parquet', 'p', 'variable', None, None, 'generator', 'generator'),
            ('base', 'sources/bus.parquet', 'bus', 'dimension', 'nodes', 'str', 'bus', 'bus'),
            ('base', 'sources/cost.parquet', 'cost', 'parameter', None, 'float', 'generator', 'generator'),
            ('base', 'sources/generator.parquet', 'generator', 'dimension', None, 'str', 'generator', 'generator'),
            (
                'base',
                'sources/generator.site.parquet',
                'generator.site',
                'mapping',
                None,
                None,
                'generator',
                'generator',
            ),
            ('base', 'sources/generator.site.parquet', 'generator.site', 'mapping', None, None, 'site', 'bus'),
            ('base', 'sources/load.parquet', 'load', 'parameter', None, 'float', 'bus', 'bus'),
            ('base', 'sources/p_max.parquet', 'p_max', 'parameter', 'rating', 'float', 'generator', 'generator'),
        ], (
            'one row per column that holds labels of each file, in path and column order: the constraint load and the '
            'parameter load are told apart by path, a mapping names each column and its dimension, a name over no '
            'dimension has one row with no column, and dtype is only what the spec declares'
        )

    @pytest.mark.parametrize(
        ('windowed', 'path', 'column', 'dim'),
        [
            pytest.param(True, 'answer/primal/soc', 'snapshot', 'snapshot', id='a-rolling-horizon-answer'),
            pytest.param(True, 'sources/load.parquet', 'snapshot', 'snapshot', id='a-rolling-horizon-cut-source'),
            pytest.param(False, 'answer/primal/p', 'scenario', 'scenario', id='a-label-sweep-answer'),
            pytest.param(False, 'sources/load.parquet', 'scenario', 'scenario', id='a-label-sweep-cut-source'),
        ],
    )
    def test_a_query_the_catalog_drives_reads_every_file_of_a_sweep_archive_as_written(
        self,
        windowed: bool,
        path: str,
        column: str,
        dim: str,
        dispatch_yaml: Path,
        dispatch_table_inputs,
        tmp_path: Path,
    ) -> None:
        """The catalog was built from the spec, so it missed a label sweep's ``scenario`` column and a window's key."""
        if windowed:
            rolling_archive(tmp_path)
            out = _unpacked(tmp_path / 'roll.zip', tmp_path / 'roll')
        else:
            out = tmp_path / 'study'
            sources = {**dispatch_table_inputs, 'load': load_by_scenario(['low', 'high'])}
            sps.solve_over(dispatch_yaml, sources, sps.EachLabel('scenario'), archive=out)
        catalog = pl.read_parquet(out / 'catalog.parquet')

        for (held,), rows in catalog.group_by('path'):
            listed = set(rows['column'].drop_nulls())
            assert listed == _labels_of(out / str(held)), f'{held} holds the label columns its rows name, and no other'
            pl.scan_parquet(out / str(held)).select(*listed).collect()
        assert catalog.filter(path=path, column=column)['dim'].to_list() == [dim], (
            f'{path} holds {column!r} as written, over the dimension the sweep cut'
        )

    def test_a_rolling_horizon_catalogs_its_windows_and_their_horizons(self, tmp_path: Path) -> None:
        """Each window's tables and the table of each window's horizon are listed with the dimension a column holds."""
        rolling_archive(tmp_path)
        out = _unpacked(tmp_path / 'roll.zip', tmp_path / 'roll')
        catalog = pl.read_parquet(out / 'catalog.parquet')

        assert catalog.filter(path='answer/primal/soc', column='snapshot_start')['dim'].to_list() == ['snapshot'], (
            'the key a window table carries is where the window started, a label of the dimension the axis cut'
        )
        horizons = catalog.filter(path='answer/horizon.parquet').select('column', 'dim').rows()
        assert horizons == [('snapshot', 'snapshot'), ('snapshot_start', 'snapshot')], (
            "each window's horizon maps the window to labels of the windowed dimension"
        )


class TestSeveralArchivesReadAsOneTable:
    def test_a_sweep_carries_the_spec_it_answered_once(
        self, dispatch_yaml: Path, dispatch_table_inputs, tmp_path: Path
    ) -> None:
        """Every slice answers one spec, so the sweep holds it once rather than a copy per slice."""
        sources = {**dispatch_table_inputs, 'load': load_by_scenario(['low', 'high'])}
        runs = sps.solve_over(dispatch_yaml, sources, sps.EachLabel('scenario'), archive=tmp_path / 'case')

        assert runs.spec == sps.solve(dispatch_yaml, dispatch_table_inputs).spec, (
            'the spec one solve of the same file carries'
        )
        assert sps.read_archive(tmp_path / 'case').spec == runs.spec, 'and an archived sweep reads it back'

    def test_archived_cases_say_whether_they_are_comparable(
        self, dispatch_yaml: Path, dispatch_table_inputs, tmp_path
    ) -> None:
        """An archived answer carries the spec it answered, so two cases are like with like only where it matches."""
        other = override(raw_of(dispatch_yaml), **{'variables.p.bounds.upper': 1000.0})
        for name, spec in (('base', dispatch_yaml), ('capped', other)):
            sps.solve(spec, dispatch_table_inputs, archive=tmp_path / name)

        base, capped = sps.read_archive(tmp_path / 'base'), sps.read_archive(tmp_path / 'capped')
        assert base.spec == to_spec(dispatch_yaml), 'an answer read back carries the spec it answered'
        assert base.spec != capped.spec, 'and two models are not comparing like with like'


#: A quantity `examples/dispatch.yaml` never names, so no saved table carries it.
_UNDECLARED = 'sum(p * cost, over=generator)'


class TestAnArchiveInAnotherLayout:
    """A file in another layout is refused by name, and `read_inputs` still reads a spec and data it can."""

    @pytest.mark.parametrize(
        'stamp', [pytest.param(ARCHIVE_IN_ANOTHER_LAYOUT, id='another-layout'), pytest.param(None, id='no-stamp')]
    )
    @pytest.mark.parametrize('read', [sps.read_archive, sps.read_inputs], ids=['read_archive', 'read_inputs'])
    def test_a_spec_and_sources_in_another_layout_are_refused_with_the_files_that_solve_them_again(
        self,
        read: Callable[[Path], object],
        stamp: dict[str, object] | None,
        dispatch_yaml: Path,
        dispatch_table_inputs,
        tmp_path: Path,
    ) -> None:
        """The refusal names the files that hold the spec and the data, stamped or not, and they solve as before."""
        out = archive_restamped(
            archive_written(dispatch_yaml, dispatch_table_inputs, tmp_path / 'case'), stamp, tmp_path / 'old'
        )

        with pytest.raises(sps.errors.LayoutError) as refused:
            read(out)
        says = str(refused.value)
        missing = [
            part for part in (repr(str(out)), 'spec.yaml', 'sources/<key>.parquet', 'to_spec') if part not in says
        ]
        assert not missing, (
            f'the refusal names the archive and how to read its spec and data, and is short of {missing}'
        )

        sources = {member.stem: member for member in (out / 'sources').glob('*.parquet')}
        with (
            sps.solve(to_spec(out / 'spec.yaml'), sources) as again,
            sps.solve(dispatch_yaml, dispatch_table_inputs) as direct,
        ):
            assert again.objective == pytest.approx(direct.objective), (
                'the files the refusal names solve the same model'
            )

    def test_read_inputs_gives_back_what_a_sweep_runs_again_with(self, tmp_path: Path) -> None:
        sps.solve_over(WINDOW, span_sources(12), CARRIED_AXIS, archive=tmp_path / 'roll')
        archived = sps.read_archive(tmp_path / 'roll')
        inputs = sps.read_inputs(tmp_path / 'roll')

        assert inputs.axis == archived.axis, 'the axis the sweep ran with'
        unlike = [key for key in archived.sources if not inputs.sources[key].equals(archived.sources[key])]
        assert inputs.sources.keys() == archived.sources.keys(), 'one table per source the archive holds'
        assert not unlike, f'sources that differ from what read_archive gives back: {unlike}'


class TestAQuantityTheArchiveNeverSaved:
    def test_an_archive_reads_an_undeclared_expression_as_the_solve_did(
        self, dispatch_yaml: Path, dispatch_table_inputs, tmp_path: Path
    ) -> None:
        """The archive rebuilds its own spec over its own data, and reads the saved values against that build."""
        with sps.solve(dispatch_yaml, dispatch_table_inputs, archive=tmp_path / 'case') as solved:
            want = solved.evaluate(_UNDECLARED)['value'].sum()
        read = sps.read_archive(tmp_path / 'case').evaluate(_UNDECLARED)['value'].sum()
        assert read == pytest.approx(want, rel=1e-9), 'the archive reads the expression as the live answer did'

    def test_an_archive_reads_back_an_undeclared_expression_however_its_rebuild_sums(self, tmp_path: Path) -> None:
        """``osemosys_utopia`` sums in no fixed order, so builds differ in the last bit, which a digest once refused."""
        spec = expanded(port_spec('osemosys_utopia'))
        sps.solve(spec, port_sources('osemosys_utopia'), archive=tmp_path / 'run.zip').close()
        variable = next(iter(sps.check(spec).variables))
        assert sps.read_archive(tmp_path / 'run.zip').evaluate(f'sum({variable})').height == 1
