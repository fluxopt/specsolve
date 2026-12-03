"""``archive=``: a spec, its data and its answer as one file, and back.

What attaches from the archive is what attached from the caller's own tables,
table for table, over every ported instance.
"""

from __future__ import annotations

import json
import shutil
import zipfile
from typing import TYPE_CHECKING

import polars as pl
import pytest
import yaml as pyyaml
from mathspec import to_spec

import specsolve as sps
from specsolve._answer.layout import ANSWER_LAYOUT, METRICS_FILE
from specsolve._answer.outputs import KINDS
from specsolve._archive_layout import ANSWER_DIR, INPUTS_LAYOUT, _staging_for
from specsolve._inputs import as_program
from specsolve._names import RUN
from specsolve._sources import attachable, tidy_sources
from tests.conftest import (
    DISPATCH_COST,
    DISPATCH_GENERATORS,
    DISPATCH_P_MAX,
    DISPATCH_SNAPSHOTS,
    PORT_REFERENCES,
    _dispatch_load,
    expanded,
    load_by_scenario,
    override,
    port_sources,
    port_spec,
    raw_of,
    rolling_archive,
)
from tests.models import CARRIED_AXIS, INFEASIBLE, WINDOW, span_sources

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping
    from pathlib import Path

    from mathspec.spec import Spec

    from specsolve._answer.outputs import Output


def _question(archive: sps.types.Result | sps.types.Sweep) -> tuple[Spec, Mapping[str, object]]:
    """The pair every verb takes, read off an archive."""
    return archive.spec, archive.sources


def _archived(spec, sources, out: Path, outputs: frozenset[Output] = frozenset()) -> Path:
    """The archive a solve writes, which is the only way one is made."""
    with sps.solve(spec, sources, archive=out, outputs=outputs):
        return out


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
        """An integer variable leaves the duals undefined and the export leaves
        them out; an expression that cannot be evaluated on this data is left out
        the same way, and `expression()` still says why."""
        spec = {
            'dimensions': {'t': {'dtype': 'int', 'ordered': True}},
            'parameters': {'load': {'dims': ['t']}},
            'variables': {'p': {'dims': ['t'], 'bounds': {'lower': 0}, 'domain': 'integer'}},
            'constraints': {'meet': {'dims': ['t'], 'expression': 'p >= load'}},
            'expressions': {'twice': '2 * p', 'price': 'dual(meet)'},
            'objective': {'sense': 'minimize', 'expression': 'sum(p)'},
        }
        sources = {'t': range(2), 'load': [1.5, 2.5]}
        with sps.solve(spec, sources, archive=tmp_path / 'case') as result:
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
            'spec.yaml',
        ], 'no dual/ — there are none to write, and reasons.parquet says so; no activity/, which was not asked for'
        assert [p.name for p in (out / 'expression').iterdir()] == ['twice.parquet'], 'the one that evaluated'
        assert pl.read_parquet(out / 'expression' / 'twice.parquet')['value'].to_list() == [4.0, 6.0], (
            'twice the integer dispatch that meets 1.5 and 2.5'
        )

    def test_an_archived_solution_carries_the_activities_it_was_asked_for(
        self, dispatch_yaml, dispatch_table_inputs, tmp_path
    ):
        """An answer asked for its activities archives each row's left-hand side, and reads it back."""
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
        spec = {
            'dimensions': {'t': {'dtype': 'int', 'ordered': True}},
            'parameters': {'load': {'dims': ['t']}},
            'variables': {'p': {'dims': ['t'], 'bounds': {'lower': 0}, 'domain': 'integer'}},
            'constraints': {'meet': {'dims': ['t'], 'expression': 'p >= load'}},
            'expressions': {'twice': '2 * p', 'price': 'dual(meet)'},
            'objective': {'sense': 'minimize', 'expression': 'sum(p)'},
        }
        sources = {'t': range(2), 'load': [1.5, 2.5]}
        with sps.solve(spec, sources, archive=tmp_path / 'case') as result:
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
        spec = {
            'dimensions': {'t': {'dtype': 'int', 'ordered': True}},
            'parameters': {'load': {'dims': ['t']}},
            'variables': {'p': {'dims': ['t'], 'bounds': {'lower': 0}, 'domain': 'integer'}},
            'constraints': {'meet': {'dims': ['t'], 'expression': 'p >= load'}},
            'expressions': {'twice': '2 * p', 'price': 'dual(meet)'},
            'objective': {'sense': 'minimize', 'expression': 'sum(p)'},
        }
        sources = {'t': range(2), 'load': [1.5, 2.5]}
        with sps.solve(spec, sources, archive=tmp_path / 'case') as result:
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
        """A scan returns what the file holds at the read; a read, what it held at the read."""
        dispatch_result, saved = dispatch_archived
        loaded = sps.read_archive(saved)
        scanned = sps.scan_archive(saved)
        was = dispatch_result.primal('p')
        was.with_columns(pl.col('value') * 2).write_parquet(saved / 'answer' / 'primal' / 'p.parquet')

        assert scanned.primal('p')['value'].to_list() == (was['value'] * 2).to_list(), (
            'the scan reads the file it finds'
        )
        assert loaded.primal('p').equals(was), 'and the answer read whole is what the file held at the read'

    def test_read_back_is_in_index_order_and_stays_there(self, dispatch_yaml, dispatch_table_inputs, tmp_path):
        """A read is a join, and a join settles no order — so the read states one.

        Index order is row-major over the coordinate product of the dimensions
        sorted by name: `generator` varies slowest, in the order its data gave
        the labels, and `snapshot` varies within it.
        """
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

    @pytest.mark.parametrize('name', sorted(PORT_REFERENCES), ids=str)
    def test_what_attaches_from_the_archive_is_what_attached_from_the_tables(self, name: str, tmp_path: Path) -> None:
        program = expanded(port_spec(name)).program
        sources = port_sources(name)
        archive = _archived(expanded(port_spec(name)), sources, tmp_path / 'model.zip')
        spec, unpacked = _question(sps.read_archive(archive, tmp_path / 'out'))

        assert set(unpacked) == set(attachable(program)), (
            'the archive holds one member per attachable key — every declared parameter, dimension and relation, '
            'and nothing a piecewise block derives'
        )
        before = tidy_sources(program, sources)
        after = tidy_sources(to_spec(spec).program, unpacked)
        differing = [key for key in before if not before[key].equals(after[key])]
        assert not differing, (
            f'tables that came back changed: {differing} — the archive carries the labels, values and dtypes'
        )
        tidied = sps.tidy(expanded(port_spec(name)), sources)
        unlike = [key for key, table in tidied.items() if not unpacked[key].equals(table)]
        assert not unlike, f'members that are not the table tidy() returns: {unlike}'

    def test_the_round_trip_solves_to_the_same_objective(
        self, dispatch_yaml: Path, dispatch_table_inputs, tmp_path: Path
    ) -> None:
        archive = _archived(dispatch_yaml, dispatch_table_inputs, tmp_path / 'dispatch.zip')
        with (
            sps.solve(dispatch_yaml, dispatch_table_inputs) as direct,
            sps.solve(*_question(sps.read_archive(archive, tmp_path / 'out'))) as unpacked,
        ):
            assert unpacked.objective == pytest.approx(direct.objective, rel=1e-9), (
                'the archive builds the model the tables did'
            )

    def test_plain_python_shapes_are_written_as_the_tables_they_stand_for(
        self, dispatch_yaml: Path, tmp_path: Path
    ) -> None:
        """A dict, a positional sequence and a bare label range all come back as tidy tables."""
        sources = {
            'p_max': dict(zip(DISPATCH_GENERATORS, DISPATCH_P_MAX, strict=True)),
            'cost': list(DISPATCH_COST),
            'load': pl.DataFrame({'snapshot': range(DISPATCH_SNAPSHOTS), 'value': _dispatch_load()}),
            'snapshot': range(DISPATCH_SNAPSHOTS),
            'generator': list(DISPATCH_GENERATORS),
        }
        archive = _archived(dispatch_yaml, sources, tmp_path / 'dispatch.zip')
        _, unpacked = _question(sps.scan_archive(archive, tmp_path / 'out'))
        cost = pl.read_parquet(unpacked['cost'])
        snapshot = pl.read_parquet(unpacked['snapshot'])

        assert cost.columns == ['generator', 'value', RUN], 'a positional sequence is spread over its labels'
        assert cost['value'].to_list() == list(DISPATCH_COST), 'in label order'
        assert snapshot.columns == ['snapshot', 'specsolve_position', RUN], (
            'a bare label range is written as a labels table'
        )
        assert snapshot['specsolve_position'].to_list() == list(range(DISPATCH_SNAPSHOTS)), (
            'one row per label, numbered in label order'
        )

    def test_the_archive_is_the_file_and_stored_parquet(
        self, dispatch_yaml: Path, dispatch_table_inputs, tmp_path: Path
    ) -> None:
        archive = _archived(dispatch_yaml, dispatch_table_inputs, tmp_path / 'dispatch.zip')
        with zipfile.ZipFile(archive) as zipped:
            members = {info.filename: info.compress_type for info in zipped.infolist()}
            beside_the_answer = {name for name in members if not name.startswith('answer/')}
            assert beside_the_answer == {
                'format.json',
                'spec.yaml',
                'catalog.parquet',
                *(f'sources/{k}.parquet' for k in dispatch_table_inputs),
            }, (
                'the layout is its stamp, spec.yaml, one parquet member per source key, the catalog saying what each '
                'file holds, and the answer under its own'
            )
            assert json.loads(zipped.read('format.json')) == {'layout': INPUTS_LAYOUT, 'specsolve': sps.__version__}, (
                'the spec and the sources are stamped with a layout of their own, apart from the answer'
            )
            assert any(name.startswith('answer/') for name in members), 'every archive carries the answer that made it'
            assert set(members.values()) == {zipfile.ZIP_STORED}, 'members are stored — parquet is already compressed'
            assert to_spec(pyyaml.safe_load(zipped.read('spec.yaml'))) == to_spec(dispatch_yaml), (
                'spec.yaml is the spec the source file declares'
            )

    def test_a_parquet_path_is_archived_as_the_table_the_solve_read(
        self, dispatch_yaml: Path, dispatch_table_inputs, tmp_path: Path
    ) -> None:
        """The archive holds one form whatever arrived, so a path is not copied as its own bytes."""
        load = dispatch_table_inputs['load'].with_columns(pl.lit('a stray column').alias('note'))
        path = tmp_path / 'load.parquet'
        load.write_parquet(path)
        sources = {**dispatch_table_inputs, 'load': str(path)}
        archive = _archived(dispatch_yaml, sources, tmp_path / 'dispatch')
        member = archive / 'sources' / 'load.parquet'

        held = pl.read_parquet(member)
        assert held.drop(RUN).equals(sps.tidy(dispatch_yaml, sources)['load']), (
            'the stray column is gone, as it is at attach, and the run column is the only one added'
        )
        assert held[RUN].unique().to_list() == ['dispatch'], 'stamped with the run that wrote it'

    def test_labels_given_as_an_iterator_are_archived_as_the_solve_read_them(
        self, dispatch_yaml: Path, dispatch_table_inputs, tmp_path: Path
    ) -> None:
        """The archive read the sources a second time after the solve, so a one-shot iterator came back empty.

        The solve answered, then the archive raised a `DataError` naming labels
        the exhausted iterator did not hold, and the answer was lost.
        """
        sources = {**dispatch_table_inputs, 'generator': iter(DISPATCH_GENERATORS)}
        archive = _archived(dispatch_yaml, sources, tmp_path / 'dispatch')

        held = pl.read_parquet(archive / 'sources' / 'generator.parquet')
        assert held['generator'].to_list() == list(DISPATCH_GENERATORS), 'the labels the build read, in label order'

    def test_a_path_rewritten_after_the_build_is_archived_as_the_table_the_solve_read(
        self, dispatch_yaml: Path, dispatch_table_inputs, tmp_path: Path
    ) -> None:
        """The archive read a path again after the solve, so a file rewritten meanwhile was archived as the new table."""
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
        halved = pl.DataFrame(
            {
                'snapshot': dispatch_table_inputs['load']['snapshot'],
                'value': dispatch_table_inputs['load']['value'] * 0.5,
            }
        )
        with sps.build(dispatch_yaml, dispatch_table_inputs) as model:
            before = model.solve().objective
            after = model.update({'load': halved}).solve(archive=tmp_path / 'updated.zip')
            assert after.objective != pytest.approx(before, rel=1e-9), (
                'the update moved the answer, or this proves nothing'
            )

        loaded = sps.read_archive(tmp_path / 'updated.zip', tmp_path / 'updated')
        with sps.solve(*_question(loaded)) as resolved:
            assert resolved.objective == pytest.approx(after.objective, rel=1e-9), (
                'the archived question is the updated one, so it re-solves to the answer it carries'
            )


def _solved(how: str, spec: Path, sources: dict, tmp_path: Path) -> sps.types.Result:
    """One answer of *spec* over *sources*, reached as *how* names."""
    if how == 'a regular solve':
        return sps.solve(spec, sources)
    if how == 'solve, archive=dir':
        return sps.solve(spec, sources, archive=tmp_path / 'case')
    if how == 'Model.solve, archive=dir':
        return sps.build(spec, sources).solve(archive=tmp_path / 'case')
    if how == 'solve, archive=zip':
        return sps.solve(spec, sources, archive=tmp_path / 'case.zip')
    sps.solve(spec, sources, archive=tmp_path / 'case')
    return sps.read_archive(tmp_path / 'case')


class TestAZipAndADirectory:
    """An archive is a zip or a directory, and reads the same from either."""

    def test_unpack_lays_the_archive_out_in_the_directory(
        self, dispatch_yaml: Path, dispatch_table_inputs, tmp_path: Path
    ) -> None:
        archive = _archived(dispatch_yaml, dispatch_table_inputs, tmp_path / 'dispatch.zip')
        spec, sources = _question(sps.scan_archive(archive, tmp_path / 'out'))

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
            _question(sps.read_archive(path, tmp_path / 'out'))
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
        assert spread == packed, 'the same members, laid out instead of packed'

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


#: A relation with a role, a named expression over no dimension, and a
#: constraint sharing its name with a parameter, which names outside the flat
#: namespace may do.
_CATALOGED = {
    'dimensions': {'generator': {'dtype': 'str'}, 'bus': {'dtype': 'str', 'description': 'nodes'}},
    'relations': {'sited': {'key': 'generator', 'values': {'at': 'bus'}}},
    'parameters': {
        'p_max': {'dims': ['generator'], 'description': 'rating'},
        'cost': {'dims': ['generator']},
        'load': {'dims': ['bus']},
    },
    'variables': {'p': {'dims': ['generator'], 'bounds': {'lower': 0, 'upper': 'p_max'}}},
    'constraints': {'load': {'dims': ['bus'], 'expression': 'sum(p, over=generator, by=sited[at]) == load'}},
    'expressions': {'spend': {'expression': 'sum(p * cost)', 'description': 'what the dispatch costs'}},
    'objective': {'sense': 'minimize', 'expression': 'sum(p * cost)'},
}


def _cataloged_sources(north: float) -> dict[str, object]:
    """``_CATALOGED``'s data, *north* the load at the bus whose only generator is rated 100."""
    generators = ['wind', 'gas']
    return {
        'generator': generators,
        'bus': ['north', 'south'],
        'sited': pl.DataFrame({'generator': generators, 'at': ['north', 'south']}),
        'p_max': pl.DataFrame({'generator': generators, 'value': [100.0, 200.0]}),
        'cost': pl.DataFrame({'generator': generators, 'value': [1.0, 50.0]}),
        'load': pl.DataFrame({'bus': ['north', 'south'], 'value': [north, 80.0]}),
    }


def _held_files(archive: Path) -> set[str]:
    """Every source, and every table of the answer, as its path inside *archive*: a file, or a sweep's directory."""
    held = [*(archive / 'sources').glob('*.parquet')]
    held += [path for kind in KINDS for path in (archive / ANSWER_DIR / kind).glob('*')]
    return {path.relative_to(archive).as_posix() for path in held}


def _columns_of(held: Path) -> set[str]:
    """The columns of a table's file, or of the first slice's where a sweep holds a directory of them."""
    return set(pl.read_parquet_schema(min(held.glob('*.parquet')) if held.is_dir() else held))


def _labels_of(held: Path) -> set[str]:
    """The columns of a table's file that hold labels: neither the value nor one specsolve adds."""
    return {column for column in _columns_of(held) if column != 'value' and not column.startswith('specsolve_')}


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

    def test_the_archive_lands_whole(
        self, dispatch_yaml: Path, dispatch_table_inputs, tmp_path: Path, monkeypatch
    ) -> None:
        """The archive is renamed into place: a missing parent is made, and a failure leaves nothing."""
        from mathspec.spec import Spec

        out = tmp_path / 'nested' / 'dispatch.zip'
        _archived(dispatch_yaml, dispatch_table_inputs, out)
        assert sorted(p.name for p in out.parent.iterdir()) == ['dispatch.zip'], 'the archive alone, no .part beside it'

        def fails(self):
            raise RuntimeError('the box went away')

        monkeypatch.setattr(Spec, 'to_yaml', fails)
        later = tmp_path / 'later.zip'
        with pytest.raises(RuntimeError, match='went away'):
            sps.solve(dispatch_yaml, dispatch_table_inputs, archive=later)
        assert not list(tmp_path.glob('later*')), 'a write that did not finish leaves nothing under either name'

    @pytest.mark.parametrize(
        'archive',
        [
            pytest.param(lambda spec, sources, out: _archived(spec, sources, out), id='solve'),
            pytest.param(
                lambda spec, sources, out: sps.solve_over(
                    spec,
                    {**sources, 'load': load_by_scenario(['low', 'high'])},
                    sps.EachLabel('scenario'),
                    archive=out.with_suffix('.zip'),
                ),
                id='solve_over-zip',
            ),
        ],
    )
    def test_a_directory_of_archives_never_globs_one_still_being_written(
        self, archive, dispatch_yaml: Path, dispatch_table_inputs, tmp_path: Path, monkeypatch
    ) -> None:
        """A directory of archives is read as ``read_parquet('<dir>/*/<member>')``, so nothing staged may sit there.

        A sweep laid its answer out in ``<dir>/tmpXXXX/answer/``, which that glob
        read as an archive while it was written, and a reader that globbed
        during a solve failed once the scratch was removed. Looked at the moment
        the catalogs are written, when the answer and the staged archive are both
        complete on disk and nothing has landed yet. A sweep's directory archive
        is written where it lies, slice by slice, so a zip is the one staged.
        """
        from specsolve import _archive_layout as archive_layout

        staged: list[Path] = []
        catalogs = archive_layout._write_catalogs

        def watched(*args, **kwargs):
            staged.extend(p.relative_to(tmp_path) for p in tmp_path.rglob('*') if p.is_file())
            return catalogs(*args, **kwargs)

        monkeypatch.setattr(archive_layout, '_write_catalogs', watched)
        archive(dispatch_yaml, dispatch_table_inputs, tmp_path / 'study')
        (out,) = tmp_path.iterdir()
        assert out.stem == 'study', 'and nothing staged is left beside the archive'
        if out.is_dir():
            members = {p.relative_to(out).as_posix() for p in out.rglob('*') if p.is_file()}
        else:
            with zipfile.ZipFile(out) as packed:
                members = set(packed.namelist())
        globbed = sorted(str(p) for p in staged if len(p.parts) > 1 and p.relative_to(p.parts[0]).as_posix() in members)
        assert globbed == [], f'staged where <dir>/*/<member> reads them, before the archive landed: {globbed}'

    def test_two_writers_to_one_target_stage_in_separate_places(self, tmp_path: Path) -> None:
        """The staging name is not a function of the target, so two writers cannot meet in it."""
        out = tmp_path / 'case'

        assert _staging_for(out) != _staging_for(out), 'two writers to one target stage in separate places'

    def test_a_written_archive_leaves_no_staging_beside_it(
        self, dispatch_yaml: Path, dispatch_table_inputs, tmp_path
    ) -> None:
        """What a writer stages is its own to remove, in both containers."""
        for name in ('case', 'case.zip'):
            _archived(dispatch_yaml, dispatch_table_inputs, tmp_path / name)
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

        with sps.solve(*_question(loaded)) as resolved:
            assert resolved.objective == pytest.approx(loaded.objective, rel=1e-9), (
                'the question in the archive is the one its answer answered'
            )

    @pytest.mark.parametrize(
        ('how', 'held'),
        [
            pytest.param('a regular solve', None, id='a regular solve holds none'),
            pytest.param('solve, archive=dir', 'paths', id='solve into a directory points at its sources'),
            pytest.param('Model.solve, archive=dir', 'paths', id='Model.solve into a directory points at its sources'),
            pytest.param('solve, archive=zip', 'tables', id='solve into a zip holds the tables it wrote'),
            pytest.param('read back', 'tables', id='read back holds the tables'),
        ],
    )
    def test_an_answer_carries_its_sources_exactly_where_an_archive_holds_it(
        self, how: str, held: str | None, dispatch_yaml: Path, dispatch_table_inputs, tmp_path: Path
    ) -> None:
        """An archive always carries its sources and a regular answer does not, so `sources` is `None` only for the latter."""
        result = _solved(how, dispatch_yaml, dispatch_table_inputs, tmp_path)
        if held is None:
            assert result.sources is None, 'no archive holds this answer, so it holds no sources'
            return
        assert result.sources is not None, 'an archive holds this answer, so it carries the sources'
        assert set(result.sources) == set(tidy_sources(as_program(to_spec(dispatch_yaml)), dispatch_table_inputs)), (
            'one source per key the file declares'
        )
        if held == 'paths':
            assert all(
                path == tmp_path / 'case' / 'sources' / f'{name}.parquet' for name, path in result.sources.items()
            ), "each source is the path to the archive's member"
            assert all(path.is_file() for path in result.sources.values()), 'and each path is there'
        else:
            assert all(isinstance(table, (pl.DataFrame, pl.LazyFrame)) for table in result.sources.values()), (
                'each source is a table in memory'
            )
        with sps.solve(result.spec, result.sources) as again:
            assert again.objective == pytest.approx(result.objective, rel=1e-9), 'the sources ask the question again'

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
        halved = pl.DataFrame(
            {
                'snapshot': dispatch_table_inputs['load']['snapshot'],
                'value': dispatch_table_inputs['load']['value'] * 0.5,
            }
        )
        sps.solve(dispatch_yaml, dispatch_table_inputs, archive=tmp_path / 'base').close()
        sps.solve(dispatch_yaml, {**dispatch_table_inputs, 'load': halved}, archive=tmp_path / 'halved').close()
        base, other = sps.read_archive(tmp_path / 'base'), sps.read_archive(tmp_path / 'halved')

        assert base.spec == other.spec == base.spec, 'one document, so the spec cannot separate them'
        moved = [name for name in sorted(base.sources) if not base.sources[name].equals(other.sources[name])]
        assert moved == ['load'], (
            'and comparing the sources names the one input that moved, not merely that something did'
        )

    @pytest.mark.parametrize('read', [sps.read_archive, sps.scan_archive], ids=['read', 'scanned'])
    def test_the_sources_an_archive_gives_back_archive_again_as_the_same_tables(
        self,
        read: Callable[[Path], sps.types.Result | sps.types.Sweep],
        dispatch_yaml: Path,
        dispatch_table_inputs,
        tmp_path,
    ) -> None:
        """A scanned source is the member itself, so it carries the first archive's `specsolve_run`, which the solve leaves out."""
        sps.solve(dispatch_yaml, dispatch_table_inputs, archive=tmp_path / 'first').close()
        sps.solve(*_question(read(tmp_path / 'first')), archive=tmp_path / 'second').close()
        first, second = sps.read_archive(tmp_path / 'first'), sps.read_archive(tmp_path / 'second')

        assert all(second.sources[name].equals(table) for name, table in first.sources.items()), (
            'the same tables are archived again, whichever reader gave them back'
        )
        assert pl.read_parquet(tmp_path / 'second' / 'sources' / 'load.parquet')[RUN].unique().to_list() == [
            'second'
        ], 'and the member is stamped with the run that wrote it, not the one it was read from'

    def test_a_sweep_archive_holds_the_sources_it_was_cut_from(
        self, dispatch_yaml: Path, dispatch_table_inputs, tmp_path: Path
    ) -> None:
        """A sweep archives its sources whole, not one slice of them."""
        whole = tmp_path / 'load.parquet'
        load_by_scenario(['low', 'high']).write_parquet(whole)
        sources = {**dispatch_table_inputs, 'load': whole}
        sps.solve_over(dispatch_yaml, sources, sps.EachLabel('scenario'), archive=tmp_path / 'study')
        study = sps.read_archive(tmp_path / 'study')

        assert isinstance(study, sps.types.Sweep), 'the archive carries an axis, or this is testing the other type'
        held = pl.read_parquet(tmp_path / 'study' / 'sources' / 'load.parquet')
        assert held['scenario'].unique().sort().to_list() == ['high', 'low'], (
            'the member is the whole source the sweep was cut from, not one slice of it'
        )
        assert held[RUN].unique().to_list() == ['study'], (
            'stamped with the archive name as a solve archive is, the sweep key belonging to the slices and not the data'
        )

    def test_a_sweep_over_labels_given_as_an_iterator_reads_them_once(
        self, dispatch_yaml: Path, dispatch_table_inputs, tmp_path: Path
    ) -> None:
        """Every slice and the archive read each source again, so a one-shot iterator was empty after the first read.

        The second slice raised a `DataError` naming labels the exhausted iterator
        did not hold.
        """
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
        """``name`` was the only key, and a constraint named as a parameter is a second ``load``.

        A query on ``name = 'load'`` interleaved the two. The catalog had no path to
        tell ``sources/load.parquet`` from ``answer/dual/load.parquet``, and no run
        to tell one archive's catalog from another's.
        """
        _archived(to_spec(_CATALOGED), _cataloged_sources(50.0), tmp_path / 'base', frozenset({'activity'}))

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
            ('base', 'sources/load.parquet', 'load', 'parameter', None, 'float', 'bus', 'bus'),
            ('base', 'sources/p_max.parquet', 'p_max', 'parameter', 'rating', 'float', 'generator', 'generator'),
            ('base', 'sources/sited.parquet', 'sited', 'relation', None, None, 'at', 'bus'),
            ('base', 'sources/sited.parquet', 'sited', 'relation', None, None, 'generator', 'generator'),
        ], (
            'one row per column that holds labels of each file, in path and column order: the constraint load and the parameter '
            'load are told apart by path, a relation names each role and its dimension, a name over no dimension has '
            'one row with no column, and dtype is only what the spec declares'
        )

    def test_a_parameter_passed_in_another_column_order_is_catalogued_as_its_tidy_table(self, tmp_path: Path) -> None:
        """A parameter passed as a path in another column order is archived as its tidy table, in the spec's order."""
        spec = to_spec(
            {
                'dimensions': {'generator': {'dtype': 'str'}, 'snapshot': {'dtype': 'int', 'ordered': True}},
                'parameters': {'p_max': {'dims': ['generator', 'snapshot']}},
                'variables': {'p': {'dims': ['generator', 'snapshot'], 'bounds': {'lower': 0, 'upper': 'p_max'}}},
                'objective': {'sense': 'minimize', 'expression': 'sum(p)'},
            }
        )
        path = tmp_path / 'p_max.parquet'
        pl.DataFrame(
            {
                'value': [100.0, 90.0],
                'snapshot': [0, 0],
                'note': ['a stray column'] * 2,
                'generator': ['wind', 'gas'],
            }
        ).write_parquet(path)
        _archived(spec, {'generator': ['wind', 'gas'], 'snapshot': [0], 'p_max': str(path)}, tmp_path / 'case')
        held = pl.read_parquet_schema(tmp_path / 'case' / 'sources' / 'p_max.parquet')
        catalog = pl.read_parquet(tmp_path / 'case' / 'catalog.parquet')
        places = catalog.filter(pl.col('path') == 'sources/p_max.parquet').select('column', 'dim').rows()

        assert list(held) == ['generator', 'snapshot', 'value', RUN], (
            "the archived file is the tidy table: the declared order rather than the caller's, the stray column gone"
        )
        assert places == [('generator', 'generator'), ('snapshot', 'snapshot')], (
            'the catalog lists the columns of the archived file, and not the stray one the caller wrote'
        )

    @pytest.mark.parametrize(
        ('north', 'sweep', 'answered'),
        [
            pytest.param(50.0, False, True, id='solve'),
            pytest.param(500.0, False, False, id='infeasible'),
            pytest.param(50.0, True, True, id='sweep'),
        ],
    )
    def test_every_archive_catalogs_the_files_it_holds_and_no_other(
        self, north: float, sweep: bool, answered: bool, tmp_path: Path
    ) -> None:
        """The catalog listed what the spec declares, so an infeasible solve's catalog named tables it has no file for."""
        out, sources = tmp_path / 'case', _cataloged_sources(north)
        if sweep:
            load = pl.concat([sources['load'].with_columns(scenario=pl.lit(name)) for name in ('low', 'high')])
            sps.solve_over(to_spec(_CATALOGED), {**sources, 'load': load}, sps.EachLabel('scenario'), archive=out)
        else:
            _archived(to_spec(_CATALOGED), sources, out)
        catalog = pl.read_parquet(out / 'catalog.parquet')
        held = _held_files(out)

        assert any(path.startswith(f'{ANSWER_DIR}/') for path in held) == answered, 'the case leaves the tables it says'
        assert set(catalog['name']) == {path.split('/')[-1].removesuffix('.parquet') for path in held}, (
            'the catalog names what the archive holds a file for, and nothing it does not'
        )
        assert set(catalog['path']) == held, (
            'every source and answer file is listed by its path, and every path is there'
        )
        assert catalog.select('path', 'column').is_duplicated().sum() == 0, 'a path and a column name one row'
        assert catalog[RUN].unique().to_list() == ['case'], 'every row carries the archive it came from'
        for path, column in catalog.drop_nulls('column').select('path', 'column').iter_rows():
            assert column in _columns_of(out / path), f'{path} holds the column {column!r} its row names'
        assert all(RUN in _columns_of(out / path) for path in held), 'every file listed carries the run'
        assert RUN not in set(catalog['column']), (
            'the run on every file holds no labels, so the catalog lists it nowhere'
        )

    @pytest.mark.parametrize('sweep', [pytest.param(False, id='solve'), pytest.param(True, id='sweep')])
    def test_every_parquet_file_an_archive_holds_carries_the_run(self, sweep: bool, tmp_path: Path) -> None:
        """Every writer of an archived answer adds the run itself, so the files the catalog leaves out need a check too.

        An integer ``p`` leaves the duals out, which writes ``reasons.parquet``,
        and ``activity`` is an output, so both are among the files checked.
        """
        integer = {**_CATALOGED, 'variables': {'p': {**_CATALOGED['variables']['p'], 'domain': 'integer'}}}
        out, sources = tmp_path / 'case', _cataloged_sources(50.0)
        if sweep:
            load = pl.concat([sources['load'].with_columns(scenario=pl.lit(name)) for name in ('low', 'high')])
            sps.solve_over(
                to_spec(integer),
                {**sources, 'load': load},
                sps.EachLabel('scenario'),
                archive=out,
                outputs={'activity'},
            )
        else:
            _archived(to_spec(integer), sources, out, frozenset({'activity'}))
        held = {path.relative_to(out).as_posix() for path in out.rglob('*.parquet')}

        activity = 'activity/load/000000.parquet' if sweep else 'activity/load.parquet'
        assert {f'{ANSWER_DIR}/reasons.parquet', f'{ANSWER_DIR}/{activity}'} <= held, (
            'the case writes the two files the catalog test does not reach'
        )
        assert not [path for path in held if RUN not in pl.read_parquet_schema(out / path)], 'a file without the run'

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
        """The catalog was built from the spec, so a sweep archive's files did not hold what it listed.

        A label sweep's files hold a ``scenario`` column the catalog did not
        list, and a rolling horizon's the key that says where each window began.
        """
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
        """Each window's tables and the table of each window's horizon are listed with the dimension their columns hold."""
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


def _restamped(tree: Path, stamp: dict[str, object] | None, out: Path) -> Path:
    """*tree*, a directory archive, at *out* with *stamp* as the ``format.json`` its members carry, or none; packed where *out* is a zip."""
    if stamp is None:
        (tree / 'format.json').unlink()
    else:
        (tree / 'format.json').write_text(json.dumps(stamp))
    if out.suffix != '.zip':
        return tree.rename(out)
    with zipfile.ZipFile(out, 'w') as zipped:
        for member in sorted(tree.rglob('*')):
            if member.is_file():
                zipped.write(member, member.relative_to(tree).as_posix())
    return out


_IN_ANOTHER_LAYOUT = {'layout': 0, 'specsolve': '0.0.1a359'}


class TestSeveralArchivesReadAsOneTable:
    def test_a_case_that_wrote_a_file_and_one_that_did_not_are_still_one_table(
        self, dispatch_yaml: Path, dispatch_table_inputs, tmp_path: Path
    ) -> None:
        """A phase that never ran writes zero rather than no column, so the rows concatenate."""
        sps.solve(dispatch_yaml, dispatch_table_inputs, archive=tmp_path / 'solved')
        with sps.build(dispatch_yaml, dispatch_table_inputs) as model:
            model.write(tmp_path / 'model.lp')
            model.solve(archive=tmp_path / 'written')

        cases = ('solved', 'written')
        rows = [sps.read_archive(tmp_path / case).metrics for case in cases]
        assert [row.write_seconds == 0.0 for row in rows] == [True, False], (
            'the first case never wrote a file and the second did, or the two schemas were never in question'
        )
        files = pl.concat(pl.read_parquet(tmp_path / case / ANSWER_DIR / METRICS_FILE) for case in cases)
        assert files.height == 2, 'and the two files a warehouse globs are one table'

    @pytest.mark.parametrize('table', ['record', 'metrics'], ids=str)
    def test_a_directory_of_solves_and_sweeps_globs_into_one_table(
        self, table: str, dispatch_yaml: Path, dispatch_table_inputs, tmp_path: Path
    ) -> None:
        """A warehouse tool reads a glob with the schema of one file, so every archive writes the same columns.

        A sweep once wrote its key under the axis's own name and a slice's metrics
        in other columns than a solve's, and a strict glob refused the mix. A solve
        writes one file and a sweep one per slice, so the two are one glob each.
        """
        runs = tmp_path / 'runs'
        sps.solve(dispatch_yaml, dispatch_table_inputs, archive=runs / 'single').close()
        sweep_sources = {**dispatch_table_inputs, 'load': load_by_scenario(['low', 'high'])}
        sps.solve_over(dispatch_yaml, sweep_sources, sps.EachLabel('scenario'), archive=runs / 'scenarios')
        sps.solve_over(WINDOW, span_sources(12), CARRIED_AXIS, archive=runs / 'rolling')

        solves = runs / '*' / ANSWER_DIR / f'{table}.parquet'
        slices = runs / '*' / ANSWER_DIR / table / '*.parquet'
        files = [*runs.glob(f'*/{ANSWER_DIR}/{table}.parquet'), *runs.glob(f'*/{ANSWER_DIR}/{table}/*.parquet')]
        schemas = {file.relative_to(runs).as_posix(): pl.read_parquet_schema(file) for file in files}
        assert len({tuple(schema.items()) for schema in schemas.values()}) == 1, (
            f'one schema across a solve and two kinds of sweep: {schemas}'
        )
        globbed = pl.concat([pl.read_parquet(str(solves)), pl.read_parquet(str(slices))]).sort(RUN, 'slice')
        assert globbed.select(RUN, 'slice_axis', 'slice').rows() == [
            ('rolling', 'snapshot_start', '0'),
            ('rolling', 'snapshot_start', '4'),
            ('rolling', 'snapshot_start', '8'),
            ('scenarios', 'scenario', 'high'),
            ('scenarios', 'scenario', 'low'),
            ('single', None, None),
        ], 'the two globs read every row, the slice named as text and null for the single solve'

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
        """An archived answer carries the spec it answered, so two cases compare like with like only where theirs match."""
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
        ('stamp', 'named'),
        [
            pytest.param(
                {'layout': 0, 'specsolve': '0.0.1a359'},
                f'layout 0, written by specsolve 0.0.1a359, and this package reads layout {ANSWER_LAYOUT}',
                id='another-layout',
            ),
            pytest.param({'answer': 0}, 'with no layout stamp', id='the-stamp-0.1.0-wrote'),
            pytest.param(None, 'with no layout stamp', id='no-stamp'),
        ],
    )
    def test_an_answer_in_another_layout_is_refused_by_name(
        self, dispatch_yaml: Path, dispatch_table_inputs, tmp_path: Path, stamp: dict | None, named: str
    ) -> None:
        """An answer in another layout names the specsolve that wrote it; one with no stamp is refused too."""
        archive = tmp_path / 'solution'
        sps.solve(dispatch_yaml, dispatch_table_inputs, archive=archive)
        file = archive / ANSWER_DIR / 'format.json'
        if stamp is None:
            file.unlink()
        else:
            file.write_text(json.dumps(stamp))

        with pytest.raises(sps.errors.LayoutError, match=r'sps\.read_inputs') as refused:
            sps.read_archive(archive)
        assert named in str(refused.value), 'the refusal names the layout it found, and the version where one wrote it'

    @pytest.mark.parametrize('suffix', [pytest.param('', id='directory'), pytest.param('.zip', id='zip')])
    def test_read_inputs_reads_the_spec_and_the_data_of_an_archive_whose_answer_is_in_another_layout(
        self, dispatch_yaml: Path, dispatch_table_inputs, tmp_path: Path, suffix: str
    ) -> None:
        """The answer and the inputs are stamped apart, so an answer in an old layout does not lock the inputs away."""
        tree = _archived(dispatch_yaml, dispatch_table_inputs, tmp_path / 'case')
        (tree / ANSWER_DIR / 'format.json').write_text(json.dumps(_IN_ANOTHER_LAYOUT))
        out = _restamped(tree, json.loads((tree / 'format.json').read_text()), tmp_path / f'old{suffix}')

        with pytest.raises(sps.errors.LayoutError) as refused:
            sps.read_archive(out)
        assert f'sps.read_inputs({str(out)!r})' in str(refused.value), (
            'the refusal names the archive as the caller passed it, and the reader that still takes it'
        )

        inputs = sps.read_inputs(out)
        assert inputs.axis is None, 'an archive of one solve holds no axis'
        with (
            sps.solve(inputs.spec, inputs.sources) as again,
            sps.solve(dispatch_yaml, dispatch_table_inputs) as direct,
        ):
            assert again.objective == pytest.approx(direct.objective), 'the inputs read back solve the same model'

    @pytest.mark.parametrize(
        'stamp', [pytest.param(_IN_ANOTHER_LAYOUT, id='another-layout'), pytest.param(None, id='no-stamp')]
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
        """The refusal names the files that hold the spec and the data, and those files solve to the same objective.

        An archive written before the spec and the sources had a stamp of their
        own carries none, and is refused the same way.
        """
        out = _restamped(_archived(dispatch_yaml, dispatch_table_inputs, tmp_path / 'case'), stamp, tmp_path / 'old')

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
        """``osemosys_utopia`` sums its costs over rows in no fixed order, so each build differs in the last bit.

        Reading an archive compared a digest of the built model to the last bit,
        so every archive of it refused an undeclared read as built from other
        data. An archive is read as it was written now, with no digest compared.
        """
        from tests.conftest import expanded, port_sources, port_spec

        spec = expanded(port_spec('osemosys_utopia'))
        sps.solve(spec, port_sources('osemosys_utopia'), archive=tmp_path / 'run.zip').close()
        variable = next(iter(sps.check(spec).variables))
        assert sps.read_archive(tmp_path / 'run.zip').evaluate(f'sum({variable})').height == 1
