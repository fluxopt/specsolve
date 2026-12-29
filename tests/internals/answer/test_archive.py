"""``archive=``: a spec, its data and its answer as one file or directory, and back."""

from __future__ import annotations

import json
import shutil
import zipfile
from typing import TYPE_CHECKING

import polars as pl
import pytest
from mathspec import override, to_spec
from mathspec.spec import Spec

import specsolve as sps
from specsolve import _archive_layout as archive_layout
from specsolve._answer import ENTRIES
from specsolve._answer.layout import ANSWER_LAYOUT
from specsolve._archive_layout import ANSWER_DIR, INPUTS_LAYOUT, _staging_for
from specsolve._names import InternalColumn
from specsolve._sources import attachable
from tests.helpers import PORT_REFERENCES, named_spec, port_sources, port_spec, rolling_archive
from tests.models import (
    CARRIED_AXIS,
    DISPATCH_COST,
    DISPATCH_GENERATORS,
    DISPATCH_P_MAX,
    DISPATCH_SNAPSHOTS,
    DISPATCH_SPEC,
    DISPATCH_YAML,
    INFEASIBLE,
    WINDOW,
    dispatch_table_inputs,
    load_by_scenario,
    scenario_sources,
    span_sources,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping
    from pathlib import Path

    from specsolve.types import Output


def archive_written(spec, sources, out: Path, outputs: frozenset[Output] = frozenset()) -> Path:
    """The archive a solve writes, which is the only way one is made."""
    with sps.solve(spec, sources, archive=out, outputs=outputs):
        return out


ARCHIVE_CATALOGED = named_spec('archive_cataloged')


def archive_cataloged_sources(north: float) -> dict[str, object]:
    """``_CATALOGED``'s data, *north* the load at the bus whose only generator is rated 100."""
    generators = ['wind', 'gas']
    return {
        'generator': generators,
        'bus': ['north', 'south'],
        'generator.site': pl.DataFrame({'generator': generators, 'site': ['north', 'south']}),
        'p_max': pl.DataFrame({'generator': generators, 'value': [100.0, 200.0]}),
        'cost': pl.DataFrame({'generator': generators, 'value': [1.0, 50.0]}),
        'load': pl.DataFrame({'bus': ['north', 'south'], 'value': [north, 80.0]}),
    }


def archive_columns_of(held: Path) -> set[str]:
    """The columns of a table's file, or of the first slice's where a sweep holds a directory of them."""
    return set(pl.read_parquet_schema(min(held.glob('*.parquet')) if held.is_dir() else held))


def archive_restamped(tree: Path, stamp: dict[str, object] | None, out: Path) -> Path:
    """*tree*, a directory archive, at *out* with *stamp* as its ``format.json``, or none; a zip where *out* is one."""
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


def archive_sources_without_the_run(tree: Path) -> None:
    """Every source of *tree*, a directory archive, written again without its run column, as a store of its own might."""
    for source in (tree / 'sources').glob('*.parquet'):
        pl.read_parquet(source).drop(InternalColumn.RUN).write_parquet(source)


ARCHIVE_IN_ANOTHER_LAYOUT = {'layout': 0, 'specsolve': '0.0.1a359'}

INTEGER = named_spec('archive_integer')


def archive_question(
    archive: sps.types.Result | sps.types.Sweep | sps.types.ArchivedInputs,
) -> tuple[Spec, Mapping[str, object]]:
    """The pair every verb takes, read off an archive."""
    return archive.spec, archive.sources


INTEGER_SOURCES = {'t': range(2), 'load': [1.5, 2.5]}

#: ``ARCHIVE_CATALOGED`` with an integer dispatch.
INTEGER_DISPATCH = {'variables': {'p': {'domain': 'integer'}}}


@pytest.fixture
def dispatch_archived(tmp_path):
    """The dispatch model solved with its archive at ``solution/``, closed after the test."""
    with sps.solve(DISPATCH_YAML, dispatch_table_inputs(), archive=tmp_path / 'solution') as result:
        yield result, tmp_path / 'solution'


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


def archive_answered(how: str, out: Path) -> Path:
    """The dispatch model's archive at *out*: one solve, a sweep over scenarios, or one over windows."""
    if how == 'solve':
        return archive_written(DISPATCH_YAML, dispatch_table_inputs(), out)
    axis = sps.EachLabel('scenario') if how == 'sweep' else sps.EachWindow('snapshot', horizon=2, lookahead=1)
    load = load_by_scenario(['low', 'high']) if how == 'sweep' else dispatch_table_inputs()['load']
    sps.solve_over(DISPATCH_YAML, {**dispatch_table_inputs(), 'load': load}, axis, archive=out)
    return out


def archive_tables(answer: sps.types.Result | sps.types.Sweep) -> dict[str, pl.DataFrame]:
    """Every table *answer* gives, by name: its values, and its rows without the run, which no answer is read by."""
    if isinstance(answer, sps.types.Sweep):
        rows = {'records': answer.records, 'metrics': answer.metrics}
    else:
        rows = {'records': pl.DataFrame([answer.record]), 'metrics': pl.DataFrame([answer.metrics])}
    return {
        'p': answer.primal('p'),
        'power_balance': answer.dual('power_balance'),
        **{name: table.drop(InternalColumn.RUN) for name, table in rows.items()},
    }


def _held_files(archive):
    """Every source, and every table of the answer, as its path inside *archive*: a file, or a sweep's directory."""
    held = [*(archive / 'sources').glob('*.parquet')]
    held += [path for kind in ENTRIES for path in (archive / ANSWER_DIR / kind).glob('*')]
    return {path.relative_to(archive).as_posix() for path in held}


def _labels_of(held: Path) -> set[str]:
    """The columns of a table's file that hold labels: neither the value nor one specsolve adds."""
    return {column for column in archive_columns_of(held) if column != 'value' and not column.startswith('specsolve_')}


def _unpacked(packed: Path, into: Path) -> Path:
    with zipfile.ZipFile(packed) as archive:
        archive.extractall(into)
    return into


def _damaged(path, damage):
    """*path* deleted where *damage* is None, short of the column *damage* names, or a stamp rewritten to *damage*."""
    if damage is None:
        shutil.rmtree(path) if path.is_dir() else path.unlink()
    elif isinstance(damage, str):
        pl.read_parquet(path).drop(damage).write_parquet(path)
    else:
        path.write_text(json.dumps(damage))


class TestContract:
    class TestAnArchivedSolution:
        def test_an_archived_solution_holds_every_kind_and_a_scan_reads_at_the_call_what_a_read_holds_whole(
            self, tmp_path
        ):
            """A solve into a directory points at its members, a scan reads each when asked, a read outlives the files."""
            saved = tmp_path / 'solution'
            with sps.solve(DISPATCH_YAML, dispatch_table_inputs(), outputs={'activity'}, archive=saved) as result:
                was = result.primal('p')
                assert result.sources == {k: saved / 'sources' / f'{k}.parquet' for k in dispatch_table_inputs()}
            for kind in ('dual', 'activity'):
                assert {p.stem for p in (saved / 'answer' / kind).iterdir()} == {'power_balance'}, (
                    f'one {kind} file per row'
                )
            loaded, scanned = sps.read_archive(saved), sps.scan_archive(saved)
            assert isinstance(loaded.sources['load'], pl.DataFrame), 'a source read whole is the table the member holds'
            assert scanned.sources['load'] == saved / 'sources' / 'load.parquet', 'a scanned one is the path to it'
            was.with_columns(pl.col('value') * 2).write_parquet(saved / 'answer' / 'primal' / 'p.parquet')
            assert scanned.primal('p')['value'].to_list() == (was['value'] * 2).to_list(), (
                'the scan reads the file found'
            )
            shutil.rmtree(saved)
            assert loaded.primal('p').equals(was), 'the answer read whole was in memory before the files went'
            with pytest.raises(FileNotFoundError):
                scanned.primal('p')

        def test_an_archived_solution_holds_every_kind_it_answered_with(self, dispatch_archived):
            """Every kind the solve answered with, tidy, as `answer/<kind>/<name>.parquet`."""
            dispatch_result, archive = dispatch_archived
            assert dispatch_result.is_ok
            out = archive / 'answer'
            table = pl.read_parquet(out / 'primal' / 'p.parquet')
            assert set(table.columns) == {'snapshot', 'generator', 'value', 'specsolve_run'}, (
                'the tidy columns, and the run every archived table carries'
            )
            assert table.height == dispatch_result.primal('p').height
            assert {p.stem for p in (out / 'dual').iterdir()} == set(sps.check(DISPATCH_YAML).constraints), (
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

        def test_an_archived_solution_reads_back_as_the_result_it_was(self, dispatch_archived):
            """Every reader answers what it answered, off the directory rather than a session."""
            dispatch_result, archive = dispatch_archived
            loaded = sps.read_archive(archive)

            assert (loaded.status, loaded.termination_condition) == (
                dispatch_result.status,
                dispatch_result.termination_condition,
            ), 'the outcome as recorded, on both axes'
            assert loaded.objective == dispatch_result.objective
            assert loaded.has_primal
            program = sps.check(DISPATCH_YAML)
            for name in program.variables:
                assert loaded.primal(name).equals(dispatch_result.primal(name))
            for name in program.constraints:
                assert loaded.dual(name).equals(dispatch_result.dual(name))

        def test_a_solve_that_left_no_values_reads_back_and_still_has_none(self, tmp_path):
            """A run that did not solve is an answer, and reads back as that answer."""
            sps.solve(*INFEASIBLE.inputs, archive=tmp_path / 'infeasible')
            loaded = sps.read_archive(tmp_path / 'infeasible')
            assert loaded.termination_condition == 'infeasible'
            assert not loaded.has_primal, 'the record says the solve produced none, so no reader is offered any'
            assert loaded.objective != loaded.objective, 'nan, as the solve reported it'
            with pytest.raises(sps.errors.NoSolutionError, match='infeasible'):
                loaded.primal('p')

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

        def test_read_back_is_in_index_order_and_stays_there(self, tmp_path):
            """A read states its order: row-major over the dimensions sorted by name, each in its data's label order."""
            sources = dispatch_table_inputs()
            generators = list(sources['p_max']['generator'])
            with sps.solve(DISPATCH_YAML, sources) as result:
                first = result.primal('p')
                assert first.equals(result.primal('p')), 'a second read agrees, to the row'

                by_declaration = first.with_columns(
                    pl.col('generator').replace_strict(generators, range(len(generators))).alias('ord')
                )
                assert by_declaration.equals(by_declaration.sort('ord', 'snapshot'))

            for i in range(3):
                sps.solve(DISPATCH_YAML, sources, archive=tmp_path / str(i) / 'solution')
            written = [
                (tmp_path / str(i) / 'solution' / 'answer' / 'primal' / 'p.parquet').read_bytes() for i in range(3)
            ]
            assert len(set(written)) == 1, 'the same model and data archive the same bytes'

    class TestAnArchiveHoldsTheSpecAndTheDataThatSolved:
        def test_an_update_that_moved_the_answer_archives_the_data_it_answered(self, tmp_path: Path) -> None:
            """An update moves the question, and the archive holds the merged data."""
            halved = dispatch_table_inputs()['load'].with_columns(pl.col('value') * 0.5)
            with sps.build(DISPATCH_YAML, dispatch_table_inputs()) as model:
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

        def test_an_updated_model_archives_the_data_it_actually_answered(self, tmp_path):
            halved = dispatch_table_inputs()['load'].with_columns(pl.col('value') * 0.5)
            with sps.build(DISPATCH_YAML, dispatch_table_inputs()) as model:
                assert model.solve().sources is None, 'no archive holds this answer, so it holds no sources'
                after = model.update({'load': halved}).solve(archive=tmp_path / 'updated.zip')
            loaded = sps.read_archive(tmp_path / 'updated.zip', tmp_path / 'updated')
            with sps.solve(loaded.spec, loaded.sources) as resolved:
                assert resolved.objective == pytest.approx(after.objective, rel=1e-9), (
                    're-solves to the answer it carries'
                )

        @pytest.mark.parametrize('name', sorted(PORT_REFERENCES), ids=str)
        def test_what_attaches_from_the_archive_is_what_attached_from_the_tables(
            self, name: str, tmp_path: Path
        ) -> None:
            program = to_spec(port_spec(name)).expand().program
            sources = port_sources(name)
            archive = archive_written(to_spec(port_spec(name)).expand(), sources, tmp_path / 'model.zip')
            spec, unpacked = archive_question(sps.read_archive(archive, tmp_path / 'out'))

            assert set(unpacked) == set(attachable(program)), (
                'the archive holds one member per attachable key — every declared parameter, dimension and mapping, '
                'and nothing a piecewise block derives'
            )
            before = sps.tidy(to_spec(port_spec(name)).expand(), sources)
            after = sps.tidy(spec, unpacked)
            differing = [key for key in before if not before[key].equals(after[key])]
            assert not differing, (
                f'tables that came back changed: {differing} — the archive carries the labels, values and dtypes'
            )
            unlike = [key for key, table in before.items() if not unpacked[key].equals(table)]
            assert not unlike, f'members that are not the table tidy() returns: {unlike}'

        def test_the_archive_is_the_file_and_stored_parquet(self, tmp_path: Path) -> None:
            archive = archive_written(DISPATCH_YAML, dispatch_table_inputs(), tmp_path / 'dispatch.zip')
            with zipfile.ZipFile(archive) as zipped:
                members = {info.filename: info.compress_type for info in zipped.infolist()}
                beside_the_answer = {name for name in members if not name.startswith('answer/')}
                assert beside_the_answer == {
                    'format.json',
                    'spec.yaml',
                    'catalog.parquet',
                    *(f'sources/{k}.parquet' for k in dispatch_table_inputs()),
                }, (
                    'the layout is its stamp, spec.yaml, one parquet member per source key, the catalog saying what each '
                    'file holds, and the answer under its own'
                )
                assert json.loads(zipped.read('format.json')) == {
                    'layout': INPUTS_LAYOUT,
                    'specsolve': sps.__version__,
                }, 'the spec and the sources are stamped with a layout of their own, apart from the answer'
                assert any(name.startswith('answer/') for name in members), (
                    'every archive carries the answer that made it'
                )
                assert set(members.values()) == {zipfile.ZIP_STORED}, (
                    'members are stored — parquet is already compressed'
                )
                assert to_spec(zipped.read('spec.yaml').decode()) == to_spec(DISPATCH_YAML), (
                    'spec.yaml is the spec the source file declares'
                )

        def test_a_parquet_path_is_archived_as_the_table_the_solve_read(self, tmp_path: Path) -> None:
            """The archive holds one form whatever arrived, so a path is not copied as its own bytes."""
            load = dispatch_table_inputs()['load'].with_columns(pl.lit('a stray column').alias('note'))
            path = tmp_path / 'load.parquet'
            load.write_parquet(path)
            sources = {**dispatch_table_inputs(), 'load': str(path)}
            archive = archive_written(DISPATCH_YAML, sources, tmp_path / 'dispatch')
            member = archive / 'sources' / 'load.parquet'

            held = pl.read_parquet(member)
            assert held.drop(InternalColumn.RUN).equals(sps.tidy(DISPATCH_YAML, sources)['load']), (
                'the stray column is gone, as it is at attach, and the run column is the only one added'
            )
            assert held[InternalColumn.RUN].unique().to_list() == ['dispatch'], 'stamped with the run that wrote it'

    class TestAZipAndADirectory:
        def test_a_zip_and_a_directory_hold_the_same_members_and_read_alike(self, tmp_path):
            """The suffix picks the container, and a zip read whole leaves nothing unpacked and holds its sources."""
            zipped = sps.solve(DISPATCH_YAML, dispatch_table_inputs(), archive=tmp_path / 'case.zip')
            sps.solve(DISPATCH_YAML, dispatch_table_inputs(), archive=tmp_path / 'case').close()
            assert all(isinstance(table, pl.DataFrame) for table in zipped.sources.values()), 'the tables it wrote'
            with zipfile.ZipFile(tmp_path / 'case.zip') as packed:
                members = {info.filename: info.compress_type for info in packed.infolist()}
                stamp = json.loads(packed.read('format.json'))
                primal = packed.read('answer/primal/p.parquet')
            assert {name for name in members if not name.startswith('answer/')} == {
                'format.json', 'spec.yaml', 'catalog.parquet', *(f'sources/{k}.parquet' for k in dispatch_table_inputs()),
            }, 'the stamp, spec.yaml, one member per source key and the catalog, and the answer under its own directory'  # fmt: skip
            assert set(members.values()) == {zipfile.ZIP_STORED}, 'members are stored — parquet is already compressed'
            assert stamp == {'layout': INPUTS_LAYOUT, 'specsolve': sps.__version__}, (
                'inputs stamped apart from the answer'
            )
            spread = {
                f.relative_to(tmp_path / 'case').as_posix() for f in (tmp_path / 'case').rglob('*') if f.is_file()
            }
            assert spread == set(members), 'the directory holds the same members, as files instead of packed'
            assert (tmp_path / 'case' / 'answer' / 'primal' / 'p.parquet').read_bytes() == primal, 'and the same bytes'
            assert sps.read_archive(tmp_path / 'case.zip').objective == zipped.objective
            assert sorted(path.name for path in tmp_path.iterdir()) == ['case', 'case.zip'], (
                'nothing staged or unpacked'
            )

        @pytest.mark.parametrize('suffix', ['', '.zip'], ids=['a directory', 'a zip'])
        def test_one_with_no_spec_is_refused(self, suffix: str, tmp_path: Path) -> None:
            path = tmp_path / f'other{suffix}'
            if suffix:
                with zipfile.ZipFile(path, 'w') as zipped:
                    zipped.writestr('sources/load.parquet', b'')
            else:
                path.mkdir()
            with pytest.raises(sps.errors.LayoutError, match=r"is not an archive: it has no 'spec\.yaml'"):
                sps.read_archive(path, tmp_path / 'out' if suffix else None)
            assert not (tmp_path / 'out').exists(), 'nothing is extracted from a zip that is not an archive'

        @pytest.mark.parametrize('zipped', [False, True], ids=['a directory', 'a zip'])
        @pytest.mark.parametrize(
            'mine',
            ['SHA256SUMS', 'notes/readme.md', 'more.parquet', 'sources/load.csv', 'sources/old/load.parquet'],
        )
        def test_a_file_it_does_not_name_is_ignored(self, mine: str, zipped: bool, tmp_path: Path) -> None:
            """A checksum file or a note beside the archive's own refused the whole archive."""
            sources, out = dispatch_table_inputs(), tmp_path / 'case'
            solved = sps.solve(DISPATCH_YAML, sources, archive=out)
            (out / mine).parent.mkdir(exist_ok=True)
            (out / mine).write_text('mine')
            if zipped:
                shutil.make_archive(str(out), 'zip', out)
                out = tmp_path / 'case.zip'
            result = sps.read_archive(out)
            assert result.primal('p').equals(solved.primal('p'))
            assert result.sources.keys() == sources.keys(), 'no source but the ones the solve read'
            assert sps.solve(result.spec, result.sources).objective == solved.objective, 'and it solves again'

        @pytest.mark.parametrize(
            ('read', 'suffix', 'into', 'says'),
            [
                pytest.param(sps.scan_archive, '.zip', None, 'needs somewhere to unpack', id='scan-a-zip-with-no-into'),
                pytest.param(
                    sps.scan_archive, '', 'anywhere', 'read where it lies', id='scan-a-directory-with-an-into'
                ),
                pytest.param(
                    sps.read_archive, '', 'anywhere', 'read where it lies', id='read-a-directory-with-an-into'
                ),
            ],
        )
        def test_into_is_asked_for_exactly_where_something_must_be_unpacked_and_kept(
            self, read, suffix, into, says, tmp_path
        ):
            out = tmp_path / f'case{suffix}'
            sps.solve(DISPATCH_YAML, dispatch_table_inputs(), archive=out)
            with pytest.raises(sps.errors.LayoutError, match=says):
                read(out, None if into is None else tmp_path / into)

        def test_unpack_lays_the_archive_out_in_the_directory(self, tmp_path: Path) -> None:
            archive = archive_written(DISPATCH_YAML, dispatch_table_inputs(), tmp_path / 'dispatch.zip')
            spec, sources = archive_question(sps.scan_archive(archive, tmp_path / 'out'))

            assert sources == {k: tmp_path / 'out' / 'sources' / f'{k}.parquet' for k in dispatch_table_inputs()}, (
                'every source comes back as the path it was extracted to, one per key'
            )
            assert all(p.is_file() for p in sources.values()), 'and each path is a file on disk'
            assert (tmp_path / 'out' / 'spec.yaml').is_file(), 'the file lands beside them, as the archive holds it'
            assert to_spec(tmp_path / 'out' / 'spec.yaml') == spec, 'and is the spec handed back'

        def test_a_directory_that_already_holds_something_is_refused(self, tmp_path: Path) -> None:
            """An archive is written whole, so it never merges into what is there."""
            out = tmp_path / 'case'
            out.mkdir()
            (out / 'mine.txt').write_text('not an archive')
            with pytest.raises(sps.errors.LayoutError, match='already holds something'):
                sps.solve(DISPATCH_YAML, dispatch_table_inputs(), archive=out)
            assert sorted(f.name for f in out.iterdir()) == ['mine.txt'], 'and what was there is untouched'

    class TestTheAnswerBesideTheQuestion:
        """An answer read back carries the spec, the sources and the axis it was solved with."""

        @pytest.mark.parametrize(
            ('how', 'held'),
            [
                pytest.param('a regular solve', None, id='a regular solve holds none'),
                pytest.param('solve, archive=dir', 'paths', id='solve into a directory points at its sources'),
                pytest.param(
                    'Model.solve, archive=dir', 'paths', id='Model.solve into a directory points at its sources'
                ),
                pytest.param('solve, archive=zip', 'tables', id='solve into a zip holds the tables it wrote'),
                pytest.param('read back', 'tables', id='read back holds the tables'),
            ],
        )
        def test_an_answer_carries_its_sources_exactly_where_an_archive_holds_it(
            self, how: str, held: str | None, tmp_path: Path
        ) -> None:
            """An archive always carries its sources and a regular answer does not, so only the latter's are `None`."""
            result = _solved(how, DISPATCH_YAML, dispatch_table_inputs(), tmp_path)
            if held is None:
                assert result.sources is None, 'no archive holds this answer, so it holds no sources'
                return
            assert result.sources is not None, 'an archive holds this answer, so it carries the sources'
            assert set(result.sources) == set(sps.tidy(DISPATCH_YAML, dispatch_table_inputs())), (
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
                assert again.objective == pytest.approx(result.objective, rel=1e-9), (
                    'the sources ask the question again'
                )

        @pytest.mark.parametrize('read', [sps.read_archive, sps.scan_archive], ids=['read', 'scanned'])
        def test_the_sources_an_archive_gives_back_archive_again_as_the_same_tables(
            self,
            read: Callable[[Path], sps.types.Result | sps.types.Sweep],
            tmp_path,
        ) -> None:
            """A scanned source is the member itself, first archive's `specsolve_run` and all, which the solve drops."""
            sps.solve(DISPATCH_YAML, dispatch_table_inputs(), archive=tmp_path / 'first').close()
            sps.solve(*archive_question(read(tmp_path / 'first')), archive=tmp_path / 'second').close()
            first, second = sps.read_archive(tmp_path / 'first'), sps.read_archive(tmp_path / 'second')

            assert all(second.sources[name].equals(table) for name, table in first.sources.items()), (
                'the same tables are archived again, whichever reader gave them back'
            )
            assert pl.read_parquet(tmp_path / 'second' / 'sources' / 'load.parquet')[
                InternalColumn.RUN
            ].unique().to_list() == ['second'], (
                'and the member is stamped with the run that wrote it, not the one it was read from'
            )

        @pytest.mark.parametrize(
            'read',
            [sps.read_archive, sps.scan_archive, sps.read_inputs],
            ids=['read_archive', 'scan_archive', 'read_inputs'],
        )
        def test_an_archive_whose_sources_lost_the_run_column_reads_back_and_solves_again(
            self, read: Callable[[Path], sps.types.Result | sps.types.ArchivedInputs], tmp_path: Path
        ) -> None:
            """The run column of a source is optional to every reader, so a store may rewrite the files to share them (#2539)."""
            with sps.solve(DISPATCH_YAML, dispatch_table_inputs(), archive=tmp_path / 'case') as result:
                objective = result.objective
            archive_sources_without_the_run(tmp_path / 'case')
            spec, sources = archive_question(read(tmp_path / 'case'))

            given = sps.tidy(DISPATCH_YAML, dispatch_table_inputs())
            back = sps.tidy(spec, sources)
            assert back.keys() == given.keys(), 'every source is read back'
            assert all(back[name].equals(table) for name, table in given.items()), 'as the table the solve read'
            with sps.solve(spec, sources) as again:
                assert again.objective == pytest.approx(objective, rel=1e-9), 'and they ask the same question'

        def test_a_sweep_resumes_at_an_archive_whose_sources_lost_the_run_column(self, tmp_path: Path) -> None:
            """The resume compares the sources without the run column, whether or not a file still has it (#2539)."""
            sources = {**dispatch_table_inputs(), 'load': load_by_scenario(['low', 'high'])}
            axis = sps.EachLabel('scenario')
            first = sps.solve_over(DISPATCH_YAML, sources, axis, archive=tmp_path / 'study')
            archive_sources_without_the_run(tmp_path / 'study')
            resumed = sps.solve_over(DISPATCH_YAML, sources, axis, archive=tmp_path / 'study')

            assert resumed.records['solved_at'].equals(first.records['solved_at']), (
                'the resume reads the finished slices back rather than solving them again'
            )

        def test_a_sweep_archive_holds_the_sources_it_was_cut_from(self, tmp_path: Path) -> None:
            """A sweep archives its sources whole, not one slice of them."""
            whole = tmp_path / 'load.parquet'
            load_by_scenario(['low', 'high']).write_parquet(whole)
            sources = {**dispatch_table_inputs(), 'load': whole}
            sps.solve_over(DISPATCH_YAML, sources, sps.EachLabel('scenario'), archive=tmp_path / 'study')
            study = sps.read_archive(tmp_path / 'study')

            assert isinstance(study, sps.types.Sweep), 'the archive carries an axis, or this is testing the other type'
            held = pl.read_parquet(tmp_path / 'study' / 'sources' / 'load.parquet')
            assert held['scenario'].unique().sort().to_list() == ['high', 'low'], (
                'the member is the whole source the sweep was cut from, not one slice of it'
            )
            assert held[InternalColumn.RUN].unique().to_list() == ['study'], (
                'stamped with the archive name as a solve archive is, '
                'the sweep key belonging to the slices and not the data'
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
            self, archive: str | None, tmp_path: Path
        ) -> None:
            """`solve_over` always knows its axis; its sources are the archive's, so a regular sweep holds none."""
            axis = sps.EachLabel('scenario')
            sources = {**dispatch_table_inputs(), 'load': load_by_scenario(['low', 'high'])}
            sweep = sps.solve_over(
                DISPATCH_YAML, sources, axis, archive=None if archive is None else tmp_path / archive
            )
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
            assert again.records['objective'].to_list() == pytest.approx(
                sweep.records['objective'].to_list(), rel=1e-9
            ), 'the sources and the axis run the sweep again'

        def test_two_archives_of_one_spec_over_different_numbers_are_told_apart(self, tmp_path: Path) -> None:
            """Two runs of one document hold the same spec, and comparing their sources names the input that moved."""
            halved = dispatch_table_inputs()['load'].with_columns(pl.col('value') * 0.5)
            sps.solve(DISPATCH_YAML, dispatch_table_inputs(), archive=tmp_path / 'base').close()
            sps.solve(DISPATCH_YAML, {**dispatch_table_inputs(), 'load': halved}, archive=tmp_path / 'halved').close()
            base, other = sps.read_archive(tmp_path / 'base'), sps.read_archive(tmp_path / 'halved')

            assert base.spec == other.spec == base.spec, 'one document, so the spec cannot separate them'
            moved = [name for name in sorted(base.sources) if not base.sources[name].equals(other.sources[name])]
            assert moved == ['load'], (
                'and comparing the sources names the one input that moved, not merely that something did'
            )

    class TestAnArchiveLandsWhole:
        def test_a_compiled_program_is_refused_before_a_sweep_opens_its_archive(self, tmp_path):
            """Compiling has no inverse, so `as_program` refuses a Program before a sweep's first slice."""
            sources = {**dispatch_table_inputs(), 'load': load_by_scenario(['low', 'high'])}
            with pytest.raises(sps.errors.SpecsolveError, match=r'compiled Program is not a spec this takes'):
                sps.solve_over(
                    sps.check(DISPATCH_YAML), sources, sps.EachLabel('scenario'), archive=tmp_path / 'never.zip'
                )
            assert not (tmp_path / 'never.zip').exists(), 'refused before an archive is opened'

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
        def test_a_compiled_program_is_not_a_model_any_verb_takes(self, verb) -> None:
            """Compiling has no inverse, so a Program is refused by `as_program`, before anything is built."""
            with pytest.raises(sps.errors.SpecsolveError, match='compiled Program is not a spec this takes'):
                verb(sps.check(DISPATCH_YAML), dispatch_table_inputs())

    class TestTheCatalog:
        def test_the_catalog_says_what_each_file_holds_and_which_column_holds_each_dimension(self, tmp_path):
            """``name`` was the only key, so a constraint named as a parameter was a second ``load``, no path or run."""
            archive_written(
                ARCHIVE_CATALOGED, archive_cataloged_sources(50.0), tmp_path / 'base', frozenset({'activity'})
            )
            assert pl.read_parquet(tmp_path / 'base' / 'catalog.parquet').rows() == [
                ('base', 'answer/activity/load.parquet', 'load', 'constraint', None, None, 'bus', 'bus'),
                ('base', 'answer/dual/load.parquet', 'load', 'constraint', None, None, 'bus', 'bus'),
                ('base', 'answer/expression/spend.parquet', 'spend', 'expression', 'what the dispatch costs', None, None, None),
                ('base', 'answer/primal/p.parquet', 'p', 'variable', None, None, 'generator', 'generator'),
                ('base', 'sources/bus.parquet', 'bus', 'dimension', 'nodes', 'str', 'bus', 'bus'),
                ('base', 'sources/cost.parquet', 'cost', 'parameter', None, 'float', 'generator', 'generator'),
                ('base', 'sources/generator.parquet', 'generator', 'dimension', None, 'str', 'generator', 'generator'),
                ('base', 'sources/generator.site.parquet', 'generator.site', 'mapping', None, None, 'generator', 'generator'),
                ('base', 'sources/generator.site.parquet', 'generator.site', 'mapping', None, None, 'site', 'bus'),
                ('base', 'sources/load.parquet', 'load', 'parameter', None, 'float', 'bus', 'bus'),
                ('base', 'sources/p_max.parquet', 'p_max', 'parameter', 'rating', 'float', 'generator', 'generator'),
            ], (
                'one row per column that holds labels of each file, in path and column order: the constraint load and the '
            'parameter load are told apart by path, a mapping names each column and its dimension, a name over no '
            'dimension has one row with no column, and dtype is only what the spec declares'
            )  # fmt: skip

        @pytest.mark.parametrize('sweep', [pytest.param(False, id='solve'), pytest.param(True, id='sweep')])
        def test_every_parquet_file_an_archive_holds_carries_the_run(self, sweep: bool, tmp_path: Path) -> None:
            """Every writer adds the run itself, so ``reasons.parquet`` and an activity, off the catalog, are checked."""
            integer = override(ARCHIVE_CATALOGED, [INTEGER_DISPATCH])
            out, sources = tmp_path / 'case', archive_cataloged_sources(50.0)
            if sweep:
                load = pl.concat([sources['load'].with_columns(scenario=pl.lit(name)) for name in ('low', 'high')])
                sps.solve_over(
                    integer,
                    {**sources, 'load': load},
                    sps.EachLabel('scenario'),
                    archive=out,
                    outputs={'activity'},
                )
            else:
                archive_written(integer, sources, out, frozenset({'activity'}))
            held = {path.relative_to(out).as_posix() for path in out.rglob('*.parquet')}

            activity = 'activity/load/000000.parquet' if sweep else 'activity/load.parquet'
            assert {'answer/reasons.parquet', f'answer/{activity}'} <= held, (
                'the case writes the two files the catalog test does not reach'
            )
            assert not [path for path in held if InternalColumn.RUN not in pl.read_parquet_schema(out / path)], (
                'a file without the run'
            )

    class TestSeveralArchivesReadAsOneTable:
        def test_a_case_that_wrote_a_file_and_one_that_did_not_are_still_one_table(self, tmp_path: Path) -> None:
            """A phase that never ran writes zero rather than no column, so the rows concatenate."""
            sps.solve(DISPATCH_YAML, dispatch_table_inputs(), archive=tmp_path / 'solved')
            with sps.build(DISPATCH_YAML, dispatch_table_inputs()) as model:
                model.write(tmp_path / 'model.lp')
                model.solve(archive=tmp_path / 'written')

            cases = ('solved', 'written')
            rows = [sps.read_archive(tmp_path / case).metrics for case in cases]
            assert [row.write_seconds == 0.0 for row in rows] == [True, False], (
                'the first case never wrote a file and the second did, or the two schemas were never in question'
            )
            files = pl.concat(pl.read_parquet(tmp_path / case / 'answer' / 'metrics.parquet') for case in cases)
            assert files.height == 2, 'and the two files a warehouse globs are one table'

        def test_archived_cases_say_whether_they_are_comparable(self, tmp_path) -> None:
            """An archived answer carries the spec it answered, so two cases are like with like only where it matches."""
            other = override(to_spec(DISPATCH_YAML), [{'variables': {'p': {'bounds': {'upper': 1000.0}}}}])
            for name, spec in (('base', DISPATCH_YAML), ('capped', other)):
                sps.solve(spec, dispatch_table_inputs(), archive=tmp_path / name)

            base, capped = sps.read_archive(tmp_path / 'base'), sps.read_archive(tmp_path / 'capped')
            assert base.spec == to_spec(DISPATCH_YAML), 'an answer read back carries the spec it answered'
            assert base.spec != capped.spec, 'and two models are not comparing like with like'

    class TestTheColumnsAnAnswerIsReadBy:
        """An answer is read by the columns it needs: a file short of one is refused, and any other column is ignored."""

        @pytest.mark.parametrize('read', [sps.read_archive, sps.scan_archive], ids=['read', 'scanned'])
        @pytest.mark.parametrize(
            ('how', 'member', 'column'),
            [
                pytest.param('solve', 'primal/p.parquet', 'value', id='the values of a variable'),
                pytest.param('solve', 'dual/power_balance.parquet', 'snapshot', id='a dimension of a dual'),
                pytest.param('solve', 'record.parquet', 'objective', id='a column of the record'),
                pytest.param('sweep', 'primal/p/000000.parquet', 'value', id="the values of a sweep's slice"),
                pytest.param('sweep', 'primal/p/000000.parquet', 'scenario', id="the key of a sweep's slice"),
                pytest.param('sweep', 'record/000001.parquet', 'slice', id="a column of a later slice's record"),
                pytest.param('sweep', 'metrics/000001.parquet', 'solves', id="a column of a later slice's metrics"),
                pytest.param('sweep', 'keys.parquet', 'scenario', id="a sweep's keys"),
                pytest.param('windows', 'horizon.parquet', 'snapshot', id='the dimension of a horizon'),
            ],
        )
        def test_an_answer_short_of_a_column_is_refused_by_the_file_and_the_column(
            self, read: Callable[[Path], object], how: str, member: str, column: str, tmp_path: Path
        ) -> None:
            """A table short of its values read back without them, and a sweep's file raised polars' own error."""
            out = archive_answered(how, tmp_path / 'case')
            _damaged(out / 'answer' / member, column)
            with pytest.raises(sps.errors.LayoutError) as refused:
                read(out)
            assert str(out / 'answer' / member) in str(refused.value), 'the refusal names the file'
            assert f"short of ['{column}']" in str(refused.value), 'and the column it lost'

        def test_a_later_slice_short_of_a_column_is_refused_as_its_table_is_read(self, tmp_path: Path) -> None:
            """A read opens every slice; a scan opens the first of each table, so polars refuses a later one at the collect."""
            out = archive_answered('sweep', tmp_path / 'case')
            _damaged(out / 'answer' / 'primal' / 'p' / '000001.parquet', 'value')
            with pytest.raises(sps.errors.LayoutError, match=r"000001\.parquet' is short of \['value'\]"):
                sps.read_archive(out)
            scanned = sps.scan_archive(out)
            with pytest.raises(pl.exceptions.PolarsError, match='value'):
                scanned.scan('p').collect()

        @pytest.mark.parametrize('read', [sps.read_archive, sps.scan_archive], ids=['read', 'scanned'])
        @pytest.mark.parametrize('how', ['solve', 'sweep', 'windows'])
        @pytest.mark.parametrize(
            ('files', 'change'),
            [
                pytest.param(
                    slice(None), lambda t: t.with_columns(project=pl.lit('north')), id='a column added to all'
                ),
                pytest.param(
                    slice(-1, None), lambda t: t.with_columns(project=pl.lit('north')), id='added to the last'
                ),
                pytest.param(slice(0, 1), lambda t: t.with_columns(project=pl.lit('north')), id='added to the first'),
                pytest.param(
                    slice(None),
                    lambda t: t.with_columns(
                        pl.lit('wind').alias(name)
                        for name in ('generator', 'snapshot', 'scenario', 'snapshot_start')
                        if name not in t.columns
                    ),
                    id='columns named after dimensions and axes',
                ),
                pytest.param(slice(None), lambda t: t.drop(InternalColumn.RUN), id='the run column gone'),
                pytest.param(slice(None), lambda t: t.select(reversed(t.columns)), id='the columns in another order'),
            ],
        )
        def test_a_column_the_answer_is_not_read_by_changes_nothing(
            self,
            read: Callable[[Path], sps.types.Result | sps.types.Sweep],
            how: str,
            files: slice,
            change: Callable[[pl.DataFrame], pl.DataFrame],
            tmp_path: Path,
        ) -> None:
            """An added column came back in every table and refused the record, and one in some slices alone refused the sweep."""
            out = archive_answered(how, tmp_path / 'case')
            before = archive_tables(sps.read_archive(out))
            for held in {file.parent for file in (out / 'answer').rglob('*.parquet')}:
                for file in sorted(held.glob('*.parquet'))[files]:
                    change(pl.read_parquet(file)).write_parquet(file)

            after = archive_tables(read(out))
            assert after.keys() == before.keys(), 'the same tables are read'
            for name, table in before.items():
                assert after[name].equals(table), f'{name} is the table it was, its columns in the order they were'

        @pytest.mark.parametrize(('how', 'mine'), [('solve', 'mine.parquet'), ('sweep', 'mine/000000.parquet')])
        def test_a_table_the_spec_does_not_declare_is_ignored(self, how: str, mine: str, tmp_path: Path) -> None:
            """A file added beside the answer's own was read back as one more variable."""
            out = archive_answered(how, tmp_path / 'case')
            (out / 'answer' / 'primal' / mine).parent.mkdir(exist_ok=True)
            pl.DataFrame({'note': ['checked']}).write_parquet(out / 'answer' / 'primal' / mine)
            answer = sps.read_archive(out)
            assert answer.primal('p').height, 'the answer reads back'
            with pytest.raises(sps.errors.SpecsolveError, match="variable 'mine'"):
                answer.primal('mine')

    class TestAnArchiveInAnotherLayout:
        @pytest.mark.parametrize(
            ('swept', 'member', 'damage', 'says'),
            [
                pytest.param(False, 'answer/record.parquet', None, ['record.parquet'], id='a-solve-without-its-record'),
                pytest.param(
                    False,
                    'answer/metrics.parquet',
                    'write_seconds',
                    ["metrics.parquet' is short of ['write_seconds']", 'solve the model again'],
                    id='metrics-short-of-a-column',
                ),
                pytest.param(
                    False,
                    'answer/format.json',
                    ARCHIVE_IN_ANOTHER_LAYOUT,
                    ['sps.read_inputs', f'layout 0, written by specsolve 0.0.1a359, and this package reads layout {ANSWER_LAYOUT}'],
                    id='an-answer-in-another-layout',
                ),
                pytest.param(
                    False, 'answer/format.json', {'answer': 0}, ['sps.read_inputs', 'with no layout stamp'],
                    id='the-stamp-0.1.0-wrote',
                ),
                pytest.param(False, 'answer/format.json', None, ['sps.read_inputs', 'with no layout stamp'], id='no-stamp'),
                pytest.param(True, 'answer/record', None, ["holds no slice under 'record'"], id='a-sweep-without-its-record'),
                pytest.param(True, 'answer/metrics', None, ["holds no slice under 'metrics'"], id='a-sweep-without-its-metrics'),
            ],
        )  # fmt: skip
        def test_an_answer_short_of_what_its_layout_holds_is_refused_by_name(
            self, swept, member, damage, says, tmp_path
        ):
            """A missing file, a column short or a stamp this package does not read is named, and so is the way out."""
            out = tmp_path / 'case'
            if swept:
                sps.solve_over(DISPATCH_SPEC, scenario_sources(), sps.EachLabel('scenario'), archive=out)
            else:
                sps.solve(DISPATCH_YAML, dispatch_table_inputs(), archive=out).close()
            _damaged(out / member, damage)
            with pytest.raises(sps.errors.LayoutError) as refused:
                sps.read_archive(out)
            missing = [part for part in says if part not in str(refused.value)]
            assert not missing, f'the refusal names what is wrong and the way out, and is short of {missing}'

        @pytest.mark.parametrize(
            ('read', 'stamp'),
            [
                pytest.param(sps.read_archive, ARCHIVE_IN_ANOTHER_LAYOUT, id='read_archive-another-layout'),
                pytest.param(sps.read_inputs, None, id='read_inputs-no-stamp'),
            ],
        )
        def test_a_spec_and_sources_in_another_layout_are_refused_with_the_files_that_solve_them_again(
            self, read, stamp, tmp_path
        ):
            out = archive_restamped(
                archive_written(DISPATCH_YAML, dispatch_table_inputs(), tmp_path / 'case'), stamp, tmp_path / 'old'
            )
            with pytest.raises(sps.errors.LayoutError) as refused:
                read(out)
            says = str(refused.value)
            missing = [
                part for part in (repr(str(out)), 'spec.yaml', 'sources/<key>.parquet', 'to_spec') if part not in says
            ]
            assert not missing, f'names the archive and how to read its spec and data, short of {missing}'

        def test_read_inputs_reads_the_spec_and_the_data_of_an_archive_whose_answer_is_in_another_layout(
            self, tmp_path
        ):
            """The answer and the inputs are stamped apart, so an answer in an old layout does not lock the inputs away."""
            out = archive_written(DISPATCH_YAML, dispatch_table_inputs(), tmp_path / 'case')
            (out / ANSWER_DIR / 'format.json').write_text(json.dumps(ARCHIVE_IN_ANOTHER_LAYOUT))
            with pytest.raises(sps.errors.LayoutError) as refused:
                sps.read_archive(out)
            assert f'sps.read_inputs({str(out)!r})' in str(refused.value), (
                'the archive as passed, and the reader that takes it'
            )
            inputs = sps.read_inputs(out)
            assert inputs.axis is None, 'an archive of one solve holds no axis'
            with (
                sps.solve(inputs.spec, inputs.sources) as again,
                sps.solve(DISPATCH_YAML, dispatch_table_inputs()) as direct,
            ):
                assert again.objective == pytest.approx(direct.objective), 'the inputs read back solve the same model'

        @pytest.mark.parametrize(
            'stamp', [pytest.param(ARCHIVE_IN_ANOTHER_LAYOUT, id='another-layout'), pytest.param(None, id='no-stamp')]
        )
        @pytest.mark.parametrize('read', [sps.read_archive, sps.read_inputs], ids=['read_archive', 'read_inputs'])
        def test_either_reader_of_inputs_in_another_layout_names_the_files_that_solve_them_again(
            self,
            read: Callable[[Path], object],
            stamp: dict[str, object] | None,
            tmp_path: Path,
        ) -> None:
            """The refusal names the files that hold the spec and the data, stamped or not, and they solve as before."""
            out = archive_restamped(
                archive_written(DISPATCH_YAML, dispatch_table_inputs(), tmp_path / 'case'), stamp, tmp_path / 'old'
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
                sps.solve(DISPATCH_YAML, dispatch_table_inputs()) as direct,
            ):
                assert again.objective == pytest.approx(direct.objective), (
                    'the files the refusal names solve the same model'
                )

        @pytest.mark.parametrize('suffix', [pytest.param('', id='directory'), pytest.param('.zip', id='zip')])
        def test_read_inputs_reads_a_restamped_directory_or_zip_whose_answer_is_in_another_layout(
            self, tmp_path: Path, suffix: str
        ) -> None:
            """The answer and the inputs are stamped apart, so an answer in an old layout does not lock the inputs away."""
            tree = archive_written(DISPATCH_YAML, dispatch_table_inputs(), tmp_path / 'case')
            (tree / 'answer' / 'format.json').write_text(json.dumps(ARCHIVE_IN_ANOTHER_LAYOUT))
            out = archive_restamped(tree, json.loads((tree / 'format.json').read_text()), tmp_path / f'old{suffix}')

            with pytest.raises(sps.errors.LayoutError) as refused:
                sps.read_archive(out)
            assert f'sps.read_inputs({str(out)!r})' in str(refused.value), (
                'the refusal names the archive as the caller passed it, and the reader that still takes it'
            )

            inputs = sps.read_inputs(out)
            assert inputs.axis is None, 'an archive of one solve holds no axis'
            with (
                sps.solve(inputs.spec, inputs.sources) as again,
                sps.solve(DISPATCH_YAML, dispatch_table_inputs()) as direct,
            ):
                assert again.objective == pytest.approx(direct.objective), 'the inputs read back solve the same model'

        def test_read_inputs_gives_back_what_a_sweep_runs_again_with(self, tmp_path: Path) -> None:
            sps.solve_over(WINDOW, span_sources(12), CARRIED_AXIS, archive=tmp_path / 'roll')
            archived = sps.read_archive(tmp_path / 'roll')
            inputs = sps.read_inputs(tmp_path / 'roll')

            assert inputs.axis == archived.axis, 'the axis the sweep ran with'
            unlike = [key for key in archived.sources if not inputs.sources[key].equals(archived.sources[key])]
            assert inputs.sources.keys() == archived.sources.keys(), 'one table per source the archive holds'
            assert not unlike, f'sources that differ from what read_archive gives back: {unlike}'


class TestRefusals:
    class TestAnArchivedSolution:
        def test_an_archived_expression_with_no_value_refuses_with_its_reason(self, tmp_path):
            """A declared expression the solve could not value reads back as the same refusal, alone and in a dataset."""
            pytest.importorskip('xarray')
            with (
                sps.solve(INTEGER, {'t': range(2), 'load': [1.5, 2.5]}, archive=tmp_path / 'case') as result,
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


class TestEdgeCases:
    class TestAnArchivedSolution:
        def test_an_integer_answer_archives_what_it_has_and_why_it_lacks_the_rest(self, tmp_path):
            """No duals and no value for an expression that reads one: the absence is written with its reason and read back (#2386)."""
            with sps.solve(INTEGER, {'t': range(2), 'load': [1.5, 2.5]}, archive=tmp_path / 'case') as result:
                with pytest.raises(sps.errors.SpecsolveError, match='integer') as no_dual:
                    result.dual('meet')
                with pytest.raises(sps.errors.SpecsolveError) as no_price:
                    result.evaluate('price')
            out = tmp_path / 'case' / 'answer'
            assert sorted(p.name for p in out.iterdir()) == [
                'expression', 'format.json', 'metrics.parquet', 'primal', 'reasons.parquet', 'record.parquet',
            ], (
                'no dual/, there being none to write, no activity/, which was not asked for, '
            'and no spec.yaml, which the archive holds once, beside answer/'
            )  # fmt: skip
            assert pl.read_parquet(out / 'reasons.parquet').drop(InternalColumn.RUN).sort('kind', 'name').rows() == [
                ('dual', '', str(no_dual.value)),
                ('expression', 'price', str(no_price.value)),
            ], 'the whole kind for the duals, one name for the expression, each with the sentence the reader gives'

            loaded = sps.read_archive(tmp_path / 'case')
            assert loaded.evaluate('twice').equals(pl.DataFrame({'t': [0, 1], 'value': [4.0, 6.0]}))
            with pytest.raises(sps.errors.SpecsolveError) as loaded_no_dual:
                loaded.dual('meet')
            with pytest.raises(sps.errors.SpecsolveError) as loaded_no_price:
                loaded.evaluate('price')
            assert str(loaded_no_dual.value) == str(no_dual.value), 'the dual refuses for the reason it refused live'
            assert str(loaded_no_price.value) == str(no_price.value), 'and the expression names the same reason'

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

    class TestAnArchiveHoldsTheSpecAndTheDataThatSolved:
        def test_a_source_is_archived_as_the_table_the_build_read_whatever_shape_it_arrived_in(self, tmp_path):
            """A dict, a sequence, a label range, a one-shot iterator and a path rewritten after the build are read once (#2383)."""
            path = tmp_path / 'load.parquet'
            dispatch_table_inputs()['load'].with_columns(pl.lit('a stray column').alias('note')).write_parquet(path)
            given = {
                'p_max': dict(zip(DISPATCH_GENERATORS, DISPATCH_P_MAX, strict=True)),
                'cost': list(DISPATCH_COST),
                'load': str(path),
                'snapshot': range(DISPATCH_SNAPSHOTS),
                'generator': list(DISPATCH_GENERATORS),
            }
            tidy = sps.tidy(DISPATCH_YAML, given)['load']
            with sps.build(DISPATCH_YAML, {**given, 'generator': iter(DISPATCH_GENERATORS)}) as model:
                dispatch_table_inputs()['load'].with_columns(pl.col('value') * 0.5).write_parquet(path)
                model.solve(archive=tmp_path / 'dispatch').close()
            held = {name: pl.read_parquet(tmp_path / 'dispatch' / 'sources' / f'{name}.parquet') for name in given}

            assert held['cost'].columns == ['generator', 'value', InternalColumn.RUN], (
                'a positional sequence is spread over its labels'
            )
            assert held['cost']['value'].to_list() == list(DISPATCH_COST), 'in label order'
            assert held['snapshot'].columns == ['snapshot', InternalColumn.RUN], 'a bare range is a labels table'
            assert held['snapshot']['snapshot'].to_list() == list(range(DISPATCH_SNAPSHOTS)), (
                'one row per label, in order'
            )
            assert held['generator']['generator'].to_list() == list(DISPATCH_GENERATORS), 'the labels the iterator gave'
            assert held['load'].drop(InternalColumn.RUN).equals(tidy), 'the table read: stray gone, values as built'

        def test_an_archive_reads_back_an_undeclared_expression_however_its_rebuild_sums(self, tmp_path):
            """``osemosys_utopia`` sums in no fixed order, so builds differ in the last bit, which a digest once refused."""
            spec = to_spec(port_spec('osemosys_utopia')).expand()
            sps.solve(spec, port_sources('osemosys_utopia'), archive=tmp_path / 'run.zip').close()
            variable = next(iter(sps.check(spec).variables))
            assert sps.read_archive(tmp_path / 'run.zip').evaluate(f'sum({variable})').height == 1

    class TestTheAnswerBesideTheQuestion:
        """An answer read back carries the spec, the sources and the axis it was solved with."""

        def test_a_sweep_over_labels_given_as_an_iterator_reads_them_once(self, tmp_path: Path) -> None:
            """Every slice and the archive read each source again, so a one-shot iterator was empty after the first read."""
            sources = {
                **dispatch_table_inputs(),
                'load': load_by_scenario(['low', 'high']),
                'generator': iter(DISPATCH_GENERATORS),
            }
            sps.solve_over(DISPATCH_YAML, sources, sps.EachLabel('scenario'), archive=tmp_path / 'study')

            held = pl.read_parquet(tmp_path / 'study' / 'sources' / 'generator.parquet')
            assert held['generator'].to_list() == list(DISPATCH_GENERATORS), (
                'the labels every slice read, in label order'
            )

    class TestAnArchiveLandsWhole:
        def test_an_archive_lands_whole_or_not_at_all(self, tmp_path, monkeypatch):
            """The archive is renamed into place: a missing parent is made, and a refusal or a failure leaves nothing."""
            out = tmp_path / 'nested' / 'dispatch.zip'
            archive_written(DISPATCH_YAML, dispatch_table_inputs(), out)
            assert sorted(p.name for p in out.parent.iterdir()) == ['dispatch.zip'], (
                'the archive alone, no .part beside it'
            )
            assert _staging_for(out) != _staging_for(out), 'two writers to one target stage in separate places'

            refused = tmp_path / 'refused.zip'
            with pytest.raises(sps.errors.DataError, match="no data provided for parameter 'cost'"):
                sps.solve(
                    DISPATCH_YAML, {k: v for k, v in dispatch_table_inputs().items() if k != 'cost'}, archive=refused
                )
            assert not refused.exists(), 'a model that cannot be built writes no archive'

            def fails(self):
                raise RuntimeError('the box went away')

            monkeypatch.setattr(Spec, 'to_yaml', fails)
            with pytest.raises(RuntimeError, match='went away'):
                sps.solve(DISPATCH_YAML, dispatch_table_inputs(), archive=tmp_path / 'later.zip')
            assert not list(tmp_path.glob('later*')), 'a write that did not finish leaves nothing under either name'

        @pytest.mark.parametrize(
            'archive',
            [
                pytest.param(lambda spec, sources, out: archive_written(spec, sources, out), id='solve'),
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
            self, archive, tmp_path: Path, monkeypatch
        ) -> None:
            """A directory of archives is read as ``read_parquet('<dir>/*/<member>')``, so nothing staged may sit there."""
            staged: list[Path] = []
            catalogs = archive_layout._write_catalog

            def watched(*args, **kwargs):
                staged.extend(p.relative_to(tmp_path) for p in tmp_path.rglob('*') if p.is_file())
                return catalogs(*args, **kwargs)

            monkeypatch.setattr(archive_layout, '_write_catalog', watched)
            archive(DISPATCH_YAML, dispatch_table_inputs(), tmp_path / 'study')
            (out,) = tmp_path.iterdir()
            assert out.stem == 'study', 'and nothing staged is left beside the archive'
            if out.is_dir():
                members = {p.relative_to(out).as_posix() for p in out.rglob('*') if p.is_file()}
            else:
                with zipfile.ZipFile(out) as packed:
                    members = set(packed.namelist())
            globbed = sorted(
                str(p) for p in staged if len(p.parts) > 1 and p.relative_to(p.parts[0]).as_posix() in members
            )
            assert globbed == [], f'staged where <dir>/*/<member> reads them, before the archive landed: {globbed}'

    class TestTheCatalog:
        @pytest.mark.parametrize(
            ('north', 'sweep'),
            [pytest.param(500.0, False, id='infeasible'), pytest.param(50.0, True, id='integer-sweep-with-activities')],
        )
        def test_every_archive_catalogs_the_files_it_holds_and_every_file_carries_the_run(self, north, sweep, tmp_path):
            """The catalog listed what the spec declares, so an infeasible solve's named tables it has no file for."""
            out, sources = tmp_path / 'case', archive_cataloged_sources(north)
            if sweep:
                spec = override(ARCHIVE_CATALOGED, [INTEGER_DISPATCH])
                load = pl.concat([sources['load'].with_columns(scenario=pl.lit(name)) for name in ('low', 'high')])
                axis = sps.EachLabel('scenario')
                sps.solve_over(spec, {**sources, 'load': load}, axis, archive=out, outputs=frozenset({'activity'}))
            else:
                archive_written(ARCHIVE_CATALOGED, sources, out)
                with pytest.raises(sps.errors.NoSolutionError, match='infeasible'):
                    sps.read_archive(out).primal('p')
            catalog = pl.read_parquet(out / 'catalog.parquet')
            held = _held_files(out)

            assert any(path.startswith(f'{ANSWER_DIR}/') for path in held) == sweep, 'the case leaves its tables'
            assert set(catalog['path']) == held, 'every source and answer file is listed by its path, and only those'
            assert catalog.select('path', 'column').is_duplicated().sum() == 0, 'a path and a column name one row'
            assert catalog[InternalColumn.RUN].unique().to_list() == ['case'], (
                'every row carries the archive it came from'
            )
            every = {path.relative_to(out).as_posix() for path in out.rglob('*.parquet')}
            assert not [path for path in every if InternalColumn.RUN not in pl.read_parquet_schema(out / path)], (
                'a file without the run'
            )

        def test_a_query_the_catalog_drives_reads_every_file_of_a_rolling_horizon_as_written(self, tmp_path):
            """The catalog was built from the spec, so it missed a window's key column."""
            rolling_archive(tmp_path)
            out = tmp_path / 'roll'
            with zipfile.ZipFile(tmp_path / 'roll.zip') as packed:
                packed.extractall(out)
            catalog = pl.read_parquet(out / 'catalog.parquet')
            for (held,), rows in catalog.group_by('path'):
                listed = set(rows['column'].drop_nulls())
                labels = {
                    c for c in archive_columns_of(out / str(held)) if c != 'value' and not c.startswith('specsolve_')
                }
                assert listed == labels, f'{held} holds the label columns its rows name, and no other'
            for path in ('answer/primal/soc', 'answer/horizon.parquet'):
                assert catalog.filter(path=path).select('column', 'dim').rows() == [
                    ('snapshot', 'snapshot'), ('snapshot_start', 'snapshot'),
                ], f'{path} holds the window key as a label of the windowed dimension'  # fmt: skip

        def test_a_parameter_passed_in_another_column_order_is_catalogued_as_its_tidy_table(
            self, tmp_path: Path
        ) -> None:
            """A parameter passed as a path in another column order is archived as its tidy table, in the spec's order."""
            spec = named_spec(
                'over_g_t',
                {'parameters': {'p_max': {'dims': ['g', 't']}}, 'variables': {'x': {'bounds': {'upper': 'p_max'}}}},
            )
            path = tmp_path / 'p_max.parquet'
            pl.DataFrame(
                {'value': [100.0, 90.0], 't': [0, 0], 'note': ['a stray column'] * 2, 'g': ['wind', 'gas']}
            ).write_parquet(path)
            archive_written(spec, {'g': ['wind', 'gas'], 't': [0], 'p_max': str(path)}, tmp_path / 'case')
            held = pl.read_parquet_schema(tmp_path / 'case' / 'sources' / 'p_max.parquet')
            catalog = pl.read_parquet(tmp_path / 'case' / 'catalog.parquet')
            places = catalog.filter(pl.col('path') == 'sources/p_max.parquet').select('column', 'dim').rows()

            assert list(held) == ['g', 't', 'value', InternalColumn.RUN], (
                "the archived file is the tidy table: the declared order rather than the caller's, the stray column gone"
            )
            assert places == [('g', 'g'), ('t', 't')], (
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
            """The catalog listed what the spec declares, so an infeasible solve's named tables it has no file for."""
            out, sources = tmp_path / 'case', archive_cataloged_sources(north)
            if sweep:
                load = pl.concat([sources['load'].with_columns(scenario=pl.lit(name)) for name in ('low', 'high')])
                sps.solve_over(ARCHIVE_CATALOGED, {**sources, 'load': load}, sps.EachLabel('scenario'), archive=out)
            else:
                archive_written(ARCHIVE_CATALOGED, sources, out)
            catalog = pl.read_parquet(out / 'catalog.parquet')
            held = _held_files(out)

            assert any(path.startswith('answer/') for path in held) == answered, 'the case leaves the tables it says'
            assert set(catalog['name']) == {path.split('/')[-1].removesuffix('.parquet') for path in held}, (
                'the catalog names what the archive holds a file for, and nothing it does not'
            )
            assert set(catalog['path']) == held, (
                'every source and answer file is listed by its path, and every path is there'
            )
            assert catalog.select('path', 'column').is_duplicated().sum() == 0, 'a path and a column name one row'
            assert catalog[InternalColumn.RUN].unique().to_list() == ['case'], (
                'every row carries the archive it came from'
            )
            for path, column in catalog.drop_nulls('column').select('path', 'column').iter_rows():
                assert column in archive_columns_of(out / path), f'{path} holds the column {column!r} its row names'
            assert all(InternalColumn.RUN in archive_columns_of(out / path) for path in held), (
                'every file listed carries the run'
            )
            assert InternalColumn.RUN not in set(catalog['column']), (
                'the run on every file holds no labels, so the catalog lists it nowhere'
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
            tmp_path: Path,
        ) -> None:
            """The catalog was built from the spec, so it missed a label sweep's ``scenario`` column and a window's key."""
            if windowed:
                rolling_archive(tmp_path)
                out = _unpacked(tmp_path / 'roll.zip', tmp_path / 'roll')
            else:
                out = tmp_path / 'study'
                sources = {**dispatch_table_inputs(), 'load': load_by_scenario(['low', 'high'])}
                sps.solve_over(DISPATCH_YAML, sources, sps.EachLabel('scenario'), archive=out)
            catalog = pl.read_parquet(out / 'catalog.parquet')

            for (held,), rows in catalog.group_by('path'):
                listed = set(rows['column'].drop_nulls())
                assert listed == _labels_of(out / str(held)), (
                    f'{held} holds the label columns its rows name, and no other'
                )
                pl.scan_parquet(out / str(held)).select(*listed).collect()
            assert catalog.filter(path=path, column=column)['dim'].to_list() == [dim], (
                f'{path} holds {column!r} as written, over the dimension the sweep cut'
            )

    class TestSeveralArchivesReadAsOneTable:
        def test_a_sweep_carries_the_spec_it_answered_once(self, tmp_path: Path) -> None:
            """Every slice answers one spec, so the sweep holds it once rather than a copy per slice."""
            sources = {**dispatch_table_inputs(), 'load': load_by_scenario(['low', 'high'])}
            runs = sps.solve_over(DISPATCH_YAML, sources, sps.EachLabel('scenario'), archive=tmp_path / 'case')

            assert runs.spec == sps.solve(DISPATCH_YAML, dispatch_table_inputs()).spec, (
                'the spec one solve of the same file carries'
            )
            assert sps.read_archive(tmp_path / 'case').spec == runs.spec, 'and an archived sweep reads it back'
