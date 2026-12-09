"""``archive=``: a spec, its data and its answer as one file, and back, from the inside: these tests patch a function or read a private name."""

from __future__ import annotations

import json
import zipfile
from typing import TYPE_CHECKING

import polars as pl
import pytest
import yaml as pyyaml
from mathspec import to_spec
from mathspec.spec import Spec

import specsolve as sps
from specsolve import _archive_layout as archive_layout
from specsolve._answer.layout import ANSWER_LAYOUT, METRICS_FILE
from specsolve._answer.outputs import KINDS
from specsolve._archive_layout import ANSWER_DIR, INPUTS_LAYOUT, _staging_for
from specsolve._inputs import as_program
from specsolve._names import InternalColumn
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
    port_sources,
    port_spec,
)
from tests.models import (
    ARCHIVE_CATALOGED,
    ARCHIVE_IN_ANOTHER_LAYOUT,
    CARRIED_AXIS,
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


class TestAnArchiveHoldsTheSpecAndTheDataThatSolved:
    """What an archive writes of its sources is what the solve read, and it solves again to the same answer."""

    @pytest.mark.parametrize('name', sorted(PORT_REFERENCES), ids=str)
    def test_what_attaches_from_the_archive_is_what_attached_from_the_tables(self, name: str, tmp_path: Path) -> None:
        program = expanded(port_spec(name)).program
        sources = port_sources(name)
        archive = archive_written(expanded(port_spec(name)), sources, tmp_path / 'model.zip')
        spec, unpacked = archive_question(sps.read_archive(archive, tmp_path / 'out'))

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
        archive = archive_written(dispatch_yaml, sources, tmp_path / 'dispatch.zip')
        _, unpacked = archive_question(sps.scan_archive(archive, tmp_path / 'out'))
        cost = pl.read_parquet(unpacked['cost'])
        snapshot = pl.read_parquet(unpacked['snapshot'])

        assert cost.columns == ['generator', 'value', InternalColumn.RUN], (
            'a positional sequence is spread over its labels'
        )
        assert cost['value'].to_list() == list(DISPATCH_COST), 'in label order'
        assert snapshot.columns == ['snapshot', 'specsolve_position', InternalColumn.RUN], (
            'a bare label range is written as a labels table'
        )
        assert snapshot['specsolve_position'].to_list() == list(range(DISPATCH_SNAPSHOTS)), (
            'one row per label, numbered in label order'
        )

    def test_the_archive_is_the_file_and_stored_parquet(
        self, dispatch_yaml: Path, dispatch_table_inputs, tmp_path: Path
    ) -> None:
        archive = archive_written(dispatch_yaml, dispatch_table_inputs, tmp_path / 'dispatch.zip')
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
        archive = archive_written(dispatch_yaml, sources, tmp_path / 'dispatch')
        member = archive / 'sources' / 'load.parquet'

        held = pl.read_parquet(member)
        assert held.drop(InternalColumn.RUN).equals(sps.tidy(dispatch_yaml, sources)['load']), (
            'the stray column is gone, as it is at attach, and the run column is the only one added'
        )
        assert held[InternalColumn.RUN].unique().to_list() == ['dispatch'], 'stamped with the run that wrote it'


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


def _held_files(archive: Path) -> set[str]:
    """Every source, and every table of the answer, as its path inside *archive*: a file, or a sweep's directory."""
    held = [*(archive / 'sources').glob('*.parquet')]
    held += [path for kind in KINDS for path in (archive / ANSWER_DIR / kind).glob('*')]
    return {path.relative_to(archive).as_posix() for path in held}


class TestAnArchiveLandsWhole:
    """A reader never meets an archive that is half written."""

    def test_the_archive_lands_whole(
        self, dispatch_yaml: Path, dispatch_table_inputs, tmp_path: Path, monkeypatch
    ) -> None:
        """The archive is renamed into place: a missing parent is made, and a failure leaves nothing."""
        out = tmp_path / 'nested' / 'dispatch.zip'
        archive_written(dispatch_yaml, dispatch_table_inputs, out)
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
        self, archive, dispatch_yaml: Path, dispatch_table_inputs, tmp_path: Path, monkeypatch
    ) -> None:
        """A directory of archives is read as ``read_parquet('<dir>/*/<member>')``, so nothing staged may sit there."""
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


class TestTheAnswerBesideTheQuestion:
    """An answer read back carries the spec, the sources and the axis it was solved with."""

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
        """An archive always carries its sources and a regular answer does not, so only the latter's are `None`."""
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

    @pytest.mark.parametrize('read', [sps.read_archive, sps.scan_archive], ids=['read', 'scanned'])
    def test_the_sources_an_archive_gives_back_archive_again_as_the_same_tables(
        self,
        read: Callable[[Path], sps.types.Result | sps.types.Sweep],
        dispatch_yaml: Path,
        dispatch_table_inputs,
        tmp_path,
    ) -> None:
        """A scanned source is the member itself, first archive's `specsolve_run` and all, which the solve drops."""
        sps.solve(dispatch_yaml, dispatch_table_inputs, archive=tmp_path / 'first').close()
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
        assert held[InternalColumn.RUN].unique().to_list() == ['study'], (
            'stamped with the archive name as a solve archive is, '
            'the sweep key belonging to the slices and not the data'
        )


class TestTheCatalog:
    """The catalog names every file an archive holds and the column each dimension is in."""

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
        archive_written(spec, {'generator': ['wind', 'gas'], 'snapshot': [0], 'p_max': str(path)}, tmp_path / 'case')
        held = pl.read_parquet_schema(tmp_path / 'case' / 'sources' / 'p_max.parquet')
        catalog = pl.read_parquet(tmp_path / 'case' / 'catalog.parquet')
        places = catalog.filter(pl.col('path') == 'sources/p_max.parquet').select('column', 'dim').rows()

        assert list(held) == ['generator', 'snapshot', 'value', InternalColumn.RUN], (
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
        """The catalog listed what the spec declares, so an infeasible solve's named tables it has no file for."""
        out, sources = tmp_path / 'case', archive_cataloged_sources(north)
        if sweep:
            load = pl.concat([sources['load'].with_columns(scenario=pl.lit(name)) for name in ('low', 'high')])
            sps.solve_over(
                to_spec(ARCHIVE_CATALOGED), {**sources, 'load': load}, sps.EachLabel('scenario'), archive=out
            )
        else:
            archive_written(to_spec(ARCHIVE_CATALOGED), sources, out)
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
        assert catalog[InternalColumn.RUN].unique().to_list() == ['case'], 'every row carries the archive it came from'
        for path, column in catalog.drop_nulls('column').select('path', 'column').iter_rows():
            assert column in archive_columns_of(out / path), f'{path} holds the column {column!r} its row names'
        assert all(InternalColumn.RUN in archive_columns_of(out / path) for path in held), (
            'every file listed carries the run'
        )
        assert InternalColumn.RUN not in set(catalog['column']), (
            'the run on every file holds no labels, so the catalog lists it nowhere'
        )

    @pytest.mark.parametrize('sweep', [pytest.param(False, id='solve'), pytest.param(True, id='sweep')])
    def test_every_parquet_file_an_archive_holds_carries_the_run(self, sweep: bool, tmp_path: Path) -> None:
        """Every writer adds the run itself, so ``reasons.parquet`` and an activity, off the catalog, are checked."""
        integer = {
            **ARCHIVE_CATALOGED,
            'variables': {'p': {**ARCHIVE_CATALOGED['variables']['p'], 'domain': 'integer'}},
        }
        out, sources = tmp_path / 'case', archive_cataloged_sources(50.0)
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
            archive_written(to_spec(integer), sources, out, frozenset({'activity'}))
        held = {path.relative_to(out).as_posix() for path in out.rglob('*.parquet')}

        activity = 'activity/load/000000.parquet' if sweep else 'activity/load.parquet'
        assert {f'{ANSWER_DIR}/reasons.parquet', f'{ANSWER_DIR}/{activity}'} <= held, (
            'the case writes the two files the catalog test does not reach'
        )
        assert not [path for path in held if InternalColumn.RUN not in pl.read_parquet_schema(out / path)], (
            'a file without the run'
        )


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
        """A warehouse tool reads a glob with the schema of one file, so a solve and a sweep's slices share one."""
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
        globbed = pl.concat([pl.read_parquet(str(solves)), pl.read_parquet(str(slices))]).sort(
            InternalColumn.RUN, 'slice'
        )
        assert globbed.select(InternalColumn.RUN, 'slice_axis', 'slice').rows() == [
            ('rolling', 'snapshot_start', '0'),
            ('rolling', 'snapshot_start', '4'),
            ('rolling', 'snapshot_start', '8'),
            ('scenarios', 'scenario', 'high'),
            ('scenarios', 'scenario', 'low'),
            ('single', None, None),
        ], 'the two globs read every row, the slice named as text and null for the single solve'


class TestAnArchiveInAnotherLayout:
    """A file in another layout is refused by name, and `read_inputs` still reads a spec and data it can."""

    @pytest.mark.parametrize(
        ('stamp', 'named'),
        [
            pytest.param(
                ARCHIVE_IN_ANOTHER_LAYOUT,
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
        tree = archive_written(dispatch_yaml, dispatch_table_inputs, tmp_path / 'case')
        (tree / ANSWER_DIR / 'format.json').write_text(json.dumps(ARCHIVE_IN_ANOTHER_LAYOUT))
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
            sps.solve(dispatch_yaml, dispatch_table_inputs) as direct,
        ):
            assert again.objective == pytest.approx(direct.objective), 'the inputs read back solve the same model'
