"""``archive=``: a spec, its data and its answer as one file or directory, and back."""

from __future__ import annotations

import json
import shutil
import zipfile
from typing import TYPE_CHECKING

import polars as pl
import pytest
from mathspec import to_spec
from mathspec.spec import Spec

import specsolve as sps
from specsolve import _archive_layout as archive_layout
from specsolve._answer import ENTRIES
from specsolve._answer.layout import ANSWER_LAYOUT
from specsolve._archive_layout import ANSWER_DIR, INPUTS_LAYOUT, _staging_for
from specsolve._names import InternalColumn
from tests.conftest import (
    DISPATCH_COST,
    DISPATCH_GENERATORS,
    DISPATCH_P_MAX,
    DISPATCH_SNAPSHOTS,
    DISPATCH_SPEC,
    expanded,
    load_by_scenario,
    port_sources,
    port_spec,
    rolling_archive,
)
from tests.models import (
    ARCHIVE_CATALOGED,
    ARCHIVE_IN_ANOTHER_LAYOUT,
    archive_cataloged_sources,
    archive_columns_of,
    archive_restamped,
    archive_written,
    scenario_sources,
)

if TYPE_CHECKING:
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


class TestAnArchivedSolution:
    def test_an_archived_solution_holds_every_kind_and_a_scan_reads_at_the_call_what_a_read_holds_whole(
        self, dispatch_yaml, dispatch_table_inputs, tmp_path
    ):
        """A solve into a directory points at its members, a scan reads each when asked, a read outlives the files."""
        saved = tmp_path / 'solution'
        with sps.solve(dispatch_yaml, dispatch_table_inputs, outputs={'activity'}, archive=saved) as result:
            was = result.primal('p')
            assert result.sources == {k: saved / 'sources' / f'{k}.parquet' for k in dispatch_table_inputs}
        for kind in ('dual', 'activity'):
            assert {p.stem for p in (saved / 'answer' / kind).iterdir()} == {'power_balance'}, (
                f'one {kind} file per row'
            )
        loaded, scanned = sps.read_archive(saved), sps.scan_archive(saved)
        assert isinstance(loaded.sources['load'], pl.DataFrame), 'a source read whole is the table the member holds'
        assert scanned.sources['load'] == saved / 'sources' / 'load.parquet', 'a scanned one is the path to it'
        was.with_columns(pl.col('value') * 2).write_parquet(saved / 'answer' / 'primal' / 'p.parquet')
        assert scanned.primal('p')['value'].to_list() == (was['value'] * 2).to_list(), 'the scan reads the file found'
        shutil.rmtree(saved)
        assert loaded.primal('p').equals(was), 'the answer read whole was in memory before the files went'
        with pytest.raises(FileNotFoundError):
            scanned.primal('p')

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


class TestAnArchiveHoldsTheSpecAndTheDataThatSolved:
    def test_a_source_is_archived_as_the_table_the_build_read_whatever_shape_it_arrived_in(
        self, dispatch_yaml, dispatch_table_inputs, tmp_path
    ):
        """A dict, a sequence, a label range, a one-shot iterator and a path rewritten after the build are read once (#2383)."""
        path = tmp_path / 'load.parquet'
        dispatch_table_inputs['load'].with_columns(pl.lit('a stray column').alias('note')).write_parquet(path)
        given = {
            'p_max': dict(zip(DISPATCH_GENERATORS, DISPATCH_P_MAX, strict=True)),
            'cost': list(DISPATCH_COST),
            'load': str(path),
            'snapshot': range(DISPATCH_SNAPSHOTS),
            'generator': list(DISPATCH_GENERATORS),
        }
        tidy = sps.tidy(dispatch_yaml, given)['load']
        with sps.build(dispatch_yaml, {**given, 'generator': iter(DISPATCH_GENERATORS)}) as model:
            dispatch_table_inputs['load'].with_columns(pl.col('value') * 0.5).write_parquet(path)
            model.solve(archive=tmp_path / 'dispatch').close()
        held = {name: pl.read_parquet(tmp_path / 'dispatch' / 'sources' / f'{name}.parquet') for name in given}

        assert held['cost'].columns == ['generator', 'value', InternalColumn.RUN], (
            'a positional sequence is spread over its labels'
        )
        assert held['cost']['value'].to_list() == list(DISPATCH_COST), 'in label order'
        assert held['snapshot'].columns == ['snapshot', InternalColumn.RUN], 'a bare range is a labels table'
        assert held['snapshot']['snapshot'].to_list() == list(range(DISPATCH_SNAPSHOTS)), 'one row per label, in order'
        assert held['generator']['generator'].to_list() == list(DISPATCH_GENERATORS), 'the labels the iterator gave'
        assert held['load'].drop(InternalColumn.RUN).equals(tidy), 'the table read: stray gone, values as built'

    def test_an_updated_model_archives_the_data_it_actually_answered(
        self, dispatch_yaml, dispatch_table_inputs, tmp_path
    ):
        halved = dispatch_table_inputs['load'].with_columns(pl.col('value') * 0.5)
        with sps.build(dispatch_yaml, dispatch_table_inputs) as model:
            assert model.solve().sources is None, 'no archive holds this answer, so it holds no sources'
            after = model.update({'load': halved}).solve(archive=tmp_path / 'updated.zip')
        loaded = sps.read_archive(tmp_path / 'updated.zip', tmp_path / 'updated')
        with sps.solve(loaded.spec, loaded.sources) as resolved:
            assert resolved.objective == pytest.approx(after.objective, rel=1e-9), 're-solves to the answer it carries'

    def test_an_archive_reads_back_an_undeclared_expression_however_its_rebuild_sums(self, tmp_path):
        """``osemosys_utopia`` sums in no fixed order, so builds differ in the last bit, which a digest once refused."""
        spec = expanded(port_spec('osemosys_utopia'))
        sps.solve(spec, port_sources('osemosys_utopia'), archive=tmp_path / 'run.zip').close()
        variable = next(iter(sps.check(spec).variables))
        assert sps.read_archive(tmp_path / 'run.zip').evaluate(f'sum({variable})').height == 1


class TestAZipAndADirectory:
    def test_a_zip_and_a_directory_hold_the_same_members_and_read_alike(
        self, dispatch_yaml, dispatch_table_inputs, tmp_path
    ):
        """The suffix picks the container, and a zip read whole leaves nothing unpacked and holds its sources."""
        zipped = sps.solve(dispatch_yaml, dispatch_table_inputs, archive=tmp_path / 'case.zip')
        sps.solve(dispatch_yaml, dispatch_table_inputs, archive=tmp_path / 'case').close()
        assert all(isinstance(table, pl.DataFrame) for table in zipped.sources.values()), 'the tables it wrote'
        with zipfile.ZipFile(tmp_path / 'case.zip') as packed:
            members = {info.filename: info.compress_type for info in packed.infolist()}
            stamp = json.loads(packed.read('format.json'))
            primal = packed.read('answer/primal/p.parquet')
        assert {name for name in members if not name.startswith('answer/')} == {
            'format.json', 'spec.yaml', 'catalog.parquet', *(f'sources/{k}.parquet' for k in dispatch_table_inputs),
        }, 'the stamp, spec.yaml, one member per source key and the catalog, and the answer under its own directory'  # fmt: skip
        assert set(members.values()) == {zipfile.ZIP_STORED}, 'members are stored — parquet is already compressed'
        assert stamp == {'layout': INPUTS_LAYOUT, 'specsolve': sps.__version__}, 'inputs stamped apart from the answer'
        spread = {f.relative_to(tmp_path / 'case').as_posix() for f in (tmp_path / 'case').rglob('*') if f.is_file()}
        assert spread == set(members), 'the directory holds the same members, as files instead of packed'
        assert (tmp_path / 'case' / 'answer' / 'primal' / 'p.parquet').read_bytes() == primal, 'and the same bytes'
        assert sps.read_archive(tmp_path / 'case.zip').objective == zipped.objective
        assert sorted(path.name for path in tmp_path.iterdir()) == ['case', 'case.zip'], 'nothing staged or unpacked'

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
    def test_a_zip_outside_the_layout_is_refused(self, members, says, tmp_path):
        path = tmp_path / 'other.zip'
        with zipfile.ZipFile(path, 'w') as zipped:
            for name, data in members.items():
                zipped.writestr(name, data)
        with pytest.raises(sps.errors.LayoutError) as excinfo:
            sps.read_archive(path, tmp_path / 'out')
        assert says in str(excinfo.value), 'the message names what was found, and the layout archive= writes'
        assert not (tmp_path / 'out').exists(), 'nothing is extracted from a zip that is not an archive'

    @pytest.mark.parametrize(
        ('read', 'suffix', 'into', 'says'),
        [
            pytest.param(sps.scan_archive, '.zip', None, 'needs somewhere to unpack', id='scan-a-zip-with-no-into'),
            pytest.param(sps.scan_archive, '', 'anywhere', 'read where it lies', id='scan-a-directory-with-an-into'),
            pytest.param(sps.read_archive, '', 'anywhere', 'read where it lies', id='read-a-directory-with-an-into'),
        ],
    )
    def test_into_is_asked_for_exactly_where_something_must_be_unpacked_and_kept(
        self, read, suffix, into, says, dispatch_yaml, dispatch_table_inputs, tmp_path
    ):
        out = tmp_path / f'case{suffix}'
        sps.solve(dispatch_yaml, dispatch_table_inputs, archive=out)
        with pytest.raises(sps.errors.LayoutError, match=says):
            read(out, None if into is None else tmp_path / into)


class TestAnArchiveLandsWhole:
    def test_an_archive_lands_whole_or_not_at_all(self, dispatch_yaml, dispatch_table_inputs, tmp_path, monkeypatch):
        """The archive is renamed into place: a missing parent is made, and a refusal or a failure leaves nothing."""
        out = tmp_path / 'nested' / 'dispatch.zip'
        archive_written(dispatch_yaml, dispatch_table_inputs, out)
        assert sorted(p.name for p in out.parent.iterdir()) == ['dispatch.zip'], 'the archive alone, no .part beside it'
        assert _staging_for(out) != _staging_for(out), 'two writers to one target stage in separate places'

        refused = tmp_path / 'refused.zip'
        with pytest.raises(sps.errors.DataError, match="no data provided for parameter 'cost'"):
            sps.solve(dispatch_yaml, {k: v for k, v in dispatch_table_inputs.items() if k != 'cost'}, archive=refused)
        assert not refused.exists(), 'a model that cannot be built writes no archive'

        def fails(self):
            raise RuntimeError('the box went away')

        monkeypatch.setattr(Spec, 'to_yaml', fails)
        with pytest.raises(RuntimeError, match='went away'):
            sps.solve(dispatch_yaml, dispatch_table_inputs, archive=tmp_path / 'later.zip')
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
        catalogs = archive_layout._write_catalog

        def watched(*args, **kwargs):
            staged.extend(p.relative_to(tmp_path) for p in tmp_path.rglob('*') if p.is_file())
            return catalogs(*args, **kwargs)

        monkeypatch.setattr(archive_layout, '_write_catalog', watched)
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

    def test_a_compiled_program_is_refused_before_a_sweep_opens_its_archive(
        self, dispatch_yaml, dispatch_table_inputs, tmp_path
    ):
        """Compiling has no inverse, so `as_program` refuses a Program before a sweep's first slice."""
        sources = {**dispatch_table_inputs, 'load': load_by_scenario(['low', 'high'])}
        with pytest.raises(sps.errors.SpecsolveError, match=r'compiled Program is not a spec this takes'):
            sps.solve_over(sps.check(dispatch_yaml), sources, sps.EachLabel('scenario'), archive=tmp_path / 'never.zip')
        assert not (tmp_path / 'never.zip').exists(), 'refused before an archive is opened'


def _held_files(archive):
    """Every source, and every table of the answer, as its path inside *archive*: a file, or a sweep's directory."""
    held = [*(archive / 'sources').glob('*.parquet')]
    held += [path for kind in ENTRIES for path in (archive / ANSWER_DIR / kind).glob('*')]
    return {path.relative_to(archive).as_posix() for path in held}


class TestTheCatalog:
    def test_the_catalog_says_what_each_file_holds_and_which_column_holds_each_dimension(self, tmp_path):
        """``name`` was the only key, so a constraint named as a parameter was a second ``load``, no path or run."""
        archive_written(
            to_spec(ARCHIVE_CATALOGED), archive_cataloged_sources(50.0), tmp_path / 'base', frozenset({'activity'})
        )
        assert pl.read_parquet(tmp_path / 'base' / 'catalog.parquet').rows() == [
            ('base', 'answer/activity/load.parquet', 'load', 'constraint', None, None, 'bus', 'bus'),
            ('base', 'answer/dual/load.parquet', 'load', 'constraint', None, None, 'bus', 'bus'),
            ('base', 'answer/expression/spend.parquet', 'spend', 'expression', 'what the dispatch costs', None, None, None),
            ('base', 'answer/primal/p.parquet', 'p', 'variable', None, None, 'generator', 'generator'),
            ('base', 'sources/bus.parquet', 'bus', 'dimension', 'nodes', 'str', 'bus', 'bus'),
            ('base', 'sources/cost.parquet', 'cost', 'parameter', None, 'float', 'generator', 'generator'),
            ('base', 'sources/generator.parquet', 'generator', 'dimension', None, 'str', 'generator', 'generator'),
            ('base', 'sources/load.parquet', 'load', 'parameter', None, 'float', 'bus', 'bus'),
            ('base', 'sources/p_max.parquet', 'p_max', 'parameter', 'rating', 'float', 'generator', 'generator'),
            ('base', 'sources/sited.parquet', 'sited', 'relation', None, None, 'at', 'bus'),
            ('base', 'sources/sited.parquet', 'sited', 'relation', None, None, 'generator', 'generator'),
        ], (
            'one row per column that holds labels of each file, in path and column order: the constraint load and the '
            'parameter load are told apart by path, a relation names each role and its dimension, a name over no '
            'dimension has one row with no column, and dtype is only what the spec declares'
        )  # fmt: skip

    @pytest.mark.parametrize(
        ('north', 'sweep'),
        [pytest.param(500.0, False, id='infeasible'), pytest.param(50.0, True, id='integer-sweep-with-activities')],
    )
    def test_every_archive_catalogs_the_files_it_holds_and_every_file_carries_the_run(self, north, sweep, tmp_path):
        """The catalog listed what the spec declares, so an infeasible solve's named tables it has no file for."""
        out, sources = tmp_path / 'case', archive_cataloged_sources(north)
        if sweep:
            spec = {
                **ARCHIVE_CATALOGED,
                'variables': {'p': {**ARCHIVE_CATALOGED['variables']['p'], 'domain': 'integer'}},
            }
            load = pl.concat([sources['load'].with_columns(scenario=pl.lit(name)) for name in ('low', 'high')])
            axis = sps.EachLabel('scenario')
            sps.solve_over(to_spec(spec), {**sources, 'load': load}, axis, archive=out, outputs=frozenset({'activity'}))
        else:
            archive_written(to_spec(ARCHIVE_CATALOGED), sources, out)
            with pytest.raises(sps.errors.NoSolutionError, match='infeasible'):
                sps.read_archive(out).primal('p')
        catalog = pl.read_parquet(out / 'catalog.parquet')
        held = _held_files(out)

        assert any(path.startswith(f'{ANSWER_DIR}/') for path in held) == sweep, 'the case leaves its tables'
        assert set(catalog['path']) == held, 'every source and answer file is listed by its path, and only those'
        assert catalog.select('path', 'column').is_duplicated().sum() == 0, 'a path and a column name one row'
        assert catalog[InternalColumn.RUN].unique().to_list() == ['case'], 'every row carries the archive it came from'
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
            labels = {c for c in archive_columns_of(out / str(held)) if c != 'value' and not c.startswith('specsolve_')}
            assert listed == labels, f'{held} holds the label columns its rows name, and no other'
        for path in ('answer/primal/soc', 'answer/horizon.parquet'):
            assert catalog.filter(path=path).select('column', 'dim').rows() == [
                ('snapshot', 'snapshot'), ('snapshot_start', 'snapshot'),
            ], f'{path} holds the window key as a label of the windowed dimension'  # fmt: skip


def _damaged(path, damage):
    """*path* deleted where *damage* is None, short of the column *damage* names, or a stamp rewritten to *damage*."""
    if damage is None:
        shutil.rmtree(path) if path.is_dir() else path.unlink()
    elif isinstance(damage, str):
        pl.read_parquet(path).drop(damage).write_parquet(path)
    else:
        path.write_text(json.dumps(damage))


class TestAnArchiveInAnotherLayout:
    @pytest.mark.parametrize(
        ('swept', 'member', 'damage', 'says'),
        [
            pytest.param(False, 'answer/record.parquet', None, ['record.parquet'], id='a-solve-without-its-record'),
            pytest.param(
                False,
                'answer/metrics.parquet',
                'write_seconds',
                ["Metrics row that is short of ['write_seconds']", 'solve the model again'],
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
        self, swept, member, damage, says, dispatch_yaml, dispatch_table_inputs, tmp_path
    ):
        """A missing file, a column short or a stamp this package does not read is named, and so is the way out."""
        out = tmp_path / 'case'
        if swept:
            sps.solve_over(DISPATCH_SPEC, scenario_sources(), sps.EachLabel('scenario'), archive=out)
        else:
            sps.solve(dispatch_yaml, dispatch_table_inputs, archive=out).close()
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
        self, read, stamp, dispatch_yaml, dispatch_table_inputs, tmp_path
    ):
        out = archive_restamped(
            archive_written(dispatch_yaml, dispatch_table_inputs, tmp_path / 'case'), stamp, tmp_path / 'old'
        )
        with pytest.raises(sps.errors.LayoutError) as refused:
            read(out)
        says = str(refused.value)
        missing = [
            part for part in (repr(str(out)), 'spec.yaml', 'sources/<key>.parquet', 'to_spec') if part not in says
        ]
        assert not missing, f'names the archive and how to read its spec and data, short of {missing}'

    def test_read_inputs_reads_the_spec_and_the_data_of_an_archive_whose_answer_is_in_another_layout(
        self, dispatch_yaml, dispatch_table_inputs, tmp_path
    ):
        """The answer and the inputs are stamped apart, so an answer in an old layout does not lock the inputs away."""
        out = archive_written(dispatch_yaml, dispatch_table_inputs, tmp_path / 'case')
        (out / ANSWER_DIR / 'format.json').write_text(json.dumps(ARCHIVE_IN_ANOTHER_LAYOUT))
        with pytest.raises(sps.errors.LayoutError) as refused:
            sps.read_archive(out)
        assert f'sps.read_inputs({str(out)!r})' in str(refused.value), (
            'the archive as passed, and the reader that takes it'
        )
        inputs = sps.read_inputs(out)
        assert inputs.axis is None, 'an archive of one solve holds no axis'
        with sps.solve(inputs.spec, inputs.sources) as again, sps.solve(dispatch_yaml, dispatch_table_inputs) as direct:
            assert again.objective == pytest.approx(direct.objective), 'the inputs read back solve the same model'
