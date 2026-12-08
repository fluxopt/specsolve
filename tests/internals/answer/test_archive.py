"""``archive=``: a spec, its data and its answer as one file or directory, and back."""

from __future__ import annotations

import json
import shutil
import zipfile

import polars as pl
import pytest
import yaml as pyyaml
from mathspec import to_spec
from mathspec.spec import Spec

import specsolve as sps
from specsolve import _archive_layout as archive_layout
from specsolve._answer.layout import ANSWER_LAYOUT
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
    DISPATCH_SPEC,
    PORT_REFERENCES,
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
    INFEASIBLE,
    archive_cataloged_sources,
    archive_columns_of,
    archive_question,
    archive_restamped,
    archive_written,
    scenario_sources,
)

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
    """The dispatch model solved with its activities, archived at ``solution/``, closed after the test."""
    with sps.solve(dispatch_yaml, dispatch_table_inputs, outputs={'activity'}, archive=tmp_path / 'solution') as result:
        yield result, tmp_path / 'solution'


class TestAnArchivedSolution:
    def test_an_archived_solution_holds_every_kind_and_reads_back_as_the_result_it_was(
        self, dispatch_archived, dispatch_yaml
    ):
        """Every kind, tidy under `answer/<kind>/<name>.parquet`, the record beside them, and every reader off the files."""
        result, archive = dispatch_archived
        out = archive / 'answer'
        program = sps.check(dispatch_yaml)
        table = pl.read_parquet(out / 'primal' / 'p.parquet')
        assert set(table.columns) == {'snapshot', 'generator', 'value', 'specsolve_run'}, 'the tidy columns and the run'
        assert table.height == result.primal('p').height
        for kind in ('dual', 'activity'):
            assert {p.stem for p in (out / kind).iterdir()} == set(program.constraints), f'one {kind} file per row'

        record = pl.read_parquet(out / 'record.parquet')
        assert record.columns == [
            'status', 'termination_condition', 'objective', 'has_primal', 'dual_bound', 'optimality_gap',
            'solved_at', 'specsolve_run', 'slice_axis', 'slice', 'solver', 'solver_version', 'solver_options',
            'specsolve_version', 'mathspec_version',
        ], 'the columns a sweep writes per slice, the slice null'  # fmt: skip
        assert record.height == 1, 'one solve, one row'
        assert record.row(0, named=True) == {
            'status': result.status,
            'termination_condition': result.termination_condition,
            'objective': result.objective,
            'has_primal': result.has_primal,
            'dual_bound': None,
            'optimality_gap': None,
            'solved_at': result.solved_at,
            'specsolve_run': 'solution',
            'slice_axis': None,
            'slice': None,
            **result.provenance._asdict(),
        }, 'the row carries what the result itself reports, not a second reading of the solve'

        loaded = sps.read_archive(archive)
        assert (loaded.status, loaded.termination_condition) == (result.status, result.termination_condition), (
            'the outcome as recorded, on both axes'
        )
        assert loaded.objective == result.objective
        assert loaded.has_primal
        for name in program.variables:
            assert loaded.primal(name).equals(result.primal(name))
        for name in program.constraints:
            assert loaded.dual(name).equals(result.dual(name))
            assert pl.read_parquet(out / 'activity' / f'{name}.parquet').drop(RUN).equals(result.activity(name))
            assert loaded.activity(name).equals(result.activity(name))
        undeclared = 'sum(p * cost, over=generator)'
        assert loaded.evaluate(undeclared)['value'].sum() == pytest.approx(
            result.evaluate(undeclared)['value'].sum(), rel=1e-9
        ), 'the archive rebuilds its spec over its data and reads an expression it never saved as the live answer did'

    def test_an_integer_answer_archives_what_it_has_and_why_it_lacks_the_rest(self, tmp_path):
        """No duals and no value for an expression that reads one: the absence is written with its reason and read back."""
        with sps.solve(INTEGER, INTEGER_SOURCES, archive=tmp_path / 'case') as result:
            with pytest.raises(sps.errors.SpecsolveError) as no_dual:
                result.dual('meet')
            with pytest.raises(sps.errors.SpecsolveError) as no_price:
                result.evaluate('price')
            with pytest.raises(sps.errors.SpecsolveError, match='integer'):
                result.to_dataset(kind='dual')
        out = tmp_path / 'case' / 'answer'
        assert sorted(p.name for p in out.iterdir()) == [
            'expression', 'format.json', 'metrics.parquet', 'primal', 'reasons.parquet', 'record.parquet', 'spec.yaml',
        ], 'no dual/ — there are none to write, and reasons.parquet says so; no activity/, which was not asked for'  # fmt: skip
        assert [p.name for p in (out / 'expression').iterdir()] == ['twice.parquet'], 'the one that evaluated'
        assert pl.read_parquet(out / 'expression' / 'twice.parquet')['value'].to_list() == [4.0, 6.0], '2 * ceil(load)'
        absent = pl.read_parquet(out / 'reasons.parquet').drop('specsolve_run')
        assert absent.columns == ['kind', 'name', 'reason'], 'the kind, what is missing under it, and why'
        assert absent.sort('kind', 'name').rows() == [
            ('dual', '', str(no_dual.value)),
            ('expression', 'price', str(no_price.value)),
        ], 'the whole kind for the duals, one name for the expression, each with the sentence the reader gives'

        loaded = sps.read_archive(tmp_path / 'case')
        assert loaded.evaluate('twice').equals(pl.DataFrame({'t': [0, 1], 'value': [4.0, 6.0]}))
        with pytest.raises(sps.errors.SpecsolveError) as loaded_no_dual:
            loaded.dual('meet')
        with pytest.raises(sps.errors.SpecsolveError) as loaded_no_price:
            loaded.evaluate('price')
        assert 'integer' in str(no_dual.value), 'the solve left no dual because the model is integer'
        assert str(loaded_no_dual.value) == str(no_dual.value), 'the dual refuses for the reason it refused live'
        assert str(loaded_no_price.value) == str(no_price.value), 'and the expression names the same reason'

    def test_a_solve_that_left_no_values_reads_back_and_still_has_none(self, tmp_path):
        sps.solve(*INFEASIBLE.inputs, archive=tmp_path / 'infeasible')
        loaded = sps.read_archive(tmp_path / 'infeasible')
        assert loaded.termination_condition == 'infeasible'
        assert not loaded.has_primal, 'the record says the solve produced none, so no reader is offered any'
        assert loaded.objective != loaded.objective, 'nan, as the solve reported it'
        with pytest.raises(sps.errors.NoSolutionError, match='infeasible'):
            loaded.primal('p')

    def test_a_scanned_answer_reads_its_tables_at_the_call_and_one_read_whole_outlives_them(self, dispatch_archived):
        """`read_archive` holds sources and values when it returns; `scan_archive` reads each file when asked."""
        result, saved = dispatch_archived
        loaded = sps.read_archive(saved)
        scanned = sps.scan_archive(saved)
        was = result.primal('p')
        assert isinstance(loaded.sources['load'], pl.DataFrame), 'a source read whole is the table the member holds'
        assert scanned.sources['load'] == saved / 'sources' / 'load.parquet', 'a scanned one is the path to it'
        assert scanned.primal('p').equals(was), 'both read the same answer while the directory is there'

        was.with_columns(pl.col('value') * 2).write_parquet(saved / 'answer' / 'primal' / 'p.parquet')
        assert scanned.primal('p')['value'].to_list() == (was['value'] * 2).to_list(), 'the scan reads the file found'
        assert loaded.primal('p').equals(was), 'and the answer read whole is what the file had at the read'
        shutil.rmtree(saved)
        assert loaded.primal('p').equals(was), 'the answer read whole was in memory before the files went'
        with pytest.raises(FileNotFoundError):
            scanned.primal('p')

    def test_read_back_is_in_index_order_and_stays_there(self, dispatch_yaml, dispatch_table_inputs, tmp_path):
        """A read states its order: row-major over the dimensions sorted by name, each in its data's label order."""
        generators = list(dispatch_table_inputs['p_max']['generator'])
        with sps.solve(dispatch_yaml, dispatch_table_inputs) as result:
            first = result.primal('p')
            assert first.equals(result.primal('p')), 'a second read agrees, to the row'
            ordered = first.with_columns(
                pl.col('generator').replace_strict(generators, range(len(generators))).alias('o')
            )
            assert ordered.equals(ordered.sort('o', 'snapshot'))

        for i in range(3):
            sps.solve(dispatch_yaml, dispatch_table_inputs, archive=tmp_path / str(i) / 'solution')
        written = [(tmp_path / str(i) / 'solution' / 'answer' / 'primal' / 'p.parquet').read_bytes() for i in range(3)]
        assert len(set(written)) == 1, 'the same model and data archive the same bytes'


class TestAnArchiveHoldsTheSpecAndTheDataThatSolved:
    @pytest.mark.parametrize('name', sorted(PORT_REFERENCES), ids=str)
    def test_what_attaches_from_the_archive_is_what_attached_from_the_tables(self, name, tmp_path):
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
        assert not differing, f'tables that came back changed: {differing} — the archive carries labels, values, dtypes'
        tidied = sps.tidy(expanded(port_spec(name)), sources)
        unlike = [key for key, table in tidied.items() if not unpacked[key].equals(table)]
        assert not unlike, f'members that are not the table tidy() returns: {unlike}'

    def test_a_source_is_archived_as_the_table_the_build_read_whatever_shape_it_arrived_in(
        self, dispatch_yaml, dispatch_table_inputs, tmp_path
    ):
        """A dict, a sequence, a label range, a one-shot iterator and a path rewritten after the build are read once."""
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

        assert held['cost'].columns == ['generator', 'value', RUN], 'a positional sequence is spread over its labels'
        assert held['cost']['value'].to_list() == list(DISPATCH_COST), 'in label order'
        assert held['snapshot'].columns == ['snapshot', 'specsolve_position', RUN], 'a bare range is a labels table'
        assert held['snapshot']['specsolve_position'].to_list() == list(range(DISPATCH_SNAPSHOTS)), 'a row per label'
        assert held['generator']['generator'].to_list() == list(DISPATCH_GENERATORS), 'the labels the iterator gave'
        assert held['load'].drop(RUN).equals(tidy), 'the table read: stray gone, values as built'
        assert held['load'][RUN].unique().to_list() == ['dispatch'], 'stamped with the run that wrote it'

    def test_an_updated_model_archives_the_data_it_actually_answered(
        self, dispatch_yaml, dispatch_table_inputs, tmp_path
    ):
        halved = dispatch_table_inputs['load'].with_columns(pl.col('value') * 0.5)
        with sps.build(dispatch_yaml, dispatch_table_inputs) as model:
            before = model.solve().objective
            after = model.update({'load': halved}).solve(archive=tmp_path / 'updated.zip')
            assert after.objective != pytest.approx(before, rel=1e-9), 'the update moved the answer'

        loaded = sps.read_archive(tmp_path / 'updated.zip', tmp_path / 'updated')
        with sps.solve(*archive_question(loaded)) as resolved:
            assert resolved.objective == pytest.approx(after.objective, rel=1e-9), 're-solves to the answer it carries'


class TestAZipAndADirectory:
    def test_a_zip_and_a_directory_hold_the_same_members_and_read_alike(
        self, dispatch_yaml, dispatch_table_inputs, tmp_path
    ):
        """The suffix picks the container; a zip unpacks only where it is scanned, and no writer leaves its staging."""
        sps.solve(dispatch_yaml, dispatch_table_inputs, archive=tmp_path / 'case.zip').close()
        sps.solve(dispatch_yaml, dispatch_table_inputs, archive=tmp_path / 'case').close()
        assert sorted(path.name for path in tmp_path.iterdir()) == ['case', 'case.zip'], 'no staging left'
        with zipfile.ZipFile(tmp_path / 'case.zip') as zipped:
            members = {info.filename: info.compress_type for info in zipped.infolist()}
            stamp = json.loads(zipped.read('format.json'))
            spec = to_spec(pyyaml.safe_load(zipped.read('spec.yaml')))
        assert {name for name in members if not name.startswith('answer/')} == {
            'format.json',
            'spec.yaml',
            'catalog.parquet',
            *(f'sources/{k}.parquet' for k in dispatch_table_inputs),
        }, 'the stamp, spec.yaml, one member per source key and the catalog, and the answer under its own directory'
        assert any(name.startswith('answer/') for name in members), 'every archive carries the answer that made it'
        assert set(members.values()) == {zipfile.ZIP_STORED}, 'members are stored — parquet is already compressed'
        assert stamp == {'layout': INPUTS_LAYOUT, 'specsolve': sps.__version__}, 'inputs stamped apart from the answer'
        assert spec == to_spec(dispatch_yaml), 'spec.yaml is the spec the source file declares'
        spread = sorted(
            f.relative_to(tmp_path / 'case').as_posix() for f in (tmp_path / 'case').rglob('*') if f.is_file()
        )
        assert spread == sorted(members), 'the directory holds the same members, as files instead of packed'

        case = sps.read_archive(tmp_path / 'case.zip')
        assert case.primal('p').height > 0, 'the answer came back with no directory named to read it off'
        assert sorted(path.name for path in tmp_path.iterdir()) == ['case', 'case.zip'], 'unpacked members gone'
        assert sps.read_archive(tmp_path / 'case').objective == case.objective
        assert sps.scan_archive(tmp_path / 'case').sources['load'].parent.parent == tmp_path / 'case', (
            'a directory archive is scanned where it lies, so there is no second copy to keep alive'
        )

        loaded = sps.read_archive(tmp_path / 'case.zip', tmp_path / 'out')
        scanned = sps.scan_archive(tmp_path / 'case.zip', tmp_path / 'out')
        spec, sources = archive_question(scanned)
        assert sources == {k: tmp_path / 'out' / 'sources' / f'{k}.parquet' for k in dispatch_table_inputs}, (
            'every source comes back as the path it was extracted to, one per key'
        )
        assert all(p.is_file() for p in sources.values()), 'and each path is a file on disk'
        assert to_spec(tmp_path / 'out' / 'spec.yaml') == spec, 'the spec lands beside them and is the one handed back'
        shutil.rmtree(tmp_path / 'out')
        assert loaded.primal('p').equals(case.primal('p')), 'the answer was read whole before the members went'
        with pytest.raises(FileNotFoundError):
            scanned.primal('p')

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
            archive_question(sps.read_archive(path, tmp_path / 'out'))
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

    @pytest.mark.parametrize('sweep', [pytest.param(False, id='solve'), pytest.param(True, id='solve_over-zip')])
    def test_a_directory_of_archives_never_globs_one_still_being_written(
        self, sweep, dispatch_yaml, dispatch_table_inputs, tmp_path, monkeypatch
    ):
        """A directory of archives is read as ``read_parquet('<dir>/*/<member>')``, so nothing staged may sit there."""
        staged = []
        catalogs = archive_layout._write_catalogs

        def watched(*args, **kwargs):
            staged.extend(p.relative_to(tmp_path) for p in tmp_path.rglob('*') if p.is_file())
            return catalogs(*args, **kwargs)

        monkeypatch.setattr(archive_layout, '_write_catalogs', watched)
        if sweep:
            sources = {**dispatch_table_inputs, 'load': load_by_scenario(['low', 'high'])}
            sps.solve_over(dispatch_yaml, sources, sps.EachLabel('scenario'), archive=tmp_path / 'study.zip')
        else:
            archive_written(dispatch_yaml, dispatch_table_inputs, tmp_path / 'study')
        (out,) = tmp_path.iterdir()
        assert out.stem == 'study', 'and nothing staged is left beside the archive'
        if out.is_dir():
            members = {p.relative_to(out).as_posix() for p in out.rglob('*') if p.is_file()}
        else:
            with zipfile.ZipFile(out) as packed:
                members = set(packed.namelist())
        globbed = sorted(str(p) for p in staged if len(p.parts) > 1 and p.relative_to(p.parts[0]).as_posix() in members)
        assert globbed == [], f'staged where <dir>/*/<member> reads them, before the archive landed: {globbed}'


class TestACompiledProgramIsNotAModel:
    @pytest.mark.parametrize('verb', ['build', 'solve', 'solve_over', 'solve_over-archived'])
    def test_a_compiled_program_is_refused_by_every_verb_before_anything_is_built(
        self, verb, dispatch_yaml, dispatch_table_inputs, tmp_path
    ):
        """Compiling has no inverse, so `as_program` refuses a Program before a build or a sweep's first slice."""
        program = sps.check(dispatch_yaml)
        sources = {**dispatch_table_inputs, 'load': load_by_scenario(['low', 'high'])}
        with pytest.raises(
            sps.errors.SpecsolveError, match=r'compiled Program is not a spec this takes.*was compiled from'
        ):
            if verb == 'build':
                sps.build(program, dispatch_table_inputs)
            elif verb == 'solve':
                sps.solve(program, dispatch_table_inputs)
            else:
                archive = tmp_path / 'never.zip' if verb == 'solve_over-archived' else None
                sps.solve_over(program, sources, sps.EachLabel('scenario'), archive=archive)
        assert not (tmp_path / 'never.zip').exists(), 'refused before an archive is opened'


def _solved(how, spec, sources, tmp_path):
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


class TestTheAnswerBesideTheQuestion:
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
        self, how, held, dispatch_yaml, dispatch_table_inputs, tmp_path
    ):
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

    @pytest.mark.parametrize(
        'archive',
        [
            pytest.param(None, id='a regular sweep'),
            pytest.param('runs', id='a sweep into a directory'),
            pytest.param('runs.zip', id='a sweep into a zip'),
        ],
    )
    def test_a_sweep_carries_its_axis_and_its_sources_where_an_archive_holds_it(
        self, archive, dispatch_yaml, dispatch_table_inputs, tmp_path
    ):
        """A sweep archives its sources whole, each read once, and holds its spec once rather than a copy per slice."""
        axis = sps.EachLabel('scenario')
        whole = tmp_path / 'load.parquet'
        load_by_scenario(['low', 'high']).write_parquet(whole)
        sources = {**dispatch_table_inputs, 'load': whole, 'generator': iter(DISPATCH_GENERATORS)}
        sweep = sps.solve_over(dispatch_yaml, sources, axis, archive=None if archive is None else tmp_path / archive)
        assert sweep.axis == axis, 'the axis the sweep was cut by'
        assert sweep.spec == to_spec(dispatch_yaml), 'the spec one solve of the same file carries'
        if archive is None:
            assert sweep.sources is None, 'no archive holds this sweep, so it holds no sources'
            return
        assert sweep.sources is not None, 'an archive holds this sweep, so it carries the sources'
        if archive == 'runs':
            out = tmp_path / 'runs'
            assert all(path == out / 'sources' / f'{name}.parquet' for name, path in sweep.sources.items()), (
                "each source is the path to the archive's member"
            )
            assert all(path.is_file() for path in sweep.sources.values()), 'and each path is there'
            study = sps.read_archive(out)
            assert isinstance(study, sps.types.Sweep), 'the archive carries an axis, or this is testing the other type'
            assert study.spec == sweep.spec, 'and an archived sweep reads its spec back'
            held = pl.read_parquet(out / 'sources' / 'load.parquet')
            assert held['scenario'].unique().sort().to_list() == ['high', 'low'], 'the whole source, not a slice'
            assert held[RUN].unique().to_list() == ['runs'], 'stamped with the archive name, the key the slices own'
            assert pl.read_parquet(out / 'sources' / 'generator.parquet')['generator'].to_list() == list(
                DISPATCH_GENERATORS
            ), 'the labels every slice read off one iterator, in label order'
            inputs = sps.read_inputs(out)
            assert inputs.axis == study.axis, 'read_inputs gives back the axis the sweep ran with'
            unlike = [key for key in study.sources if not inputs.sources[key].equals(study.sources[key])]
            assert inputs.sources.keys() == study.sources.keys(), 'one table per source the archive holds'
            assert not unlike, f'sources that differ from what read_archive gives back: {unlike}'
        else:
            assert all(isinstance(table, (pl.DataFrame, pl.LazyFrame)) for table in sweep.sources.values()), (
                'each source is a table in memory'
            )
        again = sps.solve_over(sweep.spec, sweep.sources, sweep.axis)
        assert again.records['objective'].to_list() == pytest.approx(sweep.records['objective'].to_list(), rel=1e-9), (
            'the sources and the axis run the sweep again'
        )

    @pytest.mark.parametrize('read', [sps.read_archive, sps.scan_archive], ids=['read', 'scanned'])
    def test_the_sources_an_archive_gives_back_archive_again_as_the_same_tables(
        self, read, dispatch_yaml, dispatch_table_inputs, tmp_path
    ):
        """A scanned source is the member itself, first archive's `specsolve_run` and all, which the solve drops."""
        sps.solve(dispatch_yaml, dispatch_table_inputs, archive=tmp_path / 'first').close()
        sps.solve(*archive_question(read(tmp_path / 'first')), archive=tmp_path / 'second').close()
        first, second = sps.read_archive(tmp_path / 'first'), sps.read_archive(tmp_path / 'second')

        assert all(second.sources[name].equals(table) for name, table in first.sources.items()), 'the same tables again'
        assert pl.read_parquet(tmp_path / 'second' / 'sources' / 'load.parquet')[RUN].unique().to_list() == [
            'second'
        ], 'and the member is stamped with the run that wrote it, not the one it was read from'

    def test_two_archives_are_told_apart_by_their_spec_and_their_sources(
        self, dispatch_yaml, dispatch_table_inputs, tmp_path
    ):
        """An answer carries the spec it answered and the data it was asked of, so a comparison names what moved."""
        halved = {**dispatch_table_inputs, 'load': dispatch_table_inputs['load'].with_columns(pl.col('value') * 0.5)}
        capped = override(raw_of(dispatch_yaml), **{'variables.p.bounds.upper': 1000.0})
        for name, spec, sources in (
            ('base', dispatch_yaml, dispatch_table_inputs),
            ('halved', dispatch_yaml, halved),
            ('capped', capped, dispatch_table_inputs),
        ):
            sps.solve(spec, sources, archive=tmp_path / name).close()
        base, other, capped = (sps.read_archive(tmp_path / name) for name in ('base', 'halved', 'capped'))

        assert base.spec == to_spec(dispatch_yaml), 'an answer read back carries the spec it answered'
        assert base.spec == other.spec, 'one document, so the spec cannot separate them'
        moved = [name for name in sorted(base.sources) if not base.sources[name].equals(other.sources[name])]
        assert moved == ['load'], 'and comparing the sources names the one input that moved, not merely that one did'
        assert base.spec != capped.spec, 'two models are not comparing like with like'


def _labels_of(held):
    """The columns of a table's file that hold labels: neither the value nor one specsolve adds."""
    return {column for column in archive_columns_of(held) if column != 'value' and not column.startswith('specsolve_')}


def _held_files(archive):
    """Every source, and every table of the answer, as its path inside *archive*: a file, or a sweep's directory."""
    held = [*(archive / 'sources').glob('*.parquet')]
    held += [path for kind in KINDS for path in (archive / ANSWER_DIR / kind).glob('*')]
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

    def test_a_parameter_passed_in_another_column_order_is_catalogued_as_its_tidy_table(self, tmp_path):
        spec = to_spec(
            {
                'dimensions': {'generator': {'dtype': 'str'}, 'snapshot': {'dtype': 'int', 'ordered': True}},
                'parameters': {'p_max': {'dims': ['generator', 'snapshot']}},
                'variables': {'p': {'dims': ['generator', 'snapshot'], 'bounds': {'lower': 0, 'upper': 'p_max'}}},
                'objective': {'sense': 'minimize', 'expression': 'sum(p)'},
            }
        )
        path = tmp_path / 'p_max.parquet'
        stray = ['a stray column'] * 2
        pl.DataFrame(
            {'value': [100.0, 90.0], 'snapshot': [0, 0], 'note': stray, 'generator': ['wind', 'gas']}
        ).write_parquet(path)
        archive_written(spec, {'generator': ['wind', 'gas'], 'snapshot': [0], 'p_max': str(path)}, tmp_path / 'case')
        held = pl.read_parquet_schema(tmp_path / 'case' / 'sources' / 'p_max.parquet')
        catalog = pl.read_parquet(tmp_path / 'case' / 'catalog.parquet')
        places = catalog.filter(pl.col('path') == 'sources/p_max.parquet').select('column', 'dim').rows()

        assert list(held) == ['generator', 'snapshot', 'value', RUN], 'tidy: declared order, stray column gone'
        assert places == [('generator', 'generator'), ('snapshot', 'snapshot')], 'the archived columns, no stray'

    @pytest.mark.parametrize(
        ('north', 'sweep', 'integer'),
        [
            pytest.param(50.0, False, False, id='solve'),
            pytest.param(500.0, False, False, id='infeasible'),
            pytest.param(50.0, True, False, id='sweep'),
            pytest.param(50.0, False, True, id='integer-solve-with-activities'),
            pytest.param(50.0, True, True, id='integer-sweep-with-activities'),
        ],
    )
    def test_every_archive_catalogs_the_files_it_holds_and_every_file_carries_the_run(
        self, north, sweep, integer, tmp_path
    ):
        """The catalog listed what the spec declares, so an infeasible solve's named tables it has no file for."""
        spec = ARCHIVE_CATALOGED
        if integer:
            spec = {**spec, 'variables': {'p': {**spec['variables']['p'], 'domain': 'integer'}}}
        outputs = frozenset({'activity'} if integer else ())
        out, sources = tmp_path / 'case', archive_cataloged_sources(north)
        if sweep:
            load = pl.concat([sources['load'].with_columns(scenario=pl.lit(name)) for name in ('low', 'high')])
            axis = sps.EachLabel('scenario')
            sps.solve_over(to_spec(spec), {**sources, 'load': load}, axis, archive=out, outputs=outputs)
        else:
            archive_written(to_spec(spec), sources, out, outputs)
        catalog = pl.read_parquet(out / 'catalog.parquet')
        held = _held_files(out)

        assert any(path.startswith(f'{ANSWER_DIR}/') for path in held) == (north < 100), 'the case leaves its tables'
        assert set(catalog['name']) == {path.split('/')[-1].removesuffix('.parquet') for path in held}, (
            'the catalog names what the archive holds a file for, and nothing it does not'
        )
        assert set(catalog['path']) == held, (
            'every source and answer file is listed by its path, and every path is there'
        )
        assert catalog.select('path', 'column').is_duplicated().sum() == 0, 'a path and a column name one row'
        assert catalog[RUN].unique().to_list() == ['case'], 'every row carries the archive it came from'
        for path, column in catalog.drop_nulls('column').select('path', 'column').iter_rows():
            assert column in archive_columns_of(out / path), f'{path} holds the column {column!r} its row names'
        assert RUN not in set(catalog['column']), 'the run holds no labels, so the catalog lists it nowhere'
        every = {path.relative_to(out).as_posix() for path in out.rglob('*.parquet')}
        assert not [path for path in every if RUN not in pl.read_parquet_schema(out / path)], 'a file without the run'
        if integer:
            activity = 'activity/load/000000.parquet' if sweep else 'activity/load.parquet'
            assert {f'{ANSWER_DIR}/reasons.parquet', f'{ANSWER_DIR}/{activity}'} <= every, (
                'the case writes the reasons and an activity, which no catalog row reaches'
            )

    @pytest.mark.parametrize(
        ('windowed', 'cut'),
        [
            pytest.param(
                True,
                [('answer/primal/soc', 'snapshot'), ('answer/primal/soc', 'snapshot_start'), ('sources/load.parquet', 'snapshot')],
                id='a-rolling-horizon',
            ),
            pytest.param(
                False, [('answer/primal/p', 'scenario'), ('sources/load.parquet', 'scenario')], id='a-label-sweep'
            ),
        ],
    )  # fmt: skip
    def test_a_query_the_catalog_drives_reads_every_file_of_a_sweep_archive_as_written(
        self, windowed, cut, dispatch_yaml, dispatch_table_inputs, tmp_path
    ):
        """The catalog was built from the spec, so it missed a label sweep's ``scenario`` column and a window's key."""
        if windowed:
            rolling_archive(tmp_path)
            out = tmp_path / 'roll'
            with zipfile.ZipFile(tmp_path / 'roll.zip') as packed:
                packed.extractall(out)
            dim = 'snapshot'
        else:
            out = tmp_path / 'study'
            sources = {**dispatch_table_inputs, 'load': load_by_scenario(['low', 'high'])}
            sps.solve_over(dispatch_yaml, sources, sps.EachLabel('scenario'), archive=out)
            dim = 'scenario'
        catalog = pl.read_parquet(out / 'catalog.parquet')

        for (held,), rows in catalog.group_by('path'):
            listed = set(rows['column'].drop_nulls())
            assert listed == _labels_of(out / str(held)), f'{held} holds the label columns its rows name, and no other'
            pl.scan_parquet(out / str(held)).select(*listed).collect()
        for path, column in cut:
            assert catalog.filter(path=path, column=column)['dim'].to_list() == [dim], (
                f'{path} holds {column!r} as written, a label of the dimension the sweep cut'
            )
        if windowed:
            horizons = catalog.filter(path='answer/horizon.parquet').select('column', 'dim').rows()
            assert horizons == [('snapshot', 'snapshot'), ('snapshot_start', 'snapshot')], (
                "each window's horizon maps the window to labels of the windowed dimension"
            )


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
                False, 'answer/format.json', {'answer': 0}, ['sps.read_inputs', 'with no layout stamp'], id='the-stamp-0.1.0-wrote'
            ),
            pytest.param(False, 'answer/format.json', None, ['sps.read_inputs', 'with no layout stamp'], id='no-stamp'),
            pytest.param(True, 'answer/record', None, ["holds no slice under 'record'"], id='a-sweep-without-its-record'),
            pytest.param(True, 'answer/metrics', None, ["holds no slice under 'metrics'"], id='a-sweep-without-its-metrics'),
            pytest.param(
                True, 'answer/record/*.parquet', None, ["holds no slice under 'record'"], id='no-record-file-ever-landed'
            ),
        ],
    )  # fmt: skip
    def test_an_answer_short_of_what_its_layout_holds_is_refused_by_name(
        self, swept, member, damage, says, dispatch_yaml, dispatch_table_inputs, tmp_path
    ):
        """A missing file, a column short or a stamp this package does not read is named, and so is the way out."""
        out = tmp_path / 'case'
        if swept:
            sps.solve_over(DISPATCH_SPEC, scenario_sources(), sps.EachLabel('scenario'), archive=out)
            assert sps.read_archive(out).records.height == 3, 'the whole one reads back first'
        else:
            sps.solve(dispatch_yaml, dispatch_table_inputs, archive=out).close()
        for path in out.glob(member):
            _damaged(path, damage)

        with pytest.raises(sps.errors.LayoutError) as refused:
            sps.read_archive(out)
        missing = [part for part in says if part not in str(refused.value)]
        assert not missing, f'the refusal names what is wrong and the way out, and is short of {missing}'

    @pytest.mark.parametrize(
        'stamp', [pytest.param(ARCHIVE_IN_ANOTHER_LAYOUT, id='another-layout'), pytest.param(None, id='no-stamp')]
    )
    @pytest.mark.parametrize('read', [sps.read_archive, sps.read_inputs], ids=['read_archive', 'read_inputs'])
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

        sources = {member.stem: member for member in (out / 'sources').glob('*.parquet')}
        with (
            sps.solve(to_spec(out / 'spec.yaml'), sources) as again,
            sps.solve(dispatch_yaml, dispatch_table_inputs) as direct,
        ):
            assert again.objective == pytest.approx(direct.objective), 'the files it names solve the same model'

    @pytest.mark.parametrize('suffix', [pytest.param('', id='directory'), pytest.param('.zip', id='zip')])
    def test_read_inputs_reads_the_spec_and_the_data_of_an_archive_whose_answer_is_in_another_layout(
        self, dispatch_yaml, dispatch_table_inputs, tmp_path, suffix
    ):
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
        with sps.solve(inputs.spec, inputs.sources) as again, sps.solve(dispatch_yaml, dispatch_table_inputs) as direct:
            assert again.objective == pytest.approx(direct.objective), 'the inputs read back solve the same model'


class TestAQuantityTheArchiveNeverSaved:
    def test_an_archive_reads_back_an_undeclared_expression_however_its_rebuild_sums(self, tmp_path):
        """``osemosys_utopia`` sums in no fixed order, so builds differ in the last bit, which a digest once refused."""
        spec = expanded(port_spec('osemosys_utopia'))
        sps.solve(spec, port_sources('osemosys_utopia'), archive=tmp_path / 'run.zip').close()
        variable = next(iter(sps.check(spec).variables))
        assert sps.read_archive(tmp_path / 'run.zip').evaluate(f'sum({variable})').height == 1
