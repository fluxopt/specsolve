"""The sources, how a table is collected, and a polars without streaming or parquet, from the inside: these tests patch a function or read a private name."""

from __future__ import annotations

import shutil
import sys
import zoneinfo
from dataclasses import replace

import polars as pl
import pytest

import specsolve as sps
from specsolve import _api as api
from specsolve import _collect as collect
from specsolve import _parquet as parquet
from specsolve import _sources as reading
from specsolve._attached import Dimension
from specsolve._collect import collected, collected_groups
from specsolve._encoding import _coordinate_positions
from specsolve._engine import assembly
from specsolve._engine.scope import Scope, position_column
from specsolve._inputs import as_table
from specsolve._names import COEFF, COL, RUN
from specsolve._sinks import SOLVERS
from specsolve._sources import attachable, tidy_sources
from tests.conftest import expanded, override, raw_of
from tests.models import (
    BASIS_ONLY,
    DATA_PARITY_MAP,
    DATA_PARITY_P_MAX,
    DATA_PARITY_RELATION_SPEC,
    DENSE_SOURCES_GENERATORS,
    DENSE_SOURCES_SPEC,
    VERTEX,
    data_parity_tidy,
    data_parity_written,
    dense_sources_dense,
    dense_sources_sources,
)
from tests.piecewise_models import NONCONVEX_YAML


class TestTheShapesASourceArrivesIn:
    def test_a_string_is_a_parquet_path_at_every_door_and_a_dimension_s_labels_need_no_pyarrow(
        self, tmp_path, monkeypatch
    ):
        """Every reader goes through `as_table`; the linopy lane brings pandas and xarray, and nothing says pyarrow."""
        table = pl.DataFrame({'snapshot': [0, 1], 'value': [1.0, 2.0]})
        table.write_parquet(tmp_path / 'load.parquet')
        assert as_table(str(tmp_path / 'load.parquet')).collect().equals(table), 'a str is scanned as parquet'
        assert as_table(tmp_path / 'load.parquet').collect().equals(table), 'and so is a Path'
        assert as_table(table).collect().equals(table), 'a table is normalised as before'
        assert as_table(2.0) is None, 'a number is not a table, and the caller says what it is'

        path = data_parity_written(tmp_path, DATA_PARITY_RELATION_SPEC)
        data_parity_tidy(g=['w', 's']).write_parquet(tmp_path / 'g.parquet')
        sources = {
            **DATA_PARITY_P_MAX,
            **DATA_PARITY_MAP,
            'b': data_parity_tidy(b=['n', 'e']),
            'g': str(tmp_path / 'g.parquet'),
        }
        monkeypatch.setitem(sys.modules, 'pyarrow', None)
        with sps.solve(path, sources) as relational:
            assert relational.is_ok
        from tests.oracle import specsolve_linopy

        built = specsolve_linopy.build(path, sources)
        assert set(built.variables['x'].coords['g'].to_numpy()) == {'w', 's'}, 'the linopy lane read the same path'


class TestCheckAndTheErrorTree:
    def test_a_solver_this_environment_cannot_run_is_refused_before_the_build(
        self, dispatch_yaml, dispatch_table_inputs, monkeypatch
    ):
        """A name in the closed set is not a promise the package is installed, faked by naming a package nothing has."""
        monkeypatch.setattr(SOLVERS['gurobi'], 'requires', ('a_package_no_environment_has',))
        monkeypatch.setattr(api, 'build_model', lambda *_a, **_k: pytest.fail('the model was built before the refusal'))
        with pytest.raises(ModuleNotFoundError, match=r'not installed here.*\[gurobi\] extra'):
            sps.solve(dispatch_yaml, dispatch_table_inputs, solver_name='gurobi')


class TestAResultAndItsBridges:
    def test_a_second_solve_does_not_rewrite_the_first_result(self, dispatch_yaml, dispatch_table_inputs):
        key = ['snapshot', 'generator']
        with sps.build(dispatch_yaml, dispatch_table_inputs) as model:
            first = model.solve()
            before = first.primal('p').sort(key)
            assert first.is_ok
            built = model._built
            model._built = replace(
                built, tables=replace(built.tables, obj=built.tables.obj.with_columns(-pl.col(COEFF)))
            )
            second = model.solve()
            assert not second.primal('p').sort(key).equals(before), 'the second solve really moved'
            assert first.primal('p').sort(key).equals(before), 'and the first still reports its own'
            assert first.objective != pytest.approx(second.objective), 'the two solves answered differently'


class TestADenseParameterTable:
    def test_a_dimension_is_read_once_and_cast_by_one_expression_however_many_tables_are_over_it(self, monkeypatch):
        """PyPSA declares hundreds of parameters over a dozen dimensions, each read again and cast in its own expression."""
        reads, casts, read, cast = [], [], reading._labels_table, pl.Expr.cast

        def counted_read(source, dim, dtype):
            reads.append(dim)
            return read(source, dim, dtype)

        def counted_cast(self, dtype, *args, **kwargs):
            if isinstance(dtype, pl.Enum) and tuple(dtype.categories) == tuple(DENSE_SOURCES_GENERATORS):
                casts.append(dtype)
            return cast(self, dtype, *args, **kwargs)

        monkeypatch.setattr(reading, '_labels_table', counted_read)
        monkeypatch.setattr(pl.Expr, 'cast', counted_cast)
        spec = {
            **DENSE_SOURCES_SPEC,
            'dimensions': {**DENSE_SOURCES_SPEC['dimensions'], 'site': {}},
            'relations': {'sited': {'key': 'g', 'values': 'site'}},
            'parameters': {**DENSE_SOURCES_SPEC['parameters'], 'cost': {'dims': ['g']}, 'floor': {'dims': ['g', 't']}},
        }
        sites = ['north', 'south'] * (len(DENSE_SOURCES_GENERATORS) // 2)
        sources = dense_sources_sources(dense_sources_dense()) | {
            'site': ['north', 'south'],
            'sited': pl.DataFrame({'g': DENSE_SOURCES_GENERATORS, 'site': sites}),
            'cost': pl.DataFrame({'g': DENSE_SOURCES_GENERATORS, 'value': 1.0}),
            'floor': dense_sources_dense().with_columns(value=0.0),
        }
        sps.build(spec, sources).close()
        assert sorted(reads) == ['g', 'site', 't'], f'the labels were read as {sorted(reads)}, each dimension once'
        assert len(casts) == 1, f'`g` was cast by {len(casts)} expressions, where the one its tables share is enough'

    def test_a_large_table_over_one_dimension_is_checked_by_hashing_its_column(self):
        """One key column hashes once either way, so a lookup of each label into a position only adds to it (#2154)."""
        labels = pl.Series('g', [f'g{i}' for i in range(60_000)])
        table = pl.DataFrame({'g': labels, 'value': 1.0})
        assert _coordinate_positions(('g',), table, {'g': Dimension.of('g', labels)}) is None, 'hashed, not positioned'


class TestACurveShorterThanItsBreakpointDimension:
    def test_a_curve_narrowed_by_its_own_breakpoints_asks_for_nothing_extra(self):
        """A `where:` naming a values parameter declares no second name to attach, and the curve still solves."""
        spec = override(
            raw_of(NONCONVEX_YAML),
            **{
                'piecewise.cost_curve.where': 'bp_x',
                'parameters.bp_x.missing': 'absent',
                'parameters.bp_y.missing': 'absent',
            },
        )
        curve = {
            'snapshot': [0], 'bp': [0, 1, 2], 'load': pl.DataFrame({'snapshot': [0], 'value': [25.0]}),
            'bp_x': [0.0, 10.0, 40.0], 'bp_y': [0.0, 50.0, 140.0],
        }  # fmt: skip
        program = expanded(spec, 'piecewise').program
        names = ['bp', 'bp_x', 'bp_y', 'load', 'snapshot']
        assert sorted(attachable(program)) == names, "the file's own names, none a block invented"
        assert sorted(tidy_sources(program, curve)) == names, '`tidy_sources` gives back one table per name it takes'
        assert sps.solve(expanded(spec), curve).objective == pytest.approx(95.0), 'the narrowed curve solves'


class PanicException(BaseException):
    """What pyo3 raises when polars panics: not an ``Exception``, so an ordinary ``except`` misses it."""


def _shift_shaped(snapshots, stores):
    """A constraint's rows joined to a variable moved one snapshot along, as a cyclic ``shift`` builds it."""
    keys = pl.DataFrame({
        'snapshot': [s for s in range(snapshots) for _ in range(stores)],
        'store': [f's{k}' for _ in range(snapshots) for k in range(stores)],
    })  # fmt: skip
    positions = pl.DataFrame({'snapshot': range(snapshots), 'position': range(snapshots)}).lazy()
    moved = (
        keys.with_row_index('col_index')
        .lazy()
        .join(positions.rename({'position': 'position_in'}), on='snapshot')
        .with_columns(((pl.col('position_in') + 1) % snapshots).alias('position_out'))
        .drop('snapshot', 'position_in')
        .join(positions.rename({'position': 'position_out'}), on='position_out')
        .drop('position_out')
    )
    return keys.with_row_index('row').lazy().join(moved, on=['snapshot', 'store']).select('row', 'col_index')


@pytest.fixture
def engines(monkeypatch):
    """Every engine a collect of specsolve's names, read where specsolve picks it: polars runs an eager select unnamed."""
    named, original = [], collect._engine

    def recording():
        named.append(original())
        return named[-1]

    monkeypatch.setattr(collect, '_engine', recording)
    return named


def _build_wide():
    """A constraint over dimensions no variable spans: four labels on each of two reach 8 columns and 16 rows."""
    labels = ['p', 'q', 'r', 's']
    sps.build(
        {
            'dimensions': {'a': {'dtype': 'str'}, 'b': {'dtype': 'str'}},
            'parameters': {'c': {'dims': ['a', 'b']}},
            'variables': {'x': {'dims': ['a']}, 'y': {'dims': ['b']}},
            'constraints': {'cap': {'dims': ['a', 'b'], 'expression': 'x + y <= c'}},
            'objective': {'sense': 'maximize', 'expression': 'sum(x) + sum(y)'},
        },
        {
            'a': labels,
            'b': labels,
            'c': pl.DataFrame({'a': [a for a in labels for _ in labels], 'b': labels * 4, 'value': 1.0}),
        },
    )


class TestHowATableIsCollected:
    def test_a_join_runs_in_the_order_it_was_written_and_a_coordinate_product_in_index_order(self, monkeypatch):
        """polars reorders joins by cost and the streaming engine picks the side it buffers, yet an index is row-major."""
        plans, original = [], pl.LazyFrame.collect

        def recording(self, *args, **kwargs):
            plans.append(self.explain(optimizations=kwargs.get('optimizations', pl.QueryOptFlags())))
            return original(self, *args, **kwargs)

        with monkeypatch.context() as patched:
            patched.setattr(pl.LazyFrame, 'collect', recording)
            assert collected(_shift_shaped(50, 4)).height == 200, 'one row per (snapshot, store)'
        keyed = [line.strip() for line in plans[-1].splitlines() if 'LEFT PLAN ON' in line]
        assert keyed[0] == 'LEFT PLAN ON: [col("snapshot"), col("store")]', (
            f'the outermost join is the one written last, on both keys; polars ran {keyed}'
        )
        spec = {
            'dimensions': {'a': {'dtype': 'int'}, 'b': {'dtype': 'int'}},
            'variables': {'x': {'dims': ['a', 'b']}},
            'objective': {'sense': 'minimize', 'expression': 'sum(x)'},
        }
        with sps.build(spec, {'a': list(range(2)), 'b': list(range(50))}) as model:
            built = model._built
            product = Scope(built.program, built.attached, built.variables).product(('a', 'b')).pipe(collected)
        positions = product.select(position_column('a'), position_column('b')).rows()
        assert positions == sorted(positions), 'row-major: `a` varies slowest'

    def test_tables_asked_for_in_groups_come_back_in_those_groups(self, monkeypatch):
        """One pass answers every group, and each answer goes back to the group and the place it was asked in."""
        passes, original = [], pl.collect_all

        def recording(tables, **kwargs):
            passes.append(len(tables))
            return original(tables, **kwargs)

        monkeypatch.setattr(pl, 'collect_all', recording)
        ones, none, pair = collected_groups(
            [pl.LazyFrame({'a': [1]})], [], [pl.LazyFrame({'b': [2]}), pl.LazyFrame({'c': [3]})]
        )
        assert passes == [3], 'the three tables of the three groups are collected in one pass'
        assert [table.columns for table in ones] == [['a']], 'the first group holds its one table'
        assert not none, 'a group that asked for nothing holds nothing'
        assert [table.columns for table in pair] == [['b'], ['c']], 'the last group holds its two, in the order asked'

    def test_the_bounds_are_collected_in_memory(self, monkeypatch, dispatch_yaml, dispatch_table_inputs):
        """polars 2.0 streams the bounds' ordered join 4.6 to 5.5 times slower than it runs it in memory (#1857)."""
        monkeypatch.setattr(assembly, 'IN_MEMORY_REACH', 0)
        engines, original = {}, pl.LazyFrame.collect

        def recording(self, *args, **kwargs):
            engines.setdefault(tuple(self.collect_schema().names()), set()).add(kwargs.get('engine'))
            return original(self, *args, **kwargs)

        monkeypatch.setattr(pl.LazyFrame, 'collect', recording)
        sps.solve(dispatch_yaml, dispatch_table_inputs)
        assert engines[(COL, 'lb', 'ub')] == {'in-memory'}, f'every bounds collect is in-memory: {engines}'

    @pytest.mark.parametrize(
        ('limit', 'spec', 'left_to_polars'),
        [
            pytest.param(assembly.IN_MEMORY_REACH, 'dispatch', False, id='a-small-model'),
            pytest.param(0, 'dispatch', True, id='columns-over-the-limit'),
            pytest.param(15, 'wide', True, id='rows-over-the-limit'),
            pytest.param(16, 'wide', False, id='rows-at-the-limit'),
        ],
    )
    def test_the_reach_against_the_limit_decides_the_build_engine_and_a_collect_after_it_is_polars_choice(
        self, engines, monkeypatch, limit, spec, left_to_polars, dispatch_yaml, dispatch_table_inputs
    ):
        """Above `IN_MEMORY_REACH` polars chooses the engine, at it memory does, a streaming query's fixed cost (#1857)."""
        monkeypatch.setattr(assembly, 'IN_MEMORY_REACH', limit)
        sps.build(dispatch_yaml, dispatch_table_inputs) if spec == 'dispatch' else _build_wide()
        if left_to_polars:
            assert 'auto' in engines, 'the build left its engine to polars'
        else:
            assert set(engines) == {'in-memory'}, f'{engines.count("auto")} of {len(engines)} left to polars'
        collected(pl.LazyFrame({'probe': [0]}))
        assert engines[-1] == 'auto', 'a block hands the engine back on exit, so the query after it is polars choice'

    def test_a_polars_without_streaming_is_probed_and_a_solve_falls_back_to_the_in_memory_engine(
        self, monkeypatch, dispatch_yaml, dispatch_table_inputs
    ):
        """The browser build's polars has no streaming engine, and refuses it with a panic an ``except`` misses."""
        collect.collect_engine.cache_clear()
        assert collect.collect_engine() == 'auto', 'the polars this suite runs on has the streaming engine'
        original = pl.LazyFrame.collect

        def refuse(self, *args, engine='auto', **kwargs):
            if engine == 'streaming':
                raise PanicException("activate 'new_streaming, ' feature")
            return original(self, *args, engine=engine, **kwargs)

        monkeypatch.setattr(pl.LazyFrame, 'collect', refuse)
        collect.collect_engine.cache_clear()
        try:
            assert collect.collect_engine() == 'in-memory'
            result = sps.solve(dispatch_yaml, dispatch_table_inputs, outputs={'activity'})
        finally:
            collect.collect_engine.cache_clear()
        assert result.termination_condition == 'optimal'
        assert result.primal('p')['value'].sum() == pytest.approx(result.activity('power_balance')['value'].sum()), (
            'the primals and the activities were read back through the same engine and agree'
        )
        assert (result.dual('power_balance')['value'] > 0).all(), 'every snapshot has a price'


def _missing(*args, **kwargs):
    raise AttributeError("'builtins.PyLazyFrame' object has no attribute 'sink_parquet'")


def _take_parquet_away(monkeypatch, *, pyarrow=False):
    """Every polars parquet call raise ``AttributeError``, as the browser build's do, pyarrow present or not."""
    for owner, name in (
        (pl.DataFrame, 'write_parquet'), (pl.LazyFrame, 'sink_parquet'),
        (pl, 'read_parquet'), (pl, 'scan_parquet'), (pl, 'read_parquet_schema'),
    ):  # fmt: skip
        monkeypatch.setattr(owner, name, _missing)
    if not pyarrow:
        monkeypatch.setattr(parquet, 'find_spec', lambda name: None)
    parquet._polars_has_parquet.cache_clear()


@pytest.fixture
def without_parquet(monkeypatch):
    """Takes parquet away from polars with ``without_parquet(pyarrow=...)``, and gives it back after the test."""
    yield lambda pyarrow=False: _take_parquet_away(monkeypatch, pyarrow=pyarrow)
    parquet._polars_has_parquet.cache_clear()


def _by_scenario(inputs):
    return {**inputs, 'load': pl.concat([inputs['load'].with_columns(scenario=pl.lit(n)) for n in ('low', 'high')])}


def _saved(dispatch_yaml, inputs, tmp_path):
    """One of each thing on disk a reader takes, written while parquet still works."""
    sps.solve(dispatch_yaml, inputs, archive=tmp_path / 'archive')
    sps.solve_over(dispatch_yaml, _by_scenario(inputs), sps.EachLabel('scenario'), archive=tmp_path / 'sweep')
    inputs['load'].write_parquet(tmp_path / 'load.parquet')
    return {'archive': tmp_path / 'archive', 'sweep': tmp_path / 'sweep', 'path': tmp_path / 'load.parquet'}


CALLS = [
    ('a-source-path', lambda yaml, inputs, saved, tmp: sps.solve(yaml, {**inputs, 'load': saved['path']}), 'a source given as the path'),
    ('solve-archive', lambda yaml, inputs, saved, tmp: sps.solve(yaml, inputs, archive=tmp / 'new'), 'archive='),
    ('solve-over-archive', lambda yaml, inputs, saved, tmp: sps.solve_over(yaml, _by_scenario(inputs), sps.EachLabel('scenario'), archive=tmp / 'new'), 'archive='),
    ('solve-over-zip', lambda yaml, inputs, saved, tmp: sps.solve_over(yaml, _by_scenario(inputs), sps.EachLabel('scenario'), archive=tmp / 'new.zip'), 'archive='),
    ('read-sweep-archive', lambda yaml, inputs, saved, tmp: sps.read_archive(saved['sweep']), 'reading an archive'),
    ('scan-sweep-archive', lambda yaml, inputs, saved, tmp: sps.scan_archive(saved['sweep']), 'reading an archive'),
    ('read-archive', lambda yaml, inputs, saved, tmp: sps.read_archive(saved['archive']), 'reading an archive'),
    ('scan-archive', lambda yaml, inputs, saved, tmp: sps.scan_archive(saved['archive']), 'reading an archive'),
    ('read-inputs', lambda yaml, inputs, saved, tmp: sps.read_inputs(saved['archive']), 'reading an archive'),
]  # fmt: skip


class TestEveryFileGoesThroughPyarrowOrIsRefused:
    def test_a_polars_without_parquet_is_probed_and_a_solve_from_tables_needs_none(
        self, without_parquet, dispatch_yaml, dispatch_table_inputs
    ):
        parquet._polars_has_parquet.cache_clear()
        assert parquet.require('a test') == 'polars', 'the polars this suite runs on reads and writes parquet'
        without_parquet()
        assert not parquet._polars_has_parquet(), 'the probe reads the missing parquet as no parquet'
        assert sps.solve(dispatch_yaml, dispatch_table_inputs).termination_condition == 'optimal'
        sweep = sps.solve_over(dispatch_yaml, _by_scenario(dispatch_table_inputs), sps.EachLabel('scenario'))
        assert sweep.records['termination_condition'].unique().to_list() == ['optimal'], 'every scenario solved'

    @pytest.mark.parametrize(('call', 'names'), [pytest.param(call, names, id=label) for label, call, names in CALLS])
    def test_every_call_that_needs_parquet_says_so_by_name_and_goes_through_pyarrow_where_it_can(
        self, monkeypatch, without_parquet, call, names, dispatch_yaml, dispatch_table_inputs, tmp_path
    ):
        """The refusal names the call, where polars raises from inside itself; with pyarrow the same call succeeds."""
        saved = _saved(dispatch_yaml, dispatch_table_inputs, tmp_path)
        without_parquet()
        with pytest.raises(sps.errors.SpecsolveError, match='this polars was built without it') as raised:
            call(dispatch_yaml, dispatch_table_inputs, saved, tmp_path)
        assert names in str(raised.value), 'the refusal names the call'
        assert 'Load pyarrow first' in str(raised.value), 'and names what lifts it'
        assert not list(tmp_path.glob('new*')), 'nothing was written before the refusal'
        monkeypatch.undo()
        pytest.importorskip('pyarrow')
        without_parquet(pyarrow=True)
        call(dispatch_yaml, dispatch_table_inputs, saved, tmp_path)

    def test_a_sweep_is_archived_and_read_back_with_no_time_zone_database(
        self, monkeypatch, without_parquet, dispatch_yaml, dispatch_table_inputs, tmp_path
    ):
        """Archiving a sweep read each slice's record out as Python values, and its UTC timestamp needs the database."""
        pytest.importorskip('pyarrow')
        without_parquet(pyarrow=True)
        monkeypatch.setitem(sys.modules, 'tzdata', None)
        zoneinfo.reset_tzpath(to=[])
        zoneinfo.ZoneInfo.clear_cache()
        try:
            runs = sps.solve_over(
                dispatch_yaml,
                _by_scenario(dispatch_table_inputs),
                sps.EachLabel('scenario'),
                archive=tmp_path / 'study.zip',
            )
            study = sps.read_archive(tmp_path / 'study.zip', tmp_path / 'study')
            again = sps.solve_over(study.spec, study.sources, study.axis)
        finally:
            zoneinfo.reset_tzpath()
            zoneinfo.ZoneInfo.clear_cache()
        assert study.records.drop(RUN).equals(runs.records.drop(RUN)), 'every record, its timestamp included'
        assert study.primal('p').equals(runs.primal('p')), 'and every value'
        assert again.records['objective'].to_list() == pytest.approx(runs.records['objective'].to_list()), (
            'and it solves again from what the archive holds'
        )

    def test_an_answer_archived_through_pyarrow_reads_back_its_enums_and_a_scan_reads_at_the_call(
        self, without_parquet, dispatch_yaml, dispatch_table_inputs, tmp_path
    ):
        """pyarrow writes no Enum until it is cast, and a scan through it reads the footer at once and the rows later."""
        pytest.importorskip('pyarrow')
        without_parquet(pyarrow=True)
        with sps.solve(*VERTEX.inputs, outputs=BASIS_ONLY, archive=tmp_path / 'case') as solved:
            columns, rows = solved.variable_basis('x'), solved.constraint_basis('cap')
        archived = sps.read_archive(tmp_path / 'case')
        assert isinstance(archived, sps.types.Result)
        assert archived.variable_basis('x').equals(columns), "a column's status, its Enum included"
        assert archived.constraint_basis('cap').equals(rows), "and a row's"

        saved = tmp_path / 'solution'
        with sps.solve(dispatch_yaml, dispatch_table_inputs, archive=saved) as solved:
            was = solved.primal('p')
        scanned = sps.scan_archive(saved)
        parquet.write(was.with_columns(pl.col('value') * 2), saved / 'answer' / 'primal' / 'p.parquet')
        assert scanned.primal('p')['value'].to_list() == (was['value'] * 2).to_list(), 'the rows are read at the call'
        shutil.rmtree(saved)
        with pytest.raises(FileNotFoundError):
            scanned.primal('p')
