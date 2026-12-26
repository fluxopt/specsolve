"""The sources, and a polars without streaming or parquet, from the inside: these tests patch a function or read a private name."""

from __future__ import annotations

import shutil
import sys
import zoneinfo
from dataclasses import replace

import polars as pl
import pytest
from mathspec import override, to_spec

import specsolve as sps
from specsolve import _collect as collect
from specsolve import _parquet as parquet
from specsolve._names import InternalColumn
from specsolve._sources import as_sources, attachable, tidy_sources
from tests.models import (
    BASIS_ONLY,
    DATA_PARITY_MAP,
    DATA_PARITY_MAPPING_SPEC,
    DATA_PARITY_P_MAX,
    DENSE_SOURCES_GENERATORS,
    DENSE_SOURCES_SPEC,
    DISPATCH_YAML,
    NONCONVEX_YAML,
    VERTEX,
    data_parity_tidy,
    data_parity_written,
    dense_sources_dense,
    dense_sources_sources,
    dispatch_table_inputs,
)


class PanicException(BaseException):
    """What pyo3 raises when polars panics: not an ``Exception``, so an ordinary ``except`` misses it."""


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

    def test_each_pandas_column_is_read_once_per_verb_however_often_it_is_read_after(self, dispatch_yaml, monkeypatch):
        """A pandas source is converted where the verb receives it, so a dimension read twice and an update cost one read each."""
        pd = pytest.importorskip('pandas')
        from specsolve import _inputs

        read = []
        real = _inputs.read_column

        def counted(values, owner):
            read.append(owner)
            return real(values, owner)

        monkeypatch.setattr(_inputs, 'read_column', counted)
        generators = pd.Index(['wind', 'gas'], name='generator')
        sources = {
            'snapshot': pd.DataFrame({'snapshot': range(4)}),
            'generator': pd.DataFrame({'generator': generators}),
            'p_max': pd.Series([100.0, 200.0], index=generators),
            'cost': pd.Series([1.0, 50.0], index=generators),
            'load': pd.DataFrame({'snapshot': range(4), 'value': [80.0, 90.0, 70.0, 60.0]}),
        }
        with sps.build(dispatch_yaml, sources) as model:
            assert len(read) == 8, f'one read per pandas column, and each of the five sources read once: {read}'
            read.clear()
            model.update({'cost': sources['cost'] * 2})
            assert len(read) == 2, f'an update reads the columns of the source it is given, and no other: {read}'


@pytest.fixture
def without_parquet(monkeypatch):
    """Takes parquet away from polars with ``without_parquet(pyarrow=...)``, and gives it back after the test."""
    yield lambda pyarrow=False: _take_parquet_away(monkeypatch, pyarrow=pyarrow)
    parquet._polars_has_parquet.cache_clear()


@pytest.fixture
def polars_without_parquet(monkeypatch):
    """A polars without parquet, and no pyarrow, for the whole test."""
    _take_parquet_away(monkeypatch)
    yield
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
    ('solve-over-zip', lambda yaml, inputs, saved, tmp: sps.solve_over(yaml, _by_scenario(inputs), sps.EachLabel('scenario'), archive=tmp / 'new.zip'), 'archive='),
    ('read-sweep-archive', lambda yaml, inputs, saved, tmp: sps.read_archive(saved['sweep']), 'reading an archive'),
]  # fmt: skip

#: Every call that reads or writes a file, each with the words its refusal names it by.
EVERY_PARQUET_CALL = [
    (
        'a-source-path',
        lambda yaml, inputs, saved, tmp: sps.solve(yaml, {**inputs, 'load': saved['path']}),
        'a source given as the path',
    ),
    ('solve-archive', lambda yaml, inputs, saved, tmp: sps.solve(yaml, inputs, archive=tmp / 'new'), 'archive='),
    (
        'solve-over-archive',
        lambda yaml, inputs, saved, tmp: sps.solve_over(
            yaml, _by_scenario(inputs), sps.EachLabel('scenario'), archive=tmp / 'new'
        ),
        'archive=',
    ),
    (
        'solve-over-zip',
        lambda yaml, inputs, saved, tmp: sps.solve_over(
            yaml, _by_scenario(inputs), sps.EachLabel('scenario'), archive=tmp / 'new.zip'
        ),
        'archive=',
    ),
    ('read-sweep-archive', lambda yaml, inputs, saved, tmp: sps.read_archive(saved['sweep']), 'reading an archive'),
    ('scan-sweep-archive', lambda yaml, inputs, saved, tmp: sps.scan_archive(saved['sweep']), 'reading an archive'),
    ('read-archive', lambda yaml, inputs, saved, tmp: sps.read_archive(saved['archive']), 'reading an archive'),
    ('scan-archive', lambda yaml, inputs, saved, tmp: sps.scan_archive(saved['archive']), 'reading an archive'),
    ('read-inputs', lambda yaml, inputs, saved, tmp: sps.read_inputs(saved['archive']), 'reading an archive'),
]


@pytest.fixture
def no_time_zone_database(monkeypatch):
    """A Python that can name no time zone, as the browser's is until ``tzdata`` is loaded."""
    monkeypatch.setitem(sys.modules, 'tzdata', None)
    zoneinfo.reset_tzpath(to=[])
    zoneinfo.ZoneInfo.clear_cache()
    yield
    zoneinfo.reset_tzpath()
    zoneinfo.ZoneInfo.clear_cache()


#: One curve over ``bp``, its breakpoints handed over as bare sequences, dense against the labels.
_ONE_DIM_CURVE = {
    'snapshot': [0],
    'bp': [0, 1, 2],
    'load': pl.DataFrame({'snapshot': [0], 'value': [25.0]}),
    'bp_x': [0.0, 10.0, 40.0],
    'bp_y': [0.0, 50.0, 140.0],
}


def _nominated_condition_spec():
    """`NONCONVEX_YAML` narrowed by `where: bp_x`, so the weights exist where `bp_x` has a row."""
    return override(
        to_spec(NONCONVEX_YAML),
        [
            {
                'piecewise': {'cost_curve': {'where': 'bp_x'}},
                'parameters': {'bp_x': {'missing': 'absent'}, 'bp_y': {'missing': 'absent'}},
            }
        ],
    )


class TestContract:
    class TestTheShapesASourceArrivesIn:
        """A parquet path, a table and plain Python reach one answer, and a shape that does not fit is refused."""

        def test_a_string_is_a_parquet_path_at_every_door(self, tmp_path):
            """Every reader of a source goes through `as_table`, so a path attaches the same everywhere."""
            from specsolve._inputs import as_table

            table = pl.DataFrame({'snapshot': [0, 1], 'value': [1.0, 2.0]})
            table.write_parquet(tmp_path / 'load.parquet')
            assert as_table(str(tmp_path / 'load.parquet')).collect().equals(table), 'a str is scanned as parquet'
            assert as_table(tmp_path / 'load.parquet').collect().equals(table), 'and so is a Path'
            assert as_table(table).collect().equals(table), 'a table is normalised as before'
            assert as_table(2.0) is None, 'a number is not a table, and the caller says what it is'

    class TestAResultAndItsBridges:
        """A result is tables until it is closed, and pandas and xarray are bridges out of it."""

        def test_a_second_solve_does_not_rewrite_the_first_result(self):
            key = ['snapshot', 'generator']
            sources = dispatch_table_inputs()
            with sps.build(DISPATCH_YAML, sources) as model:
                first = model.solve()
                before = first.primal('p').sort(key)
                assert first.is_ok

                built = model._built
                negated = replace(built.tables, obj=built.tables.obj.with_columns(-pl.col(InternalColumn.COEFFICIENT)))
                model._built = replace(built, tables=negated)
                second = model.solve()

                assert not second.primal('p').sort(key).equals(before), 'the second solve really moved'
                assert first.primal('p').sort(key).equals(before), 'and the first still reports its own'
                assert first.objective != pytest.approx(second.objective), 'and the two objectives differ'


class TestRefusals:
    class TestEveryFileGoesThroughPyarrowOrIsRefused:
        @pytest.mark.parametrize(
            ('call', 'names'), [pytest.param(call, names, id=label) for label, call, names in EVERY_PARQUET_CALL]
        )
        def test_every_call_that_needs_parquet_says_so_by_name(self, monkeypatch, call, names, tmp_path):
            """The refusal names the call, where polars would raise an ``AttributeError`` from inside itself."""
            saved = _saved(DISPATCH_YAML, dispatch_table_inputs(), tmp_path)
            _take_parquet_away(monkeypatch)
            try:
                with pytest.raises(sps.errors.SpecsolveError, match='this polars was built without it') as raised:
                    call(DISPATCH_YAML, dispatch_table_inputs(), saved, tmp_path)
            finally:
                parquet._polars_has_parquet.cache_clear()
            assert names in str(raised.value), 'the refusal names the call'
            assert 'Load pyarrow first' in str(raised.value), 'and names what lifts it'
            assert not list(tmp_path.glob('new*')), 'nothing was written before the refusal'

        @pytest.mark.parametrize(
            ('call', 'names'), [pytest.param(call, names, id=label) for label, call, names in CALLS]
        )
        def test_every_call_that_needs_parquet_says_so_by_name_and_goes_through_pyarrow_where_it_can(
            self, monkeypatch, without_parquet, call, names, tmp_path
        ):
            """The refusal names the call, where polars raises from inside itself; with pyarrow the same call succeeds."""
            saved = _saved(DISPATCH_YAML, dispatch_table_inputs(), tmp_path)
            without_parquet()
            with pytest.raises(sps.errors.SpecsolveError, match='this polars was built without it') as raised:
                call(DISPATCH_YAML, dispatch_table_inputs(), saved, tmp_path)
            assert names in str(raised.value), 'the refusal names the call'
            assert 'Load pyarrow first' in str(raised.value), 'and names what lifts it'
            assert not list(tmp_path.glob('new*')), 'nothing was written before the refusal'
            monkeypatch.undo()
            pytest.importorskip('pyarrow')
            without_parquet(pyarrow=True)
            call(DISPATCH_YAML, dispatch_table_inputs(), saved, tmp_path)


class TestEdgeCases:
    class TestHowATableIsCollected:
        def test_the_files_and_the_lazy_tables_are_read_in_one_pass(self, monkeypatch, tmp_path):
            """A sweep hands each window its cuts as lazy tables, which were collected one after the other (#2512)."""
            passes = []
            original = pl.collect_all

            def recording(tables, **kwargs):
                passes.append(len(tables))
                return original(tables, **kwargs)

            sources = dispatch_table_inputs()
            sources['cost'].write_parquet(path := tmp_path / 'cost.parquet')
            sources |= {'cost': path, 'load': sources['load'].lazy(), 'p_max': sources['p_max'].lazy()}
            monkeypatch.setattr(pl, 'collect_all', recording)
            tidied = sps.tidy(DISPATCH_YAML, sources)
            assert passes[0] == 3, 'the file and both lazy tables, collected together'
            assert tidied['load'].equals(sps.tidy(DISPATCH_YAML, dispatch_table_inputs())['load'])

        def test_a_polars_without_streaming_is_probed_and_a_solve_falls_back_to_the_in_memory_engine(self, monkeypatch):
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
                result = sps.solve(DISPATCH_YAML, dispatch_table_inputs(), outputs={'activity'})
            finally:
                collect.collect_engine.cache_clear()
            assert result.termination_condition == 'optimal'
            assert result.primal('p')['value'].sum() == pytest.approx(
                result.activity('power_balance')['value'].sum()
            ), 'the primals and the activities were read back through the same engine and agree'
            assert (result.dual('power_balance')['value'] > 0).all(), 'every snapshot has a price'

    class TestTheProbe:
        def test_the_probe_sees_no_parquet(self, polars_without_parquet):
            assert not parquet._polars_has_parquet(), 'the probe reads the missing parquet as no parquet'

    class TestEveryFileGoesThroughPyarrowOrIsRefused:
        def test_a_solve_from_tables_needs_no_parquet(self, polars_without_parquet):
            result = sps.solve(DISPATCH_YAML, dispatch_table_inputs())
            assert result.termination_condition == 'optimal'
            sweep = sps.solve_over(DISPATCH_YAML, _by_scenario(dispatch_table_inputs()), sps.EachLabel('scenario'))
            assert sweep.records['termination_condition'].unique().to_list() == ['optimal'], 'every scenario solved'

        @pytest.mark.parametrize('call', [pytest.param(call, id=label) for label, call, _ in EVERY_PARQUET_CALL])
        def test_every_call_that_needs_parquet_goes_through_pyarrow_where_it_can_be_imported(
            self, monkeypatch, call, tmp_path
        ):
            """The same calls succeed where pyarrow is importable, reading what polars wrote and writing what it reads."""
            pytest.importorskip('pyarrow')
            saved = _saved(DISPATCH_YAML, dispatch_table_inputs(), tmp_path)
            _take_parquet_away(monkeypatch, pyarrow=True)
            try:
                call(DISPATCH_YAML, dispatch_table_inputs(), saved, tmp_path)
            finally:
                parquet._polars_has_parquet.cache_clear()

        def test_a_sweep_is_archived_and_read_back_with_no_time_zone_database(
            self, monkeypatch, no_time_zone_database, tmp_path
        ):
            """Archiving a sweep read each slice's record out as Python values, and its UTC timestamp needs the database."""
            pytest.importorskip('pyarrow')
            _take_parquet_away(monkeypatch, pyarrow=True)
            try:
                sources = _by_scenario(dispatch_table_inputs())
                runs = sps.solve_over(DISPATCH_YAML, sources, sps.EachLabel('scenario'), archive=tmp_path / 'study.zip')
                study = sps.read_archive(tmp_path / 'study.zip', tmp_path / 'study')
                again = sps.solve_over(study.spec, study.sources, study.axis)
            finally:
                parquet._polars_has_parquet.cache_clear()
            assert study.records.drop(InternalColumn.RUN).equals(runs.records.drop(InternalColumn.RUN)), (
                'every record, its timestamp included'
            )
            assert study.primal('p').equals(runs.primal('p')), 'and every value'
            assert again.records['objective'].to_list() == pytest.approx(runs.records['objective'].to_list()), (
                'and it solves again from what the archive holds'
            )

        def test_a_dimension_s_labels_may_be_a_parquet_path_without_pyarrow(self, tmp_path, monkeypatch):
            """A polars built with parquet reads a path itself, so nothing asks for pyarrow."""
            path = data_parity_written(tmp_path, DATA_PARITY_MAPPING_SPEC)
            labels = tmp_path / 'g.parquet'
            data_parity_tidy(g=['w', 's']).write_parquet(labels)
            sources = {**DATA_PARITY_P_MAX, **DATA_PARITY_MAP, 'b': data_parity_tidy(b=['n', 'e']), 'g': str(labels)}

            monkeypatch.setitem(sys.modules, 'pyarrow', None)
            with sps.solve(path, sources) as relational:
                assert relational.is_ok

        def test_a_dimension_s_labels_may_be_a_parquet_path_without_pyarrow_on_the_linopy_lane_too(
            self, tmp_path, monkeypatch
        ):
            """The linopy lane brings pandas and xarray, and nothing says it brings pyarrow."""
            pyarrow = pytest.importorskip('pyarrow')
            from tests.oracle import specsolve_linopy

            path = data_parity_written(tmp_path, DATA_PARITY_MAPPING_SPEC)
            labels = tmp_path / 'g.parquet'
            data_parity_tidy(g=['w', 's']).write_parquet(labels)
            sources = {**DATA_PARITY_P_MAX, **DATA_PARITY_MAP, 'b': data_parity_tidy(b=['n', 'e']), 'g': str(labels)}

            # pandas factorizes through pyarrow's cached compute module, which cannot load once the import is blocked
            pyarrow.array(['w']).dictionary_encode()
            monkeypatch.setitem(sys.modules, 'pyarrow', None)
            with sps.solve(path, sources) as relational:
                assert relational.is_ok
            built = specsolve_linopy.build(path, sources)
            assert set(built.variables['x'].coords['g'].to_numpy()) == {'w', 's'}, 'the linopy lane read the same path'

        def test_an_answer_archived_through_pyarrow_reads_back_its_enums_and_a_scan_reads_at_the_call(
            self, without_parquet, tmp_path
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
            with sps.solve(DISPATCH_YAML, dispatch_table_inputs(), archive=saved) as solved:
                was = solved.primal('p')
            scanned = sps.scan_archive(saved)
            parquet.write(was.with_columns(pl.col('value') * 2), saved / 'answer' / 'primal' / 'p.parquet')
            assert scanned.primal('p')['value'].to_list() == (was['value'] * 2).to_list(), (
                'the rows are read at the call'
            )
            shutil.rmtree(saved)
            with pytest.raises(FileNotFoundError):
                scanned.primal('p')

        def test_polars_has_parquet_where_it_was_built_with_it(self):
            parquet._polars_has_parquet.cache_clear()
            assert parquet.require('a test') == 'polars', 'the polars this suite runs on reads and writes parquet'

    class TestADenseParameterTable:
        def test_a_dimension_is_read_once_however_many_parameters_and_mappings_are_over_it(self, monkeypatch):
            """PyPSA's spec declares hundreds of parameters over a dozen dimensions, whose labels each check read again."""
            from specsolve import _sources as reading

            reads, real = [], reading._labels_table

            def counted(source, dim, dtype):
                reads.append(dim)
                return real(source, dim, dtype)

            monkeypatch.setattr(reading, '_labels_table', counted)
            spec = override(
                DENSE_SOURCES_SPEC,
                [
                    {
                        'dimensions': {'site': {}},
                        'mappings': {'g': {'site': {'dim': 'site'}}},
                        'parameters': {'cost': {'dims': ['g']}, 'floor': {'dims': ['g', 't']}},
                    }
                ],
            )
            sources = dense_sources_sources(dense_sources_dense()) | {
                'site': ['north', 'south'],
                'g.site': pl.DataFrame(
                    {'g': DENSE_SOURCES_GENERATORS, 'site': ['north', 'south'] * (len(DENSE_SOURCES_GENERATORS) // 2)}
                ),
                'cost': pl.DataFrame({'g': DENSE_SOURCES_GENERATORS, 'value': 1.0}),
                'floor': dense_sources_dense().with_columns(value=0.0),
            }
            sps.build(spec, sources).close()
            assert sorted(reads) == ['g', 'site', 't'], (
                f'the labels were read as {sorted(reads)}, where each dimension once is enough'
            )

        def test_a_dimension_is_cast_into_its_enum_by_one_expression_however_many_tables_carry_it(self, monkeypatch):
            """A cast to an `Enum` of many labels costs a fixed time per expression, and PyPSA casts hundreds of tables."""
            built, real = [], pl.Expr.cast

            def counted(self, dtype, *args, **kwargs):
                if isinstance(dtype, pl.Enum):
                    built.append(tuple(dtype.categories))
                return real(self, dtype, *args, **kwargs)

            monkeypatch.setattr(pl.Expr, 'cast', counted)
            spec = override(DENSE_SOURCES_SPEC, [{'parameters': {'cost': {'dims': ['g']}, 'floor': {'dims': ['g']}}}])
            sources = dense_sources_sources(dense_sources_dense()) | {
                'cost': pl.DataFrame({'g': DENSE_SOURCES_GENERATORS, 'value': 1.0}),
                'floor': pl.DataFrame({'g': DENSE_SOURCES_GENERATORS, 'value': 0.0}),
            }
            sps.build(spec, sources).close()
            casts = sum(1 for categories in built if categories == tuple(DENSE_SOURCES_GENERATORS))
            assert casts == 1, f'`g` was cast by {casts} expressions, where the one its three tables share is enough'

        def test_a_large_table_over_one_dimension_is_checked_by_hashing_its_column(self):
            """One key column hashes once either way, so a lookup of each label into a position only adds to it (#2154)."""
            from specsolve._attached import Dimension
            from specsolve._encoding import _coordinate_positions

            labels = pl.Series('g', [f'g{i}' for i in range(60_000)])
            table = pl.DataFrame({'g': labels, 'value': 1.0})
            assert _coordinate_positions(('g',), table, {'g': Dimension.of('g', labels)}) is None, (
                'one column is hashed, not turned into positions'
            )

    class TestACurveShorterThanItsBreakpointDimension:
        """A `where:` on the block narrows the curve, alike on both lanes."""

        def test_a_curve_narrowed_by_its_own_breakpoints_asks_for_nothing_extra(self):
            """A `where:` naming a values parameter declares no second name to attach, and the curve still solves."""
            program = to_spec(_nominated_condition_spec()).expand('piecewise').program

            assert sorted(attachable(program)) == ['bp', 'bp_x', 'bp_y', 'load', 'snapshot'], (
                "the file's own parameters and dimensions, and nothing a block invented"
            )
            assert sorted(tidy_sources(program, as_sources(program, _ONE_DIM_CURVE))[0]) == [
                'bp',
                'bp_x',
                'bp_y',
                'load',
                'snapshot',
            ], 'and `tidy_sources` gives back one table per name it takes'
            assert sps.solve(to_spec(_nominated_condition_spec()).expand(), _ONE_DIM_CURVE).objective == pytest.approx(
                95.0
            ), 'and the data still attaches and the curve solves, narrowed to the rows of its own breakpoints'
