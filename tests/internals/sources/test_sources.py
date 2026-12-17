"""The sources, from the inside, a topic to a class: these tests patch a function or read a private name."""

from __future__ import annotations

import sys
from dataclasses import replace

import polars as pl
import pytest

import specsolve as sps
from specsolve import _collect as collect
from specsolve._names import InternalColumn
from specsolve._sources import as_sources, attachable, tidy_sources
from tests.conftest import (
    expanded,
    override,
    raw_of,
)
from tests.models import (
    DATA_PARITY_MAP,
    DATA_PARITY_MAPPING_SPEC,
    DATA_PARITY_P_MAX,
    DENSE_SOURCES_GENERATORS,
    DENSE_SOURCES_SPEC,
    data_parity_tidy,
    data_parity_written,
    dense_sources_dense,
    dense_sources_sources,
)
from tests.oracle import specsolve_linopy  # skips the module without the oracle
from tests.piecewise_models import NONCONVEX_YAML

# --- api ---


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

    def test_each_pandas_column_is_read_once_per_verb_however_often_it_is_read_after(self, dispatch_yaml, monkeypatch):
        """A pandas source is converted where the verb receives it, so a dimension read twice and an update cost one read each."""
        pd = pytest.importorskip('pandas')
        from specsolve import _inputs

        read = []
        real = _inputs._pandas_column

        def counted(values, owner):
            read.append(owner)
            return real(values, owner)

        monkeypatch.setattr(_inputs, '_pandas_column', counted)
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


class TestCheckAndTheErrorTree:
    """What is wrong with a model or a call is said before data is read, in one tree of errors."""

    def test_a_solver_this_environment_cannot_run_is_refused_before_the_build(
        self, dispatch_yaml, dispatch_table_inputs, monkeypatch
    ):
        """A name in the closed set is not a promise the package is installed, faked by naming a package nothing has."""
        from specsolve import _api as api
        from specsolve._sinks import SOLVERS

        sources = dispatch_table_inputs
        monkeypatch.setattr(SOLVERS['gurobi'], 'requires', ('a_package_no_environment_has',))
        monkeypatch.setattr(api, 'Assembly', lambda *_a, **_k: pytest.fail('the model was built before the refusal'))

        with pytest.raises(ModuleNotFoundError, match=r'not installed here.*\[gurobi\] extra'):
            sps.solve(dispatch_yaml, sources, solver_name='gurobi')


class TestAResultAndItsBridges:
    """A result is tables until it is closed, and pandas and xarray are bridges out of it."""

    def test_a_second_solve_does_not_rewrite_the_first_result(self, dispatch_yaml, dispatch_table_inputs):
        key = ['snapshot', 'generator']
        sources = dispatch_table_inputs
        with sps.build(dispatch_yaml, sources) as model:
            first = model.solve()
            before = first.primal('p').sort(key)
            assert first.is_ok

            built = model._built
            negated = replace(built.tables, obj=built.tables.obj.with_columns(-pl.col(InternalColumn.COEFFICIENT)))
            model._built = replace(built, tables=negated)
            second = model.solve()

            assert not second.primal('p').sort(key).equals(before), 'the second solve really moved'
            assert first.primal('p').sort(key).equals(before), 'and the first still reports its own'
            assert first.objective != pytest.approx(second.objective)


# --- data parity ---


class TestTheLabelsOfADimension:
    def test_a_dimension_s_labels_may_be_a_parquet_path_without_pyarrow(self, tmp_path, monkeypatch):
        """The linopy lane brings pandas and xarray, and nothing says it brings pyarrow."""

        path = data_parity_written(tmp_path, DATA_PARITY_MAPPING_SPEC)
        labels = tmp_path / 'g.parquet'
        data_parity_tidy(g=['w', 's']).write_parquet(labels)
        sources = {**DATA_PARITY_P_MAX, **DATA_PARITY_MAP, 'b': data_parity_tidy(b=['n', 'e']), 'g': str(labels)}

        monkeypatch.setitem(sys.modules, 'pyarrow', None)
        with sps.solve(path, sources) as relational:
            assert relational.is_ok
        built = specsolve_linopy.build(path, sources)
        assert set(built.variables['x'].coords['g'].to_numpy()) == {'w', 's'}, 'the linopy lane read the same path'


# --- dense sources ---


class TestADenseParameterTable:
    def test_a_dimension_is_read_once_however_many_parameters_and_mappings_are_over_it(self, monkeypatch):
        """PyPSA's spec declares hundreds of parameters over a dozen dimensions, whose labels each check read again."""
        from specsolve import _sources as reading

        reads, real = [], reading._labels_table

        def counted(source, dim, dtype):
            reads.append(dim)
            return real(source, dim, dtype)

        monkeypatch.setattr(reading, '_labels_table', counted)
        spec = {
            **DENSE_SOURCES_SPEC,
            'dimensions': {**DENSE_SOURCES_SPEC['dimensions'], 'site': {}},
            'mappings': {'g': {'site': {'dim': 'site'}}},
            'parameters': {**DENSE_SOURCES_SPEC['parameters'], 'cost': {'dims': ['g']}, 'floor': {'dims': ['g', 't']}},
        }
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
        spec = {
            **DENSE_SOURCES_SPEC,
            'parameters': {**DENSE_SOURCES_SPEC['parameters'], 'cost': {'dims': ['g']}, 'floor': {'dims': ['g']}},
        }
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


# --- piecewise ---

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
        raw_of(NONCONVEX_YAML),
        **{
            'piecewise.cost_curve.where': 'bp_x',
            'parameters.bp_x.missing': 'absent',
            'parameters.bp_y.missing': 'absent',
        },
    )


class TestACurveShorterThanItsBreakpointDimension:
    """A `where:` on the block narrows the curve, alike on both lanes."""

    def test_a_curve_narrowed_by_its_own_breakpoints_asks_for_nothing_extra(self):
        """A `where:` naming a values parameter declares no second name to attach, and the curve still solves."""
        program = expanded(_nominated_condition_spec(), 'piecewise').program

        assert sorted(attachable(program)) == ['bp', 'bp_x', 'bp_y', 'load', 'snapshot'], (
            "the file's own parameters and dimensions, and nothing a block invented"
        )
        assert sorted(tidy_sources(program, as_sources(program, _ONE_DIM_CURVE))) == [
            'bp',
            'bp_x',
            'bp_y',
            'load',
            'snapshot',
        ], 'and `tidy_sources` gives back one table per name it takes'
        assert sps.solve(expanded(_nominated_condition_spec()), _ONE_DIM_CURVE).objective == pytest.approx(95.0), (
            'and the data still attaches and the curve solves, narrowed to the rows of its own breakpoints'
        )


# --- polars without streaming ---


class PanicException(BaseException):
    """What pyo3 raises when polars panics: not an ``Exception``, so an ordinary ``except`` misses it."""


@pytest.fixture
def polars_without_streaming(monkeypatch):
    """A polars whose streaming engine is missing, the way the browser build's is."""
    original = pl.LazyFrame.collect

    def refuse(self, *args, engine='auto', **kwargs):
        if engine == 'streaming':
            raise PanicException("activate 'new_streaming, ' feature")
        return original(self, *args, engine=engine, **kwargs)

    monkeypatch.setattr(pl.LazyFrame, 'collect', refuse)
    collect.collect_engine.cache_clear()
    yield
    collect.collect_engine.cache_clear()


class TestPolarsWithoutStreaming:
    def test_the_probe_sees_the_refusal(self, polars_without_streaming):
        assert collect.collect_engine() == 'in-memory'

    def test_a_solve_and_its_readers_fall_back_to_the_in_memory_engine(
        self, polars_without_streaming, dispatch_yaml, dispatch_table_inputs
    ):
        result = sps.solve(dispatch_yaml, dispatch_table_inputs, outputs={'activity'})
        assert result.termination_condition == 'optimal'
        assert result.primal('p')['value'].sum() == pytest.approx(result.activity('power_balance')['value'].sum()), (
            'the primals and the activities were read back through the same engine and agree'
        )
        assert (result.dual('power_balance')['value'] > 0).all(), 'every snapshot has a price'

    def test_polars_chooses_the_engine_where_it_has_streaming(self):
        collect.collect_engine.cache_clear()
        assert collect.collect_engine() == 'auto', 'the polars this suite runs on has the streaming engine'
