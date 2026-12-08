"""Native API: YAML → streaming engine → solver, with linopy never imported, which a subprocess asserts.

This module is pandas-free, and what a model or a source is refused for at load is in ``frozen/api.yaml``.
"""

from __future__ import annotations

import importlib.util
import subprocess
import sys
import textwrap
from unittest import mock

import numpy as np
import polars as pl
import pytest
from mathspec import to_spec
from mathspec.spec import Spec

import specsolve as sps
from specsolve._answer.outputs import OUTPUTS
from specsolve._sinks import SOLVERS
from tests.conftest import (
    DISPATCH_COST,
    DISPATCH_GENERATORS,
    DISPATCH_P_MAX,
    _dispatch_load,
    expanded,
    port_sources,
    port_spec,
)

#: ``examples/dispatch.yaml``'s numbers in another shape than a table, with what they stand for spelled as one.
SHAPES = [
    pytest.param(
        {
            'p_max': dict(zip(DISPATCH_GENERATORS, DISPATCH_P_MAX, strict=True)),
            'cost': dict(zip(DISPATCH_GENERATORS, DISPATCH_COST, strict=True)),
            'load': dict(enumerate(_dispatch_load())),
        },
        {},
        id='a-dict-carries-its-own-labels',
    ),
    pytest.param(
        {'p_max': list(DISPATCH_P_MAX), 'cost': list(DISPATCH_COST), 'load': _dispatch_load()},
        {},
        id='a-sequence-is-positional-against-the-labels',
    ),
    pytest.param(
        {'cost': 7.0},
        {'cost': pl.DataFrame({'generator': list(DISPATCH_GENERATORS), 'value': [7.0] * 3})},
        id='one-number-stands-for-every-coordinate',
    ),
]

#: One parameter over two dimensions — what a dict and a sequence cannot cover.
TWO_DIMS = {
    'dimensions': {'g': {'dtype': 'str'}, 't': {'dtype': 'int', 'ordered': True}},
    'parameters': {'cap': {'dims': ['g', 't']}},
    'variables': {'x': {'dims': ['g', 't'], 'bounds': {'lower': 0, 'upper': 'cap'}}},
    'objective': {'sense': 'maximize', 'expression': 'sum(x)'},
}

#: A model whose variables `p` and `P` differ only by case.
CASE_PAIR = {
    'dimensions': {'t': {'dtype': 'int', 'ordered': True}},
    'parameters': {'load': {'dims': ['t']}},
    'variables': {name: {'dims': ['t'], 'bounds': {'lower': 0, 'upper': 10}} for name in ('p', 'P')},
    'constraints': {'meet': {'dims': ['t'], 'expression': 'p >= load'}},
    'expressions': {'spend': '2 * p'},
    'objective': {'sense': 'minimize', 'expression': 'sum(p)'},
}

SCALAR_SPEC = {
    'dimensions': {'f': {'dtype': 'str'}},
    'parameters': {'cost': {'dims': ['f']}, 'budget': {'dims': []}},
    'variables': {
        'x': {'dims': ['f'], 'bounds': {'lower': 0, 'upper': 100}},
        'slack': {'dims': [], 'bounds': {'lower': 0, 'upper': 10}},
    },
    'constraints': {'budget_row': {'dims': [], 'expression': 'sum(x, over=f) - slack <= budget'}},
    'expressions': {'price': {'dims': [], 'expression': 'dual(budget_row)'}, 'twice': '2 * slack'},
    'objective': {'sense': 'maximize', 'expression': 'sum(x * cost)'},
}

SCALAR_SOURCES = {'f': ['a', 'b', 'c'], 'cost': {'a': 1.0, 'b': 2.0, 'c': 3.0}, 'budget': 120.0}

TWO_VARIABLE_SPEC = {
    'dimensions': {'snapshot': {'dtype': 'int', 'ordered': True}, 'generator': {'dtype': 'str'}},
    'parameters': {'p_max': {'dims': ['generator']}, 'load': {'dims': ['snapshot']}},
    'variables': {
        'p': {'dims': ['snapshot', 'generator'], 'bounds': {'lower': 0, 'upper': 'p_max'}},
        'shed': {'dims': ['snapshot'], 'bounds': {'lower': 0}},
    },
    'constraints': {'balance': {'dims': ['snapshot'], 'expression': 'sum(p, over=generator) + shed == load'}},
    'expressions': {'shed_twice': '2 * shed', 'total': 'sum(p, over=generator)'},
    'objective': {'sense': 'minimize', 'expression': 'sum(shed)'},
}

TWO_VARIABLE_SOURCES = {
    'p_max': pl.DataFrame({'generator': ['wind', 'gas'], 'value': [100.0, 200.0]}),
    'load': pl.DataFrame({'snapshot': list(range(4)), 'value': [90.0] * 4}),
    'snapshot': range(4),
    'generator': ['wind', 'gas'],
}


def _over(name: str) -> dict:
    """A model whose one dimension is called *name*."""
    return {
        'dimensions': {name: {'dtype': 'str'}},
        'parameters': {'need': {'dims': [name]}},
        'variables': {'p': {'dims': [name], 'bounds': {'lower': 0, 'upper': 10}}},
        'constraints': {'meet': {'dims': [name], 'expression': 'p >= need'}},
        'objective': {'sense': 'minimize', 'expression': f'sum(p, over={name})'},
    }


def _left_absent(missing: str) -> dict:
    """[`SCALAR_SPEC`][] with ``slack`` left absent under *missing*."""
    slack = {**SCALAR_SPEC['variables']['slack'], 'where': 'budget > 999', 'missing': missing}
    return {**SCALAR_SPEC, 'variables': {**SCALAR_SPEC['variables'], 'slack': slack}}


def _read(reader: str, name: object):
    def read(spec, sources, tmp_path):
        with sps.solve(spec, sources, outputs={'activity'}) as result:
            return getattr(result, reader)(name)

    return read


def _archived(spec, sources, tmp_path):
    sps.solve(spec, sources, archive=tmp_path / 'case')
    with sps.read_archive(tmp_path / 'case') as loaded:
        return loaded.evaluate('twice')


def _swept(spec, sources, tmp_path):
    cost = pl.DataFrame(
        {'draw': [0] * len(sources['cost']), 'f': list(sources['cost']), 'value': sources['cost'].values()}
    )
    return sps.solve_over(spec, {**sources, 'cost': cost}, sps.EachLabel('draw')).evaluate('twice').drop('draw')


class TestTheVerbs:
    """What `check`, `solve`, `build` and `write` take, and that none of them needs linopy."""

    def test_runtime_is_linopy_free(self, dispatch_yaml):
        """Import the package, build and solve on Arrow sources — linopy, xarray, pandas and pyarrow never load."""
        absent = ('linopy', 'xarray', 'pandas', 'pyarrow')
        script = textwrap.dedent(f"""
        import sys
        assert "linopy" not in sys.modules

        import polars as pl
        import specsolve as sps
        for lib in {absent!r}:
            assert lib not in sys.modules, f"package import pulled in {{lib}}"

        result = sps.solve(
            {str(dispatch_yaml)!r},
            {{
                "p_max": pl.DataFrame({{"generator": ["wind", "solar", "gas"],
                                       "value": [100.0, 60.0, 200.0]}}),
                "cost": pl.DataFrame({{"generator": ["wind", "solar", "gas"],
                                      "value": [1.0, 2.0, 50.0]}}),
                "load": pl.DataFrame({{"snapshot": [0, 1, 2],
                                      "value": [80.0, 120.0, 150.0]}}),
                "snapshot": range(3),
                "generator": ["wind", "solar", "gas"],
            }},
        )
        assert result.is_ok
        assert isinstance(result.primal("p"), pl.DataFrame), "no dataframe on either side"
        assert result.primal("p").height == 9
        result.close()
        for lib in {absent!r}:
            assert lib not in sys.modules, f"solve pulled in {{lib}}"
        print("LINOPY_FREE_OK")
    """)
        out = subprocess.run([sys.executable, '-c', script], capture_output=True, text=True, timeout=300)
        assert out.returncode == 0, out.stderr
        assert 'LINOPY_FREE_OK' in out.stdout

    @pytest.mark.parametrize('form', ['path', 'str', 'dict', 'spec'])
    def test_every_verb_opens_a_model_the_way_the_language_does(
        self, dispatch_yaml, dispatch_table_inputs, tmp_path, form
    ):
        """One first argument across the five verbs, and it is `to_spec`'s own."""
        spec = {
            'path': dispatch_yaml,
            'str': str(dispatch_yaml),
            'dict': to_spec(dispatch_yaml).to_dict(),
            'spec': to_spec(dispatch_yaml),
        }[form]
        with sps.solve(dispatch_yaml, dispatch_table_inputs) as reference:
            expected = reference.objective

        assert sps.check(spec).variables['p'].dims == ('generator', 'snapshot'), (
            'check compiles it, and the program is the same one whichever form the model arrived as'
        )
        with sps.build(spec, dispatch_table_inputs) as model:
            assert model.solve('highs').objective == pytest.approx(expected, rel=1e-9), 'build takes it'
        with sps.solve(spec, dispatch_table_inputs) as result:
            assert result.objective == pytest.approx(expected, rel=1e-9), 'and so does solve'
        assert sps.write(spec, dispatch_table_inputs, tmp_path / f'{form}.lp').exists(), 'and write'

        one_draw = {**dispatch_table_inputs, 'load': dispatch_table_inputs['load'].with_columns(draw=pl.lit(0))}
        runs = sps.solve_over(spec, one_draw, sps.EachLabel('draw'))
        assert runs.keys == [0], 'a sweep of one slice still runs, whatever the model arrived as'
        assert runs.records['objective'].to_list() == pytest.approx([expected], rel=1e-9), (
            'and the sweep reaches the answer the one-shot verbs do'
        )

    def test_check_needs_no_data_and_every_refusal_is_one_catchable_tree(self, dispatch_yaml, dispatch_table_inputs):
        """One ``except`` covers the package; a list of models, an unknown solver and a registry are not offered."""
        for program in (sps.check(dispatch_yaml), to_spec(dispatch_yaml).program):
            assert program.variables['p'].dims == ('generator', 'snapshot'), 'the dimensions sorted by name'
            assert program.parameters['load'].dims == ('snapshot',)
        for cls in (sps.errors.LanguageError, sps.errors.DataError):
            assert issubclass(cls, sps.errors.SpecsolveError)
        for cls in (sps.errors.SchemaError, sps.errors.DimensionError):
            assert issubclass(cls, sps.errors.LanguageError)
        assert not issubclass(sps.errors.DataError, sps.errors.LanguageError), 'the model/run split is real'
        assert issubclass(sps.errors.SpecsolveError, ValueError)

        with pytest.raises(sps.errors.LanguageError, match='Merge the entries'):
            sps.check([dispatch_yaml, dispatch_yaml])
        with pytest.raises(sps.errors.SpecsolveError, match='unknown solver'):
            sps.solve(dispatch_yaml, dispatch_table_inputs, solver_name='cplex')
        assert set(SOLVERS) == {'highs', 'gurobi', 'xpress'}, 'the set of solvers is closed, with no fallback'
        assert not hasattr(sps, 'register'), 'the operator set is closed, so both lanes accept the same language'

    @pytest.mark.parametrize(
        'raw',
        [
            pytest.param({'dimensionz': {}}, id='unknown-key'),
            pytest.param({'dimensions': {'g': {'dtype': 'complex'}}}, id='bad-dtype'),
            pytest.param({'version': 99}, id='unknown-version'),
            pytest.param(
                {
                    'dimensions': {'g': {'dtype': 'str'}},
                    'constraints': {'c': {'dims': ['g'], 'expression': 'nope <= 1'}},
                },
                id='undeclared-name',
            ),
        ],
    )
    def test_a_wrong_model_raises_one_tree(self, raw: dict[str, object], tmp_path):
        """Every documented function answers with `SpecsolveError` (#527)."""
        functions = {
            'to_spec': lambda: to_spec(raw),
            'sps.check': lambda: sps.check(raw),
            'sps.solve': lambda: sps.solve(raw, {}),
            'sps.write': lambda: sps.write(raw, {}, str(tmp_path / 'm.lp')),
            'Spec.model_validate': lambda: Spec.model_validate(raw),
        }
        for name, call in functions.items():
            with pytest.raises(sps.errors.SpecsolveError) as ei:
                call()
            assert 'errors.pydantic.dev' not in str(ei.value), f"{name} leaks pydantic's envelope"


class TestTheShapesASourceArrivesIn:
    """A parquet path, a table and plain Python reach one answer, and a shape that does not fit is refused."""

    def test_a_parquet_path_is_read_at_the_build_as_the_table_it_holds(
        self, dispatch_yaml, dispatch_table_inputs, tmp_path
    ):
        """A file rewritten after the build does not reach the model, and a curve keeps its own length."""
        paths = {}
        for name, table in dispatch_table_inputs.items():
            table.write_parquet(tmp_path / f'{name}.parquet')
            paths[name] = str(tmp_path / f'{name}.parquet')
        with sps.build(dispatch_yaml, paths) as model:
            dispatch_table_inputs['cost'].with_columns(pl.col('value') * 10).write_parquet(paths['cost'])
            with model.solve() as after, sps.solve(dispatch_yaml, dispatch_table_inputs) as before:
                assert after.is_ok
                assert after.objective == pytest.approx(before.objective, rel=1e-9), (
                    'the solve read the files as they were at the build'
                )
                assert after.evaluate('sum(p * cost)')['value'].sum() == pytest.approx(
                    before.evaluate('sum(p * cost)')['value'].sum(), rel=1e-9
                ), 'and so does an expression read after the solve'

        tables = port_sources('piecewise_ragged')
        ragged = {}
        for name, table in tables.items():
            table.write_parquet(tmp_path / f'ragged_{name}.parquet')
            ragged[name] = str(tmp_path / f'ragged_{name}.parquet')
        with (
            sps.solve(expanded(port_spec('piecewise_ragged')), ragged) as from_paths,
            sps.solve(expanded(port_spec('piecewise_ragged')), tables) as from_tables,
        ):
            assert from_paths.objective == pytest.approx(from_tables.objective, rel=1e-9), (
                'a points parameter read from a file keeps its own curve length'
            )

    @pytest.mark.parametrize(('given', 'spelled'), SHAPES)
    def test_plain_python_sources_reach_the_same_answer_as_tables(
        self, dispatch_yaml, dispatch_table_inputs, given, spelled
    ):
        """A scalar covers the dimensions the parameter declares, not just a 0-D one."""
        with (
            sps.solve(dispatch_yaml, dispatch_table_inputs | spelled) as tables,
            sps.solve(dispatch_yaml, dispatch_table_inputs | given) as plain,
        ):
            assert plain.objective == pytest.approx(tables.objective, rel=1e-9)

    @pytest.mark.parametrize(
        ('source', 'match'),
        [
            pytest.param(object(), 'cannot adapt', id='nothing-table-shaped-at-all'),
            pytest.param({('wind', 0): 1.0}, 'a dict maps one label to one value', id='a-dict'),
            pytest.param([1.0, 2.0, 3.0, 4.0], 'a sequence runs along one dimension', id='a-sequence'),
        ],
    )
    def test_a_plain_python_source_that_does_not_fit_is_refused(self, source, match):
        """A dict and a sequence carry one axis, and the rewrite is the table that carries both."""
        with pytest.raises(sps.errors.DataError, match=match):
            sps.build(TWO_DIMS, {'cap': source}).close()

    def test_a_one_level_series_cannot_cover_two_dimensions(self):
        """A pandas Series is a sequence with its index along: one axis, declined the same way."""
        pandas = pytest.importorskip('pandas')
        series = pandas.Series([1.0, 2.0], index=pandas.Index(['wind', 'gas'], name='g'))
        with pytest.raises(sps.errors.DataError, match='a sequence runs along one dimension'):
            sps.build(TWO_DIMS, {'cap': series}).close()

    def test_tidy_returns_one_table_per_declared_name_in_its_canonical_columns_which_solve_alike(
        self, dispatch_yaml, dispatch_table_inputs
    ):
        """A dimension is its labels and their positions, a parameter its dimensions and `value`, and both are sources."""
        generators = ['gas', 'wind', 'solar']
        sources = {
            **dispatch_table_inputs,
            'generator': pl.DataFrame({'generator': generators, 'colour': ['a', 'b', 'c']}),
            'p_max': dict(zip(generators, DISPATCH_P_MAX, strict=True)),
            'cost': pl.DataFrame({'generator': generators, 'value': DISPATCH_COST, 'note': ['x', 'y', 'z']}),
        }
        tables = sps.tidy(dispatch_yaml, sources)

        assert sorted(tables) == ['cost', 'generator', 'load', 'p_max', 'snapshot'], 'one table per declared name'
        assert tables['generator'].columns == ['generator', 'specsolve_position'], 'the extra column is gone'
        assert tables['generator']['generator'].to_list() == generators, 'the labels keep the order they arrived in'
        assert tables['generator']['specsolve_position'].to_list() == [0, 1, 2], 'positions count from 0 in that order'
        assert tables['generator'].schema['specsolve_position'] == pl.Int64, 'the position is an Int64'
        assert tables['cost'].columns == ['generator', 'value'], 'a parameter is its dimensions and value, nothing else'
        assert tables['p_max'].columns == ['generator', 'value'], 'a plain-Python shape comes back as the same table'
        with sps.solve(dispatch_yaml, sources) as direct, sps.solve(dispatch_yaml, tables) as tidied:
            assert tidied.objective == pytest.approx(direct.objective, rel=1e-9), 'the tidy tables build the same model'


class TestTheNamesAModelMayNotTake:
    """A name that differs from another only by case, or that the build reserves, is refused at load."""

    @pytest.mark.parametrize('name', ['value', 'Value', 'VALUE'], ids=str)
    def test_a_dimension_named_value_is_refused_at_load(self, name):
        """A table holds a dimension's labels beside a column named `value`, which query engines read without case."""
        with pytest.raises(sps.errors.SpecsolveError, match=rf"^dimension '{name}' has the name of the column 'value'"):
            sps.check(_over(name))

    @pytest.mark.parametrize(
        'name', ['row', 'col', 'col_index', 'coeff', 'cval', 'constant', 'val', 'ord', 'label', 'position'], ids=str
    )
    def test_a_dimension_named_like_a_column_the_build_writes_builds(self, name):
        """The engine's own columns carry the ``specsolve_`` prefix, so a dimension called ``row`` is none of them."""
        sources = {name: ['a', 'b'], 'need': pl.DataFrame({name: ['a', 'b'], 'value': [1.0, 2.0]})}
        with sps.solve(_over(name), sources) as result:
            assert result.objective == pytest.approx(3.0), 'each label meets its need, whatever the dimension is called'
            assert result.dual('meet').height == 2, 'and the row reads back once per label'

    @pytest.mark.parametrize('verb', ['check', 'build', 'solve', 'archive'], ids=str)
    def test_every_verb_refuses_a_case_pair_rather_than_only_the_front_one(self, verb, tmp_path):
        """A rule only `check` enforced is one `solve` walks past."""
        sources = {'t': range(2), 'load': [1.0, 2.0]}
        call = {
            'check': lambda: sps.check(CASE_PAIR),
            'build': lambda: sps.build(CASE_PAIR, sources),
            'solve': lambda: sps.solve(CASE_PAIR, sources),
            'archive': lambda: sps.solve(CASE_PAIR, sources, archive=tmp_path / 'case.zip'),
        }[verb]
        with pytest.raises(sps.errors.SpecsolveError, match='differ only by case'):
            call()
        assert not (tmp_path / 'case.zip').exists(), 'and a refused archive leaves no file behind'


class TestAnEntryWithNoDimensions:
    @pytest.mark.parametrize(
        ('spec', 'read', 'expected'),
        [
            pytest.param(SCALAR_SPEC, _read('primal', 'slack'), [{'value': 10.0}], id='primal'),
            pytest.param(SCALAR_SPEC, _read('dual', 'budget_row'), [{'value': 2.0}], id='dual'),
            pytest.param(SCALAR_SPEC, _read('activity', 'budget_row'), [{'value': 120.0}], id='activity'),
            pytest.param(SCALAR_SPEC, _read('evaluate', 'price'), [{'value': 2.0}], id='an-expression-of-the-dual'),
            pytest.param(SCALAR_SPEC, _read('evaluate', 'slack'), [{'value': 10.0}], id='bare'),
            pytest.param(SCALAR_SPEC, _read('evaluate', '2 * slack'), [{'value': 20.0}], id='arithmetic'),
            pytest.param(
                SCALAR_SPEC,
                _read('evaluate', {'dims': ['f'], 'expression': 'x + slack'}),
                [{'f': 'a', 'value': 10.0}, {'f': 'b', 'value': 40.0}, {'f': 'c', 'value': 110.0}],
                id='broadcast-over-a-dimension',
            ),
            pytest.param(
                SCALAR_SPEC, _read('evaluate', 'sum(x, over=f) - slack'), [{'value': 120.0}], id='the-rows-left-side'
            ),
            pytest.param(SCALAR_SPEC, _read('evaluate', 'twice'), [{'value': 20.0}], id='declared'),
            pytest.param(SCALAR_SPEC, _archived, [{'value': 20.0}], id='archive'),
            pytest.param(SCALAR_SPEC, _swept, [{'value': 20.0}], id='solve_over'),
            pytest.param(_left_absent(0), _read('evaluate', '2 * slack'), [{'value': 0.0}], id='absent-missing-zero'),
            pytest.param(_left_absent('absent'), _read('evaluate', '2 * slack'), [], id='absent-under-missing-absent'),
        ],
    )
    def test_an_entry_with_no_dimensions_reads_back_at_its_one_coordinate(self, spec, read, expected, tmp_path):
        """A product over no dimensions has one coordinate, so each reader returns one row; polars 2.0 gave none (#1858)."""
        assert read(spec, SCALAR_SOURCES, tmp_path).to_dicts() == expected, (
            'the solved value, zero where the variable is neutral, and no row where it is absent'
        )


class TestAResultAndItsBridges:
    """A result is tables until it is closed, and pandas and xarray are bridges out of it."""

    def test_a_result_is_tables_and_pandas_and_xarray_are_bridges_out_of_it(self, dispatch_result, dispatch_yaml):
        """`to_pandas`, `to_dataarray` and `to_dataset` take `kind=`, one per call, `primal` by default."""
        assert dispatch_result.is_ok
        assert np.isfinite(dispatch_result.objective)
        table = dispatch_result.primal('p')
        assert isinstance(table, pl.DataFrame)
        assert table.columns == ['generator', 'snapshot', 'value'], 'the dimensions sorted by name, then the value'
        balance = table.group_by('snapshot').agg(pl.col('value').sum()).sort('snapshot')
        assert np.allclose(balance['value'], _dispatch_load()), 'the generators meet the load at every snapshot'

        pandas = pytest.importorskip('pandas')
        tidy = dispatch_result.to_pandas('p')
        assert isinstance(tidy, pandas.DataFrame)
        assert list(tidy.columns) == table.columns
        assert len(tidy) == table.height
        assert table['value'].sum() == pytest.approx(tidy['value'].sum())
        constraint = next(iter(sps.check(dispatch_yaml).constraints))
        assert dispatch_result.to_pandas(constraint, 'dual')['value'].tolist() == (
            dispatch_result.dual(constraint)['value'].to_list()
        )
        with pytest.raises(sps.errors.SpecsolveError, match='primal, dual, expression'):
            dispatch_result.to_pandas('p', 'objective')

        pytest.importorskip('xarray')
        array = dispatch_result.to_dataarray('p')
        assert array.name == 'p', "named for the variable, not 'value' — the tidy column it came from"
        assert sorted(array.dims) == ['generator', 'snapshot'], 'the labelled form keeps each dimension'
        assert array.sizes['generator'] == 3
        wind_0 = tidy.query("generator == 'wind' and snapshot == 0")['value'].iloc[0]
        assert float(array.sel(generator='wind', snapshot=0)) == pytest.approx(wind_0), 'the tidy form, indexed'
        assert dispatch_result.to_dataarray(constraint, 'dual').name == constraint
        ds = dispatch_result.to_dataset('p')
        assert list(ds.data_vars) == ['p'], 'the variables named, and no other'
        first = tidy.iloc[0]
        assert float(ds['p'].sel(snapshot=first['snapshot'], generator=first['generator'])) == pytest.approx(
            first['value']
        )
        assert set(dispatch_result.to_dataset(kind='dual').data_vars) == set(sps.check(dispatch_yaml).constraints), (
            'all of one kind by default, as to_dataset() is all of the variables'
        )

    def test_a_dataset_holds_every_variable_or_expression_by_default_each_over_its_own_dims(self):
        pytest.importorskip('xarray')
        with sps.solve(TWO_VARIABLE_SPEC, TWO_VARIABLE_SOURCES) as result:
            variables = result.to_dataset()
            subset = result.to_dataset('shed')
            expressions = result.to_dataset(kind='expression')
            named = result.to_dataset('total', kind='expression')
        assert set(variables.data_vars) == {'p', 'shed'}, 'every variable, none named'
        assert sorted(variables['p'].dims) == ['generator', 'snapshot'], 'each variable keeps its own dimensions'
        assert list(variables['shed'].dims) == ['snapshot'], 'each variable keeps its own dimensions'
        assert set(subset.data_vars) == {'shed'}, 'named ones only'
        assert set(expressions.data_vars) == {'shed_twice', 'total'}, 'every declared expression, none named'
        assert list(expressions['total'].dims) == ['snapshot'], 'each over its own dimensions'
        assert set(named.data_vars) == {'total'}, 'named ones only'

    @pytest.mark.parametrize(
        ('absent', 'bridge'),
        [
            pytest.param('pandas', 'to_pandas', id='to_pandas-without-pandas'),
            pytest.param('xarray', 'to_dataarray', id='to_dataarray-without-xarray'),
            pytest.param('xarray', 'to_dataset', id='to_dataset-without-xarray'),
        ],
    )
    def test_a_bridge_out_names_the_package_to_install(self, dispatch_result, absent, bridge):
        """A bridge out of a bare install names the package to add: pandas first, where an install has neither."""
        named = absent if importlib.util.find_spec('pandas') is not None else 'pandas'
        with (
            mock.patch.dict(sys.modules, {absent: None}),
            pytest.raises(ModuleNotFoundError, match=f'pip install {named}'),
        ):
            getattr(dispatch_result, bridge)('p')

    @pytest.mark.parametrize(
        'read',
        [
            pytest.param(lambda result: result.primal('p'), id='primal'),
            pytest.param(lambda result: result.dual('power_balance'), id='dual'),
            pytest.param(lambda result: result.evaluate('sum(p, over=generator)'), id='evaluate'),
            pytest.param(lambda result: result.dual_ray('power_balance'), id='dual-ray'),
            pytest.param(lambda result: result.activity('power_balance'), id='activity'),
            pytest.param(lambda result: result.slack('power_balance'), id='slack'),
            pytest.param(lambda result: result.reduced_cost('p'), id='reduced-cost'),
            pytest.param(lambda result: result.variable_basis('p'), id='variable-basis'),
            pytest.param(lambda result: result.constraint_basis('power_balance'), id='constraint-basis'),
        ],
    )
    def test_a_closed_result_says_it_was_closed_and_what_was_read_before_stays_valid(
        self, dispatch_yaml, dispatch_table_inputs, read
    ):
        """Every reader says so before it says anything else; a table read before the close is its own data."""
        result = sps.solve(dispatch_yaml, dispatch_table_inputs, outputs=set(OUTPUTS))
        table, objective = result.primal('p'), result.objective
        assert result.primal('p').height == table.height > 0, 'still readable, with no close in sight'
        result.close()
        assert table.height > 0, 'a table read before the close is its own data'
        assert result.objective == objective, 'and the outcome needs no model to report'
        with pytest.raises(sps.errors.SpecsolveError, match='this result was closed'):
            read(result)
