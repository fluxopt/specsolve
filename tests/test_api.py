"""Native API: YAML → streaming engine → solver, with linopy never imported, which a subprocess asserts.

This module is pandas-free, and what a model or a source is refused for at load is in ``frozen/api.yaml``.
"""

from __future__ import annotations

import hashlib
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
from specsolve._answer import OUTPUTS
from specsolve._sinks import WRITERS
from tests.conftest import (
    DISPATCH_COST,
    DISPATCH_GENERATORS,
    DISPATCH_P_MAX,
    _dispatch_load,
    scaled_dispatch,
    solve_written_file,
)

#: ``examples/dispatch.yaml``'s numbers as plain Python rather than tables.
_PLAIN = {
    'dict': {
        'p_max': dict(zip(DISPATCH_GENERATORS, DISPATCH_P_MAX, strict=True)),
        'cost': dict(zip(DISPATCH_GENERATORS, DISPATCH_COST, strict=True)),
        'load': dict(enumerate(_dispatch_load())),
    },
    'sequence': {
        'p_max': list(DISPATCH_P_MAX),
        'cost': list(DISPATCH_COST),
        'load': _dispatch_load(),
    },
}


#: One parameter over two dimensions — what a dict and a sequence cannot cover.
_TWO_DIMS = {
    'dimensions': {'g': {'dtype': 'str'}, 't': {'dtype': 'int', 'ordered': True}},
    'parameters': {'cap': {'dims': ['g', 't']}},
    'variables': {'x': {'dims': ['g', 't'], 'bounds': {'lower': 0, 'upper': 'cap'}}},
    'objective': {'sense': 'maximize', 'expression': 'sum(x)'},
}


def _labelled(dtype: str) -> dict:
    """A model over one dimension `d` of *dtype*, whose one parameter `p` is over it."""
    return {
        'dimensions': {'d': {'dtype': dtype}},
        'parameters': {'p': {'dims': ['d']}},
        'variables': {'x': {'dims': ['d'], 'bounds': {'lower': 0}}},
        'constraints': {'c': {'dims': ['d'], 'expression': 'x >= p'}},
        'objective': {'sense': 'minimize', 'expression': 'sum(x)'},
    }


#: Labels a read would give another meaning, each with the model they are given to and the refusal.
_MISREAD_LABELS = [
    pytest.param(
        'str',
        lambda pd: pd.DataFrame({'d': pd.Series([1, 'a'], dtype=object)}),
        'more than one type',
        id='a-pandas-object-column-of-two-types',
    ),
    pytest.param(
        'int', lambda pd: np.array([1, 'a'], dtype=object), 'more than one type', id='a-numpy-object-array-of-two-types'
    ),
    pytest.param('float', lambda pd: np.array([1.0, np.nan]), 'hold a null', id='nan-in-a-numpy-array'),
    pytest.param('float', lambda pd: pd.DataFrame({'d': [1.0, np.nan]}), 'hold a null', id='nan-in-a-pandas-column'),
    pytest.param(
        'int',
        lambda pd: pd.DataFrame({'d': pd.array([1, None], dtype='Int64')}),
        'hold a null',
        id='a-gap-in-a-pandas-nullable-integer',
    ),
    pytest.param('int', lambda pd: pd.Index([1, None], dtype='Int64'), 'hold a null', id='a-gap-in-a-pandas-index'),
    pytest.param(
        'str',
        lambda pd: pd.DataFrame({'d': pd.array(['a', None], dtype='string')}),
        'hold a null',
        id='a-gap-in-a-pandas-string-column',
    ),
    pytest.param(
        'str', lambda pd: pd.Series(['a', 'b']), 'a pandas Series, which holds labels twice over', id='a-pandas-series'
    ),
    pytest.param('str', lambda pd: {'a': 1, 'b': 2}, 'are a dict, whose keys would be the labels', id='a-dict'),
    pytest.param(
        'datetime',
        lambda pd: pd.DataFrame({'d': pd.period_range('2030-01', periods=2, freq='M')}),
        'holds Period values',
        id='a-pandas-period',
    ),
    pytest.param('int', lambda pd: np.array([[1, 2]]), 'a numpy array of shape', id='a-two-dimensional-array'),
]

#: Labels in each shape a caller holds them in, read to the same labels as the list of them.
_LABEL_SHAPES = [
    pytest.param('int', lambda pd: np.array([3, 1], dtype='int32'), id='a-numpy-int32-array'),
    pytest.param('str', lambda pd: np.array(['b', 'a']), id='a-numpy-string-array'),
    pytest.param('str', lambda pd: pl.Series(['b', 'a']), id='an-unnamed-polars-series'),
    pytest.param('str', lambda pd: pd.Index(['b', 'a']), id='a-pandas-index'),
    pytest.param(
        'int', lambda pd: pd.DataFrame({'d': pd.array([3, 1], dtype='Int64')}), id='a-pandas-nullable-integer'
    ),
    pytest.param('str', lambda pd: pd.DataFrame({'d': pd.Categorical(['b', 'a'])}), id='a-pandas-categorical'),
    pytest.param('int', lambda pd: iter([3, 1]), id='an-iterator'),
]


#: A model whose variables `p` and `P` differ only by case.
CASE_PAIR = {
    'dimensions': {'t': {'dtype': 'int', 'ordered': True}},
    'parameters': {'load': {'dims': ['t']}},
    'variables': {name: {'dims': ['t'], 'bounds': {'lower': 0, 'upper': 10}} for name in ('p', 'P')},
    'constraints': {'meet': {'dims': ['t'], 'expression': 'p >= load'}},
    'expressions': {'spend': '2 * p'},
    'objective': {'sense': 'minimize', 'expression': 'sum(p)'},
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


class TestTheVerbs:
    """What `solve`, `build` and `write` take, and that none of them needs linopy."""

    def test_solve(self, dispatch_result, dispatch_table_inputs):
        sources = dispatch_table_inputs
        assert dispatch_result.is_ok
        assert np.isfinite(dispatch_result.objective)
        balance = dispatch_result.primal('p').group_by('snapshot').agg(pl.col('value').sum()).sort('snapshot')
        assert np.allclose(balance['value'], sources['load']['value'])

    def test_a_name_the_result_does_not_hold_is_a_specsolve_error(self, dispatch_result):
        """One type for every unknown name, as a sweep raises, and its message printed as written (#2388)."""
        with pytest.raises(sps.errors.SpecsolveError) as raised:
            dispatch_result.primal('nope')
        assert not isinstance(raised.value, KeyError), 'not a KeyError, whose str quotes the message'
        assert str(raised.value).startswith("unknown variable 'nope'"), 'the message as written, unquoted'

    def test_build_context_manager_and_write(self, dispatch_yaml, dispatch_table_inputs, tmp_path):
        sources = dispatch_table_inputs
        with sps.build(dispatch_yaml, sources) as model:
            result = model.solve()
            assert result.is_ok
            objective_direct = result.objective

        lp = sps.write(dispatch_yaml, sources, tmp_path / 'm.lp')
        assert solve_written_file(lp) == pytest.approx(objective_direct, rel=1e-9)

    def test_write_suffix_dispatch(self, dispatch_yaml, dispatch_table_inputs, tmp_path):
        sources = dispatch_table_inputs
        out = sps.write(dispatch_yaml, sources, tmp_path / 'm.lp')
        assert out.stat().st_size > 0
        with pytest.raises(ValueError, match='unknown output format'):
            sps.write(dispatch_yaml, sources, tmp_path / 'm.nc')

    def test_both_writes_take_a_path_and_return_it(self, dispatch_yaml, dispatch_table_inputs, tmp_path):
        """`sps.write` and `Model.write` take *path* by one name and hand back the path written (#2387)."""
        written = sps.write(dispatch_yaml, dispatch_table_inputs, path=str(tmp_path / 'a.lp'))
        assert written == tmp_path / 'a.lp', 'the module-level write hands back the path, as a Path'
        with sps.build(dispatch_yaml, dispatch_table_inputs) as model:
            again = model.write(path=str(tmp_path / 'b.lp'))
        assert again == tmp_path / 'b.lp', "and so does the model's"
        assert again.read_bytes() == written.read_bytes(), 'one model, one file'

    @pytest.mark.parametrize('suffix', sorted(WRITERS))
    def test_one_model_writes_the_same_bytes_every_time(self, suffix: str, tmp_path) -> None:
        """A model sized well past one morsel is written to the same bytes every time, in every format (#109)."""
        spec, sources = scaled_dispatch(n_generators=20, n_snapshots=200)
        written = set()
        for attempt in range(3):
            path = sps.write(spec, sources, tmp_path / f'{attempt}{suffix}')
            written.add(hashlib.sha256(path.read_bytes()).hexdigest())
        assert len(written) == 1, f'three writes of one model produced different {suffix} bytes'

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

    @pytest.mark.parametrize(
        'form',
        ['path', 'str', 'dict', 'spec'],
    )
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
            assert model.solve(solver_name='highs').objective == pytest.approx(expected, rel=1e-9), 'build takes it'
        with sps.solve(spec, dispatch_table_inputs) as result:
            assert result.objective == pytest.approx(expected, rel=1e-9), 'and so does solve'
        assert sps.write(spec, dispatch_table_inputs, tmp_path / f'{form}.lp').exists(), 'and write'

        one_draw = {**dispatch_table_inputs, 'load': dispatch_table_inputs['load'].with_columns(draw=pl.lit(0))}
        runs = sps.solve_over(spec, one_draw, sps.EachLabel('draw'))
        assert runs.keys == [0], 'a sweep of one slice still runs, whatever the model arrived as'
        assert runs.records['objective'].to_list() == pytest.approx([expected], rel=1e-9), (
            'and the sweep reaches the answer the one-shot verbs do'
        )

    def test_a_list_of_models_is_refused(self, dispatch_yaml):
        """Composition is merging entries, not passing several models."""
        with pytest.raises(sps.errors.LanguageError, match='Merge the entries'):
            sps.check([dispatch_yaml, dispatch_yaml])

    def test_no_operator_registry_on_this_package(self):
        """The operator set is closed, so both lanes accept the same language."""
        assert not hasattr(sps, 'register')


class TestTheShapesASourceArrivesIn:
    """A parquet path, a table and plain Python reach one answer, and a shape that does not fit is refused."""

    def test_a_points_parameter_supplied_as_a_parquet_path_keeps_its_own_curve_length(self, tmp_path):
        from tests.conftest import expanded, port_sources, port_spec

        tables = port_sources('piecewise_ragged')
        paths = {}
        for name, table in tables.items():
            table.write_parquet(tmp_path / f'{name}.parquet')
            paths[name] = str(tmp_path / f'{name}.parquet')

        with (
            sps.solve(expanded(port_spec('piecewise_ragged')), paths) as from_paths,
            sps.solve(expanded(port_spec('piecewise_ragged')), tables) as from_tables,
        ):
            assert from_paths.objective == pytest.approx(from_tables.objective, rel=1e-9), (
                'a curve read from a file is the curve read from a table'
            )

    def test_parquet_path_sources(self, dispatch_yaml, dispatch_table_inputs, tmp_path):
        sources = dispatch_table_inputs
        paths = {}
        for name, table in sources.items():
            p = tmp_path / f'{name}.parquet'
            table.write_parquet(p)
            paths[name] = str(p)

        with sps.solve(dispatch_yaml, paths) as result:
            assert result.is_ok
            objective = result.objective

        with sps.solve(dispatch_yaml, sources) as ref:
            assert objective == pytest.approx(ref.objective, rel=1e-9)

    @pytest.mark.parametrize('shape', sorted(_PLAIN), ids=sorted(_PLAIN))
    def test_plain_python_sources_reach_the_same_answer_as_tables(self, dispatch_yaml, dispatch_table_inputs, shape):
        """A dict carries its own labels, and a sequence is positional against the dimension's labels."""
        tables = dispatch_table_inputs
        with sps.solve(dispatch_yaml, tables) as from_tables:
            expected = from_tables.objective

        labels = {'snapshot': tables['snapshot'], 'generator': tables['generator']}
        with sps.solve(dispatch_yaml, _PLAIN[shape] | labels) as plain:
            assert plain.objective == pytest.approx(expected, rel=1e-9)

    def test_one_number_stands_for_every_coordinate(self, dispatch_yaml, dispatch_table_inputs):
        """A scalar covers the dimensions the parameter declares, not just a 0-D one."""
        tables = dispatch_table_inputs
        flat = {**tables, 'cost': 7.0}
        spelled = {**tables, 'cost': pl.DataFrame({'generator': list(DISPATCH_GENERATORS), 'value': [7.0] * 3})}

        with (
            sps.solve(dispatch_yaml, flat) as broadcast,
            sps.solve(dispatch_yaml, spelled) as written,
        ):
            assert broadcast.objective == pytest.approx(written.objective, rel=1e-9)

    def test_a_plain_python_source_that_does_not_fit_is_refused(self, dispatch_yaml, dispatch_table_inputs):
        """Nothing table-shaped at all; a sequence of the wrong length and a number for labels are frozen cases."""
        with pytest.raises(sps.errors.DataError, match='cannot adapt'):
            sps.build(dispatch_yaml, {**dispatch_table_inputs, 'p_max': object()}).close()

    @pytest.mark.parametrize(
        ('source', 'match'),
        [
            pytest.param({('wind', 0): 1.0}, 'a dict maps one label to one value', id='a-dict'),
            pytest.param([1.0, 2.0, 3.0, 4.0], 'a sequence runs along one dimension', id='a-sequence'),
        ],
    )
    def test_a_flat_shape_cannot_cover_two_dimensions(self, source, match):
        """Both carry one axis, and the rewrite is the table that carries both."""
        with pytest.raises(sps.errors.DataError, match=match):
            sps.build(_TWO_DIMS, {'cap': source}).close()

    def test_a_one_level_series_cannot_cover_two_dimensions(self):
        """A pandas Series is a sequence with its index along: one axis, declined the same way."""
        pandas = pytest.importorskip('pandas')
        series = pandas.Series([1.0, 2.0], index=pandas.Index(['wind', 'gas'], name='g'))
        with pytest.raises(sps.errors.DataError, match='a sequence runs along one dimension'):
            sps.build(_TWO_DIMS, {'cap': series}).close()

    @pytest.mark.parametrize(('dtype', 'labels', 'match'), _MISREAD_LABELS)
    def test_labels_a_read_would_give_another_meaning_are_refused_as_they_arrive(self, dtype, labels, match):
        """Two types in one column, a gap written as NaN or NA, or a shape with labels in two places is refused rather than guessed."""
        pd = pytest.importorskip('pandas')
        with pytest.raises(sps.errors.DataError, match=match):
            sps.build(_labelled(dtype), {'d': labels(pd), 'p': 1.0}).close()

    @pytest.mark.parametrize(('dtype', 'labels'), _LABEL_SHAPES)
    def test_labels_read_the_same_in_every_shape_a_caller_holds_them_in(self, dtype, labels):
        """numpy, pandas and polars sequences are read by one rule, to the labels the plain list gives."""
        pd = pytest.importorskip('pandas')
        given = labels(pd)
        listed = [3, 1] if dtype == 'int' else ['b', 'a']
        assert sps.tidy(_labelled(dtype), {'d': given, 'p': 1.0})['d'].equals(
            sps.tidy(_labelled(dtype), {'d': listed, 'p': 1.0})['d']
        ), 'the same labels, in the order they arrived'

    def test_values_of_two_types_in_a_list_are_refused_by_name(self):
        """A list read strictly is refused with the types it mixes, where polars raised a TypeError."""
        with pytest.raises(
            sps.errors.DataError, match=r"^parameter 'p' holds values of more than one type \(float, int\)"
        ):
            sps.build(_labelled('str'), {'d': ['a', 'b'], 'p': [1, 2.5]}).close()

    def test_a_relation_given_as_a_sequence_is_refused_before_any_source_is_read(self):
        """Only a table carries a mapping's columns, which its kind alone says."""
        spec = {
            'dimensions': {'g': {'dtype': 'str'}, 'bus': {'dtype': 'str'}},
            'mappings': {'g': {'bus': {'dim': 'bus'}}},
            'variables': {'x': {'dims': ['g'], 'bounds': {'lower': 0, 'upper': 1}}},
            'objective': {'sense': 'maximize', 'expression': 'sum(x)'},
        }
        with pytest.raises(sps.errors.DataError, match=r"^mapping 'g.bus': cannot adapt list to a table"):
            sps.build(spec, {'g': ['a'], 'bus': ['n'], 'g.bus': ['n']}).close()

    def test_a_parquet_source_is_read_at_the_build_so_a_file_rewritten_afterwards_does_not_reach_the_model(
        self, dispatch_yaml, dispatch_table_inputs, tmp_path
    ) -> None:
        path = tmp_path / 'cost.parquet'
        dispatch_table_inputs['cost'].write_parquet(path)
        with sps.build(dispatch_yaml, dispatch_table_inputs | {'cost': str(path)}) as model:
            dispatch_table_inputs['cost'].with_columns(pl.col('value') * 10).write_parquet(path)
            with model.solve() as after, sps.solve(dispatch_yaml, dispatch_table_inputs) as before:
                assert after.objective == pytest.approx(before.objective, rel=1e-9), (
                    'the solve read the file as it was at the build'
                )
                assert after.evaluate('sum(p * cost)')['value'].sum() == pytest.approx(
                    before.evaluate('sum(p * cost)')['value'].sum(), rel=1e-9
                ), 'and so does an expression read after the solve'


SCALAR_SPEC = {
    'dimensions': {'f': {'dtype': 'str'}},
    'parameters': {'cost': {'dims': ['f']}, 'budget': {'dims': []}},
    'variables': {
        'x': {'dims': ['f'], 'bounds': {'lower': 0, 'upper': 100}},
        'slack': {'dims': [], 'bounds': {'lower': 0, 'upper': 10}},
    },
    'constraints': {'budget_row': {'dims': [], 'expression': 'sum(x, over=f) - slack <= budget'}},
    'expressions': {'price': {'dims': [], 'expression': 'dual(budget_row)'}},
    'objective': {'sense': 'maximize', 'expression': 'sum(x * cost)'},
}


SCALAR_SOURCES = {'f': ['a', 'b', 'c'], 'cost': {'a': 1.0, 'b': 2.0, 'c': 3.0}, 'budget': 120.0}


def _left_absent(missing: str) -> dict:
    """[`SCALAR_SPEC`][] with ``slack`` left absent under *missing*."""
    slack = {**SCALAR_SPEC['variables']['slack'], 'where': 'budget > 999', 'missing': missing}
    return {**SCALAR_SPEC, 'variables': {**SCALAR_SPEC['variables'], 'slack': slack}}


def _archived(spec, sources, tmp_path):
    sps.solve(spec, sources, archive=tmp_path / 'case')
    with sps.read_archive(tmp_path / 'case') as loaded:
        return loaded.evaluate('twice')


def _swept(spec, sources, tmp_path):
    cost = pl.DataFrame(
        {'draw': [0] * len(sources['cost']), 'f': list(sources['cost']), 'value': sources['cost'].values()}
    )
    return sps.solve_over(spec, {**sources, 'cost': cost}, sps.EachLabel('draw')).evaluate('twice').drop('draw')


def _evaluated(expression):
    def read(spec, sources, tmp_path):
        with sps.solve(spec, sources) as result:
            return result.evaluate(expression)

    return read


class TestCheckAndTheErrorTree:
    """What is wrong with a model or a call is said before data is read, in one tree of errors."""

    def test_check_and_the_spec_program_need_no_data(self, dispatch_yaml):
        for program in (sps.check(dispatch_yaml), to_spec(dispatch_yaml).program):
            assert program.variables['p'].dims == ('generator', 'snapshot'), 'the dimensions sorted by name'
            assert program.parameters['load'].dims == ('snapshot',)

    def test_error_hierarchy_is_one_catchable_tree(self):
        """One ``except`` covers the package, and the model/run split is real."""
        for cls in (sps.errors.LanguageError, sps.errors.DataError):
            assert issubclass(cls, sps.errors.SpecsolveError)
        for cls in (sps.errors.SchemaError, sps.errors.DimensionError):
            assert issubclass(cls, sps.errors.LanguageError)
        assert not issubclass(sps.errors.DataError, sps.errors.LanguageError)
        assert issubclass(sps.errors.SpecsolveError, ValueError)

    def test_an_unknown_solver_is_refused_with_the_alternatives(self, dispatch_yaml, dispatch_table_inputs):
        """The set of solvers is closed, and a name outside it never falls back to the default."""
        from specsolve._sinks import SOLVERS

        sources = dispatch_table_inputs
        with pytest.raises(sps.errors.SpecsolveError, match='unknown solver'):
            sps.solve(dispatch_yaml, sources, solver_name='cplex')
        assert set(SOLVERS) == {'highs', 'gurobi', 'xpress'}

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


class TestTheNamesAModelMayNotTake:
    """A name that differs from another only by case, or that the build reserves, is refused at load."""

    @pytest.mark.parametrize('name', ['value', 'Value', 'VALUE'], ids=str)
    def test_a_dimension_named_value_is_refused_at_load(self, name):
        """A table holds a dimension's labels beside a column named `value`, which query engines read without case."""
        with pytest.raises(sps.errors.SpecsolveError, match=rf"^dimension '{name}' has the name of the column 'value'"):
            sps.check(_over(name))

    @pytest.mark.parametrize(
        'name', ['row', 'col', 'col_index', 'coeff', 'cval', 'constant', 'val', 'ord', 'label'], ids=str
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


TWO_VARIABLE_SPEC = {
    'dimensions': {'snapshot': {'dtype': 'int', 'ordered': True}, 'generator': {'dtype': 'str'}},
    'parameters': {'p_max': {'dims': ['generator']}, 'load': {'dims': ['snapshot']}},
    'variables': {
        'p': {'dims': ['snapshot', 'generator'], 'bounds': {'lower': 0, 'upper': 'p_max'}},
        'shed': {'dims': ['snapshot'], 'bounds': {'lower': 0}},
    },
    'constraints': {
        'balance': {
            'dims': ['snapshot'],
            'expression': 'sum(p, over=generator) + shed == load',
        }
    },
    'objective': {'sense': 'minimize', 'expression': 'sum(shed)'},
}

TWO_VARIABLE_SOURCES = {
    'p_max': pl.DataFrame({'generator': ['wind', 'gas'], 'value': [100.0, 200.0]}),
    'load': pl.DataFrame({'snapshot': list(range(4)), 'value': [90.0] * 4}),
    'snapshot': range(4),
    'generator': ['wind', 'gas'],
}


class TestAnEntryWithNoDimensions:
    @pytest.mark.parametrize(
        ('read', 'expected'),
        [
            pytest.param(lambda r: r.primal('slack'), 10.0, id='primal'),
            pytest.param(lambda r: r.dual('budget_row'), 2.0, id='dual'),
            pytest.param(lambda r: r.activity('budget_row'), 120.0, id='activity'),
            pytest.param(lambda r: r.evaluate('price'), 2.0, id='an-expression-reading-the-dual'),
        ],
    )
    def test_an_entry_with_no_dimensions_reads_back_its_one_value(self, read, expected):
        """A product over no dimensions has one coordinate, so each reader returns one row; polars 2.0 gave none."""
        with sps.solve(SCALAR_SPEC, SCALAR_SOURCES, outputs={'activity'}) as result:
            assert read(result).to_dicts() == [{'value': expected}], 'one row, holding the solver value'

    @pytest.mark.parametrize(
        ('spec', 'read', 'expected'),
        [
            pytest.param(SCALAR_SPEC, _evaluated('slack'), [{'value': 10.0}], id='bare'),
            pytest.param(SCALAR_SPEC, _evaluated('2 * slack'), [{'value': 20.0}], id='arithmetic'),
            pytest.param(
                SCALAR_SPEC,
                _evaluated({'dims': ['f'], 'expression': 'x + slack'}),
                [{'f': 'a', 'value': 10.0}, {'f': 'b', 'value': 40.0}, {'f': 'c', 'value': 110.0}],
                id='broadcast-over-a-dimension',
            ),
            pytest.param(
                SCALAR_SPEC, _evaluated('sum(x, over=f) - slack'), [{'value': 120.0}], id='the-rows-left-side'
            ),
            pytest.param(SCALAR_SPEC, _evaluated('twice'), [{'value': 20.0}], id='declared'),
            pytest.param(SCALAR_SPEC, _archived, [{'value': 20.0}], id='archive'),
            pytest.param(SCALAR_SPEC, _swept, [{'value': 20.0}], id='solve_over'),
            pytest.param(_left_absent(0), _evaluated('2 * slack'), [{'value': 0.0}], id='absent-under-missing-zero'),
            pytest.param(_left_absent('absent'), _evaluated('2 * slack'), [], id='absent-under-missing-absent'),
        ],
    )
    def test_an_expression_reads_a_variable_with_no_dimensions_at_its_one_coordinate(
        self, spec, read, expected, tmp_path
    ):
        """A scalar variable reads through an expression as a dimensioned one does at one coordinate (#1858)."""
        spec = {**spec, 'expressions': {'twice': {'dims': [], 'expression': '2 * slack'}}}
        assert read(spec, SCALAR_SOURCES, tmp_path).to_dicts() == expected, (
            'the solved value, zero where the variable is neutral, and no row where it is absent'
        )


class TestAResultAndItsBridges:
    """A result is tables until it is closed, and pandas and xarray are bridges out of it."""

    def test_a_result_stays_readable_until_it_is_closed(self, dispatch_yaml, dispatch_table_inputs):
        sources = dispatch_table_inputs
        result = sps.solve(dispatch_yaml, sources)
        height = result.primal('p').height
        assert height > 0
        assert result.primal('p').height == height, 'still readable, with no close in sight'

        result.close()
        with pytest.raises(sps.errors.SpecsolveError, match='this result was closed'):
            result.primal('p')

    def test_primal_is_a_table_and_to_pandas_is_the_bridge(self, dispatch_result):
        table = dispatch_result.primal('p')
        assert isinstance(table, pl.DataFrame)
        assert table.columns == ['generator', 'snapshot', 'value'], 'the dimensions sorted by name, then the value'

        pandas = pytest.importorskip('pandas')
        converted = dispatch_result.to_pandas('p')
        assert isinstance(converted, pandas.DataFrame)
        assert list(converted.columns) == table.columns
        assert len(converted) == table.height
        assert table['value'].sum() == pytest.approx(converted['value'].sum())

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

    def test_solution_to_dataarray(self, dispatch_result):
        """`to_dataarray` is the bridge to labelled array math."""
        pytest.importorskip('xarray')
        arr = dispatch_result.to_dataarray('p')
        tidy = dispatch_result.to_pandas('p')

        assert arr.name == 'p', "named for the variable, not 'value' — the tidy column it came from"
        assert sorted(arr.dims) == ['generator', 'snapshot']
        assert arr.sizes['generator'] == 3
        wind_0 = tidy.query("generator == 'wind' and snapshot == 0")['value'].iloc[0]
        assert float(arr.sel(generator='wind', snapshot=0)) == pytest.approx(wind_0), (
            'the labelled form is the tidy form, indexed'
        )

    def test_solution_to_dataset(self, dispatch_result):
        """Several variables at once, each keeping its own dimensions."""
        pytest.importorskip('xarray')
        ds = dispatch_result.to_dataset('p')
        tidy = dispatch_result.to_pandas('p')

        assert list(ds.data_vars) == ['p']
        assert sorted(ds['p'].dims) == ['generator', 'snapshot']
        first = tidy.iloc[0]
        assert float(ds['p'].sel(snapshot=first['snapshot'], generator=first['generator'])) == pytest.approx(
            first['value']
        )

    def test_every_bridge_takes_a_kind(self, dispatch_result, dispatch_yaml):
        """`to_pandas`, `to_dataarray` and `to_dataset` take `kind=`, one per call, `primal` by default."""
        pytest.importorskip('xarray')
        constraint = next(iter(sps.check(dispatch_yaml).constraints))
        tidy = dispatch_result.to_pandas(constraint, 'dual')
        assert tidy['value'].tolist() == dispatch_result.dual(constraint)['value'].to_list()
        array = dispatch_result.to_dataarray(constraint, 'dual')
        assert array.name == constraint
        assert set(dispatch_result.to_dataset(kind='dual').data_vars) == set(sps.check(dispatch_yaml).constraints), (
            'all of one kind by default, as to_dataset() is all of the variables'
        )
        with pytest.raises(sps.errors.SpecsolveError, match='primal, dual, expression'):
            dispatch_result.to_pandas('p', 'objective')

    def test_a_dataset_of_expressions_holds_every_one_this_data_evaluates(self):
        pytest.importorskip('xarray')
        spec = {**TWO_VARIABLE_SPEC, 'expressions': {'shed_twice': '2 * shed', 'total': 'sum(p, over=generator)'}}
        with sps.solve(spec, TWO_VARIABLE_SOURCES) as result:
            ds = result.to_dataset(kind='expression')
            assert set(ds.data_vars) == {'shed_twice', 'total'}, 'every declared expression, none named'
            assert list(ds['total'].dims) == ['snapshot'], 'each over its own dimensions'
            assert set(result.to_dataset('total', kind='expression').data_vars) == {'total'}, 'named ones only'

    def test_to_dataset_defaults_to_every_variable(self):
        pytest.importorskip('xarray')
        with sps.solve(TWO_VARIABLE_SPEC, TWO_VARIABLE_SOURCES) as result:
            ds = result.to_dataset()
            subset = result.to_dataset('shed')

        assert set(ds.data_vars) == {'p', 'shed'}
        assert sorted(ds['p'].dims) == ['generator', 'snapshot']
        assert list(ds['shed'].dims) == ['snapshot'], 'each variable keeps its own dimensions'
        assert set(subset.data_vars) == {'shed'}

    def test_what_was_read_before_a_close_stays_valid(self, dispatch_yaml, dispatch_table_inputs):
        sol = sps.solve(dispatch_yaml, dispatch_table_inputs)
        table = sol.primal('p')
        objective = sol.objective
        sol.close()

        assert table.height > 0, 'a table read before the close is its own data'
        assert sol.objective == objective, 'and the outcome needs no model to report'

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
    def test_a_closed_result_says_it_was_closed(self, dispatch_yaml, dispatch_table_inputs, read):
        """Every reader says so before it says anything else, whichever table it would have read."""
        result = sps.solve(dispatch_yaml, dispatch_table_inputs, outputs=set(OUTPUTS))
        result.close()
        with pytest.raises(sps.errors.SpecsolveError, match='this result was closed'):
            read(result)


class TestTidy:
    def test_tidy_returns_one_table_per_declared_name_in_its_canonical_columns(
        self, dispatch_yaml, dispatch_table_inputs
    ):
        """A dimension is its labels in position order, a parameter its dimensions and `value` (#2383)."""
        generators = ['gas', 'wind', 'solar']
        sources = {
            **dispatch_table_inputs,
            'generator': pl.DataFrame({'generator': generators, 'colour': ['a', 'b', 'c']}),
            'p_max': dict(zip(generators, DISPATCH_P_MAX, strict=True)),
            'cost': pl.DataFrame({'generator': generators, 'value': DISPATCH_COST, 'note': ['x', 'y', 'z']}),
        }
        tables = sps.tidy(dispatch_yaml, sources)

        assert sorted(tables) == ['cost', 'generator', 'load', 'p_max', 'snapshot'], 'one table per declared name'
        assert tables['generator'].columns == ['generator'], (
            'the extra column is gone, and no position stands beside it'
        )
        assert tables['generator']['generator'].to_list() == generators, 'the labels keep the order they arrived in'
        assert tables['cost'].columns == ['generator', 'value'], 'a parameter is its dimensions and value, nothing else'
        assert tables['p_max'].columns == ['generator', 'value'], 'a plain-Python shape comes back as the same table'

    def test_what_tidy_returns_solves_as_the_sources_did(self, dispatch_yaml, dispatch_table_inputs):
        """The tidy tables are sources too, so an archive of them asks the same question."""
        with (
            sps.solve(dispatch_yaml, dispatch_table_inputs) as direct,
            sps.solve(dispatch_yaml, sps.tidy(dispatch_yaml, dispatch_table_inputs)) as tidied,
        ):
            assert tidied.objective == pytest.approx(direct.objective, rel=1e-9), 'the tidy tables build the same model'
