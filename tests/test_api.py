"""Native API: YAML → streaming engine → solver, and what a model or a source is refused for at load."""

from __future__ import annotations

import importlib.util
import subprocess
import sys
import textwrap
from typing import TYPE_CHECKING
from unittest import mock

import numpy as np
import polars as pl
import pytest
from mathspec import override, rename, to_spec
from mathspec.spec import Spec

import specsolve as sps
from specsolve._answer import OUTPUTS
from specsolve._sinks import SOLVERS
from tests.helpers import named_spec, patched_file
from tests.models import (
    DISPATCH_COST,
    DISPATCH_GENERATORS,
    DISPATCH_P_MAX,
    DISPATCH_SPEC,
    DISPATCH_YAML,
    LP,
    SCALAR_ROW,
    dispatch_load,
    dispatch_table_inputs,
)

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

#: ``examples/dispatch.yaml``'s numbers as plain Python rather than tables.
_PLAIN = {
    'dict': {
        'p_max': dict(zip(DISPATCH_GENERATORS, DISPATCH_P_MAX, strict=True)),
        'cost': dict(zip(DISPATCH_GENERATORS, DISPATCH_COST, strict=True)),
        'load': dict(enumerate(dispatch_load())),
    },
    'sequence': {
        'p_max': list(DISPATCH_P_MAX),
        'cost': list(DISPATCH_COST),
        'load': dispatch_load(),
    },
}

#: One parameter over two dimensions — what a dict and a sequence cannot cover.
TWO_DIMS = named_spec(
    'over_g_t', {'parameters': {'cap': {'dims': ['g', 't']}}, 'variables': {'x': {'bounds': {'upper': 'cap'}}}}
)


#: A model over one dimension `d`, whose one parameter `p` is over it, by the dtype of `d`.
_LABELLED = {
    'str': named_spec('api_labels_str'),
    'int': named_spec('api_labels_int'),
    'datetime': named_spec('api_labels_datetime'),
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
    pytest.param('int', lambda pd: np.array([1.0, np.nan]), 'hold a null', id='nan-in-a-numpy-array'),
    pytest.param('int', lambda pd: pd.DataFrame({'d': [1.0, np.nan]}), 'hold a null', id='nan-in-a-pandas-column'),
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

#: A source of the values over ``t`` that reads the caller's array where it lies, by its shape.
_SHARING_AN_ARRAY = [
    pytest.param(lambda values: values, id='a-numpy-array'),
    pytest.param(lambda values: pl.Series(values), id='a-polars-series'),
    pytest.param(lambda values: pl.DataFrame({'t': [0, 1], 'value': values}), id='a-polars-table'),
    pytest.param(
        lambda values: pytest.importorskip('pandas').Series(values, index=[0, 1], copy=False), id='a-pandas-series'
    ),
    pytest.param(
        lambda values: (pa := pytest.importorskip('pyarrow')).table({'t': [0, 1], 'value': pa.array(values)}),
        id='a-pyarrow-table',
    ),
]

#: A model whose variables `p` and `P` differ only by case.
CASE_PAIR = override(LP.spec, [{'variables': {'P': {'dims': ['t'], 'bounds': {'lower': 0, 'upper': 100}}}}])

#: Every kind of name a model declares, each once, for a name that collides with one.
NAMED = named_spec(
    'over_t',
    {
        'parameters': {'load': {'dims': ['t']}},
        'constraints': {'meet': {'dims': ['t'], 'expression': 'x >= load'}},
        'expressions': {'spend': '2 * x'},
    },
)

#: One parameter, read as a bound, whose dimension has no labels of its own.
CAPPED = named_spec(
    'over_g', {'parameters': {'cap': {'dims': ['g']}}, 'variables': {'x': {'bounds': {'upper': 'cap'}}}}
)

#: A window and a shift over ``g``, which a test renames.
WINDOWED = named_spec(
    'over_g_t',
    {
        'parameters': {
            'width': {'dims': ['g'], 'dtype': 'int'},
            'lead': {'dims': ['g'], 'dtype': 'int'},
            'need': {'dims': ['g', 't']},
        },
        'constraints': {
            'window': {'dims': ['g', 't'], 'expression': 'sum_back(x, along=t, window=width) >= need'},
            'moved': {'dims': ['g', 't'], 'expression': 'shift(x, along=t, offset=lead, edge=0) <= 10'},
        },
    },
)

#: A variable that stays inside the reserved-name tests' bounds.
BOUNDED = {'dims': ['t'], 'bounds': {'lower': 0, 'upper': 10}}


SCALAR_SOURCES = {'f': ['a', 'b', 'c'], 'cost': {'a': 1.0, 'b': 2.0, 'c': 3.0}, 'budget': 120.0}

#: [`SCALAR_ROW`][] with an expression that reads the dual of its one row.
PRICED_SCALAR_SPEC = override(SCALAR_ROW, [{'expressions': {'price': {'dims': [], 'expression': 'dual(budget_row)'}}}])


def _renamed(spec: Spec, name: str) -> Spec:
    """*spec* with its dimension ``g`` called *name*."""
    return rename(spec, {'g': name})


def _over(name: str) -> Spec:
    """A model whose one dimension is called *name*."""
    met = {'parameters': {'need': {'dims': ['g']}}, 'constraints': {'meet': {'dims': ['g'], 'expression': 'x >= need'}}}
    return _renamed(named_spec('over_g', met), name)


def _left_absent(missing: str) -> Spec:
    """[`SCALAR_ROW`][] with ``slack`` left absent under *missing*."""
    return override(SCALAR_ROW, [{'variables': {'slack': {'where': 'budget > 999', 'missing': missing}}}])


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


def _walked(extra: dict, mappings: dict, expression: str) -> Spec:
    """A model whose one constraint joins through *mappings*, with both ends named and *extra* dimensions declared."""
    return named_spec(
        'over_g_t',
        {
            'dimensions': {'bus': {'dtype': 'str'}} | extra,
            'mappings': mappings,
            'parameters': {'load': {'dims': ['bus']}},
            'constraints': {'bal': {'dims': ['bus', 't'], 'expression': expression}},
        },
    )


def _read(reader: str, name: object):
    def read(spec, sources, tmp_path):
        with sps.solve(spec, sources, outputs={'activity'}) as result:
            return getattr(result, reader)(name)

    return read


class TestContract:
    class TestTheVerbs:
        """What `check`, `solve`, `build` and `write` take."""

        def test_solve(self, dispatch_result):
            sources = dispatch_table_inputs()
            assert dispatch_result.is_ok
            assert np.isfinite(dispatch_result.objective)
            balance = dispatch_result.primal('p').group_by('snapshot').agg(pl.col('value').sum()).sort('snapshot')
            assert np.allclose(balance['value'], sources['load']['value'])

        def test_runtime_is_linopy_free(self):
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
            {str(DISPATCH_YAML)!r},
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
        def test_every_verb_opens_a_model_the_way_the_language_does(self, tmp_path: Path, form: str) -> None:
            """One first argument across the five verbs, and it is `to_spec`'s own; both writes hand back their path (#2387)."""
            spec = {
                'path': DISPATCH_YAML,
                'str': str(DISPATCH_YAML),
                'dict': to_spec(DISPATCH_YAML).to_dict(),
                'spec': to_spec(DISPATCH_YAML),
            }[form]
            with sps.solve(DISPATCH_YAML, dispatch_table_inputs()) as reference:
                expected = reference.objective

            assert sps.check(spec).variables['p'].dims == ('generator', 'snapshot'), 'check reads every form alike'
            with sps.build(spec, dispatch_table_inputs()) as model:
                assert model.solve(solver_name='highs').objective == pytest.approx(expected, rel=1e-9), 'build takes it'
                built = model.write(path=str(tmp_path / f'{form}-built.lp'))
            with sps.solve(spec, dispatch_table_inputs()) as result:
                assert result.objective == pytest.approx(expected, rel=1e-9), 'and so does solve'
            written = sps.write(spec, dispatch_table_inputs(), path=str(tmp_path / f'{form}.lp'))
            assert written == tmp_path / f'{form}.lp', 'and write, which hands back the path it wrote, as a Path'
            assert built == tmp_path / f'{form}-built.lp', "and so does the model's write"
            assert built.read_bytes() == written.read_bytes(), 'one model, one file'

            one_draw = {**dispatch_table_inputs(), 'load': dispatch_table_inputs()['load'].with_columns(draw=pl.lit(0))}
            runs = sps.solve_over(spec, one_draw, sps.EachLabel('draw'))
            assert runs.keys == [0], 'a sweep of one slice still runs, whatever the model arrived as'
            assert runs.records['objective'].to_list() == pytest.approx([expected], rel=1e-9), (
                'and a sweep of one slice'
            )

        def test_every_refusal_is_one_catchable_tree_and_no_list_or_registry_is_offered(self) -> None:
            """One ``except`` covers the package; a list of models, an unknown solver and a registry are not offered."""
            for cls in (sps.errors.LanguageError, sps.errors.DataError):
                assert issubclass(cls, sps.errors.SpecsolveError)
            for cls in (sps.errors.SchemaError, sps.errors.DimensionError):
                assert issubclass(cls, sps.errors.LanguageError)
            assert not issubclass(sps.errors.DataError, sps.errors.LanguageError), 'the model/run split is real'
            assert issubclass(sps.errors.SpecsolveError, ValueError)

            with pytest.raises(sps.errors.LanguageError, match='Merge the entries'):
                sps.check([DISPATCH_YAML, DISPATCH_YAML])
            with pytest.raises(sps.errors.SpecsolveError, match='unknown solver'):
                sps.solve(DISPATCH_YAML, dispatch_table_inputs(), solver_name='cplex')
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
        def test_a_wrong_model_raises_one_tree(self, raw: dict, tmp_path: Path) -> None:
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
        """Plain Python reaches the answer a table does, and a shape that does not fit is refused."""

        def test_one_number_stands_for_every_coordinate_of_the_dimensions_its_parameter_declares(self) -> None:
            spelled = pl.DataFrame({'generator': list(DISPATCH_GENERATORS), 'value': [7.0] * 3})
            with (
                sps.solve(DISPATCH_YAML, dispatch_table_inputs() | {'cost': spelled}) as table,
                sps.solve(DISPATCH_YAML, dispatch_table_inputs() | {'cost': 7.0}) as scalar,
            ):
                assert scalar.objective == pytest.approx(table.objective, rel=1e-9), 'a scalar is not only a 0-D source'

        @pytest.mark.parametrize(
            ('source', 'match'),
            [
                pytest.param(object(), 'cannot adapt', id='nothing-table-shaped-at-all'),
                pytest.param({('wind', 0): 1.0}, 'a dict maps one label to one value', id='a-dict'),
                pytest.param([1.0, 2.0, 3.0, 4.0], 'a sequence runs along one dimension', id='a-sequence'),
            ],
        )
        def test_a_plain_python_source_that_does_not_fit_is_refused(self, source: object, match: str) -> None:
            """A dict and a sequence carry one axis, and the rewrite is the table that carries both."""
            with pytest.raises(sps.errors.DataError, match=match):
                sps.build(TWO_DIMS, {'cap': source}).close()

        @pytest.mark.parametrize(
            ('sources', 'match'),
            [
                pytest.param({'p_max': [100.0, 60.0]}, 'one value per label', id='a-sequence-of-the-wrong-length'),
                pytest.param({'snapshot': 3.0}, 'cannot read labels out of float', id='labels-that-are-one-number'),
            ],
        )
        def test_a_plain_python_source_that_does_not_match_its_labels_is_refused(
            self, sources: dict, match: str
        ) -> None:
            """A sequence is positional against the dimension's labels, and one number is no list of labels."""
            with pytest.raises(sps.errors.DataError, match=match):
                sps.build(DISPATCH_SPEC, dispatch_table_inputs() | sources).close()

        def test_a_positional_source_needs_the_labels_it_is_written_against(self) -> None:
            """A sequence says what the values are and not what they are labelled, and no lane reads labels off the parameters."""
            with pytest.raises(sps.errors.DataError, match='nothing else supplies the labels'):
                sps.build(CAPPED, {'cap': [1.0, 2.0]}).close()

        def test_parquet_path_sources(self, tmp_path):
            sources = dispatch_table_inputs()
            paths = {}
            for name, table in sources.items():
                p = tmp_path / f'{name}.parquet'
                table.write_parquet(p)
                paths[name] = str(p)

            with sps.solve(DISPATCH_YAML, paths) as result:
                assert result.is_ok
                objective = result.objective

            with sps.solve(DISPATCH_YAML, sources) as ref:
                assert objective == pytest.approx(ref.objective, rel=1e-9), (
                    'a parquet path reaches the answer a table does'
                )

        @pytest.mark.parametrize('shape', sorted(_PLAIN), ids=sorted(_PLAIN))
        def test_plain_python_sources_reach_the_same_answer_as_tables(self, shape):
            """A dict carries its own labels, and a sequence is positional against the dimension's labels."""
            tables = dispatch_table_inputs()
            with sps.solve(DISPATCH_YAML, tables) as from_tables:
                expected = from_tables.objective

            labels = {'snapshot': tables['snapshot'], 'generator': tables['generator']}
            with sps.solve(DISPATCH_YAML, _PLAIN[shape] | labels) as plain:
                assert plain.objective == pytest.approx(expected, rel=1e-9), (
                    'plain Python reaches the answer a table does'
                )

        @pytest.mark.parametrize(('dtype', 'labels'), _LABEL_SHAPES)
        def test_labels_read_the_same_in_every_shape_a_caller_holds_them_in(self, dtype, labels):
            """numpy, pandas and polars sequences are read by one rule, to the labels the plain list gives."""
            pd = pytest.importorskip('pandas')
            given = labels(pd)
            listed = [3, 1] if dtype == 'int' else ['b', 'a']
            assert sps.tidy(_LABELLED[dtype], {'d': given, 'p': 1.0})['d'].equals(
                sps.tidy(_LABELLED[dtype], {'d': listed, 'p': 1.0})['d']
            ), 'the same labels, in the order they arrived'

        def test_a_parquet_source_is_read_at_the_build_so_a_file_rewritten_afterwards_does_not_reach_the_model(
            self, tmp_path
        ) -> None:
            path = tmp_path / 'cost.parquet'
            dispatch_table_inputs()['cost'].write_parquet(path)
            with sps.build(DISPATCH_YAML, dispatch_table_inputs() | {'cost': str(path)}) as model:
                dispatch_table_inputs()['cost'].with_columns(pl.col('value') * 10).write_parquet(path)
                with model.solve() as after, sps.solve(DISPATCH_YAML, dispatch_table_inputs()) as before:
                    assert after.objective == pytest.approx(before.objective, rel=1e-9), (
                        'the solve read the file as it was at the build'
                    )
                    assert after.evaluate('sum(p * cost)')['value'].sum() == pytest.approx(
                        before.evaluate('sum(p * cost)')['value'].sum(), rel=1e-9
                    ), 'and so does an expression read after the solve'

        @pytest.mark.parametrize(
            'changed',
            [
                pytest.param({'extra': 5.0}, id='another-parameter'),
                pytest.param({'t': [0, 1]}, id='the-labels'),
            ],
        )
        @pytest.mark.parametrize('shape', _SHARING_AN_ARRAY)
        def test_an_array_overwritten_after_the_build_leaves_the_model_its_numbers(self, shape, changed) -> None:
            """A model copies its data, so an update of something else does not read an overwritten array (#2481)."""
            spec = named_spec(
                'lp',
                {
                    'parameters': {'extra': {'dims': ['t']}},
                    'constraints': {'meet': {'expression': 'p >= load + extra'}},
                },
            )
            load = np.array([10.0, 20.0])
            sources = {'t': [0, 1], 'price': 1.0, 'extra': 0.0}
            with sps.build(spec, sources | {'load': shape(load)}) as model:
                load[:] = 50.0
                with model.update(changed).solve() as after:
                    assert after.objective == pytest.approx(30.0 + 2 * changed.get('extra', 0.0), rel=1e-9), (
                        'the load is the one the model was built from'
                    )
                    assert after.evaluate('sum(load)')['value'].sum() == pytest.approx(30.0, rel=1e-9), (
                        'and so it is where the answer reads it'
                    )

        @pytest.mark.parametrize(
            'keys',
            [
                pytest.param(lambda pairs: pairs, id='a-column-per-member'),
                pytest.param(lambda pairs: pairs.select(cover=pl.struct('start', 'snapshot')), id='a-struct'),
            ],
        )
        def test_labels_and_members_overwritten_after_they_are_read_leave_the_tables_as_they_were(self, keys) -> None:
            """The label columns are copied too, however the labels of a dimension with members are written (#2481)."""
            spec = named_spec('dimension_tables_two_roles', {'parameters': {'w': {'dims': ['cover']}}})
            labels = np.array([1, 2])
            pairs = pl.DataFrame({'start': labels, 'snapshot': labels})
            sources = {'snapshot': labels, 'cover': pairs, 'cost': 1.0, 'w': keys(pairs).with_columns(value=1.0)}
            tables = sps.tidy(spec, sources)
            labels[:] = 9
            held = [
                tables['snapshot']['snapshot'],
                *tables['cover'].select('start', 'snapshot'),
                *tables['w']['cover'].struct.unnest().select('start', 'snapshot'),
            ]
            assert [column.to_list() for column in held] == [[1, 2]] * 5, (
                'the labels, the tuples and the struct packed from them are all as they were given'
            )

        def test_datetime_labels_overwritten_after_they_are_read_leave_the_table_as_it_was(self) -> None:
            """pyarrow hands polars a numpy array of datetimes without a copy, which polars alone does not (#2481)."""
            pa = pytest.importorskip('pyarrow')
            days = np.array(['2030-01-01', '2030-01-02'], dtype='datetime64[us]')
            given = days.tolist()
            tables = sps.tidy(named_spec('data_parity_capped_datetime'), {'d': pa.table({'d': days}), 'cap': 1.0})
            days[:] = np.datetime64('1999-01-01')
            assert tables['d']['d'].to_list() == given, 'the labels are the ones given, in their order'

        def test_a_dict_changed_after_the_build_leaves_the_model_its_numbers(self) -> None:
            """An update of the labels reads a dict again, so the model keeps a dict of its own (#2481)."""
            load = {0: 10.0, 1: 20.0}
            with sps.build(LP.spec, {'t': [0, 1], 'price': 1.0, 'load': load}) as model:
                load[0] = 50.0
                assert model.update({'t': [0, 1]}).solve().objective == pytest.approx(30.0, rel=1e-9), (
                    'the load is the one the model was built from'
                )

    class TestCheckAndTheErrorTree:
        """What is wrong with a model or a call is said before data is read, in one tree of errors."""

        def test_check_and_the_spec_program_need_no_data(self):
            for program in (sps.check(DISPATCH_YAML), to_spec(DISPATCH_YAML).program):
                assert program.variables['p'].dims == ('generator', 'snapshot'), 'the dimensions sorted by name'
                assert program.parameters['load'].dims == ('snapshot',), 'and a parameter keeps its one dimension'

        @pytest.mark.parametrize(
            ('verb', 'objective', 'says'),
            [
                pytest.param(
                    'check', 'sum(p ** 2)', 'has a variable in its base or exponent', id='a-power-over-a-variable'
                ),
                pytest.param(
                    'build',
                    'sum(p ** 2)',
                    'has a variable in its base or exponent',
                    id='a-power-over-a-variable-through-build',
                ),
                pytest.param(
                    'build',
                    'sum(p) * sum(p)',
                    'sums of more than one term',
                    id='two-reductions-multiplied-through-build',
                ),
            ],
        )
        def test_check_reports_language_errors_before_any_data_is_bound(
            self, verb: str, objective: str, says: str, tmp_path: Path
        ) -> None:
            """check enforces the ceiling with no data attached, and build reports the same refusal with the data attached."""
            spec = patched_file(tmp_path, 'dispatch', {'objective': {'sense': 'minimize', 'expression': objective}})
            call = {
                'check': lambda: sps.check(spec),
                'build': lambda: sps.build(spec, dispatch_table_inputs()).close(),
            }[verb]
            with pytest.raises(sps.errors.LanguageError, match=says):
                call()

        def test_check_catches_a_dimension_error_with_no_sources_bound(self) -> None:
            """check reaches a dimension rule without a byte of data."""
            stray = {'dims': ['snapshot'], 'expression': 'p <= p_max'}
            with pytest.raises(sps.errors.DimensionError):
                sps.check(override(DISPATCH_SPEC, [{'constraints': {'stray': stray}}]))

    class TestTheNamesAModelMayNotTake:
        """A name that differs from another only by case, or that the build reserves, is refused at load."""

        @pytest.mark.parametrize('name', ['value', 'Value', 'VALUE'], ids=str)
        def test_a_dimension_named_value_is_refused_at_load(self, name: str) -> None:
            """A table holds a dimension's labels beside a column named `value`, which query engines read without case."""
            with pytest.raises(
                sps.errors.SpecsolveError, match=rf"^dimension '{name}' has the name of the column 'value'"
            ):
                sps.check(_over(name))

        @pytest.mark.parametrize('verb', ['build', 'solve', 'archive'], ids=str)
        def test_every_verb_refuses_a_case_pair_rather_than_only_the_front_one(self, verb: str, tmp_path: Path) -> None:
            """A rule only `check` enforced is one `solve` lets through."""
            sources = LP.sources
            call = {
                'build': lambda: sps.build(CASE_PAIR, sources),
                'solve': lambda: sps.solve(CASE_PAIR, sources),
                'archive': lambda: sps.solve(CASE_PAIR, sources, archive=tmp_path / 'case.zip'),
            }[verb]
            with pytest.raises(sps.errors.SpecsolveError, match='differ only by case'):
                call()
            assert not (tmp_path / 'case.zip').exists(), 'and a refused archive leaves no file behind'

        @pytest.mark.parametrize(
            'patch',
            [
                pytest.param({'variables': {'X': BOUNDED}}, id='two-variables'),
                pytest.param({'parameters': {'X': {'dims': ['t']}}}, id='a-parameter-beside-a-variable'),
                pytest.param({'dimensions': {'T': {'dtype': 'int'}}}, id='two-dimensions'),
                pytest.param({'expressions': {'SPEND': '3 * x'}}, id='two-named-expressions'),
                pytest.param({'expressions': {'X': '3 * x'}}, id='a-named-expression-beside-a-variable'),
                pytest.param(
                    {'constraints': {'MEET': {'dims': ['t'], 'expression': 'x >= load'}}}, id='two-constraints'
                ),
            ],
        )
        def test_two_names_in_one_namespace_differing_only_by_case_are_refused(self, patch: dict) -> None:
            """x beside X is refused, since on a case-insensitive filesystem their files fold into one."""
            with pytest.raises(sps.errors.SpecsolveError, match='differ only by case'):
                sps.check(override(NAMED, [patch]))

        def test_a_case_pair_across_two_namespaces_is_allowed(self) -> None:
            """The rule is per namespace, so a constraint named as a variable is built beside meet, two rows each."""
            spec = override(NAMED, [{'constraints': {'X': {'dims': ['t'], 'expression': 'x >= load'}}}])
            with sps.build(spec, {'t': [0, 1], 'load': [1.0, 2.0]}) as model:
                metrics = model.metrics()
            assert (metrics.rows, metrics.columns) == (4, 2), 'two rows each of meet and X, over the two values of x'

        @pytest.mark.parametrize(
            ('patch', 'refused'),
            [
                pytest.param(
                    {'dimensions': {'specsolve_t': {'dtype': 'int'}}}, "dimension 'specsolve_t'", id='a-dimension'
                ),
                pytest.param(
                    {'dimensions': {'specsolve_position': {'dtype': 'int'}}},
                    "dimension 'specsolve_position'",
                    id='a-dimension-named-as-the-column-that-numbers-its-labels',
                ),
                pytest.param(
                    {'parameters': {'specsolve_load': {'dims': ['t']}}}, "parameter 'specsolve_load'", id='a-parameter'
                ),
                pytest.param({'variables': {'specsolve_x': BOUNDED}}, "variable 'specsolve_x'", id='a-variable'),
                pytest.param(
                    {'constraints': {'specsolve_meet': {'dims': ['t'], 'expression': 'x >= load'}}},
                    "constraint 'specsolve_meet'",
                    id='a-constraint',
                ),
                pytest.param(
                    {'expressions': {'specsolve_spend': '3 * x'}},
                    "named expression 'specsolve_spend'",
                    id='a-named-expression',
                ),
                pytest.param(
                    {'mappings': {'t': {'specsolve_next': {'dim': 't', 'missing': 'absent'}}}},
                    "mapping 'specsolve_next' of 't'",
                    id='a-mapping',
                ),
                pytest.param(
                    {'sos': {'specsolve_pick': {'variable': 'x', 'along': 't', 'type': 1}}},
                    "sos set 'specsolve_pick'",
                    id='an-sos-set',
                ),
                pytest.param(
                    {'assumptions': {'specsolve_positive': 'load >= 0'}},
                    "assumption 'specsolve_positive'",
                    id='an-assumption',
                ),
            ],
        )
        def test_a_name_that_starts_with_the_reserved_prefix_is_refused(self, patch: dict, refused: str) -> None:
            """Every column specsolve adds starts with specsolve_, so a declared name that does could collide with one."""
            with pytest.raises(
                sps.errors.SpecsolveError, match=rf"^{refused} starts with 'specsolve_', which is reserved"
            ):
                sps.check(override(NAMED, [patch]))

        @pytest.mark.parametrize('name', ['Specsolve_run', 'SPECSOLVE_RUN', 'specSolve_p'], ids=str)
        def test_the_reserved_prefix_is_refused_in_any_letter_case(self, name: str) -> None:
            """SQL, DuckDB and Power BI read column names without case, so a capital does not pass the reserved prefix."""
            with pytest.raises(
                sps.errors.SpecsolveError, match=rf"^variable '{name}' starts with 'specsolve_', which is reserved"
            ):
                sps.check(override(NAMED, [{'variables': {name: BOUNDED}}]))

    class TestAnEntryWithNoDimensions:
        @pytest.mark.parametrize(
            ('spec', 'read', 'expected'),
            [
                pytest.param(SCALAR_ROW, _read('primal', 'slack'), [{'value': 10.0}], id='primal'),
                pytest.param(SCALAR_ROW, _read('dual', 'budget_row'), [{'value': 2.0}], id='dual'),
                pytest.param(SCALAR_ROW, _read('activity', 'budget_row'), [{'value': 120.0}], id='activity'),
                pytest.param(
                    SCALAR_ROW,
                    _read('evaluate', {'dims': ['f'], 'expression': 'x + slack'}),
                    [{'f': 'a', 'value': 10.0}, {'f': 'b', 'value': 40.0}, {'f': 'c', 'value': 110.0}],
                    id='broadcast-over-a-dimension',
                ),
                pytest.param(
                    _left_absent(0), _read('evaluate', '2 * slack'), [{'value': 0.0}], id='absent-missing-zero'
                ),
                pytest.param(
                    _left_absent('absent'), _read('evaluate', '2 * slack'), [], id='absent-under-missing-absent'
                ),
            ],
        )
        def test_an_entry_with_no_dimensions_reads_back_at_its_one_coordinate(
            self, spec: Spec, read: Callable[..., pl.DataFrame], expected: list[dict], tmp_path: Path
        ) -> None:
            """A product over no dimensions has one coordinate, so each reader returns one row; polars 2.0 gave none (#1858)."""
            assert read(spec, SCALAR_SOURCES, tmp_path).to_dicts() == expected, (
                'zero where neutral, no row where absent'
            )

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
            with sps.solve(PRICED_SCALAR_SPEC, SCALAR_SOURCES, outputs={'activity'}) as result:
                assert read(result).to_dicts() == [{'value': expected}], 'one row, holding the solver value'

        @pytest.mark.parametrize(
            ('spec', 'read', 'expected'),
            [
                pytest.param(SCALAR_ROW, _evaluated('slack'), [{'value': 10.0}], id='bare'),
                pytest.param(SCALAR_ROW, _evaluated('2 * slack'), [{'value': 20.0}], id='arithmetic'),
                pytest.param(
                    SCALAR_ROW,
                    _evaluated({'dims': ['f'], 'expression': 'x + slack'}),
                    [{'f': 'a', 'value': 10.0}, {'f': 'b', 'value': 40.0}, {'f': 'c', 'value': 110.0}],
                    id='broadcast-over-a-dimension',
                ),
                pytest.param(
                    SCALAR_ROW, _evaluated('sum(x, over=f) - slack'), [{'value': 120.0}], id='the-rows-left-side'
                ),
                pytest.param(SCALAR_ROW, _evaluated('twice'), [{'value': 20.0}], id='declared'),
                pytest.param(SCALAR_ROW, _archived, [{'value': 20.0}], id='archive'),
                pytest.param(SCALAR_ROW, _swept, [{'value': 20.0}], id='solve_over'),
                pytest.param(
                    _left_absent(0), _evaluated('2 * slack'), [{'value': 0.0}], id='absent-under-missing-zero'
                ),
                pytest.param(_left_absent('absent'), _evaluated('2 * slack'), [], id='absent-under-missing-absent'),
            ],
        )
        def test_an_expression_reads_a_variable_with_no_dimensions_at_its_one_coordinate(
            self, spec, read, expected, tmp_path
        ):
            """A scalar variable reads through an expression as a dimensioned one does at one coordinate (#1858)."""
            spec = override(spec, [{'expressions': {'twice': {'dims': [], 'expression': '2 * slack'}}}])
            assert read(spec, SCALAR_SOURCES, tmp_path).to_dicts() == expected, (
                'the solved value, zero where the variable is neutral, and no row where it is absent'
            )

    class TestAResultAndItsBridges:
        """A result is tables until it is closed, and pandas and xarray are bridges out of it."""

        def test_a_result_is_tables_and_pandas_and_xarray_are_bridges_out_of_it(
            self, dispatch_result: sps.types.Result
        ) -> None:
            """`to_pandas`, `to_dataarray` and `to_dataset` take `kind=`, one per call, `primal` by default."""
            table = dispatch_result.primal('p')
            assert table.columns == ['generator', 'snapshot', 'value'], 'the dimensions sorted by name, then the value'
            constraint = next(iter(sps.check(DISPATCH_YAML).constraints))

            pytest.importorskip('pandas')
            tidy = dispatch_result.to_pandas('p')
            assert list(tidy.columns) == table.columns, 'the same tidy table, in pandas'
            assert tidy['value'].tolist() == table['value'].to_list()
            assert dispatch_result.to_pandas(constraint, 'dual')['value'].tolist() == (
                dispatch_result.dual(constraint)['value'].to_list()
            )
            with pytest.raises(sps.errors.SpecsolveError, match='primal, dual, expression'):
                dispatch_result.to_pandas('p', 'objective')

            pytest.importorskip('xarray')
            array = dispatch_result.to_dataarray('p')
            assert array.name == 'p', "named for the variable, not 'value' — the tidy column it came from"
            assert sorted(array.dims) == ['generator', 'snapshot'], 'the labelled form keeps each dimension'
            wind_0 = table.filter(generator='wind', snapshot=0)['value'].item()
            assert float(array.sel(generator='wind', snapshot=0)) == pytest.approx(wind_0), 'the tidy form, indexed'
            assert dispatch_result.to_dataarray(constraint, 'dual').name == constraint
            assert set(dispatch_result.to_dataset(kind='dual').data_vars) == set(
                sps.check(DISPATCH_YAML).constraints
            ), 'all of one kind by default, as to_dataset() is all of the variables'

        def test_a_dataset_holds_every_variable_or_expression_by_default_each_over_its_own_dims(self) -> None:
            pytest.importorskip('xarray')
            shed = {'dims': ['snapshot'], 'bounds': {'lower': 0}}
            spec = override(
                DISPATCH_SPEC,
                [
                    {'variables': {'shed': shed}},
                    {'expressions': {'shed_twice': '2 * shed', 'total': 'sum(p, over=generator)'}},
                ],
            )
            with sps.solve(spec, dispatch_table_inputs()) as result:
                variables, subset = result.to_dataset(), result.to_dataset('shed')
                expressions, named = result.to_dataset(kind='expression'), result.to_dataset('total', kind='expression')
            assert set(variables.data_vars) == {'p', 'shed'}, 'every variable, none named'
            assert sorted(variables['p'].dims) == ['generator', 'snapshot'], 'each variable keeps its own dimensions'
            assert list(variables['shed'].dims) == ['snapshot'], 'each variable keeps its own dimensions'
            assert set(subset.data_vars) == {'shed'}, 'named ones only'
            assert set(expressions.data_vars) == {'shed_twice', 'total'}, 'every declared expression, none named'
            assert list(expressions['total'].dims) == ['snapshot'], 'each over its own dimensions'
            assert set(named.data_vars) == {'total'}, 'named ones only'

        def test_a_closed_result_says_it_was_closed_and_what_was_read_before_stays_valid(self) -> None:
            """Every reader says so before it says anything else; a table read before the close is its own data."""
            result = sps.solve(DISPATCH_YAML, dispatch_table_inputs(), outputs=set(OUTPUTS))
            table, objective = result.primal('p'), result.objective
            result.close()
            assert table.height > 0, 'a table read before the close is its own data'
            assert result.objective == objective, 'and the outcome needs no model to report'
            readers = {'primal': 'p', 'evaluate': 'sum(p, over=generator)', 'dual_ray': 'power_balance'}
            kinds = ['dual', 'activity', 'slack', 'reduced_cost', 'variable_basis', 'constraint_basis']
            for reader, name in (readers | dict.fromkeys(kinds, 'x')).items():
                with pytest.raises(sps.errors.SpecsolveError, match='this result was closed'):
                    getattr(result, reader)(name)

        def test_a_result_stays_readable_until_it_is_closed(self):
            sources = dispatch_table_inputs()
            result = sps.solve(DISPATCH_YAML, sources)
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
            assert len(converted) == table.height, 'one pandas row per row of the table'
            assert table['value'].sum() == pytest.approx(converted['value'].sum()), 'holding the same values'

        def test_solution_to_dataarray(self, dispatch_result):
            """`to_dataarray` is the bridge to labelled array math."""
            pytest.importorskip('xarray')
            arr = dispatch_result.to_dataarray('p')
            tidy = dispatch_result.to_pandas('p')

            assert arr.name == 'p', "named for the variable, not 'value' — the tidy column it came from"
            assert sorted(arr.dims) == ['generator', 'snapshot'], 'the array keeps each dimension of the variable'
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

            assert list(ds.data_vars) == ['p'], 'the dataset holds the variable named, and nothing else'
            assert sorted(ds['p'].dims) == ['generator', 'snapshot'], 'over its own dimensions'
            first = tidy.iloc[0]
            assert float(ds['p'].sel(snapshot=first['snapshot'], generator=first['generator'])) == pytest.approx(
                first['value']
            ), 'the labelled form is the tidy form, indexed'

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
        def test_a_closed_result_says_it_was_closed(self, read):
            """Every reader says so before it says anything else, whichever table it would have read."""
            result = sps.solve(DISPATCH_YAML, dispatch_table_inputs(), outputs=set(OUTPUTS))
            result.close()
            with pytest.raises(sps.errors.SpecsolveError, match='this result was closed'):
                read(result)

    class TestTidy:
        def test_tidy_returns_one_table_per_declared_name_in_its_canonical_columns(self):
            """A dimension is its labels in position order, a parameter its dimensions and `value` (#2383)."""
            generators = ['gas', 'wind', 'solar']
            sources = {
                **dispatch_table_inputs(),
                'generator': pl.DataFrame({'generator': generators, 'colour': ['a', 'b', 'c']}),
                'p_max': dict(zip(generators, DISPATCH_P_MAX, strict=True)),
                'cost': pl.DataFrame({'generator': generators, 'value': DISPATCH_COST, 'note': ['x', 'y', 'z']}),
            }
            tables = sps.tidy(DISPATCH_YAML, sources)

            assert sorted(tables) == ['cost', 'generator', 'load', 'p_max', 'snapshot'], 'one table per declared name'
            assert tables['generator'].columns == ['generator'], (
                'the extra column is gone, and no position stands beside it'
            )
            assert tables['generator']['generator'].to_list() == generators, 'the labels keep the order they arrived in'
            assert tables['cost'].columns == ['generator', 'value'], (
                'a parameter is its dimensions and value, nothing else'
            )
            assert tables['p_max'].columns == ['generator', 'value'], (
                'a plain-Python shape comes back as the same table'
            )

        def test_what_tidy_returns_solves_as_the_sources_did(self):
            """The tidy tables are sources too, so an archive of them asks the same question."""
            with (
                sps.solve(DISPATCH_YAML, dispatch_table_inputs()) as direct,
                sps.solve(DISPATCH_YAML, sps.tidy(DISPATCH_YAML, dispatch_table_inputs())) as tidied,
            ):
                assert tidied.objective == pytest.approx(direct.objective, rel=1e-9), (
                    'the tidy tables build the same model'
                )


class TestRefusals:
    class TestTheShapesASourceArrivesIn:
        """Plain Python reaches the answer a table does, and a shape that does not fit is refused."""

        def test_a_one_level_series_cannot_cover_two_dimensions(self):
            """A pandas Series is a sequence with its index along: one axis, declined the same way."""
            pandas = pytest.importorskip('pandas')
            series = pandas.Series([1.0, 2.0], index=pandas.Index(['wind', 'gas'], name='g'))
            with pytest.raises(sps.errors.DataError, match='a sequence runs along one dimension'):
                sps.build(TWO_DIMS, {'cap': series}).close()

        @pytest.mark.parametrize('name', [pytest.param(0, id='a-number'), pytest.param(('x', 'y'), id='a-tuple')])
        def test_a_pandas_column_whose_name_is_no_string_is_an_undeclared_column(self, name):
            """It raised a TypeError; it is ignored beside the declared columns, and named where one is missing."""
            pd = pytest.importorskip('pandas')
            table = pd.DataFrame({'g': ['a', 'a'], 't': [1, 2], 'value': [3.0, 4.0], name: [5.0, 6.0]})
            labels = {'g': ['a'], 't': [1, 2]}
            assert sps.tidy(TWO_DIMS, {**labels, 'cap': table})['cap'].rows() == [('a', 1, 3.0), ('a', 2, 4.0)], (
                'the undeclared column is not read'
            )
            with pytest.raises(sps.errors.DataError, match=r"missing columns \['value'\]") as refused:
                sps.tidy(TWO_DIMS, {**labels, 'cap': table[['g', 't', name]]})
            assert str(name) in str(refused.value), 'the refusal names the column the table has instead'

        def test_a_multi_index_is_read_by_the_names_of_its_levels(self):
            """The levels attach by name, so their order is free."""
            pd = pytest.importorskip('pandas')
            levels = pd.MultiIndex.from_tuples([(1, 'a'), (2, 'a')], names=['t', 'g'])
            tables = sps.tidy(TWO_DIMS, {'g': ['a'], 't': [1, 2], 'cap': pd.Series([3.0, 4.0], index=levels)})
            assert tables['cap'].select('g', 't', 'value').rows() == [('a', 1, 3.0), ('a', 2, 4.0)], (
                'each level is the column of its dimension'
            )

        @pytest.mark.parametrize(
            'names',
            [
                pytest.param([None, None], id='unnamed'),
                pytest.param(['g', None], id='one-unnamed'),
                pytest.param(['g', 'g'], id='one-name-twice'),
                pytest.param(['g', 'x'], id='a-name-of-no-dimension'),
            ],
        )
        def test_a_multi_index_not_named_after_the_dimensions_is_refused(self, names):
            pd = pytest.importorskip('pandas')
            series = pd.Series([3.0], index=pd.MultiIndex.from_tuples([('a', 1)], names=names))
            with pytest.raises(sps.errors.DataError, match='read by the names of its levels'):
                sps.tidy(TWO_DIMS, {'g': ['a'], 't': [1, 2], 'cap': series})

        def test_the_table_a_refused_array_is_told_to_become_attaches(self):
            """The refusal advised a bare `reset_index()`, which names the values column after the array."""
            pytest.importorskip('pandas')
            xr = pytest.importorskip('xarray')
            array = xr.DataArray([[3.0, 4.0]], coords={'g': ['a'], 't': [1, 2]}, dims=['g', 't'], name='cap')
            labels = {'g': ['a'], 't': [1, 2]}
            with pytest.raises(sps.errors.DataError, match=r"array\.to_series\(\)\.reset_index\(name='value'\)"):
                sps.tidy(TWO_DIMS, {**labels, 'cap': array})
            assert sps.tidy(TWO_DIMS, {**labels, 'cap': array.to_series().reset_index(name='value')})['cap'].height == 2

        def test_a_mapping_given_as_a_multi_index_is_refused_with_the_table_to_pass(self):
            """A mapping has a column of its own beside its key, which no level names."""
            pd = pytest.importorskip('pandas')
            spec = named_spec(
                'over_g', {'dimensions': {'bus': {'dtype': 'str'}}, 'mappings': {'g': {'bus': {'dim': 'bus'}}}}
            )
            series = pd.Series(['n'], index=pd.MultiIndex.from_tuples([('a', 1)], names=['g', 'k']))
            with pytest.raises(sps.errors.DataError, match=r"^mapping 'g.bus'.*series\.reset_index\(name='bus'\)"):
                sps.tidy(spec, {'g': ['a'], 'bus': ['n'], 'g.bus': series})

        @pytest.mark.parametrize(('dtype', 'labels', 'match'), _MISREAD_LABELS)
        def test_labels_a_read_would_give_another_meaning_are_refused_as_they_arrive(self, dtype, labels, match):
            """Two types in one column, a gap written as NaN or NA, or a shape with labels in two places is refused rather than guessed."""
            pd = pytest.importorskip('pandas')
            with pytest.raises(sps.errors.DataError, match=match):
                sps.build(_LABELLED[dtype], {'d': labels(pd), 'p': 1.0}).close()

        def test_values_of_two_types_in_a_list_are_refused_by_name(self):
            """A list read strictly is refused with the types it mixes, where polars raised a TypeError."""
            with pytest.raises(
                sps.errors.DataError, match=r"^parameter 'p' holds values of more than one type \(float, int\)"
            ):
                sps.build(_LABELLED['str'], {'d': ['a', 'b'], 'p': [1, 2.5]}).close()

        def test_a_mapping_given_as_a_sequence_is_refused_before_any_source_is_read(self):
            """Only a table carries a mapping's columns, which its kind alone says."""
            spec = named_spec(
                'over_g', {'dimensions': {'bus': {'dtype': 'str'}}, 'mappings': {'g': {'bus': {'dim': 'bus'}}}}
            )
            with pytest.raises(sps.errors.DataError, match=r"^mapping 'g.bus': cannot adapt list to a table"):
                sps.build(spec, {'g': ['a'], 'bus': ['n'], 'g.bus': ['n']}).close()

    class TestAResultAndItsBridges:
        """A result is tables until it is closed, and pandas and xarray are bridges out of it."""

        @pytest.mark.parametrize(
            ('absent', 'bridge'),
            [
                pytest.param('pandas', 'to_pandas', id='to_pandas-without-pandas'),
                pytest.param('xarray', 'to_dataarray', id='to_dataarray-without-xarray'),
                pytest.param('xarray', 'to_dataset', id='to_dataset-without-xarray'),
            ],
        )
        def test_a_bridge_out_names_the_package_to_install(
            self, dispatch_result: sps.types.Result, absent: str, bridge: str
        ) -> None:
            """A bridge out of a bare install names the package to add: pandas first, where an install has neither."""
            named = absent if importlib.util.find_spec('pandas') is not None else 'pandas'
            with (
                mock.patch.dict(sys.modules, {absent: None}),
                pytest.raises(ModuleNotFoundError, match=f'pip install {named}'),
            ):
                getattr(dispatch_result, bridge)('p')


class TestEdgeCases:
    class TestTheShapesASourceArrivesIn:
        """Plain Python reaches the answer a table does, and a shape that does not fit is refused."""

        def test_a_points_parameter_supplied_as_a_parquet_path_keeps_its_own_curve_length(self, tmp_path):
            from tests.helpers import port_sources, port_spec

            tables = port_sources('piecewise_ragged')
            paths = {}
            for name, table in tables.items():
                table.write_parquet(tmp_path / f'{name}.parquet')
                paths[name] = str(tmp_path / f'{name}.parquet')

            with (
                sps.solve(to_spec(port_spec('piecewise_ragged')).expand(), paths) as from_paths,
                sps.solve(to_spec(port_spec('piecewise_ragged')).expand(), tables) as from_tables,
            ):
                assert from_paths.objective == pytest.approx(from_tables.objective, rel=1e-9), (
                    'a curve read from a file is the curve read from a table'
                )

    class TestDeclaringAMapping:
        def test_a_mapping_is_a_column_of_its_subjects_table_keyed_by_the_subject(self):
            schema = to_spec(
                {
                    'dimensions': {'bus': {}, 'generator': {}},
                    'mappings': {'generator': {'bus': {'dim': 'bus'}}},
                }
            )
            table = schema.program.dimension_tables['generator']
            assert (table.key, table.values) == (('generator',), ('bus',)), (
                'the subject keys its table and the mapping is a column named after it, with no direction'
            )

    class TestTheShapesTheRelationalLaneBuilds:
        @pytest.mark.parametrize(
            ('extra', 'mappings', 'expression', 'tables'),
            [
                pytest.param(
                    {},
                    {'g': {'bus': {'dim': 'bus'}}},
                    'sum(x, over=g, by=g[bus]) >= load',
                    {'g'},
                    id='a-mapping-of-a-plain-dimension',
                ),
                pytest.param(
                    {'connection': {'over': ['g', 'bus'], 'missing': 'absent'}},
                    {},
                    'sum(x, over=g, by=connection[bus]) >= load',
                    {'connection'},
                    id='a-dimension-with-members',
                ),
                pytest.param(
                    {'g_t': {'over': ['g', 't'], 'missing': 'refused'}},
                    {'g_t': {'bus': {'dim': 'bus'}}},
                    'sum(x, over=g, by=g_t[bus]) >= load',
                    {'g_t'},
                    id='a-mapping-of-a-dimension-with-two-members',
                ),
            ],
        )
        def test_every_table_shape_the_language_admits_passes_check(
            self, extra: dict, mappings: dict, expression: str, tables: set[str]
        ) -> None:
            """A table is joined any way its columns allow, and `check` refuses none of them."""
            program = sps.check(_walked(extra, mappings, expression))
            assert set(program.dimension_tables) == tables, (
                'one table per dimension with mappings or members, under its name'
            )

    class TestTheNamesAModelMayNotTake:
        """A name that differs from another only by case, or that the build reserves, is refused at load."""

        @pytest.mark.parametrize(
            'name', ['row', 'col', 'col_index', 'coeff', 'cval', 'constant', 'val', 'ord', 'label'], ids=str
        )
        def test_a_dimension_named_like_a_column_the_build_writes_builds(self, name: str) -> None:
            """The engine's own columns carry the ``specsolve_`` prefix, so a dimension called ``row`` is none of them."""
            sources = {name: ['a', 'b'], 'need': pl.DataFrame({name: ['a', 'b'], 'value': [1.0, 2.0]})}
            with sps.solve(_over(name), sources) as result:
                assert result.objective == pytest.approx(3.0), (
                    'each label meets its need, whatever the dimension is called'
                )
                assert result.dual('meet').height == 2, 'and the row reads back once per label'

        @pytest.mark.parametrize('name', ['__lag', '__offset', '__width'], ids=str)
        def test_a_dimension_named_like_a_column_a_window_or_a_shift_adds_builds(self, name: str) -> None:
            """A column a window or a shift adds carries the specsolve_ prefix, so a dimension called __lag is none of them (#2374)."""
            sources = {
                name: ['a', 'b'],
                't': [0, 1, 2],
                'width': pl.DataFrame({name: ['a', 'b'], 'value': [1, 2]}),
                'lead': pl.DataFrame({name: ['a', 'b'], 'value': [1, 1]}),
                'need': pl.DataFrame({name: ['a'] * 3 + ['b'] * 3, 't': [0, 1, 2] * 2, 'value': [1.0] * 6}),
            }
            with sps.solve(_renamed(WINDOWED, name), sources) as result:
                assert result.objective == pytest.approx(5.0, rel=1e-9), (
                    'a covers each of its three periods with its own unit, b every second one with two'
                )
