"""Native API: YAML → streaming engine → solver; load-time refusals are in ``frozen/api.yaml``."""

from __future__ import annotations

import importlib.util
import sys
from typing import TYPE_CHECKING, Any
from unittest import mock

import polars as pl
import pytest
from mathspec import to_spec
from mathspec.spec import Spec

import specsolve as sps
from specsolve._answer.outputs import OUTPUTS
from specsolve._sinks import SOLVERS
from tests.conftest import (
    DISPATCH_GENERATORS,
    DISPATCH_SPEC,
)
from tests.models import LP

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

#: One parameter over two dimensions — what a dict and a sequence cannot cover.
TWO_DIMS = {
    'dimensions': {'g': {'dtype': 'str'}, 't': {'dtype': 'int', 'ordered': True}},
    'parameters': {'cap': {'dims': ['g', 't']}},
    'variables': {'x': {'dims': ['g', 't'], 'bounds': {'lower': 0, 'upper': 'cap'}}},
    'objective': {'sense': 'maximize', 'expression': 'sum(x)'},
}

#: A model whose variables `p` and `P` differ only by case.
CASE_PAIR = {**LP.spec, 'variables': {**LP.spec['variables'], 'P': LP.spec['variables']['p']}}

SCALAR_SPEC = {
    'dimensions': {'f': {'dtype': 'str'}},
    'parameters': {'cost': {'dims': ['f']}, 'budget': {'dims': []}},
    'variables': {
        'x': {'dims': ['f'], 'bounds': {'lower': 0, 'upper': 100}},
        'slack': {'dims': [], 'bounds': {'lower': 0, 'upper': 10}},
    },
    'constraints': {'budget_row': {'dims': [], 'expression': 'sum(x, over=f) - slack <= budget'}},
    'objective': {'sense': 'maximize', 'expression': 'sum(x * cost)'},
}

SCALAR_SOURCES = {'f': ['a', 'b', 'c'], 'cost': {'a': 1.0, 'b': 2.0, 'c': 3.0}, 'budget': 120.0}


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


class TestTheVerbs:
    """What `check`, `solve`, `build` and `write` take."""

    @pytest.mark.parametrize('form', ['path', 'str', 'dict', 'spec'])
    def test_every_verb_opens_a_model_the_way_the_language_does(
        self, dispatch_yaml: Path, dispatch_table_inputs: dict[str, pl.DataFrame], tmp_path: Path, form: str
    ) -> None:
        """One first argument across the five verbs, and it is `to_spec`'s own; both writes hand back their path (#2387)."""
        spec = {
            'path': dispatch_yaml,
            'str': str(dispatch_yaml),
            'dict': to_spec(dispatch_yaml).to_dict(),
            'spec': to_spec(dispatch_yaml),
        }[form]
        with sps.solve(dispatch_yaml, dispatch_table_inputs) as reference:
            expected = reference.objective

        assert sps.check(spec).variables['p'].dims == ('generator', 'snapshot'), 'check reads every form alike'
        with sps.build(spec, dispatch_table_inputs) as model:
            assert model.solve(solver_name='highs').objective == pytest.approx(expected, rel=1e-9), 'build takes it'
            built = model.write(path=str(tmp_path / f'{form}-built.lp'))
        with sps.solve(spec, dispatch_table_inputs) as result:
            assert result.objective == pytest.approx(expected, rel=1e-9), 'and so does solve'
        written = sps.write(spec, dispatch_table_inputs, path=str(tmp_path / f'{form}.lp'))
        assert written == tmp_path / f'{form}.lp', 'and write, which hands back the path it wrote, as a Path'
        assert built == tmp_path / f'{form}-built.lp', "and so does the model's write"
        assert built.read_bytes() == written.read_bytes(), 'one model, one file'

        one_draw = {**dispatch_table_inputs, 'load': dispatch_table_inputs['load'].with_columns(draw=pl.lit(0))}
        runs = sps.solve_over(spec, one_draw, sps.EachLabel('draw'))
        assert runs.records['objective'].to_list() == pytest.approx([expected], rel=1e-9), 'and a sweep of one slice'

    def test_every_refusal_is_one_catchable_tree_and_no_list_or_registry_is_offered(
        self, dispatch_yaml: Path, dispatch_table_inputs: dict[str, Any]
    ) -> None:
        """One ``except`` covers the package; a list of models, an unknown solver and a registry are not offered."""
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

    def test_one_number_stands_for_every_coordinate_of_the_dimensions_its_parameter_declares(
        self, dispatch_yaml: Path, dispatch_table_inputs: dict[str, pl.DataFrame]
    ) -> None:
        spelled = pl.DataFrame({'generator': list(DISPATCH_GENERATORS), 'value': [7.0] * 3})
        with (
            sps.solve(dispatch_yaml, dispatch_table_inputs | {'cost': spelled}) as table,
            sps.solve(dispatch_yaml, dispatch_table_inputs | {'cost': 7.0}) as scalar,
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


class TestTheNamesAModelMayNotTake:
    """A name that differs from another only by case, or that the build reserves, is refused at load."""

    @pytest.mark.parametrize('name', ['value', 'Value', 'VALUE'], ids=str)
    def test_a_dimension_named_value_is_refused_at_load(self, name: str) -> None:
        """A table holds a dimension's labels beside a column named `value`, which query engines read without case."""
        with pytest.raises(sps.errors.SpecsolveError, match=rf"^dimension '{name}' has the name of the column 'value'"):
            sps.check(_over(name))

    @pytest.mark.parametrize(
        'name', ['row', 'col', 'col_index', 'coeff', 'cval', 'constant', 'val', 'ord', 'label', 'position'], ids=str
    )
    def test_a_dimension_named_like_a_column_the_build_writes_builds(self, name: str) -> None:
        """The engine's own columns carry the ``specsolve_`` prefix, so a dimension called ``row`` is none of them."""
        sources = {name: ['a', 'b'], 'need': pl.DataFrame({name: ['a', 'b'], 'value': [1.0, 2.0]})}
        with sps.solve(_over(name), sources) as result:
            assert result.objective == pytest.approx(3.0), 'each label meets its need, whatever the dimension is called'
            assert result.dual('meet').height == 2, 'and the row reads back once per label'

    @pytest.mark.parametrize('verb', ['build', 'solve', 'archive'], ids=str)
    def test_every_verb_refuses_a_case_pair_rather_than_only_the_front_one(self, verb: str, tmp_path: Path) -> None:
        """A rule only `check` enforced is one `solve` walks past."""
        sources = LP.sources
        call = {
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
            pytest.param(
                SCALAR_SPEC,
                _read('evaluate', {'dims': ['f'], 'expression': 'x + slack'}),
                [{'f': 'a', 'value': 10.0}, {'f': 'b', 'value': 40.0}, {'f': 'c', 'value': 110.0}],
                id='broadcast-over-a-dimension',
            ),
            pytest.param(_left_absent(0), _read('evaluate', '2 * slack'), [{'value': 0.0}], id='absent-missing-zero'),
            pytest.param(_left_absent('absent'), _read('evaluate', '2 * slack'), [], id='absent-under-missing-absent'),
        ],
    )
    def test_an_entry_with_no_dimensions_reads_back_at_its_one_coordinate(
        self, spec: dict, read: Callable[..., pl.DataFrame], expected: list[dict], tmp_path: Path
    ) -> None:
        """A product over no dimensions has one coordinate, so each reader returns one row; polars 2.0 gave none (#1858)."""
        assert read(spec, SCALAR_SOURCES, tmp_path).to_dicts() == expected, 'zero where neutral, no row where absent'


class TestAResultAndItsBridges:
    """A result is tables until it is closed, and pandas and xarray are bridges out of it."""

    def test_a_result_is_tables_and_pandas_and_xarray_are_bridges_out_of_it(
        self, dispatch_result: sps.types.Result, dispatch_yaml: Path
    ) -> None:
        """`to_pandas`, `to_dataarray` and `to_dataset` take `kind=`, one per call, `primal` by default."""
        table = dispatch_result.primal('p')
        assert table.columns == ['generator', 'snapshot', 'value'], 'the dimensions sorted by name, then the value'
        constraint = next(iter(sps.check(dispatch_yaml).constraints))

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
        assert set(dispatch_result.to_dataset(kind='dual').data_vars) == set(sps.check(dispatch_yaml).constraints), (
            'all of one kind by default, as to_dataset() is all of the variables'
        )

    def test_a_dataset_holds_every_variable_or_expression_by_default_each_over_its_own_dims(
        self, dispatch_table_inputs: dict[str, pl.DataFrame]
    ) -> None:
        pytest.importorskip('xarray')
        shed = {'dims': ['snapshot'], 'bounds': {'lower': 0}}
        spec = DISPATCH_SPEC | {'variables': DISPATCH_SPEC['variables'] | {'shed': shed}}
        spec['expressions'] = {'shed_twice': '2 * shed', 'total': 'sum(p, over=generator)'}
        with sps.solve(spec, dispatch_table_inputs) as result:
            variables, subset = result.to_dataset(), result.to_dataset('shed')
            expressions, named = result.to_dataset(kind='expression'), result.to_dataset('total', kind='expression')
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

    def test_a_closed_result_says_it_was_closed_and_what_was_read_before_stays_valid(
        self, dispatch_yaml: Path, dispatch_table_inputs: dict[str, pl.DataFrame]
    ) -> None:
        """Every reader says so before it says anything else; a table read before the close is its own data."""
        result = sps.solve(dispatch_yaml, dispatch_table_inputs, outputs=set(OUTPUTS))
        table, objective = result.primal('p'), result.objective
        result.close()
        assert table.height > 0, 'a table read before the close is its own data'
        assert result.objective == objective, 'and the outcome needs no model to report'
        readers = {'primal': 'p', 'evaluate': 'sum(p, over=generator)', 'dual_ray': 'power_balance'}
        kinds = ['dual', 'activity', 'slack', 'reduced_cost', 'variable_basis', 'constraint_basis']
        for reader, name in (readers | dict.fromkeys(kinds, 'x')).items():
            with pytest.raises(sps.errors.SpecsolveError, match='this result was closed'):
                getattr(result, reader)(name)
