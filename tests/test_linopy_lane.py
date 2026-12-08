"""The linopy lane: its verbs, its loader, its where evaluator, its notes; it holds no state and patches nothing."""

from __future__ import annotations

import datetime
import subprocess
import sys
import textwrap

import numpy as np
import polars as pl
import pytest
import yaml
from mathspec import program, to_spec

import specsolve as sps
from specsolve._api import attach_sources
from specsolve._sources import tidy_sources
from specsolve.errors import DataError, LanguageError, SpecsolveError
from tests.conftest import EXAMPLES_DIR, expanded, schema_of, sources_annotations
from tests.differential import differential
from tests.oracle import builder, linopy, loader, pd, specsolve_linopy, where, xr
from tests.piecewise_models import curve_table

DAYS = [datetime.date(2030, 1, d) for d in (1, 2, 3)]
INSTANTS = {'x': {'dtype': 'datetime', 'ordered': True}}

EXPRESSION_YAML = """
dimensions: {snapshot: {dtype: int, ordered: true}, generator: {dtype: str}}
parameters: {p_max: {dims: [generator]}, cost: {dims: [generator]}, load: {dims: [snapshot]}}
variables:
  p: {dims: [snapshot, generator], bounds: {lower: 0, upper: p_max}}
expressions:
  total_gen: sum(p, over=generator)
  spend: sum(p * cost, over=generator)
  squared: sum(p * p, over=generator)
  price: dual(balance)
constraints:
  balance: {dims: [snapshot], expression: total_gen == load}
objective: {sense: minimize, expression: 'sum(sum(p * cost, over=generator), over=snapshot)'}
"""

#: Distinct costs and no load at a capacity make the primal and the duals unique, so `price` compares lane to lane.
EXPRESSION_DATA = {
    'snapshot': [0, 1, 2],
    'generator': ['g1', 'g2'],
    'p_max': pd.Series({'g1': 100.0, 'g2': 100.0}),
    'cost': pd.Series({'g1': 10.0, 'g2': 20.0}),
    'load': pd.Series({0: 50.0, 1: 120.0, 2: 80.0}),
}

#: `p` absent where `p_max` is zero and declared `missing: 0`, and an entry only a nonlinear read tells from an affine one.
ZERO_ABSENCE_YAML = EXPRESSION_YAML.replace('p_max}}', 'p_max}, where: p_max > 0, missing: 0}').replace(
    '  price:', '  grown: sum(0.5 ** p, over=generator)\n  price:'
)

#: A curve whose `where:` reads `bp_x`, ragged on purpose: hydro states two breakpoints where the axis has four.
NARROWED_CURVE_YAML = """
dimensions: {snapshot: {dtype: int, ordered: true}, generator: {dtype: str}, bp: {dtype: int, ordered: true}}
parameters:
  p_max: {dims: [generator]}
  load: {dims: [snapshot]}
  bp_x: {dims: [generator, bp], missing: absent}
  bp_y: {dims: [generator, bp], missing: absent}
variables:
  p: {dims: [snapshot, generator], bounds: {lower: 0, upper: p_max}}
  op_cost: {dims: [snapshot, generator], bounds: {lower: 0}}
piecewise:
  cost_curve:
    along: bp
    dims: [snapshot, generator]
    where: bp_x
    links:
      p: [p, bp_x]
      op_cost: [op_cost, bp_y, ">="]
    method: convex
expressions:
  spend: sum(op_cost, over=generator)
constraints:
  balance: {dims: [snapshot], expression: 'sum(p, over=generator) == load'}
objective: {sense: minimize, expression: 'sum(sum(op_cost, over=generator), over=snapshot)'}
"""

#: `x` is bounded above by `ub`, which has a row at `a` alone.
BOUND_SPEC = {
    'dimensions': {'f': {'dtype': 'str'}},
    'parameters': {'ub': {'dims': ['f']}},
    'variables': {'x': {'dims': ['f'], 'bounds': {'lower': 0, 'upper': 'ub'}}},
    'constraints': {'c': {'dims': ['f'], 'expression': 'x <= 100'}},
    'objective': {'sense': 'maximize', 'expression': 'sum(x)'},
}
BOUND_DATA = {'f': ['a', 'b'], 'ub': pd.Series([10.0], index=pd.Index(['a'], name='f'))}

#: A dimension with no dtype and no labels, so only a source under its own key says which labels exist.
UNLABELLED = {
    'dimensions': {'g': {}},
    'parameters': {'cap': {'dims': ['g']}, 'cost': {'dims': ['g']}},
    'variables': {'x': {'dims': ['g'], 'bounds': {'lower': 0, 'upper': 'cap'}}},
    'objective': {'sense': 'maximize', 'expression': 'sum(x * cost)'},
}
UNLABELLED_DATA = {
    'cap': pd.Series({'wind': 40.0, 'gas': 100.0}).rename_axis('g'),
    'cost': pd.Series({'wind': 3.0, 'gas': 1.0}).rename_axis('g'),
}


def _program(dims=None, params=None) -> program.Program:
    return schema_of({'dimensions': dims or {}, 'parameters': params or {}}).program


def _master_coords(declared: program.Program, sources) -> dict:
    """The labels, through `tidy_sources`, which both lanes read data through."""
    return loader.dimension_coords(declared, tidy_sources(declared, sources))[0]


def _curve(**points: list[float]):
    """A breakpoint table from each generator's breakpoints in order."""
    return curve_table({(g, i): v for g, values in points.items() for i, v in enumerate(values)})


def _by_snapshot(table) -> dict[int, float]:
    return {int(k): float(v) for k, v in zip(table['snapshot'], table['value'], strict=True)}


class TestTheLaneIsAPureProducer:
    def test_the_lane_patches_nothing_and_builds_an_open_side_as_linopy_s_open_bound(self):
        """The lane patches nothing onto `linopy.Model`, takes `sources` as `_api.py` does, and leaves an open side open."""
        assert not hasattr(linopy.Model, 'from_yaml'), 'nothing is patched onto linopy.Model'
        assert not hasattr(linopy.Model, 'yaml'), 'nothing is patched onto linopy.Model'
        verbs = {'build': specsolve_linopy.build, 'evaluate': specsolve_linopy.evaluate}
        assert sources_annotations(verbs) == {'Mapping[str, Source]'}, (
            f'both lane verbs take sources as Mapping[str, Source], and these do not: {sources_annotations(verbs)}'
        )
        declared = program.Program(
            parameters={},
            variables={'p': program.Variable(('snapshot',), lower=None, upper=None)},
            constraints={},
            objective=None,
            dimensions={'snapshot': program.Dimension(ordered=True)},
        )
        model = linopy.Model()
        builder.build_model(model, declared, xr.Dataset(), {'snapshot': pd.Index([0, 1], name='snapshot')}, {})
        p = model.variables['p']
        assert (float(p.lower.min()), float(p.upper.max())) == (-np.inf, np.inf), (
            'an open side is the infinity on that side'
        )

    def test_in_a_fresh_process_the_lane_speaks_v1_and_agrees_with_the_package(self, tmp_path):
        """`tests/oracle.py` sets `semantics = 'v1'` at import, so both lanes are driven with nothing else imported."""
        spec = tmp_path / 'masked.yaml'
        spec.write_text(
            textwrap.dedent("""
                dimensions: {f: {dtype: str}}
                parameters:
                  gate: {dims: [f], dtype: bool, missing: false}
                  relmax: {dims: [f]}
                variables:
                  x: {dims: [f], bounds: {lower: 0, upper: 100}}
                  size: {dims: [f], where: gate, bounds: {lower: 0, upper: 50}}
                constraints:
                  env: {dims: [f], expression: "x - relmax * size <= 0"}
                objective: {sense: maximize, expression: "sum(x)"}
            """)
        )
        probe = textwrap.dedent(f"""
            import linopy, tests.linopy_lane as fkl
            print(linopy.options["semantics"])
            import warnings; warnings.simplefilter('ignore')
            import pandas as pd, polars as pl
            import specsolve as sps
            data = {{'f': ['a', 'b'], 'gate': pd.Series({{'a': True}}), 'relmax': pd.Series({{'a': 0.5, 'b': 0.5}})}}
            m = fkl.build({str(spec)!r}, data)
            m.solve(solver_name='highs', output_flag=False)
            native = sps.solve({str(spec)!r}, {{
                'f': ['a', 'b'],
                'gate': pl.DataFrame({{'f': ['a'], 'value': [True]}}),
                'relmax': pl.DataFrame({{'f': ['a', 'b'], 'value': [0.5, 0.5]}}),
            }})
            print(float(m.objective.value), native.objective)
        """)
        out = subprocess.run([sys.executable, '-c', probe], capture_output=True, text=True, check=True)
        semantics, objectives = out.stdout.splitlines()
        assert semantics == 'v1', f'the lane must select v1 on import, got {semantics!r}'
        linopy_lane, native = (float(v) for v in objectives.split())
        assert linopy_lane == pytest.approx(native), f'lanes disagree outside the harness: {linopy_lane} vs {native}'
        assert native == pytest.approx(125.0), 'the row the condition leaves out is dropped, leaving x[b] at its bound'


class TestTheLoaderReadsEveryShapeOntoTheLabels:
    @pytest.mark.parametrize(
        ('dims', 'sources', 'expected', 'kind'),
        [
            pytest.param({'x': {'dtype': 'int'}}, {'x': [10, 20]}, [10, 20], 'i', id='from-the-dimensions-own-key'),
            pytest.param(
                {'x': {}}, {'x': ['z', 'a', 'm'], 'a': {'z': 1.0}}, ['z', 'a', 'm'], 'O', id='in-source-order'
            ),
            pytest.param(
                INSTANTS,
                {'x': pd.Index(DAYS, name='x'), 'a': {DAYS[0]: 1.0}},
                pd.DatetimeIndex(DAYS),
                'M',
                id='dates-from-pandas',
            ),
            pytest.param(
                INSTANTS,
                {'x': pl.DataFrame({'x': DAYS}), 'a': {DAYS[0]: 1.0}},
                pd.DatetimeIndex(DAYS),
                'M',
                id='dates-from-polars',
            ),
            pytest.param(
                INSTANTS, {'x': DAYS, 'a': {DAYS[0]: 1.0}}, pd.DatetimeIndex(DAYS), 'M', id='dates-from-a-bare-list'
            ),
        ],
    )
    def test_the_labels_are_the_ones_the_source_brought(self, dims, sources, expected, kind):
        """A caller's labels are read in their own order, and `datetime.date` and `datetime64` are one instant."""
        labels = _master_coords(_program(dims, {'a': {'dims': ['x'], 'missing': 0}} if 'a' in sources else {}), sources)
        assert list(labels['x']) == list(expected), 'the labels arrive as given, in their own order'
        assert labels['x'].dtype.kind == kind, f'loaded as {labels["x"].dtype}'

    @pytest.mark.parametrize(
        ('declared', 'sources', 'select', 'expected', 'kind'),
        [
            pytest.param({'dims': ['x']}, {'x': [1, 2], 'a': 5.0}, {'x': 1}, 5.0, 'f', id='scalar-broadcasts'),
            pytest.param(
                {'dims': ['x']}, {'x': ['a', 'b'], 'a': {'a': 100, 'b': 60}}, {'x': 'a'}, 100.0, 'f', id='dict'
            ),
            pytest.param(
                {'dims': ['x']},
                {'x': ['a', 'b'], 'a': pd.Series([1.0, 2.0], index=pd.Index(['a', 'b'], name='x'))},
                {'x': 'b'},
                2.0,
                'f',
                id='series',
            ),
            pytest.param(
                {'dims': ['x']},
                {'x': [0, 1], 'a': pd.DataFrame({'x': [0, 1], 'value': [10.0, 20.0]})},
                {'x': 1},
                20.0,
                'f',
                id='tidy-table',
            ),
            pytest.param({'dims': ['x']}, {'x': [0, 1], 'a': [10.0, 20.0]}, {'x': 1}, 20.0, 'f', id='sequence'),
            pytest.param(
                {'dims': ['x']},
                {'x': [0, 1], 'a': pl.DataFrame({'x': [0, 1], 'value': [10.0, 20.0]})},
                {'x': 1},
                20.0,
                'f',
                id='a-polars-table',
            ),
            pytest.param(
                {'dims': ['x']},
                {'x': [0, 1], 'a': pl.LazyFrame({'x': [0, 1], 'value': [10.0, 20.0]})},
                {'x': 1},
                20.0,
                'f',
                id='a-polars-scan',
            ),
            pytest.param(
                {'dims': [], 'dtype': 'bool'}, {'a': pd.DataFrame({'value': [False]})}, {}, False, 'b', id='bool'
            ),
            pytest.param({'dims': [], 'dtype': 'str'}, {'a': pd.DataFrame({'value': ['a']})}, {}, 'a', 'U', id='str'),
            pytest.param({'dims': [], 'dtype': 'int'}, {'a': pd.DataFrame({'value': [3]})}, {}, 3, 'i', id='int'),
            pytest.param(
                {'dims': [], 'dtype': 'float'}, {'a': pd.DataFrame({'value': [2.5]})}, {}, 2.5, 'f', id='float'
            ),
        ],
    )
    def test_a_parameter_in_every_accepted_shape_loads(self, declared, sources, select, expected, kind):
        """A parameter with no dimensions keeps the dtype it declares; one with dimensions is a float."""
        dims = {d: {'dtype': 'int' if isinstance(sources[d][0], int) else 'str'} for d in declared['dims']}
        p = _program(dims, {'a': declared})
        tidy = tidy_sources(p, sources)
        loaded = loader.load_parameters(p, tidy, loader.dimension_coords(p, tidy)[0])['a'].sel(select)
        assert loaded.dtype.kind == kind, f'loaded as {loaded.dtype}'
        assert loaded.item() == expected

    @pytest.mark.parametrize(
        ('dims', 'params', 'data', 'match'),
        [
            pytest.param({'x': {'dtype': 'int'}}, {'a': {'dims': ['x']}}, {'x': [1]}, 'no data provided', id='missing'),
            pytest.param(
                {'x': {'dtype': 'int'}, 'y': {'dtype': 'int'}},
                {'a': {'dims': ['x']}},
                {
                    'x': [1],
                    'y': [2],
                    'a': pd.DataFrame({'x': [1], 'y': [2], 'value': [1.0]}).set_index(['x', 'y'])['value'],
                },
                'a pandas Series with a MultiIndex is not a source',
                id='a-multi-indexed-series',
            ),
            pytest.param(
                {'x': {'dtype': 'int'}},
                {'a': {'dims': ['x']}},
                {'x': [1], 'a': xr.DataArray([1], dims=['x'], coords={'x': [1]})},
                'not a source',
                id='a-dense-array',
            ),
            pytest.param(
                {'g': {'dtype': 'str'}},
                {'p': {'dims': ['g']}},
                {'g': ['a', 'b'], 'p': pd.Series([1.0], index=pd.Index(['z'], name='g'))},
                'that are not labels',
                id='unknown-coordinate',
            ),
        ],
    )
    def test_a_shape_that_is_no_source_is_refused(self, dims, params, data, match):
        p = _program(dims, params)
        with pytest.raises(ValueError, match=match):
            tidy, _ = attach_sources(p, data)
            loader.load_parameters(p, tidy, loader.dimension_coords(p, tidy)[0])


class TestTheWhereEvaluator:
    @pytest.mark.parametrize(
        ('condition', 'dims', 'expected'),
        [
            pytest.param(None, ('g',), True, id='no-where-is-a-scalar-true'),
            pytest.param('p_max', ('g',), [True, True, True], id='a-bare-parameter-is-an-existence-check'),
            pytest.param('p_max > 0', ('g',), [True, False, True], id='a-comparison-is-decided-per-coordinate'),
            pytest.param('t > 0', ('t',), [False, True, True], id='a-dimension-comparison-reads-the-coordinate'),
        ],
    )
    def test_a_condition_is_a_boolean_array_over_what_it_keeps(self, condition, dims, expected):
        """The linopy reading of a condition compiled through a whole model, since the resolver is the language's."""
        p_max = xr.DataArray([100, 0, 50], dims=['g'], coords={'g': ['wind', 'solar', 'gas']})
        dataset, coords = (
            (xr.Dataset({'p_max': p_max}), {'g': pd.Index(['wind', 'solar', 'gas'], name='g')})
            if dims == ('g',)
            else (xr.Dataset(), {'t': pd.Index([0, 1, 2], name='t')})
        )
        compiled = to_spec(
            {
                'dimensions': {d: {'dtype': 'int', 'ordered': True} if d == 't' else {'dtype': 'str'} for d in dims},
                'parameters': {'p_max': {'dims': list(dims)}} if dims == ('g',) else {},
                'variables': {
                    'x': {'dims': list(dims), 'where': condition or 'p_max', 'bounds': {'lower': 0, 'upper': 1}}
                },
                'objective': {'sense': 'minimize', 'expression': 'sum(x)'},
            }
        ).program
        node = compiled.variables['x'].where if condition else None
        context = where.EvaluationContext(dataset, coords, linopy.Model(), {}, compiled)
        mask = where.evaluate_where(node, context)
        assert mask.values.tolist() == expected, f'`{condition}` keeps {mask.values.tolist()}'


class TestAFailureNamesTheEntryAndTheFile:
    @pytest.mark.parametrize(
        ('tail', 'data', 'error', 'match', 'context'),
        [
            pytest.param(
                "    where: '<<<'\n", {'g': ['a']}, ValueError, 'Cannot parse the condition', "Variable 'p'", id='where'
            ),
            pytest.param(
                "constraints:\n  c:\n    dims: [g]\n    expression: 'p + 1'\n",
                {'g': ['a']},
                ValueError,
                'has no comparison operator',
                "Constraint 'c'",
                id='constraint-without-comparison',
            ),
            pytest.param(
                "objective:\n  expression: 'p == 1'\n",
                {'g': ['a']},
                ValueError,
                'holds a comparison operator',
                'The objective',
                id='objective-with-comparison',
            ),
            pytest.param(
                "constraints:\n  c:\n    dims: []\n    expression: '1 <= 2'\n",
                {'g': ['a']},
                ValueError,
                'decides nothing',
                "Constraint 'c'",
                id='a-comparison-with-no-variable-in-it',
            ),
            pytest.param(
                "parameters:\n  cap: {dims: [g]}\nconstraints:\n  c:\n    dims: [g]\n    expression: 'p <= cap'\n",
                {'g': ['a'], 'cap': pd.Series([], index=pd.Index([], name='g', dtype='object'), dtype='float64')},
                DataError,
                'has no row at g=a',
                "parameter 'cap'",
                id='a-parameter-the-data-misses-so-only-the-attach-sees-it',
            ),
            pytest.param(
                'constraints:\n  cap:\n    dims: [g]\n    expression: pp <= 100\n',
                {},
                LanguageError,
                "'pp' not found",
                "Constraint 'cap'",
                id='a-typo-fails-before-any-data-is-read',
            ),
        ],
    )
    def test_a_failure_names_the_entry_and_the_file(self, tmp_path, tail, data, error, match, context):
        bad = tmp_path / 'bad.yaml'
        bad.write_text('dimensions:\n  g: {dtype: str}\nvariables:\n  p:\n    dims: [g]\n' + tail)

        with pytest.raises(error, match=match) as raised:
            specsolve_linopy.build(bad, data)

        notes = getattr(raised.value, '__notes__', [])
        assert context in str(raised.value) or any(context in n for n in notes), f'{context} is named nowhere'
        assert any(f"while loading YAML '{bad}'" in n for n in notes), f'the file is named in no note: {notes}'


class TestBothLanesAgree:
    @pytest.mark.parametrize(
        ('spec', 'sources', 'objective', 'signs'),
        [
            pytest.param(
                {
                    'dimensions': {'i': {'dtype': 'int'}},
                    'parameters': {'on': {'dims': [], 'dtype': 'bool'}},
                    'variables': {
                        'x': {'dims': ['i'], 'bounds': {'lower': 1, 'upper': 5}, 'where': 'on'},
                        'y': {'dims': ['i'], 'bounds': {'lower': 2, 'upper': 5}},
                    },
                    'objective': {'sense': 'minimize', 'expression': 'sum(x) + sum(y)'},
                },
                {'i': [1, 2], 'on': switch},
                objective,
                {},
                id=f'a-where-on-a-scalar-bool-{label}',
            )
            for label, switch, objective in (('on', True, 6.0), ('off', False, 4.0))
        ]
        + [
            pytest.param(
                BOUND_SPEC | {'parameters': {'ub': {'dims': ['f'], 'missing': 0}}},
                BOUND_DATA,
                10.0,
                {},
                id='a-missing-bound-declared-zero-caps-at-zero',
            ),
            pytest.param(
                {
                    'dimensions': {'g': {'dtype': 'str'}},
                    'parameters': {'cap': {'dims': ['g']}, 'cost': {'dims': ['g']}},
                    'variables': {'p': {'dims': ['g'], 'bounds': {'lower': 0, 'upper': 100}}},
                    'constraints': {'limit': {'dims': ['g'], 'expression': 'cap >= p'}},
                    'objective': {'sense': 'maximize', 'expression': 'sum(cost * p, over=g)'},
                },
                {'g': ['a', 'b'], 'cap': {'a': 10.0, 'b': 20.0}, 'cost': {'a': 1.0, 'b': 1.0}},
                30.0,
                {'limit': {'<='}},
                id='a-constraint-carrying-its-terms-on-the-right-1534',
            ),
        ],
    )
    def test_both_lanes_reach_the_objective(self, spec, sources, objective, signs):
        """A `False` with no dimensions is a false condition; a `missing: 0` bound is zero; `cap >= p` builds (#1534)."""
        with differential(spec, sources) as agreed:
            assert agreed.oracle == pytest.approx(objective), f'both lanes reach {objective}'
            for name, sign in signs.items():
                assert set(np.unique(agreed.model.constraints[name].sign.values)) == sign, (
                    f'the swap flips the sense with it: {name} is built as {sign}'
                )

    @pytest.mark.parametrize('shape', ['pandas', 'polars-and-a-parquet-path'])
    def test_one_set_of_sources_reaches_both_lanes_and_they_agree_variable_by_variable(
        self, shape, dispatch_inputs, dispatch_table_inputs, tmp_path
    ):
        """One `sources` mapping reaches either lane unchanged, and the lanes agree per variable, not only in total (#60)."""
        sources = dispatch_inputs
        if shape == 'polars-and-a-parquet-path':
            dispatch_table_inputs['load'].write_parquet(tmp_path / 'load.parquet')
            sources = {**dispatch_table_inputs, 'load': tmp_path / 'load.parquet'}

        with differential(EXAMPLES_DIR / 'dispatch.yaml', sources, lp=True) as run:
            linopy_p = run.model.solution['p'].to_dataframe(name='value').reset_index()
            rel_p = run.result.to_pandas('p')
            merged = linopy_p.merge(rel_p, on=['snapshot', 'generator'], suffixes=('_linopy', '_rel'))
            assert run.result.primal('p').height == len(merged) == len(rel_p) > 0, (
                'nothing is absent here, so the rows align 1:1'
            )
            assert float(run.model.variables['p'].labels.count()), 'the linopy lane built no variables'
            assert np.allclose(merged['value_linopy'], merged['value_rel'], atol=1e-6), 'the lanes agree per variable'

    @pytest.mark.parametrize(
        ('spec', 'sources', 'error', 'match', 'verb'),
        [
            pytest.param(
                {
                    'dimensions': {'t': {'dtype': 'int', 'ordered': True}},
                    'parameters': {'eff': {'dims': ['t']}},
                    'variables': {'x': {'dims': ['t'], 'bounds': {'lower': 0, 'upper': 5}}},
                    'constraints': {'c': {'dims': ['t'], 'expression': 'x <= shift(eff, along=t, offset=1)'}},
                    'objective': {'sense': 'maximize', 'expression': 'sum(x)'},
                },
                {'eff': {0: 1.0, 1: 2.0, 2: 3.0}},
                LanguageError,
                'vacated positions',
                'check',
                id='a-shift-over-data-the-compile-step-refuses',
            ),
            pytest.param(
                BOUND_SPEC,
                BOUND_DATA,
                DataError,
                "parameter 'ub' has no row at f=b",
                'build',
                id='a-bound-the-data-does-not-cover-313',
            ),
            pytest.param(
                UNLABELLED, UNLABELLED_DATA, DataError, "dimension 'g' has no labels", 'build', id='no-labels-at-all'
            ),
        ],
    )
    def test_both_lanes_refuse_it_in_one_sentence(self, spec, sources, error, match, verb):
        """One `as_program` and one attach, both lanes: a refusal fires on either, in the same words (#313)."""
        with pytest.raises(error, match=match) as relational:
            if verb == 'check':
                sps.check(spec)
            else:
                sps.build(spec, dict(sources)).close()
        with pytest.raises(error, match=match) as linopy_lane:
            specsolve_linopy.build(spec, dict(sources))
        assert str(relational.value) == str(linopy_lane.value), 'one refusal, one wording, whichever lane was asked'

    @pytest.mark.parametrize(
        ('text', 'data', 'name', 'each'),
        [
            pytest.param(EXPRESSION_YAML, EXPRESSION_DATA, 'total_gen', None, id='referenced-by-a-constraint'),
            pytest.param(EXPRESSION_YAML, EXPRESSION_DATA, 'spend', None, id='declared-but-never-referenced'),
            pytest.param(EXPRESSION_YAML, EXPRESSION_DATA, 'squared', None, id='degree-two-the-math-never-reads'),
            pytest.param(EXPRESSION_YAML, EXPRESSION_DATA, 'price', None, id='reading-a-dual'),
            pytest.param(
                ZERO_ABSENCE_YAML,
                {**EXPRESSION_DATA, 'p_max': pd.Series({'g1': 200.0, 'g2': 0.0})},
                'grown',
                1.0,
                id='an-absent-slot-declared-zero-under-a-nonlinear-read',
            ),
            pytest.param(
                NARROWED_CURVE_YAML,
                {
                    'snapshot': [0],
                    'generator': ['hydro', 'gas'],
                    'bp': [0, 1, 2, 3],
                    'p_max': pd.Series({'hydro': 40.0, 'gas': 80.0}),
                    'load': pd.Series([50.0], index=pd.RangeIndex(1, name='snapshot')),
                    'bp_x': _curve(hydro=[0.0, 40.0], gas=[0.0, 20.0, 50.0, 80.0]),
                    'bp_y': _curve(hydro=[0.0, 200.0], gas=[0.0, 150.0, 450.0, 900.0]),
                },
                'spend',
                None,
                id='over-a-narrowed-curve',
            ),
        ],
    )
    def test_both_lanes_read_one_value_of_a_named_expression(self, tmp_path, text, data, name, each):
        """`result.evaluate(name)` and the lane's `evaluate` read one value (#562); `0.5 ** p` reads 1 at a zero."""
        path = tmp_path / 'expressions.yaml'
        path.write_text(text)
        spec = expanded(path) if 'piecewise' in text else path
        with differential(path, data) as run:
            got = _by_snapshot(run.result.evaluate(name))
            theirs = specsolve_linopy.evaluate(run.model, spec, name, dict(data)).to_series()
            want = {int(k): float(v) for k, v in theirs.items()}
            assert got == pytest.approx(want), f"the two lanes disagree about named expression '{name}'"
            if each is not None:
                assert all(v == pytest.approx(each) for v in want.values()), f'each snapshot reads {each}'


class TestWhatTheLaneTakesAndRefuses:
    @pytest.mark.parametrize('form', ['a-path', 'a-mapping', 'a-loaded-model'])
    def test_the_lane_takes_a_model_the_same_three_ways_the_runner_does(self, tmp_path, form):
        """`sps.build` and this take the same first argument, so neither decides the lane (#845)."""
        path = tmp_path / 'm.yaml'
        path.write_text(yaml.safe_dump(UNLABELLED))
        spec = {'a-path': path, 'a-mapping': UNLABELLED, 'a-loaded-model': schema_of(UNLABELLED)}[form]
        labelled = {**UNLABELLED_DATA, 'g': pd.DataFrame({'g': ['wind', 'gas']})}
        assert 'x' in specsolve_linopy.build(spec, labelled).variables, (
            'the same file, whichever way it was handed over'
        )

    def test_the_lane_values_a_written_expression_and_refuses_what_it_cannot_value(self, tmp_path):
        """An expression string reads as its declared name; a compiled Program and a MIP's dual are refused."""
        path = tmp_path / 'expressions.yaml'
        path.write_text(EXPRESSION_YAML)
        m = specsolve_linopy.build(path, dict(EXPRESSION_DATA))
        m.solve(solver_name='highs')
        written = specsolve_linopy.evaluate(m, path, 'sum(p, over=generator)', dict(EXPRESSION_DATA))
        declared = specsolve_linopy.evaluate(m, path, 'total_gen', dict(EXPRESSION_DATA))
        assert float(written.sum()) == pytest.approx(float(declared.sum())), 'one expression, one value'
        with pytest.raises(SpecsolveError, match='compiled Program'):
            specsolve_linopy.evaluate(m, to_spec(path).program, 'total_gen', dict(EXPRESSION_DATA))

        integer = tmp_path / 'integer.yaml'
        integer.write_text(EXPRESSION_YAML.replace('p_max}}', 'p_max}, domain: integer}'))
        built = specsolve_linopy.build(integer, dict(EXPRESSION_DATA))
        built.solve(solver_name='highs')
        with pytest.raises(SpecsolveError, match='duals are undefined'):
            specsolve_linopy.evaluate(built, integer, 'price', dict(EXPRESSION_DATA))
        assert float(specsolve_linopy.evaluate(built, integer, 'spend', dict(EXPRESSION_DATA)).sum()) > 0, (
            'the refusal is per entry: the affine one still reads'
        )

    def test_a_construct_this_lane_cannot_build_is_refused_in_its_own_words(self):
        """A bare parameter term in the objective, which linopy does not hold; the relational lane builds it (#894)."""
        spec = {
            'dimensions': {'t': {'dtype': 'int', 'ordered': True}},
            'parameters': {'standing': {'dims': []}},
            'variables': {'x': {'dims': ['t'], 'bounds': {'lower': 0, 'upper': 1}}},
            'objective': {'sense': 'minimize', 'expression': 'sum(x) + standing'},
        }
        assert sps.solve(spec, {'t': [0, 1], 'standing': 5.0}).objective == pytest.approx(5.0), (
            'the relational lane builds it, so the model is not the problem'
        )
        with pytest.raises(loader.OracleCannotBuildError) as refusal:
            specsolve_linopy.build(spec, {'t': [0, 1], 'standing': 5.0})
        assert str(refusal.value) == builder.OBJECTIVE_CONSTANT_IS_A_LANE_GAP, (
            "the sentence is the lane's own, which is the whole of the fix"
        )
