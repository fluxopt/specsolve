"""The linopy lane meets the relational one on a source shape and a constraint spelling only it can mis-read."""

from __future__ import annotations

import subprocess
import sys
import textwrap
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import polars as pl
import pytest
from mathspec import program

import specsolve as sps
from specsolve._api import attach_sources
from specsolve._sources import tidy_sources
from specsolve.errors import DataError, LanguageError, NoSolutionError, SpecsolveError
from tests.conftest import EXAMPLES_DIR, expanded, schema_of, sources_annotations
from tests.differential import differential
from tests.models import COMMITMENT_YAML, DIAGNOSTICS_SCALING, DIAGNOSTICS_SCALING_SOURCES
from tests.oracle import builder, linopy, loader, operators, pd, specsolve_linopy, where, xr
from tests.piecewise_models import curve_table

if TYPE_CHECKING:
    from mathspec.spec import Spec

FEASIBILITY = Path('tests/frozen/models/objective_feasibility.yaml')
ACTIVITY_RTOL = 1e-9
ACTIVITY_ONLY = frozenset({'activity'})

SCALAR_GATE = {
    'dimensions': {'i': {'dtype': 'int'}},
    'parameters': {'on': {'dims': [], 'dtype': 'bool'}},
    'variables': {
        'x': {'dims': ['i'], 'bounds': {'lower': 1, 'upper': 5}, 'where': 'on'},
        'y': {'dims': ['i'], 'bounds': {'lower': 2, 'upper': 5}},
    },
    'objective': {'sense': 'minimize', 'expression': 'sum(x) + sum(y)'},
}

TERMS_ON_THE_RIGHT = {
    'dimensions': {'g': {'dtype': 'str'}},
    'parameters': {'cap': {'dims': ['g']}},
    'variables': {'p': {'dims': ['g'], 'bounds': {'lower': 0, 'upper': 100}}},
    'constraints': {'limit': {'dims': ['g'], 'expression': 'cap >= p'}},
    'objective': {'sense': 'maximize', 'expression': 'sum(p, over=g)'},
}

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
_BOUND_SPEC = """
    dimensions:
      f: {dtype: str}
    parameters:
      ub: {dims: [f]}
    variables:
      x: {dims: [f], bounds: {lower: 0, upper: ub}}
    constraints:
      c:
        dims: [f]
        expression: x <= 100
    objective:
      sense: maximize
      expression: sum(x)
"""

_BOUND_DATA = {'f': ['a', 'b'], 'ub': pd.Series([10.0], index=pd.Index(['a'], name='f'))}


def _curve(**points: list[float]):
    """A breakpoint table from each generator's breakpoints in order."""
    return curve_table({(g, i): v for g, values in points.items() for i, v in enumerate(values)})


def _by_snapshot(table) -> dict[int, float]:
    return {int(k): float(v) for k, v in zip(table['snapshot'], table['value'], strict=True)}


class TestBothLanesReadTheSameModel:
    @pytest.mark.parametrize(
        ('spec', 'sources', 'objective'),
        [
            pytest.param(SCALAR_GATE, {'i': [1, 2], 'on': True}, 6.0, id='a-scalar-bool-condition-that-holds'),
            pytest.param(SCALAR_GATE, {'i': [1, 2], 'on': False}, 4.0, id='a-scalar-bool-condition-that-is-false'),
            pytest.param(
                TERMS_ON_THE_RIGHT,
                {'g': ['a', 'b'], 'cap': {'a': 10.0, 'b': 20.0}},
                30.0,
                id='a-constraint-carrying-its-terms-on-the-right-1534',
            ),
        ],
    )
    def test_both_lanes_reach_the_objective(self, spec, sources, objective):
        """A Python `False` with no dimensions is a false condition, and `cap >= p` builds with its sense flipped (#1534)."""
        with differential(spec, sources) as agreed:
            assert agreed.oracle == pytest.approx(objective), f'both lanes reach {objective}'

    def test_a_dense_array_is_no_source(self):
        spec = {**TERMS_ON_THE_RIGHT, 'constraints': {}}
        with pytest.raises(DataError, match=r'an xarray\.DataArray is not a source'):
            sps.build(spec, {'g': ['a'], 'cap': xr.DataArray([1.0], dims=['g'], coords={'g': ['a']})})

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

    def test_activity_matches_the_linopy_lane(self, dispatch_yaml, dispatch_inputs):
        """The linopy lane has no accessor, so its half is ``lhs`` evaluated at the solution."""
        data = dispatch_inputs
        with differential(dispatch_yaml, data, outputs=ACTIVITY_ONLY) as run:
            oracle = run.model.constraints['power_balance'].lhs.solution
            expected = pd.Series(np.asarray(oracle), index=np.asarray(oracle.indexes['snapshot'])).sort_index()
            actual = run.result.activity('power_balance').sort('snapshot')['value'].to_numpy()
            assert actual == pytest.approx(expected.to_numpy(), rel=ACTIVITY_RTOL), (
                "the activity is the value of the linopy lane's row terms at the solution"
            )


class TestAnInfeasibleSolveHasNoActivityToRead:
    def test_infeasible_solve_refuses_activity(self, dispatch_yaml, dispatch_inputs):
        """No values at all is the refusal `primal` shares — same class, same gate."""
        data = dispatch_inputs
        data = dict(data, load=pd.Series(1e6, index=data['snapshot']))  # more than every generator together

        with sps.solve(dispatch_yaml, data, outputs=ACTIVITY_ONLY) as result:
            assert not result.has_primal, 'a load past every generator leaves no values'
            with pytest.raises(NoSolutionError, match='cannot read the activity'):
                result.activity('power_balance')


class TestAModelWithNoObjective:
    def test_both_lanes_build_it_and_the_file_writes_an_empty_objective(self, tmp_path: Path) -> None:
        """The constraint is the whole model, so it binds; the answer is a point at the zero the sink was handed (#845)."""
        spec = Path('tests/frozen/models/objective_feasibility.yaml')
        sources = {'g': ['wind', 'gas'], 'cap': {'wind': 40.0, 'gas': 100.0}, 'need': 90.0}
        assert 'meet' in specsolve_linopy.build(spec, sources).constraints, 'the linopy lane built the same file'
        with sps.solve(spec, sources) as result:
            assert result.primal('x')['value'].sum() == pytest.approx(90.0), 'the constraint binds'
        assert 'obj:\n\ns.t.' in sps.write(spec, sources, tmp_path / 'f.lp').read_text(), 'an empty objective section'

    def test_a_model_with_no_objective_is_a_feasibility_problem(self, tmp_path):
        """Both lanes build it, and the answer is a point, not an optimum, at the zero the sink was handed (#845)."""
        sources = {'g': ['wind', 'gas'], 'cap': {'wind': 40.0, 'gas': 100.0}, 'need': 90.0}

        linopy_lane = specsolve_linopy.build(FEASIBILITY, sources)
        assert 'meet' in linopy_lane.constraints, 'the linopy lane built the same file'

        with sps.solve(FEASIBILITY, sources) as result:
            assert result.is_ok, 'the constraints can be met, so this is not a failed solve'
            assert result.objective == 0.0, 'nothing was optimised, so the objective is the zero it was given'
            served = result.primal('x')['value'].sum()
            assert served == pytest.approx(90.0), 'the constraint is the whole model, so it binds'

        lp = sps.write(FEASIBILITY, sources, tmp_path / 'feasibility.lp')
        assert 'obj:\n\ns.t.' in lp.read_text(), 'the objective section is written, and is empty'


class TestTheLaneRefusesADualOfAMixedIntegerModel:
    def test_the_dual_is_refused_and_the_affine_entry_still_reads(self, tmp_path: Path) -> None:
        """HiGHS stores a zero dual on every row of a mixed-integer model, so the lane refuses to read one."""
        integer = tmp_path / 'integer.yaml'
        integer.write_text(EXPRESSION_YAML.replace('p_max}}', 'p_max}, domain: integer}'))
        built = specsolve_linopy.build(integer, dict(EXPRESSION_DATA))
        built.solve(solver_name='highs')
        with pytest.raises(SpecsolveError, match='duals are undefined for a mixed-integer model'):
            specsolve_linopy.evaluate(built, integer, 'price', dict(EXPRESSION_DATA))
        assert float(specsolve_linopy.evaluate(built, integer, 'spend', dict(EXPRESSION_DATA)).sum()) > 0, (
            'the refusal is per entry: the affine one still reads'
        )


DUAL_RTOL = 1e-9


class TestADualAgreesWithTheLinopyLane:
    def test_dual_matches_the_linopy_lane(self, dispatch_yaml, dispatch_inputs):
        """The price at each snapshot, both lanes, same sign and same magnitude."""
        data = dispatch_inputs

        with differential(dispatch_yaml, data) as run:
            got = run.result.dual('power_balance')

            assert got.columns == ['snapshot', 'value'], 'a dual is tidy over the dimensions of its constraint'
            assert got.height == len(data['snapshot']), 'one price per snapshot'

            oracle = run.model.constraints['power_balance'].dual
            expected = pd.Series(np.asarray(oracle), index=np.asarray(oracle.indexes['snapshot']))
            actual = got.sort('snapshot')['value'].to_numpy()

            assert actual == pytest.approx(expected.sort_index().to_numpy(), rel=DUAL_RTOL), (
                'both lanes price each snapshot alike, to solver precision'
            )

            assert set(np.round(actual, 6)) <= set(np.round(data['cost'].to_numpy(), 6)), (
                'a price is what the marginal unit costs: with distinct costs and a binding balance, '
                'every dual sits on one of the generator costs'
            )

    def test_dual_respects_the_where_condition(self, dispatch_yaml, dispatch_inputs):
        """Duals are a label join, so a row a condition leaves out is absent — never a zero."""
        data = dispatch_inputs
        trimmed = dict(data, snapshot=data['snapshot'][:12], load=data['load'].iloc[:12])

        with differential(dispatch_yaml, trimmed) as run:
            got = run.result.dual('power_balance')
            assert got.height == 12
            assert sorted(got['snapshot'].to_list()) == list(range(12))


class TestADualThatIsNotThereIsRefusedOnTheRelationalLane:
    def test_milp_refuses_duals_and_names_the_variable(self, commitment_inputs):
        """Integrality is decidable from the program, so the message says which (#78)."""
        data = commitment_inputs

        with differential(COMMITMENT_YAML, data) as run:
            with pytest.raises(SpecsolveError) as excinfo:
                run.result.dual('balance')

            message = str(excinfo.value)
            assert 'mixed-integer' in message
            assert "'u'" in message, 'the refusal should name the non-continuous variable'
            assert len(run.result.primal('u')) > 0, 'the primal is still perfectly readable — only duals are undefined'

    def test_infeasible_solve_refuses_duals(self, dispatch_yaml, dispatch_inputs):
        """No values at all is the *other* refusal: `NoSolutionError`, the one `primal` shares."""
        data = dispatch_inputs
        data = dict(data, load=pd.Series(1e6, index=data['snapshot']))

        with sps.solve(dispatch_yaml, data) as result:
            assert not result.has_primal, 'a load past every generator leaves no values'
            assert result.termination_condition == 'infeasible'

            with pytest.raises(NoSolutionError, match='cannot read the dual'):
                result.dual('power_balance')
            with pytest.raises(NoSolutionError):
                result.primal('p')


class TestTheCoefficientRangeAgreesWithTheLinopyLane:
    def test_the_largest_magnitude_agrees_with_the_oracle(self):
        """linopy answers the same question per constraint, and the two must not drift."""
        with differential(DIAGNOSTICS_SCALING, DIAGNOSTICS_SCALING_SOURCES) as run:
            ours = {
                row['constraint']: row['largest'] for row in run.relational.diagnostics().coefficient_range.to_dicts()
            }
            theirs = run.model.constraints.coefficientrange

        for name, largest in ours.items():
            expected = max(abs(theirs.loc[name, 'min']), abs(theirs.loc[name, 'max']))
            assert largest == pytest.approx(expected), f"the lanes disagree on the widest coefficient in '{name}'"


class TestTheLinopyGrouper:
    def test_a_grouped_parameter_reads_zero_where_no_member_lands(self):
        """The combination the unstack invents is an empty sum and not a NaN, checked here since no model reaches it."""
        generator = pd.Index(['g1', 'g2'], name='generator')
        cost = xr.DataArray([1.0, 2.0], coords=[generator])
        of_bus = xr.DataArray(['a', 'b'], coords=[generator])
        of_tech = xr.DataArray(['wind', 'sun'], coords=[generator])
        labels = {'bus': pd.Index(['a', 'b'], name='bus'), 'technology': pd.Index(['wind', 'sun'], name='technology')}

        grouped = operators.operator_grouped_sum(cost, (of_bus, of_tech), into=('bus', 'technology'), labels=labels)

        assert grouped.to_series().to_dict() == {
            ('a', 'wind'): 1.0,
            ('a', 'sun'): 0.0,
            ('b', 'wind'): 0.0,
            ('b', 'sun'): 2.0,
        }, 'the two combinations nobody sits at are zero-length sums, and a zero-length sum is 0'


@pytest.fixture
def yaml_file(tmp_path):
    """Write YAML text to a file — the only shape the linopy lane accepts."""

    def write(text: str, name: str = 'm.yaml'):
        path = tmp_path / name
        path.write_text(textwrap.dedent(text).lstrip())
        return path

    return write


class TestTheLaneIsAPureProducer:
    def test_a_side_the_program_leaves_open_builds_as_linopy_s_open_bound(self):
        """A program says an open side is `None`, and linopy takes an infinity there."""
        declared = program.Program(
            parameters={},
            variables={'p': program.Variable(('snapshot',), lower=None, upper=None)},
            constraints={},
            objective=None,
            dimensions={'snapshot': program.Dimension(ordered=True)},
        )
        model = linopy.Model()
        builder.build_model(
            where.EvaluationContext(xr.Dataset(), {'snapshot': pd.Index([0, 1], name='snapshot')}, model, {}, declared)
        )
        p = model.variables['p']
        assert (float(p.lower.min()), float(p.upper.max())) == (-np.inf, np.inf), (
            'an open side is the infinity on that side'
        )

    def test_nothing_is_patched_onto_linopy_model(self):
        """Importing specsolve_linopy must not touch linopy.Model."""
        assert not hasattr(linopy.Model, 'from_yaml'), 'the lane puts no constructor on linopy.Model'
        assert not hasattr(linopy.Model, 'yaml'), 'the lane puts no attribute on linopy.Model'

    def test_the_lane_takes_sources_as_the_one_type(self):
        """The lane's two verbs annotate ``sources`` the way every verb in ``_api.py`` does."""
        verbs = {'build': specsolve_linopy.build, 'evaluate': specsolve_linopy.evaluate}
        assert sources_annotations(verbs) == {'Mapping[str, Source]'}, (
            f'both lane verbs take sources as Mapping[str, Source], and these do not: {sources_annotations(verbs)}'
        )


# ---------------------------------------------------------------------------
# loader: master coords and parameter coercion
# ---------------------------------------------------------------------------


def _schema(dims=None, params=None) -> Spec:
    raw = {}
    if dims:
        raw['dimensions'] = dims
    if params:
        raw['parameters'] = params
    return schema_of(raw)


def _program(schema: Spec):
    """The program the loader reads its entries off, as a build makes one."""

    return schema.program


def _master_coords(schema: Spec, sources=None) -> dict:
    """The labels, through `tidy_sources`, which both lanes read data through."""
    return loader.dimension_coords(_program(schema), tidy_sources(_program(schema), sources or {}))[0]


class TestTheLoaderReadsADimensionsLabelsOffItsSource:
    def test_labels_come_from_the_source_under_the_dimensions_own_key(self):
        assert list(_master_coords(_schema(dims={'x': {'dtype': 'int'}}), {'x': [10, 20]})['x']) == [10, 20], (
            'the labels are the ones the source holds under the key `x`'
        )

    def test_a_dimension_with_no_labels_is_refused(self):
        """The labels are the authority, and both lanes refuse a dimension without them in the same sentence."""
        schema = _schema(dims={'x': {}}, params={'a': {'dims': ['x']}})

        with pytest.raises(ValueError, match="dimension 'x' has no labels"):
            _master_coords(schema, {'a': {'wind': 1.0}})

    def test_the_labels_keep_the_order_they_arrived_in(self):
        """A caller's labels are read in their own order on both lanes."""
        schema = _schema(dims={'x': {}}, params={'a': {'dims': ['x'], 'missing': 0}})
        labels = _master_coords(schema, {'x': ['z', 'a', 'm'], 'a': {'z': 1.0}})['x']

        assert list(labels) == ['z', 'a', 'm'], 'source order, not sorted'

    @pytest.mark.parametrize('spelling', ['pandas', 'polars', 'a bare list'])
    def test_a_temporal_axis_is_the_same_instant_whichever_library_brought_it(self, spelling):
        """`datetime.date` out of pandas and `datetime64` out of polars are one label."""
        import datetime

        days = [datetime.date(2030, 1, d) for d in (1, 2, 3)]
        sources = {
            'pandas': pd.Index(days, name='t'),
            'polars': pl.DataFrame({'t': days}),
            'a bare list': days,
        }
        schema = _schema(
            dims={'t': {'dtype': 'datetime', 'ordered': True}}, params={'a': {'dims': ['t'], 'missing': 0}}
        )

        labels = _master_coords(schema, {'t': sources[spelling], 'a': {days[0]: 1.0}})['t']

        assert labels.dtype.kind == 'M', f'labels from {spelling} read as the instants they hold'
        assert list(labels) == list(pd.DatetimeIndex(days)), 'and as the same three of them'


class TestTheLoaderTakesEveryShapeOfAParameter:
    """Every shape a user may hand a parameter, coerced onto the master coords."""

    @pytest.mark.parametrize(
        ('values', 'data', 'select', 'expected'),
        [
            pytest.param([1, 2], 5.0, {'x': 1}, 5.0, id='scalar-broadcasts'),
            pytest.param(['a', 'b'], {'a': 100, 'b': 60}, {'x': 'a'}, 100.0, id='dict'),
            pytest.param(
                ['a', 'b'],
                pd.Series([1.0, 2.0], index=pd.Index(['a', 'b'], name='x')),
                {'x': 'b'},
                2.0,
                id='series',
            ),
            pytest.param(
                [0, 1],
                pd.DataFrame({'x': [0, 1], 'value': [10.0, 20.0]}),
                {'x': 1},
                20.0,
                id='tidy-table',
            ),
            pytest.param([0, 1], [10.0, 20.0], {'x': 1}, 20.0, id='sequence'),
            pytest.param(
                [0, 1],
                pl.DataFrame({'x': [0, 1], 'value': [10.0, 20.0]}),
                {'x': 1},
                20.0,
                id='a-polars-table',
            ),
            pytest.param(
                [0, 1],
                pl.LazyFrame({'x': [0, 1], 'value': [10.0, 20.0]}),
                {'x': 1},
                20.0,
                id='a-polars-scan',
            ),
        ],
    )
    def test_accepted_shapes(self, values, data, select, expected):
        dtype = 'int' if isinstance(values[0], int) else 'str'
        s = _schema(dims={'x': {'dtype': dtype}}, params={'a': {'dims': ['x']}})
        tidy = tidy_sources(_program(s), {'x': values, 'a': data})
        ds = loader.load_parameters(_program(s), tidy, loader.dimension_coords(_program(s), tidy)[0])
        assert float(ds['a'].sel(**select)) == expected

    @pytest.mark.parametrize(
        ('dtype', 'value', 'kind'),
        [
            pytest.param('bool', False, 'b', id='bool'),
            pytest.param('str', 'a', 'U', id='str'),
            pytest.param('int', 3, 'i', id='int'),
            pytest.param('float', 2.5, 'f', id='float'),
        ],
    )
    def test_a_dims_less_parameter_keeps_the_dtype_it_declares(self, dtype, value, kind):
        s = _schema(params={'a': {'dims': [], 'dtype': dtype}})
        tidy = tidy_sources(_program(s), {'a': pd.DataFrame({'value': [value]})})
        ds = loader.load_parameters(_program(s), tidy, loader.dimension_coords(_program(s), tidy)[0])
        assert ds['a'].dtype.kind == kind, f'declared {dtype}, loaded as {ds["a"].dtype}'
        assert ds['a'].item() == value

    @pytest.mark.parametrize(
        ('dims', 'params', 'data', 'match'),
        [
            pytest.param(
                {'x': {'dtype': 'int'}},
                {'a': {'dims': ['x']}},
                {'x': [1]},
                'no data provided',
                id='missing-required',
            ),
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
    def test_refused_shapes(self, dims, params, data, match):
        s = _schema(dims=dims, params=params)
        with pytest.raises(ValueError, match=match):
            tidy, _ = attach_sources(_program(s), data)
            loader.load_parameters(_program(s), tidy, loader.dimension_coords(_program(s), tidy)[0])


@pytest.fixture
def gens():
    """A dataset and its master coords, with one generator left absent by p_max."""
    ds = xr.Dataset({'p_max': xr.DataArray([100, 0, 50], dims=['g'], coords={'g': ['wind', 'solar', 'gas']})})
    return ds, {'g': pd.Index(['wind', 'solar', 'gas'], name='g')}


def _compiled(text, parameters=('p_max',), dimensions=('g',)):
    """The program a model with condition *text* compiles to, and that condition.

    Through a whole model, because the resolver is the language's.
    """
    from mathspec import to_spec

    spec = {
        'dimensions': {d: {'dtype': 'int', 'ordered': True} if d == 't' else {'dtype': 'str'} for d in dimensions},
        'parameters': {name: {'dims': list(dimensions)} for name in parameters},
        'variables': {'x': {'dims': list(dimensions), 'where': text, 'bounds': {'lower': 0, 'upper': 1}}},
        'objective': {'sense': 'minimize', 'expression': 'sum(x)'},
    }
    program = to_spec(spec).program
    return program, program.variables['x'].where


def _context(program, dataset, master_coords):
    return where.EvaluationContext(dataset, master_coords, linopy.Model(), {}, program)


class TestTheLaneReadsACompiledCondition:
    """The linopy reading of a compiled condition."""

    def test_no_where_is_a_scalar_true(self, gens):
        program, _ = _compiled('p_max')
        mask = where.evaluate_where(None, _context(program, *gens))
        assert mask.ndim == 0
        assert bool(mask) is True

    def test_a_bare_parameter_name_is_an_existence_check(self, gens):
        program, node = _compiled('p_max')
        assert where.evaluate_where(node, _context(program, *gens)).all()

    def test_a_comparison_is_decided_per_coordinate(self, gens):
        program, node = _compiled('p_max > 0')
        mask = where.evaluate_where(node, _context(program, *gens))
        assert [bool(mask.sel(g=g)) for g in ('wind', 'solar', 'gas')] == [True, False, True], (
            'only solar, whose p_max is 0, fails `p_max > 0`'
        )

    def test_a_dimension_comparison_is_decided_on_the_coordinate_itself(self):
        program, node = _compiled('t > 0', parameters=(), dimensions=('t',))
        mask = where.evaluate_where(node, _context(program, xr.Dataset(), {'t': pd.Index([0, 1, 2], name='t')}))
        assert [bool(mask.sel(t=t)) for t in (0, 1, 2)] == [False, True, True], 'only t=0 fails `t > 0`'


_MINIMAL = """
    dimensions:
      g: {dtype: str}
    variables:
      p:
        dims: [g]
"""


def _has_note(exc: BaseException, substring: str) -> bool:
    return any(substring in n for n in getattr(exc, '__notes__', []))


#: A parameter with no `missing:` that the data does not cover, which only the
#: data can show: the refusal names the parameter, and the file is reached
#: through `note()`.
_UNCOVERED_PARAMETER = (
    "parameters:\n  cap: {dims: [g]}\nconstraints:\n  c:\n    dims: [g]\n    expression: 'p <= cap'\n"
)
_NO_ROWS = {'g': ['a'], 'cap': pd.Series([], index=pd.Index([], name='g', dtype='object'), dtype='float64')}


class TestAFailureNamesTheEntryAndTheFile:
    """The context `add_note()` carries out of a build."""

    @pytest.mark.parametrize(
        ('tail', 'data', 'error', 'match', 'context'),
        [
            pytest.param(
                "    where: '<<<'\n",
                {},
                ValueError,
                'Cannot parse the condition',
                "Variable 'p'",
                id='malformed-where',
            ),
            pytest.param(
                "constraints:\n  c:\n    dims: [g]\n    expression: 'p + 1'\n",
                {},
                ValueError,
                'has no comparison operator',
                "Constraint 'c'",
                id='constraint-without-comparison',
            ),
            pytest.param(
                "objective:\n  expression: 'p == 1'\n",
                {},
                ValueError,
                'holds a comparison operator',
                'The objective',
                id='objective-with-comparison',
            ),
            pytest.param(
                "constraints:\n  c:\n    dims: []\n    expression: '1 <= 2'\n",
                {},
                ValueError,
                'decides nothing',
                "Constraint 'c'",
                id='a-comparison-with-no-variable-in-it',
            ),
            pytest.param(
                _UNCOVERED_PARAMETER,
                _NO_ROWS,
                DataError,
                'has no row at g=a',
                "parameter 'cap'",
                id='a-parameter-the-data-misses-so-only-the-attach-sees-it',
            ),
        ],
    )
    def test_a_failure_names_the_entry_and_the_file(self, yaml_file, tail, data, error, match, context):
        bad = yaml_file(textwrap.dedent(_MINIMAL).lstrip() + tail, 'bad.yaml')

        with pytest.raises(error, match=match) as ei:
            specsolve_linopy.build(bad, {'g': ['a'], **data})

        assert context in str(ei.value) or _has_note(ei.value, context)
        assert _has_note(ei.value, f"while loading YAML '{bad}'")


class TestTheConventionThisLaneSpeaks:
    def test_importing_the_lane_selects_the_v1_convention(self):
        """In a *fresh* process, because ``tests/oracle.py`` sets ``semantics = 'v1'`` at import."""
        probe = 'import linopy, tests.linopy_lane; print(linopy.options["semantics"])'
        out = subprocess.run([sys.executable, '-c', probe], capture_output=True, text=True, check=True)
        assert out.stdout.strip() == 'v1', f'the lane must select v1 on import, got {out.stdout.strip()!r}'

    def test_the_two_lanes_agree_about_a_narrowed_variable_without_the_harness(self, tmp_path):
        """Both lanes, driven from a subprocess with nothing but the package imported."""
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
                  env:
                    dims: [f]
                    expression: "x - relmax * size <= 0"
                objective:
                  sense: maximize
                  expression: "sum(x)"
            """).lstrip()
        )
        probe = textwrap.dedent(f"""
        import warnings; warnings.simplefilter('ignore')
        import pandas as pd, polars as pl
        import specsolve as sps
        from tests import linopy_lane as fkl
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
        linopy_lane, native = (float(v) for v in out.stdout.split())
        assert linopy_lane == pytest.approx(native), f'lanes disagree outside the harness: {linopy_lane} vs {native}'
        assert native == pytest.approx(125.0), (
            'the row the condition leaves out should be dropped, leaving x[b] at its bound'
        )

    def test_a_missing_bound_is_refused_at_build_with_the_native_lane_s_message(self, yaml_file):
        """A bound with no `missing:` that the data does not cover is a ``DataError`` at build, as on the native lane (#313)."""
        with pytest.raises(DataError) as linopy_lane:
            specsolve_linopy.build(yaml_file(_BOUND_SPEC), dict(_BOUND_DATA))
        with pytest.raises(DataError) as native:
            sps.build(yaml_file(_BOUND_SPEC), dict(_BOUND_DATA)).close()
        assert str(linopy_lane.value) == str(native.value), 'one defect, one sentence'
        assert "parameter 'ub' has no row at f=b" in str(native.value), (
            'the refusal names the parameter and the coordinate'
        )

    def test_a_missing_zero_bound_reads_as_zero_on_both_lanes(self, yaml_file):
        """`ub` is `missing: 0`, so `x` at `b` is capped at 0 and only `a` runs, to 10."""
        spec = yaml_file(_BOUND_SPEC.replace('ub: {dims: [f]}', 'ub: {dims: [f], missing: 0}'), 'zero.yaml')
        with differential(spec, dict(_BOUND_DATA)) as run:
            assert run.oracle == pytest.approx(10.0), 'b is bounded at 0, so the sum is a at 10'


class TestWhatTheLaneEvaluatesAndRefuses:
    def test_the_lane_values_an_expression_the_file_never_declared(self, yaml_file):
        """An expression string is what `evaluate` takes, alongside a name the file declares."""
        path = yaml_file(EXPRESSION_YAML, 'expressions.yaml')
        m = specsolve_linopy.build(path, dict(EXPRESSION_DATA))
        m.solve(solver_name='highs')
        written = specsolve_linopy.evaluate(m, path, 'sum(p, over=generator)', dict(EXPRESSION_DATA))
        declared = specsolve_linopy.evaluate(m, path, 'total_gen', dict(EXPRESSION_DATA))
        assert float(written.sum()) == pytest.approx(float(declared.sum())), (
            'the body and the name it is declared under are one expression, so they read one value'
        )

    def test_the_lane_refuses_an_expression_against_a_compiled_program(self, yaml_file):
        """A Program is what a model compiles to, and compiling does not run backwards."""
        from mathspec import to_spec

        path = yaml_file(EXPRESSION_YAML, 'expressions.yaml')
        m = specsolve_linopy.build(path, dict(EXPRESSION_DATA))
        m.solve(solver_name='highs')
        with pytest.raises(SpecsolveError, match='compiled Program'):
            specsolve_linopy.evaluate(m, to_spec(path).program, 'total_gen', dict(EXPRESSION_DATA))


#: A shift over a variable-free expression: the vacated positions have no
#: value, and inventing one silently pins a bound to zero.
_BARE_SHIFT = {
    'dimensions': {'t': {'dtype': 'int', 'ordered': True}},
    'parameters': {'eff': {'dims': ['t']}},
    'variables': {'x': {'dims': ['t'], 'bounds': {'lower': 0, 'upper': 5}}},
    'constraints': {'c': {'dims': ['t'], 'expression': 'x <= shift(eff, along=t, offset=1)'}},
    'objective': {'sense': 'maximize', 'expression': 'sum(x)'},
}


#: The one construct this lane accepts and cannot build: a bare parameter term
#: in the objective, which linopy does not hold. `osemosys_utopia` owes one
#: as the fixed cost of capacity that already stood in 1990.
OBJECTIVE_CONSTANT = {
    'dimensions': {'t': {'dtype': 'int', 'ordered': True}},
    'parameters': {'standing': {'dims': []}},
    'variables': {'x': {'dims': ['t'], 'bounds': {'lower': 0, 'upper': 1}}},
    'objective': {'sense': 'minimize', 'expression': 'sum(x) + standing'},
}


#: The terms on the right of the comparison. The language puts them on neither
#: side — `ConstraintDeclaration` says which side a tool gathers them onto
#: is its own arrangement — and linopy takes them only on the left.
TERM_ON_THE_RIGHT = {
    'dimensions': {'g': {'dtype': 'str'}},
    'parameters': {'cap': {'dims': ['g']}, 'cost': {'dims': ['g']}},
    'variables': {'p': {'dims': ['g'], 'bounds': {'lower': 0, 'upper': 100}}},
    'constraints': {'limit': {'dims': ['g'], 'expression': 'cap >= p'}},
    'objective': {'sense': 'maximize', 'expression': 'sum(cost * p, over=g)'},
}

TERM_ON_THE_RIGHT_DATA = {'g': ['a', 'b'], 'cap': {'a': 10.0, 'b': 20.0}, 'cost': {'a': 1.0, 'b': 1.0}}


class TestWhatTheLaneTakesAndRefuses:
    def test_one_set_of_tables_reaches_both_lanes(self, dispatch_yaml, dispatch_table_inputs, tmp_path):
        """One `sources` mapping of polars tables and a parquet path reaches either lane unchanged (#60)."""
        tables = dispatch_table_inputs
        path = tmp_path / 'load.parquet'
        tables['load'].write_parquet(path)
        sources = {**tables, 'load': path}

        with differential(dispatch_yaml, sources) as run:
            assert run.result.primal('p').height, 'the relational lane built no rows'
            assert float(run.model.variables['p'].labels.count()), 'the linopy lane built no variables'

    @pytest.mark.parametrize(
        'as_spec',
        [
            pytest.param(lambda raw, path: path, id='a-path'),
            pytest.param(lambda raw, path: raw, id='a-mapping'),
            pytest.param(lambda raw, path: schema_of(raw), id='a-loaded-model'),
        ],
    )
    def test_the_lane_takes_a_model_the_same_three_ways_the_runner_does(self, tmp_path, as_spec):
        """`sps.build` and this take the same first argument, so neither decides the lane (#845)."""
        import yaml as pyyaml

        raw = {
            'dimensions': {'g': {'dtype': 'str'}},
            'parameters': {'cap': {'dims': ['g']}},
            'variables': {'x': {'dims': ['g'], 'bounds': {'lower': 0, 'upper': 'cap'}}},
            'objective': {'sense': 'maximize', 'expression': 'sum(x)'},
        }
        path = tmp_path / 'm.yaml'
        path.write_text(pyyaml.safe_dump(raw))

        built = specsolve_linopy.build(as_spec(raw, path), {'g': ['wind', 'gas'], 'cap': {'wind': 40.0, 'gas': 100.0}})
        assert 'x' in built.variables, 'the same file, whichever way it was handed over'

    def test_a_construct_the_streaming_lane_refuses_is_refused_here_too(self):
        """One `as_program`, both lanes: the compile step's refusals fire on this lane too."""
        import specsolve as sps

        with pytest.raises(LanguageError, match='vacated positions') as native:
            sps.check(_BARE_SHIFT)
        with pytest.raises(LanguageError, match='vacated positions') as linopy_lane:
            specsolve_linopy.build(_BARE_SHIFT, {'eff': {0: 1.0, 1: 2.0, 2: 3.0}})

        assert str(native.value) == str(linopy_lane.value), 'one refusal, one wording, whichever lane was asked'

    def test_a_construct_this_lane_cannot_build_is_refused_in_its_own_words(self):
        """The mirror of the test above: the relational lane builds this one (#894)."""
        import specsolve as sps

        assert sps.solve(OBJECTIVE_CONSTANT, {'t': [0, 1], 'standing': 5.0}).objective == pytest.approx(5.0), (
            'the relational lane builds it, so the model is not the problem'
        )
        with pytest.raises(loader.OracleCannotBuildError) as refusal:
            specsolve_linopy.build(OBJECTIVE_CONSTANT, {'t': [0, 1], 'standing': 5.0})

        assert str(refusal.value) == builder.OBJECTIVE_CONSTANT_IS_A_LANE_GAP, (
            "the sentence is the lane's own, which is the whole of the fix"
        )

    def test_a_constraint_carrying_its_terms_on_the_right_builds_on_both_lanes(self):
        """`cap >= p` builds on both lanes, though linopy takes a term only on the left (#1534)."""
        with differential(TERM_ON_THE_RIGHT, TERM_ON_THE_RIGHT_DATA) as agreed:
            assert agreed.oracle == pytest.approx(30.0), 'each generator is capped by its own row, at 10 and at 20'
            assert set(np.unique(agreed.model.constraints['limit'].sign.values)) == {'<='}, (
                'the swap flips the sense with it: `cap >= p` is built as `p <= cap`'
            )

    def test_a_file_that_declares_no_labels_at_all_is_refused_on_both_lanes(self):
        """A dimension's own key is what says which labels exist, on either lane."""
        import specsolve as sps
        from specsolve.errors import DataError

        spec = {
            'dimensions': {'g': {}},
            'parameters': {'cap': {'dims': ['g']}, 'cost': {'dims': ['g']}},
            'variables': {'x': {'dims': ['g'], 'bounds': {'lower': 0, 'upper': 'cap'}}},
            'objective': {'sense': 'maximize', 'expression': 'sum(x * cost)'},
        }
        sources = {
            'cap': pd.Series({'wind': 40.0, 'gas': 100.0}).rename_axis('g'),
            'cost': pd.Series({'wind': 3.0, 'gas': 1.0}).rename_axis('g'),
        }

        with pytest.raises(DataError, match="dimension 'g' has no labels") as native:
            sps.build(spec, sources).close()
        with pytest.raises(DataError, match="dimension 'g' has no labels") as linopy_lane:
            specsolve_linopy.build(spec, sources)
        assert str(native.value) == str(linopy_lane.value), 'one refusal, one wording'

        labelled = {**sources, 'g': pd.DataFrame({'g': ['wind', 'gas']})}
        assert 'x' in specsolve_linopy.build(spec, labelled).variables

    def test_from_yaml_fails_before_data_validation(self, tmp_path):
        """A typo in an expression errors even when data= is absent."""
        f = tmp_path / 'm.yaml'
        f.write_text(
            'dimensions:\n'
            '  g: {dtype: str}\n'
            'variables:\n'
            '  p:\n'
            '    dims: [g]\n'
            'constraints:\n'
            '  cap:\n'
            '    dims: [g]\n'
            '    expression: pp <= 100\n'
        )
        with pytest.raises(ValueError, match="'pp' not found"):
            specsolve_linopy.build(f, {})

    def test_dispatch_yaml_agrees_variable_by_variable(self, dispatch_inputs):
        """The two lanes agree variable by variable, not only in total."""
        data = dispatch_inputs

        with differential(EXAMPLES_DIR / 'dispatch.yaml', data, lp=True) as run:
            linopy_p = run.model.solution['p'].to_dataframe(name='value').reset_index()
            rel_p = run.result.to_pandas('p')
            merged = linopy_p.merge(rel_p, on=['snapshot', 'generator'], suffixes=('_linopy', '_rel'))
            assert len(merged) == len(rel_p), 'nothing is absent here, so the rows align 1:1'
            assert np.allclose(merged['value_linopy'], merged['value_rel'], atol=1e-6)
