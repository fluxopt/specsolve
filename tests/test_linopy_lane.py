"""The linopy lane meets the relational one on a source shape and a constraint spelling only it can mis-read."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

import specsolve as sps
from specsolve.errors import DataError, NoSolutionError, SpecsolveError
from tests.conftest import expanded
from tests.differential import differential
from tests.models import COMMITMENT_YAML, DIAGNOSTICS_SCALING, DIAGNOSTICS_SCALING_SOURCES
from tests.oracle import operators, pd, specsolve_linopy, xr
from tests.piecewise_models import curve_table

FEASIBILITY = Path('tests/frozen/models/objective_feasibility.yaml')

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
