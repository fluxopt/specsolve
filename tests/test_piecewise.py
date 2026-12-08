"""Piecewise curves solved on generated loads against a numpy interpolation, and what each method emits and refuses.

The breakpoint guards, the curves narrowed by a `where:` and the `lp` method's own cases are in ``frozen/piecewise.yaml``
and ``frozen/piecewise_lp.yaml``.
"""

from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import polars as pl
import pytest
import yaml as pyyaml
from mathspec import advice, to_spec

import specsolve as sps
from specsolve.errors import DataError, SpecsolveError, SpecsolveWarning
from tests.conftest import EXAMPLES_DIR, expanded, override, primal_by_coordinate, raw_of, schema_of
from tests.differential import both_lanes_refuse, differential
from tests.oracle import pd, specsolve_linopy
from tests.piecewise_models import NONCONVEX_YAML, curve_table

MODELS = Path(__file__).parent / 'frozen' / 'models'
CONVEX = override(raw_of(NONCONVEX_YAML), **{'piecewise.cost_curve.method': 'convex'})
SOS2 = override(raw_of(NONCONVEX_YAML), **{'piecewise.cost_curve.method': 'sos2'})
#: The curve switched by a binary that a data flag pins.
GATED = override(
    raw_of(NONCONVEX_YAML),
    **{
        'parameters.on_flag': {'dims': ['snapshot']},
        'variables.u': {'dims': ['snapshot'], 'domain': 'binary'},
        'piecewise.cost_curve.activity': 'u',
        'constraints.commit': {'dims': ['snapshot'], 'expression': 'u == on_flag'},
        'constraints.balance.expression': 'p == load * on_flag',
    },
)
#: One combined heat and power curve: power, fuel and heat linked at each breakpoint.
CHP = raw_of(
    """
dimensions: {snapshot: {dtype: int, ordered: true}, bp: {dtype: int, ordered: true}}
parameters: {load: {dims: [snapshot]}, power_bp: {dims: [bp]}, fuel_bp: {dims: [bp]}, heat_bp: {dims: [bp]}}
variables:
  power: {dims: [snapshot], bounds: {lower: 0, upper: 100}}
  fuel: {dims: [snapshot], bounds: {lower: 0}}
  heat: {dims: [snapshot], bounds: {lower: 0}}
piecewise:
  chp: {along: bp, dims: [snapshot], links: {power: [power, power_bp], fuel: [fuel, fuel_bp], heat: [heat, heat_bp]}}
constraints: {balance: {dims: [snapshot], expression: power == load}}
objective: {sense: minimize, expression: 'sum(fuel, over=snapshot)'}
"""
)
LINES = raw_of(MODELS / 'piecewise_lp_lines.yaml')


def curve(p, bp_x, bp_y) -> float:
    return float(np.interp(p, np.asarray(bp_x), np.asarray(bp_y)))


@pytest.fixture
def nonconvex_inputs():
    """A concave curve and a load that reaches into it, so the chord undercuts the curve and the binaries bear load."""
    rng = np.random.default_rng(13)
    bp_x = pd.Series([0.0, 40.0, 100.0], index=pd.RangeIndex(3, name='bp'))
    bp_y = pd.Series([0.0, 30.0, 55.0], index=pd.RangeIndex(3, name='bp'))
    load = pd.Series(rng.uniform(5, 95, 12).round(2), index=pd.RangeIndex(12, name='snapshot'))
    return {'load': load, 'bp_x': bp_x, 'bp_y': bp_y, 'snapshot': load.index, 'bp': bp_x.index}


def _flags(values) -> pd.Series:
    return pd.Series(values, index=pd.RangeIndex(12, name='snapshot'))


def _lines(load=(5.0, 15.0, 25.0), xs=(0.0, 10.0, 20.0, 30.0), ys=(0.0, 10.0, 30.0, 60.0)) -> dict[str, pl.DataFrame]:
    """The data of the `lp` method's curve: slopes 1, 2 then 3, convex and strictly increasing in x."""
    return {
        'snapshot': pl.DataFrame({'snapshot': [0, 1, 2]}),
        'bp': pl.DataFrame({'bp': list(range(len(xs)))}),
        'load': pl.DataFrame({'snapshot': [0, 1, 2], 'value': list(load)}),
        'bp_x': pl.DataFrame({'bp': list(range(len(xs))), 'value': list(xs)}),
        'bp_y': pl.DataFrame({'bp': list(range(len(ys))), 'value': list(ys)}),
    }


class TestTheLambdaFormulationSitsOnTheCurve:
    @pytest.mark.parametrize(
        ('spec', 'gated'),
        [
            pytest.param(raw_of(NONCONVEX_YAML), False, id='adjacency'),
            pytest.param(SOS2, False, id='sos2-states-the-restriction-as-a-set'),
            pytest.param(GATED, True, id='adjacency-gated-off-by-its-activity'),
            pytest.param(override(GATED, **{'piecewise.cost_curve.method': 'sos2'}), True, id='sos2-gated-off'),
        ],
    )
    def test_each_snapshot_costs_the_curve_at_its_load_and_nothing_where_it_is_off(self, nonconvex_inputs, spec, gated):
        """On the curve, not on the chord under it; a gated-off block sets every weight to zero, which a set admits."""
        on = [1.0, 0.0] * 6 if gated else [1.0] * 12
        data = nonconvex_inputs | ({'on_flag': _flags(on)} if gated else {})
        expected = {s: curve(load, data['bp_x'], data['bp_y']) * on[s] for s, load in data['load'].items()}
        with differential(spec, data) as run:
            assert primal_by_coordinate(run.result, 'op_cost', 'snapshot') == pytest.approx(expected, abs=1e-6), (
                'each snapshot costs the curve at its load, and nothing where it is off'
            )
            assert run.oracle == pytest.approx(sum(expected.values()), rel=1e-6), 'ON the curve, not on the hull'
            if 'cost_curve_adjacency' in run.model.constraints:
                first = run.model.constraints['cost_curve_adjacency'].labels.isel({'bp': 0}).values
                assert (first != -1).all(), (
                    'the shifted term is filled at the first breakpoint, so its row stays (#289)'
                )

    def test_convex_emits_a_pure_lp_on_the_hull_and_sos2_a_set_instead_of_binaries(self, nonconvex_inputs):
        """`method: convex` relaxes the concave curve to its chord; `sos2` keeps the weights and drops what picks a segment."""
        assert all(v.domain == 'continuous' for v in expanded(CONVEX, 'piecewise').program.variables.values()), (
            'method: convex is a pure LP'
        )
        on_curve = sum(curve(v, nonconvex_inputs['bp_x'], nonconvex_inputs['bp_y']) for v in nonconvex_inputs['load'])
        with differential(CONVEX, nonconvex_inputs) as run:
            assert run.oracle == pytest.approx(sum(0.55 * v for v in nonconvex_inputs['load']), rel=1e-6), 'the chord'
            assert run.oracle < on_curve, 'the hull undercuts a concave curve'

        program = expanded(SOS2, 'piecewise').program
        assert list(program.variables) == ['cost_curve_lam', 'op_cost', 'p'], 'the weights, and no segment binaries'
        assert set(program.constraints) == {'cost_curve_convexity', 'cost_curve_p', 'cost_curve_op_cost', 'balance'}, (
            'the two rows that pick and neighbour a segment are gone with the variable they restricted'
        )
        assert all(v.domain == 'continuous' for v in program.variables.values()), 'sos2 emits no binary of its own'
        assert [(s.variable, s.sos_type, s.along) for s in program.sos.values()] == [('cost_curve_lam', 2, 'bp')], (
            'one set, over the weights, of the declared type'
        )

    def test_three_links_all_track_the_same_curve_position(self):
        power_bp = pd.Series([0.0, 50.0, 100.0], index=pd.RangeIndex(3, name='bp'))
        fuel_bp = pd.Series([10.0, 60.0, 140.0], index=pd.RangeIndex(3, name='bp'))
        heat_bp = pd.Series([0.0, 20.0, 60.0], index=pd.RangeIndex(3, name='bp'))
        load = pd.Series(np.random.default_rng(21).uniform(10, 90, 8).round(2), index=pd.RangeIndex(8, name='snapshot'))
        data = {'load': load, 'power_bp': power_bp, 'fuel_bp': fuel_bp, 'heat_bp': heat_bp}
        with differential(CHP, data | {'snapshot': load.index, 'bp': power_bp.index}) as run:
            fuel = primal_by_coordinate(run.result, 'fuel', 'snapshot')
            heat = primal_by_coordinate(run.result, 'heat', 'snapshot')
        assert fuel == pytest.approx({s: curve(v, power_bp, fuel_bp) for s, v in load.items()}, abs=1e-6), (
            'fuel sits on its curve at each load'
        )
        assert heat == pytest.approx({s: curve(v, power_bp, heat_bp) for s, v in load.items()}, abs=1e-6), (
            'and heat on its own, at the same curve position'
        )

    def test_breakpoints_may_vary_along_another_dim(self):
        """Each generator of examples/piecewise.yaml has its own convex curve, which bounds its cost with nothing to advise."""
        example = EXAMPLES_DIR / 'piecewise.yaml'
        unbounded = raw_of(example)
        del unbounded['variables']['op_cost']['bounds']
        assert not advice(to_spec(unbounded).expand('piecewise')), 'the curve bounds op_cost, so there is no note'
        with warnings.catch_warnings():
            warnings.simplefilter('error', SpecsolveWarning)
            sps.check(to_spec(unbounded).expand('piecewise'))

        gens = pd.Index(['cheap', 'mid'], name='generator')
        p_max = pd.Series({'cheap': 100.0, 'mid': 120.0})
        per_generator = pd.MultiIndex.from_product([gens, pd.RangeIndex(3, name='bp')]).to_frame(index=False)
        bp_x = per_generator.assign(value=[0.0, 40.0, 100.0, 0.0, 60.0, 120.0])
        bp_y = per_generator.assign(value=[0.0, 200.0, 800.0, 0.0, 900.0, 2700.0])
        load = pd.Series(
            (np.random.default_rng(31).uniform(0.3, 0.9, 24) * p_max.sum()).round(1),
            index=pd.RangeIndex(24, name='snapshot'),
        )
        data = {'p_max': p_max, 'load': load, 'bp_x': bp_x, 'bp_y': bp_y}
        with differential(
            example, data | {'snapshot': load.index, 'generator': gens, 'bp': pd.RangeIndex(3, name='bp')}
        ) as run:
            p = primal_by_coordinate(run.result, 'p', 'snapshot', 'generator')
            cost = primal_by_coordinate(run.result, 'op_cost', 'snapshot', 'generator')
        of = {g: (bp_x[bp_x['generator'] == g]['value'], bp_y[bp_y['generator'] == g]['value']) for g in gens}
        assert cost == pytest.approx({(s, g): curve(v, *of[g]) for (s, g), v in p.items()}, abs=1e-5), (
            'each generator costs its own curve at its dispatch'
        )

    @pytest.mark.parametrize('solver_name', ['gurobi', 'xpress'])
    def test_a_model_whose_only_discrete_part_is_a_set_solves_natively_and_records_its_bound(
        self, nonconvex_inputs, solver_name
    ):
        """No column is integral, so only the set makes the solve branch, and the record reads a bound for it."""
        pytest.importorskip({'gurobi': 'gurobipy', 'xpress': 'xpress'}[solver_name])
        on_curve = sum(curve(v, nonconvex_inputs['bp_x'], nonconvex_inputs['bp_y']) for v in nonconvex_inputs['load'])
        with sps.solve(expanded(SOS2, 'piecewise'), nonconvex_inputs, solver_name) as result:
            assert result.objective == pytest.approx(on_curve, rel=1e-6), 'the set restricts the weights natively'
            record = result.record
        assert record.dual_bound == pytest.approx(record.objective, rel=1e-3), 'a set alone is a branched solve'


class TestACurveTheLanesCannotRead:
    def test_a_curve_left_as_written_backwards_or_short_is_refused(self, nonconvex_inputs, tmp_path):
        """Unexpanded, labelled backwards (#1122) or a `{label: value}` short of a breakpoint; a row order is no order."""
        written = tmp_path / 'as_written.yaml'
        written.write_text(NONCONVEX_YAML)
        with pytest.raises(SpecsolveError, match="piecewise: 'cost_curve' is still a curve") as relational:
            sps.check(written)
        with pytest.raises(SpecsolveError, match="piecewise: 'cost_curve' is still a curve") as linopy_lane:
            specsolve_linopy.build(written, {})
        assert "expand('piecewise')" in str(relational.value) and str(relational.value) == str(linopy_lane.value), (
            'one refusal, naming the expansion, on both lanes'
        )

        convex = tmp_path / 'convex.yaml'
        convex.write_text(pyyaml.safe_dump(CONVEX))
        shuffled = pd.Index([2, 0, 1], name='bp')
        specsolve_linopy.build(
            expanded(convex),
            nonconvex_inputs
            | {
                'bp_x': pd.Series([100.0, 0.0, 40.0], index=shuffled),
                'bp_y': pd.Series([55.0, 0.0, 30.0], index=shuffled),
            },
        )
        backwards = nonconvex_inputs | {'bp': pd.Index([2, 1, 0], name='bp')}
        with pytest.raises(DataError, match='strictly increasing'):
            specsolve_linopy.build(expanded(convex), backwards)
        with pytest.raises(DataError, match='strictly increasing'):
            sps.tidy(schema_of(CONVEX).expand('piecewise'), backwards)

        short = {
            'snapshot': [0],
            'bp': [0, 1, 2],
            'load': pd.Series([25.0], index=pd.RangeIndex(1, name='snapshot')),
            'bp_x': {0: 0.0, 1: 10.0},
            'bp_y': {0: 0.0, 1: 50.0},
        }
        with pytest.raises(DataError, match=r"parameter 'bp_x' has no row at bp=2"):
            specsolve_linopy.build(expanded(written), short)

    def test_a_concave_curve_under_lp_is_refused_from_a_path_and_named_at_its_first_bend(self, tmp_path):
        """Handed over as parquet it is checked as in memory, unchecked 155 for 110 (#1123); of two bends, bp=1 (#2296)."""
        sources = _lines(ys=(0.0, 30.0, 50.0, 60.0))
        for name in ('bp_x', 'bp_y'):
            sources[name].write_parquet(tmp_path / f'{name}.parquet')
            sources[name] = tmp_path / f'{name}.parquet'
        for lane in (sps.build, specsolve_linopy.build):
            with pytest.raises(DataError, match='exact only for a convex curve'):
                lane(expanded(LINES), sources)

        stretched = override(LINES, **{'variables.p.bounds.upper': 3e6})
        bent_twice = _lines(
            load=(5e5, 1.5e6, 2.5e6), xs=(0.0, 1e6, 2e6, 3e6), ys=(0.0, 1e6, 2e6 - 1000.0, 3e6 - 3000.0)
        )
        named = {
            both_lanes_refuse(stretched, bent_twice, 'exact only for a convex curve').rpartition('Not so at ')[2]
            for _ in range(20)
        }
        assert named == {'bp=1'}, 'the curve bends the wrong way at bp=1 and bp=2, and bp=1 comes first, every build'

    def test_a_load_past_the_last_breakpoint_is_outside_an_lp_curve(self):
        """The domain rows hold the output inside the curve rather than reading it off the last slope extended."""
        with sps.solve(expanded(LINES), _lines(load=(5.0, 15.0, 45.0))) as result:
            assert not result.is_ok, 'a load past the last breakpoint has no point on the curve'


class TestACurveShorterThanItsBreakpointDimension:
    def test_a_condition_declares_no_weight_and_no_segment_where_the_curve_stops(self):
        """B is a two-point curve from (10, 100): a load of 25 runs B at 20 and A at 5, for 155, padded or narrowed."""
        x = {('A', 0): 0.0, ('A', 1): 10.0, ('A', 2): 20.0, ('B', 0): 10.0, ('B', 1): 20.0}
        y = {('A', 0): 0.0, ('A', 1): 50.0, ('A', 2): 140.0, ('B', 0): 100.0, ('B', 1): 130.0}
        given = {
            'generator': ['A', 'B'],
            'bp': [0, 1, 2],
            'load': pl.DataFrame({'value': [25.0]}),
            'p_max': pl.DataFrame({'generator': ['A', 'B'], 'value': [20.0, 20.0]}),
        }
        masked = given | {
            'bp_x': curve_table(x),
            'bp_y': curve_table(y),
            'bp_present': curve_table({(g, k): (g, k) in x for g in ('A', 'B') for k in range(3)}),
        }
        padded = given | {'bp_x': curve_table(x | {('B', 2): 20.0}), 'bp_y': curve_table(y | {('B', 2): 130.0})}
        unmasked = raw_of(MODELS / 'piecewise_short_curve.yaml')
        del unmasked['piecewise']['cost_curve']['where']
        del unmasked['parameters']['bp_present']

        with sps.build(expanded(raw_of(MODELS / 'piecewise_short_curve.yaml')), masked) as model:
            narrowed = model.metrics()
            result = model.solve('highs')
            assert result.objective == pytest.approx(155.0), 'the optimum the sets reach'
            built = {(row['generator'], row['bp']) for row in result.primal('cost_curve_seg').to_dicts()}
        with sps.build(expanded(unmasked), padded) as model:
            assert model.solve('highs').objective == pytest.approx(155.0), 'the same answer, larger'
            assert narrowed.columns < model.metrics().columns, 'an absent breakpoint declares no weight and no binary'
        assert ('B', 2) not in built, "B's curve stops at bp 1, so bp 2 has no segment to pick"
        assert ('A', 2) in built, 'A runs the whole axis'


class TestAGateThatIsAbsent:
    @pytest.mark.parametrize(
        ('method', 'missing_zero'),
        [
            pytest.param('adjacency', False, id='adjacency-ungated-where-the-gate-does-not-exist'),
            pytest.param('sos2', False, id='sos2-ungated-where-the-gate-does-not-exist'),
            pytest.param('adjacency', True, id='a-gate-declaring-missing-zero-pins-the-curve-off'),
        ],
    )
    def test_a_gate_that_does_not_exist_leaves_the_curve_ungated_unless_it_says_it_is_zero(
        self, nonconvex_inputs, method, missing_zero
    ):
        """The weights sum to 1 where the gate does not exist, as with no `activity:`, or to 0 under `missing: 0` (#1158)."""
        gate = {'dims': ['snapshot'], 'domain': 'binary', 'where': 'gate_rows'} | (
            {'missing': 0} if missing_zero else {}
        )
        raw = override(
            GATED,
            **{
                'piecewise.cost_curve.method': method,
                'parameters.gate_rows': {'dims': ['snapshot'], 'dtype': 'bool', 'missing': False},
                'variables.u': gate,
            },
        )
        if missing_zero:
            rows = dict(expanded(raw, 'piecewise').program.constraints)
            assert 'cost_curve_convexity_ungated' not in rows, 'one row, not the ungated half of a pair'
            assert rows['cost_curve_convexity'].where is None, 'the gate reads 0 where it does not exist'

        exists = [True, False] * 6
        on = [float(g) if missing_zero else float(not g) for g in exists]
        data = nonconvex_inputs | {'on_flag': _flags(on), 'gate_rows': _flags(exists)}
        model = sps.build(expanded(raw), data)
        omitted = [c for c in model.diagnostics().omissions['constraint'] if c.startswith('cost_curve')]
        assert not omitted, 'every coordinate gets a convexity row, gated by the variable or ungated'
        cost = primal_by_coordinate(model.solve(), 'op_cost', 'snapshot')
        expected = {s: curve(data['load'][s], data['bp_x'], data['bp_y']) * on[s] for s in range(12)}
        assert cost == pytest.approx(expected, abs=1e-6), 'the curve holds where it is on, and nowhere else'
