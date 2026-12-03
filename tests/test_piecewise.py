"""piecewise curves solved on generated loads, against a numpy interpolation of the curve.

The breakpoint guards and the curves narrowed by a `where:` are in ``frozen/piecewise.yaml``.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import polars as pl
import pytest
import yaml as pyyaml

import specsolve as sps
from specsolve._sources import attachable, tidy_sources
from specsolve.errors import DataError, SpecsolveError
from tests.conftest import EXAMPLES_DIR, expanded, override, primal_by_coordinate, raw_of, schema_of
from tests.differential import differential
from tests.oracle import pd, specsolve_linopy
from tests.piecewise_models import CHP_YAML, GATED_YAML, NONCONVEX_YAML, SOS2_SPEC, curve_table

#: The same model with the hull instead of the curve.
CONVEX_SPEC = override(raw_of(NONCONVEX_YAML), **{'piecewise.cost_curve.method': 'convex'})

#: A curve per generator whose `where:` says how far it runs.
SHORT_CURVE = Path(__file__).parent / 'frozen' / 'models' / 'piecewise_short_curve.yaml'


def curve(p, bp_x, bp_y) -> float:
    return float(np.interp(p, np.asarray(bp_x), np.asarray(bp_y)))


@pytest.fixture
def nonconvex_inputs():
    """A concave curve and a load that reaches into it, so the chord undercuts the curve and the binaries bear load."""
    rng = np.random.default_rng(13)
    n_s = 12
    bp_x = pd.Series([0.0, 40.0, 100.0], index=pd.RangeIndex(3, name='bp'))
    bp_y = pd.Series([0.0, 30.0, 55.0], index=pd.RangeIndex(3, name='bp'))
    load = pd.Series(rng.uniform(5, 95, n_s).round(2), index=pd.RangeIndex(n_s, name='snapshot'))
    return {'load': load, 'bp_x': bp_x, 'bp_y': bp_y, 'snapshot': load.index, 'bp': bp_x.index}


def _of(table, generator):
    """One generator's breakpoint values, in order."""
    return table.loc[table['generator'] == generator, 'value'].to_numpy()


class TestTheLambdaFormulationEndToEnd:
    def test_the_solution_sits_on_the_curve_not_on_its_hull(self, nonconvex_inputs):
        """The λ formulation reaches the curve itself, not the chord under it."""
        data = nonconvex_inputs
        expected = sum(curve(v, data['bp_x'], data['bp_y']) for v in data['load'])

        with differential(NONCONVEX_YAML, data) as run:
            assert run.oracle == pytest.approx(expected, rel=1e-6), 'ON the curve, not on the hull'

            cost = primal_by_coordinate(run.result, 'op_cost', 'snapshot')
            for s, load_v in data['load'].items():
                assert cost[s] == pytest.approx(curve(load_v, data['bp_x'], data['bp_y']), abs=1e-6)

    def test_the_convex_flag_gives_the_hull_and_stays_a_pure_lp(self, nonconvex_inputs):
        """`method: convex` drops the binaries, so the concave curve relaxes to its chord and lands below the curve."""
        data = nonconvex_inputs

        program = expanded(CONVEX_SPEC, 'piecewise').program
        assert all(v.domain == 'continuous' for v in program.variables.values()), 'method: convex is a pure LP'

        on_curve = sum(curve(v, data['bp_x'], data['bp_y']) for v in data['load'])
        chord = sum(0.55 * v for v in data['load'])  # the (100, 55) chord from the origin
        with differential(CONVEX_SPEC, data) as run:
            assert run.oracle == pytest.approx(chord, rel=1e-6)
            assert run.oracle < on_curve, 'the hull undercuts a concave curve'

    def test_three_links_all_track_the_same_curve_position(self):
        n_s = 8
        rng = np.random.default_rng(21)
        power_bp = pd.Series([0.0, 50.0, 100.0], index=pd.RangeIndex(3, name='bp'))
        fuel_bp = pd.Series([10.0, 60.0, 140.0], index=pd.RangeIndex(3, name='bp'))
        heat_bp = pd.Series([0.0, 20.0, 60.0], index=pd.RangeIndex(3, name='bp'))
        load = pd.Series(rng.uniform(10, 90, n_s).round(2), index=pd.RangeIndex(n_s, name='snapshot'))
        data = {
            'load': load,
            'power_bp': power_bp,
            'fuel_bp': fuel_bp,
            'heat_bp': heat_bp,
            'snapshot': load.index,
            'bp': power_bp.index,
        }

        with differential(CHP_YAML, data) as run:
            fuel = primal_by_coordinate(run.result, 'fuel', 'snapshot')
            heat = primal_by_coordinate(run.result, 'heat', 'snapshot')
            for s, load_v in load.items():
                assert fuel[s] == pytest.approx(curve(load_v, power_bp, fuel_bp), abs=1e-6)
                assert heat[s] == pytest.approx(curve(load_v, power_bp, heat_bp), abs=1e-6)

    def test_activity_gates_the_curve_off(self, nonconvex_inputs):
        """Gated on, the cost sits on the curve at the pinned load; gated off, it is pinned to zero."""
        data = nonconvex_inputs
        on_flag = pd.Series([1.0, 0.0] * 6, index=pd.RangeIndex(12, name='snapshot'))
        data = {**data, 'on_flag': on_flag}

        with differential(GATED_YAML, data) as run:
            cost = primal_by_coordinate(run.result, 'op_cost', 'snapshot')
            for s in on_flag.index:
                expected = curve(data['load'][s], data['bp_x'], data['bp_y']) if on_flag[s] else 0.0
                assert cost[s] == pytest.approx(expected, abs=1e-6)

    def test_breakpoints_may_vary_along_another_dim(self):
        """Each generator of examples/piecewise.yaml has its own convex curve, and each one's cost sits on its own."""
        example = EXAMPLES_DIR / 'piecewise.yaml'
        rng = np.random.default_rng(31)
        n_s = 24
        gens = pd.Index(['cheap', 'mid'], name='generator')
        bps = pd.RangeIndex(3, name='bp')
        p_max = pd.Series({'cheap': 100.0, 'mid': 120.0})
        per_generator = pd.MultiIndex.from_product([gens, bps], names=['generator', 'bp']).to_frame(index=False)
        bp_x = per_generator.assign(value=[0.0, 40.0, 100.0, 0.0, 60.0, 120.0])
        bp_y = per_generator.assign(value=[0.0, 200.0, 800.0, 0.0, 900.0, 2700.0])
        load = pd.Series(
            (rng.uniform(0.3, 0.9, n_s) * p_max.sum()).round(1),
            index=pd.RangeIndex(n_s, name='snapshot'),
        )
        data = {
            'p_max': p_max,
            'load': load,
            'bp_x': bp_x,
            'bp_y': bp_y,
            'snapshot': load.index,
            'generator': gens,
            'bp': bps,
        }

        expanded(example, 'piecewise')

        with differential(example, data) as run:
            p = primal_by_coordinate(run.result, 'p', 'snapshot', 'generator')
            cost = primal_by_coordinate(run.result, 'op_cost', 'snapshot', 'generator')
            for (s, g), pv in p.items():
                expected = curve(pv, _of(bp_x, g), _of(bp_y, g))
                assert cost[(s, g)] == pytest.approx(expected, abs=1e-5)


class TestWhatTheExpansionEmitsAndRefuses:
    def test_the_sos2_method_states_the_restriction_instead_of_building_it(self):
        """The segment variable and its two rows are gone, replaced by a set over the weights the block emits."""
        program = expanded(SOS2_SPEC, 'piecewise').program

        assert list(program.variables) == ['cost_curve_lam', 'op_cost', 'p'], (
            'the weights are emitted and the segment binaries a method with none would need are not'
        )
        assert set(program.constraints) == {
            'cost_curve_convexity',
            'cost_curve_p',
            'cost_curve_op_cost',
            'balance',
        }, 'the two rows that pick and neighbour a segment are gone with the variable they restricted'
        assert all(v.domain == 'continuous' for v in program.variables.values()), 'sos2 emits no binary of its own'
        assert [(s.variable, s.sos_type, s.along) for s in program.sos.values()] == [('cost_curve_lam', 2, 'bp')], (
            'one set, over the weights, of the declared type'
        )

    def test_the_sos2_method_reaches_the_curve_the_binaries_reach(self, nonconvex_inputs):
        """On the concave fixture a set that restricted nothing would give the chord rather than the curve."""
        data = nonconvex_inputs
        on_curve = sum(curve(v, data['bp_x'], data['bp_y']) for v in data['load'])

        with differential(SOS2_SPEC, data) as run:
            assert run.result.objective == pytest.approx(on_curve, rel=1e-6), 'ON the curve, not on the hull'
            cost = primal_by_coordinate(run.result, 'op_cost', 'snapshot')
            for s, load_v in data['load'].items():
                assert cost[s] == pytest.approx(curve(load_v, data['bp_x'], data['bp_y']), abs=1e-6)

    def test_the_sos2_method_solves_natively_where_the_sink_has_the_concept(self, nonconvex_inputs):
        pytest.importorskip('gurobipy', reason='the native SOS path needs the [gurobi] extra')
        data = nonconvex_inputs
        on_curve = sum(curve(v, data['bp_x'], data['bp_y']) for v in data['load'])
        assert sps.solve(expanded(SOS2_SPEC, 'piecewise'), data, 'gurobi').objective == pytest.approx(
            on_curve, rel=1e-6
        )

    @pytest.mark.parametrize('solver_name', ['gurobi', 'xpress'])
    def test_a_model_whose_only_discrete_part_is_a_set_records_the_bound_it_proved(self, nonconvex_inputs, solver_name):
        """No column is integral, so only the set makes the solve branch, and the record reads a bound for it."""
        pytest.importorskip({'gurobi': 'gurobipy', 'xpress': 'xpress'}[solver_name])
        with sps.solve(expanded(SOS2_SPEC, 'piecewise'), nonconvex_inputs, solver_name) as result:
            record = result.record
        assert record.dual_bound == pytest.approx(record.objective, rel=1e-3), 'a set alone is a branched solve'

    def test_the_sos2_method_gates_off_like_the_binaries_do(self, nonconvex_inputs):
        """A gated-off block sets every weight to zero, a state the set admits, so `sos2` keeps `activity`."""
        data = nonconvex_inputs
        gated = override(raw_of(GATED_YAML), **{'piecewise.cost_curve.method': 'sos2'})
        on_flag = pd.Series([1.0, 0.0] * 6, index=pd.RangeIndex(12, name='snapshot'))

        with differential(gated, {**data, 'on_flag': on_flag}) as run:
            cost = primal_by_coordinate(run.result, 'op_cost', 'snapshot')
            for s in on_flag.index:
                expected = curve(data['load'][s], data['bp_x'], data['bp_y']) if on_flag[s] else 0.0
                assert cost[s] == pytest.approx(expected, abs=1e-6)

    def test_the_adjacency_row_survives_at_the_first_breakpoint(self, nonconvex_inputs):
        """The shifted term is filled at the first breakpoint, so its row reads ``lam <= seg`` and is kept (#289)."""
        data = nonconvex_inputs
        with differential(NONCONVEX_YAML, data) as run:
            first = run.model.constraints['cost_curve_adjacency'].labels.isel({'bp': 0}).values
            assert (first != -1).all(), 'the first breakpoint lost its adjacency row'

    def test_a_curve_left_as_written_is_refused_by_both_lanes(self, tmp_path):
        """A ``piecewise:`` block is refused, not expanded, in the same words on both lanes, naming the expansion."""
        path = tmp_path / 'as_written.yaml'
        path.write_text(NONCONVEX_YAML)

        with pytest.raises(SpecsolveError, match="piecewise: 'cost_curve' is still a curve") as relational:
            sps.check(path)
        with pytest.raises(SpecsolveError, match="piecewise: 'cost_curve' is still a curve") as linopy_lane:
            specsolve_linopy.build(path, {})
        assert "expand('piecewise')" in str(relational.value) and str(relational.value) == str(linopy_lane.value), (
            'one refusal, naming the expansion, on both lanes'
        )


#: The three breakpoints of `nonconvex_inputs`, labelled the same and written in another order.
OUT_OF_ORDER_BP = pd.Index([2, 0, 1], name='bp')


class TestTheCurveIsReadInTheOrderTheModelBuildsIt:
    def test_the_linopy_lane_reads_the_curve_in_label_order(self, nonconvex_inputs, tmp_path):
        """The linopy loader walks the dimension's order: the shuffled curve attaches, the backwards labels do not."""
        path = tmp_path / 'convex.yaml'
        path.write_text(pyyaml.safe_dump(CONVEX_SPEC))
        shuffled = {
            **nonconvex_inputs,
            'bp_x': pd.Series([100.0, 0.0, 40.0], index=OUT_OF_ORDER_BP),
            'bp_y': pd.Series([55.0, 0.0, 30.0], index=OUT_OF_ORDER_BP),
        }

        specsolve_linopy.build(expanded(path), shuffled)  # a row order is not a breakpoint order

        with pytest.raises(DataError, match='strictly increasing'):
            specsolve_linopy.build(expanded(path), {**nonconvex_inputs, 'bp': pd.Index([2, 1, 0], name='bp')})

    def test_breakpoint_labels_that_run_backwards_are_refused(self, nonconvex_inputs):
        """A dimension's labels are its order, so `[2, 1, 0]` puts the breakpoints at x = 100, 40, 0 (#1122)."""
        backwards = {**nonconvex_inputs, 'bp': pd.Index([2, 1, 0], name='bp')}
        schema = schema_of(CONVEX_SPEC)

        with pytest.raises(DataError, match='strictly increasing'):
            sps.tidy(schema.expand('piecewise'), backwards)


class TestACurveCarriesAValueAtEveryBreakpoint:
    def test_a_dict_shaped_curve_is_read_for_holes_too(self, tmp_path):
        """A ``{label: value}`` curve is the one plain-Python shape that can be short, and the linopy lane reads it."""
        path = tmp_path / 'one_dim.yaml'
        path.write_text(NONCONVEX_YAML)
        data = {
            'snapshot': [0],
            'bp': [0, 1, 2],
            'load': pd.Series([25.0], index=pd.RangeIndex(1, name='snapshot')),
            'bp_x': {0: 0.0, 1: 10.0},
            'bp_y': {0: 0.0, 1: 50.0},
        }

        with pytest.raises(DataError, match=r"parameter 'bp_x' has no row at bp=2"):
            specsolve_linopy.build(expanded(path), data)


#: B is a two-point curve from (10, 100): a load of 25 runs B at 20 and A at 5, for 155.
A_AND_SHORT_B = {
    'x': {('A', 0): 0.0, ('A', 1): 10.0, ('A', 2): 20.0, ('B', 0): 10.0, ('B', 1): 20.0},
    'y': {('A', 0): 0.0, ('A', 1): 50.0, ('A', 2): 140.0, ('B', 0): 100.0, ('B', 1): 130.0},
}


@pytest.fixture
def short_curve_inputs():
    """B's rows stop at its second breakpoint, and the condition says so."""
    present = {(g, k): ((g, k) in A_AND_SHORT_B['x']) for g in ('A', 'B') for k in range(3)}
    return {
        'generator': ['A', 'B'],
        'bp': [0, 1, 2],
        'load': pl.DataFrame({'value': [25.0]}),
        'p_max': pl.DataFrame({'generator': ['A', 'B'], 'value': [20.0, 20.0]}),
        'bp_x': curve_table(A_AND_SHORT_B['x']),
        'bp_y': curve_table(A_AND_SHORT_B['y']),
        'bp_present': curve_table(present),
    }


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

    def test_the_condition_is_smaller_than_padding_the_curve_out(self, short_curve_inputs):
        """The padded breakpoint costs a weight and a binary that the condition does not declare."""
        padded = {k: v for k, v in short_curve_inputs.items() if k != 'bp_present'}
        padded['bp_x'] = curve_table({**A_AND_SHORT_B['x'], ('B', 2): 20.0})
        padded['bp_y'] = curve_table({**A_AND_SHORT_B['y'], ('B', 2): 130.0})
        unmasked = raw_of(SHORT_CURVE)
        del unmasked['piecewise']['cost_curve']['where']
        del unmasked['parameters']['bp_present']

        with sps.build(expanded(raw_of(SHORT_CURVE)), short_curve_inputs) as masked_model:
            masked = masked_model.metrics()
            assert masked_model.solve('highs').objective == pytest.approx(155.0)
        with sps.build(expanded(unmasked), padded) as padded_model:
            grown = padded_model.metrics()
            assert padded_model.solve('highs').objective == pytest.approx(155.0), 'the same answer, larger'

        assert masked.columns < grown.columns, 'an absent breakpoint declares no weight and no segment binary'

    def test_an_absent_breakpoint_declares_no_segment_binary(self, short_curve_inputs):
        """A binary kept where no weight reaches is slack the objective cannot see, so the columns are read."""
        result = sps.solve(expanded(raw_of(SHORT_CURVE)), short_curve_inputs)

        built = {(row['generator'], row['bp']) for row in result.primal('cost_curve_seg').to_dicts()}

        assert ('B', 2) not in built, "B's curve stops at bp 1, so bp 2 has no segment to pick"
        assert ('A', 2) in built, 'A runs the whole axis'

    def test_a_curve_narrowed_by_its_own_breakpoints_asks_for_nothing_extra(self):
        """A `where:` naming a values parameter declares no second name to attach, and the curve still solves."""
        program = expanded(_nominated_condition_spec(), 'piecewise').program

        assert sorted(attachable(program)) == ['bp', 'bp_x', 'bp_y', 'load', 'snapshot'], (
            "the file's own parameters and dimensions, and nothing a block invented"
        )
        assert sorted(tidy_sources(program, _ONE_DIM_CURVE)) == ['bp', 'bp_x', 'bp_y', 'load', 'snapshot'], (
            'and `tidy_sources` gives back one table per name it takes'
        )
        assert sps.solve(expanded(_nominated_condition_spec()), _ONE_DIM_CURVE).objective == pytest.approx(95.0), (
            'and the data still attaches and the curve solves, narrowed to the rows of its own breakpoints'
        )


class TestAGateThatIsAbsent:
    @pytest.mark.parametrize('method', ['adjacency', 'sos2'])
    def test_a_gate_that_does_not_exist_leaves_the_curve_ungated(self, nonconvex_inputs, method):
        """Where the gate does not exist the weights sum to 1, as in a block with no `activity:` at all (#1158)."""
        raw = raw_of(GATED_YAML)
        raw['piecewise']['cost_curve']['method'] = method
        raw['parameters']['gate_rows'] = {'dims': ['snapshot'], 'dtype': 'bool', 'missing': False}
        raw['variables']['u'] = {'dims': ['snapshot'], 'domain': 'binary', 'where': 'gate_rows'}

        gated = [True, False] * 6
        data = {
            **nonconvex_inputs,
            'on_flag': pd.Series([0.0 if g else 1.0 for g in gated], index=pd.RangeIndex(12, name='snapshot')),
            'gate_rows': pd.Series(gated, index=pd.RangeIndex(12, name='snapshot')),
        }
        model = sps.build(expanded(raw), data)
        omitted = {c for c in model.diagnostics().omissions['constraint'] if c.startswith('cost_curve')}
        assert not omitted, 'every coordinate gets a convexity row — gated by the variable, or ungated at 1'

        result = model.solve()
        cost = primal_by_coordinate(result, 'op_cost', 'snapshot')
        for s, is_gated in enumerate(gated):
            expected = 0.0 if is_gated else curve(data['load'][s], data['bp_x'], data['bp_y'])
            assert cost[s] == pytest.approx(expected, abs=1e-6), (
                'the gate decides where it exists; where it does not, the curve holds unconditionally'
            )

    def test_a_narrowed_gate_declaring_its_absence_pins_the_curve_off(self, nonconvex_inputs):
        """`missing: 0` on the gate builds the convexity row everywhere, ``sum(lam) == 0`` where the gate is absent."""
        raw = raw_of(GATED_YAML)
        raw['parameters']['gate_rows'] = {'dims': ['snapshot'], 'dtype': 'bool', 'missing': False}
        raw['variables']['u'] = {
            'dims': ['snapshot'],
            'domain': 'binary',
            'where': 'gate_rows',
            'missing': 0,
        }

        rows = dict(expanded(raw, 'piecewise').program.constraints)
        assert 'cost_curve_convexity_ungated' not in rows, (
            'a gate that says its absence is zero wants one row, not the ungated half of a pair'
        )
        assert rows['cost_curve_convexity'].where is None, (
            'and that row has no condition — the gate reads 0 where it does not exist, so the row still builds'
        )

        gated = [True, False] * 6
        data = {
            **nonconvex_inputs,
            'on_flag': pd.Series([float(g) for g in gated], index=pd.RangeIndex(12, name='snapshot')),
            'gate_rows': pd.Series(gated, index=pd.RangeIndex(12, name='snapshot')),
        }
        model = sps.build(expanded(raw), data)
        omitted = set(model.diagnostics().omissions['constraint'])
        assert not [c for c in omitted if c.startswith('cost_curve')], (
            'a gate that says what its absence means leaves every row the block emits standing'
        )

        result = model.solve()
        cost = primal_by_coordinate(result, 'op_cost', 'snapshot')
        for s, on in enumerate(gated):
            expected = curve(data['load'][s], data['bp_x'], data['bp_y']) if on else 0.0
            assert cost[s] == pytest.approx(expected, abs=1e-6), 'the curve is off where the gate does not exist'
