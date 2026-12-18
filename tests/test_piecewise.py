"""Piecewise curves on both lanes: the breakpoints a curve must have, a curve a lane cannot read, and an absent gate.

The `lp` method's own cases are in ``test_piecewise_lp.py``.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import polars as pl
import pytest
import yaml as pyyaml

import specsolve as sps
from specsolve.errors import DataError, SpecsolveError
from tests.helpers import (
    EXAMPLES_DIR,
    RTOL,
    by_coordinate,
    expanded,
    override,
    primal_by_coordinate,
    schema_of,
    spec_mapping,
)
from tests.models import CHP_YAML, GATED_YAML, NONCONVEX_YAML, SOS2_SPEC, curve_table

CONVEX = override(spec_mapping(NONCONVEX_YAML), **{'piecewise.cost_curve.method': 'convex'})

#: A curve per generator whose `where:` says how far it runs.
SHORT_CURVE = Path(__file__).parent / 'specs' / 'piecewise_short_curve.yaml'

#: Dispatch whose cost is bounded below by the segment lines of a convex curve.
LP_LINES = Path(__file__).parent / 'specs' / 'piecewise_lp_lines.yaml'

#: Slopes 1, 2 then 3 — convex, and strictly increasing in x.
BREAKPOINTS_X = [0.0, 10.0, 20.0, 30.0]
BREAKPOINTS_Y = [0.0, 10.0, 30.0, 60.0]
SNAPSHOTS = [0, 1, 2]
LOAD = [5.0, 15.0, 25.0]


def curve(p, bp_x, bp_y) -> float:
    return float(np.interp(p, np.asarray(bp_x), np.asarray(bp_y)))


def nonconvex_inputs():
    """A concave curve and a load that reaches into it, so the chord undercuts the curve and the binaries bear load."""
    from tests.oracle import pd

    rng = np.random.default_rng(13)
    bp_x = pd.Series([0.0, 40.0, 100.0], index=pd.RangeIndex(3, name='bp'))
    bp_y = pd.Series([0.0, 30.0, 55.0], index=pd.RangeIndex(3, name='bp'))
    load = pd.Series(rng.uniform(5, 95, 12).round(2), index=pd.RangeIndex(12, name='snapshot'))
    return {'load': load, 'bp_x': bp_x, 'bp_y': bp_y, 'snapshot': load.index, 'bp': bp_x.index}


def _of(table, generator):
    """One generator's breakpoint values, in order."""
    return table.loc[table['generator'] == generator, 'value'].to_numpy()


#: B is a two-point curve from (10, 100): a load of 25 runs B at 20 and A at 5, for 155.
A_AND_SHORT_B = {
    'x': {('A', 0): 0.0, ('A', 1): 10.0, ('A', 2): 20.0, ('B', 0): 10.0, ('B', 1): 20.0},
    'y': {('A', 0): 0.0, ('A', 1): 50.0, ('A', 2): 140.0, ('B', 0): 100.0, ('B', 1): 130.0},
}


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


def _two_loads() -> dict:
    """The concave curve of ``piecewise_nonconvex.yaml``, at loads of 20 and 70."""
    return {
        'snapshot': [0, 1],
        'bp': [0, 1, 2],
        'load': [20.0, 70.0],
        'bp_x': [0.0, 40.0, 100.0],
        'bp_y': [0.0, 30.0, 55.0],
    }


def _written_out_of_order() -> dict:
    """The curve of [`_two_loads`][] with its rows in the order 2, 0, 1, and no labels of `bp`."""
    return {
        'snapshot': [0, 1],
        'load': [20.0, 70.0],
        'bp_x': pl.DataFrame({'bp': [2, 0, 1], 'value': [100.0, 0.0, 40.0]}),
        'bp_y': pl.DataFrame({'bp': [2, 0, 1], 'value': [55.0, 0.0, 30.0]}),
    }


#: A curve per generator along `bp`, with no `where:` to say how far each one runs.
TWO_DIM = spec_mapping("""
dimensions:
  snapshot: {dtype: int, ordered: true}
  generator: {dtype: str}
  bp: {dtype: int, ordered: true}
parameters:
  load: {dims: [snapshot]}
  bp_x: {dims: [generator, bp]}
  bp_y: {dims: [generator, bp]}
variables:
  p: {dims: [snapshot, generator], bounds: {lower: 0, upper: 100}}
  op_cost: {dims: [snapshot, generator], bounds: {lower: 0}}
piecewise:
  cost_curve: {along: bp, dims: [snapshot, generator], links: {p: [p, bp_x], op_cost: [op_cost, bp_y]}}
constraints:
  balance: {dims: [snapshot], expression: 'sum(p, over=generator) == load'}
objective: {sense: minimize, expression: 'sum(sum(op_cost, over=generator), over=snapshot)'}
""")

#: [`A_AND_SHORT_B`][] with B carried on to (30, 200), so neither curve stops short.
WHOLE = {
    'x': {**A_AND_SHORT_B['x'], ('B', 2): 30.0},
    'y': {**A_AND_SHORT_B['y'], ('B', 2): 200.0},
}


def _one_snapshot(**curve) -> dict:
    """[`TWO_DIM`][]'s one snapshot, at a load of 25, with *curve*."""
    return {'snapshot': [0], 'generator': ['A', 'B'], 'load': [25.0], **curve}


def _present(*marked: tuple[str, int]) -> pl.DataFrame:
    """A condition over both generators' three breakpoints, true at *marked*."""
    return curve_table({(g, k): (g, k) in marked for g in ('A', 'B') for k in range(3)})


def _relational(load=None, xs=None, ys=None):
    xs = BREAKPOINTS_X if xs is None else xs
    ys = BREAKPOINTS_Y if ys is None else ys
    return {
        'snapshot': pl.DataFrame({'snapshot': SNAPSHOTS}),
        'bp': pl.DataFrame({'bp': list(range(len(xs)))}),
        'load': pl.DataFrame({'snapshot': SNAPSHOTS, 'value': LOAD if load is None else load}),
        'bp_x': pl.DataFrame({'bp': list(range(len(xs))), 'value': xs}),
        'bp_y': pl.DataFrame({'bp': list(range(len(ys))), 'value': ys}),
    }


class TestContract:
    class TestTheLambdaFormulationEndToEnd:
        def test_the_solution_sits_on_the_curve_not_on_its_hull(self):
            """The λ formulation reaches the curve itself, not the chord under it."""
            from tests.differential import differential

            data = nonconvex_inputs()
            expected = sum(curve(v, data['bp_x'], data['bp_y']) for v in data['load'])

            with differential(NONCONVEX_YAML, data) as run:
                assert run.oracle == pytest.approx(expected, rel=1e-6), 'ON the curve, not on the hull'

                cost = primal_by_coordinate(run.result, 'op_cost', 'snapshot')
                for s, load_v in data['load'].items():
                    assert cost[s] == pytest.approx(curve(load_v, data['bp_x'], data['bp_y']), abs=1e-6), (
                        'each snapshot is priced on the curve at its load'
                    )

        def test_the_convex_flag_gives_the_hull_and_stays_a_pure_lp(self):
            """`method: convex` drops the binaries, so the concave curve relaxes to its chord and lands below the curve."""
            from tests.differential import differential

            data = nonconvex_inputs()

            program = expanded(CONVEX, 'piecewise').program
            assert all(v.domain == 'continuous' for v in program.variables.values()), 'method: convex is a pure LP'

            on_curve = sum(curve(v, data['bp_x'], data['bp_y']) for v in data['load'])
            chord = sum(0.55 * v for v in data['load'])  # the (100, 55) chord from the origin
            with differential(CONVEX, data) as run:
                assert run.oracle == pytest.approx(chord, rel=1e-6), (
                    'the hull is the chord from the origin to (100, 55)'
                )
                assert run.oracle < on_curve, 'the hull undercuts a concave curve'

        def test_three_links_all_track_the_same_curve_position(self):
            from tests.differential import differential
            from tests.oracle import pd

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
                    assert fuel[s] == pytest.approx(curve(load_v, power_bp, fuel_bp), abs=1e-6), (
                        'fuel sits on its curve at the power the load sets'
                    )
                    assert heat[s] == pytest.approx(curve(load_v, power_bp, heat_bp), abs=1e-6), (
                        'heat sits on its curve at the same position'
                    )

        def test_activity_gates_the_curve_off(self):
            """Gated on, the cost sits on the curve at the pinned load; gated off, it is pinned to zero."""
            from tests.differential import differential
            from tests.oracle import pd

            data = nonconvex_inputs()
            on_flag = pd.Series([1.0, 0.0] * 6, index=pd.RangeIndex(12, name='snapshot'))
            data = {**data, 'on_flag': on_flag}

            with differential(GATED_YAML, data) as run:
                cost = primal_by_coordinate(run.result, 'op_cost', 'snapshot')
                for s in on_flag.index:
                    expected = curve(data['load'][s], data['bp_x'], data['bp_y']) if on_flag[s] else 0.0
                    assert cost[s] == pytest.approx(expected, abs=1e-6), (
                        'on where the gate is on, at zero where it is off'
                    )

        def test_breakpoints_may_vary_along_another_dim(self):
            """Each generator of examples/piecewise.yaml has its own convex curve, and each one's cost sits on its own."""
            from tests.differential import differential
            from tests.oracle import pd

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
                    assert cost[(s, g)] == pytest.approx(expected, abs=1e-5), (
                        "each generator's cost sits on its own curve"
                    )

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

        def test_the_sos2_method_reaches_the_curve_the_binaries_reach(self):
            """On the concave fixture a set that restricted nothing would give the chord rather than the curve."""
            from tests.differential import differential

            data = nonconvex_inputs()
            on_curve = sum(curve(v, data['bp_x'], data['bp_y']) for v in data['load'])

            with differential(SOS2_SPEC, data) as run:
                assert run.result.objective == pytest.approx(on_curve, rel=1e-6), 'ON the curve, not on the hull'
                cost = primal_by_coordinate(run.result, 'op_cost', 'snapshot')
                for s, load_v in data['load'].items():
                    assert cost[s] == pytest.approx(curve(load_v, data['bp_x'], data['bp_y']), abs=1e-6), (
                        'each snapshot is priced on the curve at its load'
                    )

        def test_the_sos2_method_solves_natively_where_the_sink_has_the_concept(self):
            pytest.importorskip('gurobipy', reason='the native SOS path needs the [gurobi] extra')
            data = nonconvex_inputs()
            on_curve = sum(curve(v, data['bp_x'], data['bp_y']) for v in data['load'])
            assert sps.solve(expanded(SOS2_SPEC, 'piecewise'), data, solver_name='gurobi').objective == pytest.approx(
                on_curve, rel=1e-6
            ), 'gurobi branches on the set and reaches the curve'

        def test_both_lanes_check_the_entries_a_formulation_emits(self):
            """A values parameter over a dimension its link's row is not is refused by name of the link, not of a generated row."""
            spec = override(
                spec_mapping(NONCONVEX_YAML),
                **{'dimensions.zone': {'dtype': 'str'}, 'parameters.bp_y': {'dims': ['zone', 'bp']}},
            )
            with pytest.raises(
                sps.errors.DimensionError,
                match=r"link 'op_cost' values parameter 'bp_y' is over \['zone'\], and its row \['snapshot'\] is not",
            ):
                sps.check(spec)

    class TestWhatTheBreakpointsOfACurveMustBe:
        """Increasing, bent one way under `method: convex`, and ordered by the labels of `bp` rather than by row."""

        @pytest.mark.parametrize(
            ('sources', 'says'),
            [
                pytest.param(
                    {'bp': [0, 1, 2, 3], 'bp_x': [0.0, 30.0, 60.0, 100.0], 'bp_y': [0.0, 10.0, 40.0, 50.0]},
                    'exact only for a single bend',
                    id='convex-then-concave-the-hull-would-cut-corners',
                ),
                pytest.param({'bp_x': [0.0, 50.0, 40.0]}, 'strictly increasing', id='breakpoints-that-go-backwards'),
            ],
        )
        def test_convex_breakpoints_that_are_not_convex_are_refused(self, sources, says):
            """A curve that bends both ways, whose hull would cut its corners, or whose x goes backwards is refused under `method: convex` where the data is read, on both lanes."""
            from tests.differential import both_lanes_refuse

            both_lanes_refuse(CONVEX, _two_loads() | sources, says)

        def test_the_curvature_guard_also_fires_through_the_relational_adapter(self):
            """A curve that bends one way passes the guard the backwards one above meets, and solves to its chord."""
            from tests.differential import differential

            with differential(CONVEX, _two_loads()) as run:
                assert run.result.objective == pytest.approx(49.5, rel=1e-9, abs=1e-9), (
                    'the chord at loads of 20 and 70'
                )

        def test_a_curve_written_out_of_order_is_the_same_curve(self):
            """A row order is not a breakpoint order; the order of the labels of `bp` is, so this is the curve above (#1122)."""
            from tests.differential import differential

            with differential(CONVEX, _written_out_of_order() | {'bp': [0, 1, 2]}) as run:
                assert run.result.objective == pytest.approx(49.5, rel=1e-9, abs=1e-9), 'the chord of the curve above'

    class TestACurveTheLanesCannotRead:
        def test_a_curve_left_as_written_backwards_or_short_is_refused(self, tmp_path):
            """Unexpanded, labelled backwards (#1122) or a `{label: value}` short of a breakpoint."""
            from tests.oracle import pd, specsolve_linopy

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
            backwards = nonconvex_inputs() | {'bp': pd.Index([2, 1, 0], name='bp')}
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

        def test_a_curve_short_of_a_breakpoint_is_refused(self):
            """A missing breakpoint row read as zero is a vertex at the origin, so both lanes refuse it and name the row."""
            from tests.differential import both_lanes_refuse

            short = _one_snapshot(
                bp=[0, 1, 2], bp_x=curve_table(A_AND_SHORT_B['x']), bp_y=curve_table(A_AND_SHORT_B['y'])
            )
            both_lanes_refuse(TWO_DIM, short, "parameter 'bp_x' has no row at bp=2, generator=B")

        def test_a_curve_supplied_at_every_breakpoint_passes(self):
            """The guard is about gaps, not about how the table is written."""
            from tests.differential import differential

            whole = _one_snapshot(bp=[0, 1, 2], bp_x=curve_table(WHOLE['x']), bp_y=curve_table(WHOLE['y']))
            with differential(TWO_DIM, whole) as run:
                assert run.result.objective == pytest.approx(155.0, rel=1e-9, abs=1e-9), 'B at 20 and A at 5'

        def test_a_load_past_the_last_breakpoint_is_outside_an_lp_curve(self):
            """The domain rows hold the output inside the curve rather than reading it off the last slope extended."""
            lines = expanded(spec_mapping(Path(__file__).parent / 'specs' / 'piecewise_lp_lines.yaml'))
            sources = {'snapshot': [0, 1, 2], 'bp': [0, 1, 2, 3], 'load': [5.0, 15.0, 45.0]}
            sources |= {'bp_x': [0.0, 10.0, 20.0, 30.0], 'bp_y': [0.0, 10.0, 30.0, 60.0]}
            with sps.solve(lines, sources) as result:
                assert not result.is_ok, 'a load past the last breakpoint has no point on the curve'

    class TestACurveShorterThanItsBreakpointDimension:
        """A `where:` on the block narrows the curve, alike on both lanes."""

        def test_the_condition_is_smaller_than_padding_the_curve_out(self):
            """The padded breakpoint costs a weight and a binary that the condition does not declare."""
            padded = {k: v for k, v in short_curve_inputs().items() if k != 'bp_present'}
            padded['bp_x'] = curve_table({**A_AND_SHORT_B['x'], ('B', 2): 20.0})
            padded['bp_y'] = curve_table({**A_AND_SHORT_B['y'], ('B', 2): 130.0})
            unmasked = spec_mapping(SHORT_CURVE)
            del unmasked['piecewise']['cost_curve']['where']
            del unmasked['parameters']['bp_present']

            with sps.build(expanded(spec_mapping(SHORT_CURVE)), short_curve_inputs()) as masked_model:
                masked = masked_model.metrics()
                assert masked_model.solve(solver_name='highs').objective == pytest.approx(155.0), (
                    'B runs at 20 on its own two points and A at 5'
                )
            with sps.build(expanded(unmasked), padded) as padded_model:
                grown = padded_model.metrics()
                assert padded_model.solve(solver_name='highs').objective == pytest.approx(155.0), (
                    'the same answer, larger'
                )

            assert masked.columns < grown.columns, 'an absent breakpoint declares no weight and no segment binary'

        @pytest.mark.parametrize(
            'patch',
            [
                pytest.param({'piecewise.cost_curve.method': 'adjacency'}, id='adjacency'),
                pytest.param(
                    {
                        'piecewise.cost_curve.method': 'lp',
                        'piecewise.cost_curve.links.op_cost': ['op_cost', 'bp_y', '>='],
                    },
                    id='lp',
                ),
                pytest.param({'piecewise.cost_curve.method': 'sos2'}, id='sos2'),
                pytest.param({'piecewise.cost_curve.method': 'convex'}, id='convex'),
            ],
        )
        def test_a_narrowed_curve_reaches_the_optimum_its_own_points_put_it_at(self, patch):
            """Every method reads the condition on both lanes; B runs at 20 on its own two points and A at 5."""
            from tests.differential import differential

            with differential(override(spec_mapping(SHORT_CURVE), **patch), short_curve_inputs()) as run:
                assert run.result.objective == pytest.approx(155.0, rel=1e-9, abs=1e-9), 'B at 20 and A at 5'

        @pytest.mark.parametrize(
            'bp_present',
            [pytest.param(_present(('A', 0), ('A', 1), ('A', 2), ('B', 0), ('B', 2)), id='a-gap-in-the-condition')],
        )
        def test_a_condition_with_a_gap_in_it_is_refused(self, bp_present):
            """The rows read the condition as a length, so a gap in it would build another curve; both curves are whole here."""
            from tests.differential import both_lanes_refuse

            sources = short_curve_inputs() | {
                'bp_x': curve_table(WHOLE['x']),
                'bp_y': curve_table(WHOLE['y']),
                'bp_present': bp_present,
            }
            both_lanes_refuse(SHORT_CURVE, sources, 'must mark a consecutive run')

        def test_a_condition_that_marks_no_breakpoint_leaves_no_curve(self):
            """A condition false at every breakpoint of B is no curve; B declares no weight and runs at its bound for nothing."""
            from tests.differential import differential

            sources = short_curve_inputs() | {
                'bp_x': curve_table(WHOLE['x']),
                'bp_y': curve_table(WHOLE['y']),
                'bp_present': _present(('A', 0), ('A', 1), ('A', 2)),
            }
            with differential(SHORT_CURVE, sources) as run:
                assert run.result.objective == pytest.approx(25.0, rel=1e-6, abs=1e-9), 'A carries 5 at 5 a unit'
                assert by_coordinate(run.result.primal('cost_curve_lam')) == pytest.approx(
                    {('0', 'A'): 0.5, ('1', 'A'): 0.5, ('2', 'A'): 0.0}, rel=1e-6, abs=1e-9
                ), 'A sits halfway along its first segment, and B has no weight at all'

        def test_values_missing_where_the_condition_says_present_are_still_refused(self):
            """The guard for a gap follows the condition, and with a condition declared it says to narrow that one (#1105)."""
            from tests.differential import both_lanes_refuse

            short = curve_table({('A', 0): 0.0, ('A', 1): 10.0, ('B', 0): 10.0, ('B', 1): 20.0})
            refused = both_lanes_refuse(
                SHORT_CURVE,
                short_curve_inputs() | {'bp_x': short},
                'every breakpoint the curve runs through needs a row',
            )
            assert "narrow where: 'bp_present' to where the curve runs" in refused

        def test_values_the_condition_leaves_out_are_left_alone(self):
            """A table wider than the block uses is ordinary; the row the condition leaves out is not read."""
            from tests.differential import differential

            wider = curve_table({**A_AND_SHORT_B['x'], ('B', 2): 999.0})
            with differential(SHORT_CURVE, short_curve_inputs() | {'bp_x': wider}) as run:
                assert run.result.objective == pytest.approx(155.0, rel=1e-9, abs=1e-9), 'B at 20 and A at 5'

    class TestAGateThatIsAbsent:
        @pytest.mark.parametrize(
            'missing_zero',
            [
                pytest.param(False, id='ungated-where-the-gate-does-not-exist'),
                pytest.param(True, id='a-gate-declaring-missing-zero-pins-the-curve-off'),
            ],
        )
        def test_a_gate_that_does_not_exist_leaves_the_curve_ungated_unless_it_says_it_is_zero(self, missing_zero):
            """The weights sum to 1 where the gate does not exist, as with no `activity:`, or to 0 under `missing: 0` (#1158)."""
            from tests.oracle import pd

            gate = {'dims': ['snapshot'], 'domain': 'binary', 'where': 'gate_rows'} | (
                {'missing': 0} if missing_zero else {}
            )
            raw = override(
                spec_mapping(NONCONVEX_YAML),
                **{
                    'parameters.on_flag': {'dims': ['snapshot']},
                    'parameters.gate_rows': {'dims': ['snapshot'], 'dtype': 'bool', 'missing': False},
                    'variables.u': gate,
                    'piecewise.cost_curve.activity': 'u',
                    'constraints.commit': {'dims': ['snapshot'], 'expression': 'u == on_flag'},
                    'constraints.balance.expression': 'p == load * on_flag',
                },
            )
            exists = [True, False] * 6
            on = [float(g) if missing_zero else float(not g) for g in exists]
            index = pd.RangeIndex(12, name='snapshot')
            data = nonconvex_inputs() | {
                'on_flag': pd.Series(on, index=index),
                'gate_rows': pd.Series(exists, index=index),
            }
            model = sps.build(expanded(raw), data)
            omitted = [c for c in model.diagnostics().omissions['constraint'] if c.startswith('cost_curve')]
            assert not omitted, 'every coordinate gets a convexity row, gated by the variable or ungated'
            cost = primal_by_coordinate(model.solve(), 'op_cost', 'snapshot')
            expected = {s: float(np.interp(data['load'][s], data['bp_x'], data['bp_y'])) * on[s] for s in range(12)}
            assert cost == pytest.approx(expected, abs=1e-6), 'the curve holds where it is on, and nowhere else'

        @pytest.mark.parametrize('method', ['adjacency', 'sos2'])
        def test_a_gate_that_does_not_exist_leaves_the_curve_ungated(self, method):
            """Where the gate does not exist the weights sum to 1, as in a block with no `activity:` at all (#1158)."""
            from tests.oracle import pd

            raw = spec_mapping(GATED_YAML)
            raw['piecewise']['cost_curve']['method'] = method
            raw['parameters']['gate_rows'] = {'dims': ['snapshot'], 'dtype': 'bool', 'missing': False}
            raw['variables']['u'] = {'dims': ['snapshot'], 'domain': 'binary', 'where': 'gate_rows'}

            gated = [True, False] * 6
            data = {
                **nonconvex_inputs(),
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

        def test_a_narrowed_gate_declaring_its_absence_pins_the_curve_off(self):
            """`missing: 0` on the gate builds the convexity row everywhere, ``sum(lam) == 0`` where the gate is absent."""
            from tests.oracle import pd

            raw = spec_mapping(GATED_YAML)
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
                **nonconvex_inputs(),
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

    class TestAnLpCurveAndItsHullAreOneModel:
        def test_lp_and_convex_reach_one_optimum(self):
            """Under minimisation both formulations of one convex curve are exact, so their objectives are one number."""
            hull = override(
                spec_mapping(LP_LINES),
                **{
                    'piecewise.cost_curve.method': 'convex',
                    'piecewise.cost_curve.links': {'p': ['p', 'bp_x'], 'op_cost': ['op_cost', 'bp_y']},
                },
            )

            with (
                sps.solve(expanded(spec_mapping(LP_LINES)), _relational()) as lines,
                sps.solve(expanded(hull), _relational()) as weights,
            ):
                assert lines.objective == pytest.approx(weights.objective, rel=RTOL), (
                    'the segment lines and the weights reach one optimum'
                )

    class TestWhatAnLpCurveCosts:
        def test_the_saving_is_columns_paid_for_in_rows(self):
            """`lp` declares no weight per breakpoint, and writes a row per segment plus two holding the domain instead."""
            sizes = {}
            for method, links in (
                ('convex', {'p': ['p', 'bp_x'], 'op_cost': ['op_cost', 'bp_y']}),
                ('lp', {'p': ['p', 'bp_x'], 'op_cost': ['op_cost', 'bp_y', '>=']}),
            ):
                spec = override(
                    spec_mapping(LP_LINES),
                    **{'piecewise.cost_curve.method': method, 'piecewise.cost_curve.links': links},
                )
                built = sps.build(expanded(spec), _relational())
                sizes[method] = built.metrics()
                built.close()

            weights = len(SNAPSHOTS) * len(BREAKPOINTS_X)
            assert sizes['convex'].columns - sizes['lp'].columns == weights, (
                f'lp declares no weights, so it is exactly the {weights} lambda columns lighter'
            )
            assert sizes['lp'].rows > sizes['convex'].rows, (
                'and it pays for them in rows — this is a trade, not a free win'
            )

    class TestTheCurvatureThatMakesAnLpCurveExact:
        def test_a_curve_bound_to_a_path_is_checked_like_one_in_memory(self, tmp_path):
            """A concave curve handed over as parquet is refused on both lanes; unchecked it gives 155 for 110 (#1123)."""
            from tests.oracle import specsolve_linopy

            concave = [0.0, 30.0, 50.0, 60.0]
            sources = _relational(ys=concave)
            for name in ('bp_x', 'bp_y'):
                sources[name].write_parquet(tmp_path / f'{name}.parquet')
                sources[name] = tmp_path / f'{name}.parquet'

            for lane in (sps.build, specsolve_linopy.build):
                with pytest.raises(DataError, match='exact only for a convex curve'):
                    lane(expanded(spec_mapping(LP_LINES)), sources)


class TestRefusals:
    class TestWhatTheBreakpointsOfACurveMustBe:
        def test_a_breakpoint_dimension_with_no_labels_keeps_its_own_message(self):
            """With no labels there is no order, so a curve written out of order meets the message that names the labels."""
            from tests.differential import both_lanes_refuse

            refused = both_lanes_refuse(CONVEX, _written_out_of_order(), 'has no labels')
            assert 'strictly increasing' not in refused, 'the order of the rows is not what is refused'

    class TestACurveTheLanesCannotRead:
        def test_a_dimension_with_no_labels_keeps_its_own_message(self):
            """A curve cannot be short of a breakpoint no one declared, so a complete one meets the message that names the labels."""
            from tests.differential import both_lanes_refuse

            curve = _one_snapshot(
                bp_x=curve_table({('A', 0): 0.0, ('A', 1): 20.0, ('B', 0): 10.0, ('B', 1): 20.0}),
                bp_y=curve_table({('A', 0): 0.0, ('A', 1): 140.0, ('B', 0): 100.0, ('B', 1): 130.0}),
            )
            both_lanes_refuse(TWO_DIM, curve, 'has no labels')

    class TestACurveShorterThanItsBreakpointDimension:
        def test_the_gap_message_offers_the_condition_to_a_block_that_has_none(self):
            """A ragged curve under a block with no `where:` is told to declare one; with one declared, the case above."""
            from tests.differential import both_lanes_refuse

            spec = override(
                spec_mapping(SHORT_CURVE),
                parameters={
                    'p_max': {'dims': ['generator']},
                    'load': {'dims': []},
                    'bp_x': {'dims': ['generator', 'bp'], 'missing': 'absent'},
                    'bp_y': {'dims': ['generator', 'bp'], 'missing': 'absent'},
                },
                **{
                    'piecewise.cost_curve': {
                        'along': 'bp',
                        'dims': ['generator'],
                        'links': {'p': ['p', 'bp_x'], 'op_cost': ['op_cost', 'bp_y']},
                    }
                },
            )
            sources = {name: table for name, table in short_curve_inputs().items() if name != 'bp_present'}
            both_lanes_refuse(spec, sources, 'declare a where: that sets how far the curve runs')

    class TestTheCurvatureThatMakesAnLpCurveExact:
        def test_a_curve_that_bends_the_wrong_way_twice_is_refused_at_the_first_breakpoint(self):
            """Twenty builds on each lane name `bp=1`; the refusal named `bp=1` on one build and `bp=2` on another (#2296)."""
            from tests.differential import both_lanes_refuse

            stretched = override(spec_mapping(LP_LINES), **{'variables.p.bounds.upper': 3e6})
            sources = _relational(
                load=[5e5, 1.5e6, 2.5e6], xs=[0.0, 1e6, 2e6, 3e6], ys=[0.0, 1e6, 2e6 - 1000.0, 3e6 - 3000.0]
            )

            named = {
                both_lanes_refuse(stretched, sources, 'exact only for a convex curve').rpartition('Not so at ')[2]
                for _ in range(20)
            }

            assert named == {'bp=1'}, 'the curve bends the wrong way at bp=1 and bp=2, and bp=1 comes first'


class TestEdgeCases:
    class TestWhatTheExpansionEmitsAndRefuses:
        @pytest.mark.parametrize('solver_name', ['gurobi', 'xpress'])
        def test_a_model_whose_only_discrete_part_is_a_set_records_the_bound_it_proved(self, solver_name):
            """No column is integral, so only the set makes the solve branch, and the record reads a bound for it."""
            pytest.importorskip({'gurobi': 'gurobipy', 'xpress': 'xpress'}[solver_name])
            with sps.solve(expanded(SOS2_SPEC, 'piecewise'), nonconvex_inputs(), solver_name=solver_name) as result:
                record = result.record
            assert record.dual_bound == pytest.approx(record.objective, rel=1e-3), 'a set alone is a branched solve'

        def test_the_sos2_method_gates_off_like_the_binaries_do(self):
            """A gated-off block sets every weight to zero, a state the set admits, so `sos2` keeps `activity`."""
            from tests.differential import differential
            from tests.oracle import pd

            data = nonconvex_inputs()
            gated = override(spec_mapping(GATED_YAML), **{'piecewise.cost_curve.method': 'sos2'})
            on_flag = pd.Series([1.0, 0.0] * 6, index=pd.RangeIndex(12, name='snapshot'))

            with differential(gated, {**data, 'on_flag': on_flag}) as run:
                cost = primal_by_coordinate(run.result, 'op_cost', 'snapshot')
                for s in on_flag.index:
                    expected = curve(data['load'][s], data['bp_x'], data['bp_y']) if on_flag[s] else 0.0
                    assert cost[s] == pytest.approx(expected, abs=1e-6), (
                        'on where the gate is on, at zero where it is off'
                    )

        def test_the_adjacency_row_survives_at_the_first_breakpoint(self):
            """The shifted term is filled at the first breakpoint, so its row reads ``lam <= seg`` and is kept (#289)."""
            from tests.differential import differential

            data = nonconvex_inputs()
            with differential(NONCONVEX_YAML, data) as run:
                first = run.model.constraints['cost_curve_adjacency'].labels.isel({'bp': 0}).values
                assert (first != -1).all(), 'the first breakpoint lost its adjacency row'

    class TestACurveShorterThanItsBreakpointDimension:
        """A `where:` on the block narrows the curve, alike on both lanes."""

        def test_an_absent_breakpoint_declares_no_segment_binary(self):
            """A binary kept where no weight reaches is slack the objective cannot see, so the columns are read."""
            result = sps.solve(expanded(spec_mapping(SHORT_CURVE)), short_curve_inputs())

            built = {(row['generator'], row['bp']) for row in result.primal('cost_curve_seg').to_dicts()}

            assert ('B', 2) not in built, "B's curve stops at bp 1, so bp 2 has no segment to pick"
            assert ('A', 2) in built, 'A runs the whole axis'
