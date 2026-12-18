"""Piecewise curves under `method: lp`: the curve as its own segment lines, exact where it bends the way its sign states."""

from __future__ import annotations

import re
from pathlib import Path

import polars as pl
import pytest

from tests.differential import both_lanes_refuse, differential
from tests.helpers import in_coordinate_order, override, spec_mapping

#: Dispatch whose cost is bounded below by the segment lines of a curve.
LP_LINES = Path(__file__).parent / 'specs' / 'piecewise_lp_lines.yaml'

#: A cost curve per unit, bounded below by its segment lines.
PER_UNIT = spec_mapping("""
dimensions:
  snapshot: {dtype: int, ordered: true}
  unit: {dtype: str}
  bp: {dtype: int, ordered: true}
parameters:
  load: {dims: [snapshot]}
  bp_x: {dims: [unit, bp]}
  bp_y: {dims: [unit, bp]}
variables:
  p: {dims: [snapshot, unit], bounds: {lower: 0, upper: 100}}
  op_cost: {dims: [snapshot, unit], bounds: {lower: 0}}
piecewise:
  cost_curve: {along: bp, dims: [snapshot, unit], links: {p: [p, bp_x], op_cost: [op_cost, bp_y, '>=']}, method: lp}
constraints:
  balance: {dims: [snapshot], expression: 'sum(p, over=unit) == load'}
objective: {sense: minimize, expression: sum(op_cost)}
""")

#: [`PER_UNIT`][] whose curves run as far as their values do.
RAGGED_BY_VALUES = override(
    PER_UNIT,
    **{
        'parameters.bp_x.missing': 'absent',
        'parameters.bp_y.missing': 'absent',
        'piecewise.cost_curve.where': 'bp_x',
    },
)

#: A cost curve per unit that runs as far as the condition `runs_to` marks.
RAGGED_BY_MASK = spec_mapping("""
dimensions:
  snapshot: {dtype: int, ordered: true}
  unit: {dtype: str}
  bp: {dtype: int, ordered: true}
parameters:
  load: {dims: [snapshot]}
  bp_x: {dims: [unit, bp], missing: absent}
  bp_y: {dims: [unit, bp], missing: absent}
  runs_to: {dims: [unit, bp], dtype: bool, missing: false}
variables:
  p: {dims: [snapshot, unit], bounds: {lower: 0, upper: 100}}
  op_cost: {dims: [snapshot, unit], bounds: {lower: 0}}
piecewise:
  cost_curve:
    along: bp
    dims: [snapshot, unit]
    where: runs_to
    links: {p: [p, bp_x], op_cost: [op_cost, bp_y, '>=']}
    method: lp
constraints:
  balance: {dims: [snapshot], expression: 'sum(p, over=unit) == load'}
objective: {sense: minimize, expression: sum(op_cost)}
""")


def _three_loads() -> dict:
    """Slopes 1, 2 then 3 from the origin, and a load in each segment."""
    return {
        'snapshot': [0, 1, 2],
        'bp': [0, 1, 2, 3],
        'load': [5.0, 15.0, 25.0],
        'bp_x': [0.0, 10.0, 20.0, 30.0],
        'bp_y': [0.0, 10.0, 30.0, 60.0],
    }


def _one_point() -> dict:
    """A curve that is the one point (10, 25), and a load of 10 at each snapshot."""
    return {'snapshot': [0, 1, 2], 'bp': [0], 'load': [10.0, 10.0, 10.0], 'bp_x': [10.0], 'bp_y': [25.0]}


def _by_unit(**values: list) -> pl.DataFrame:
    """One curve per unit, each from the first breakpoint: ``_by_unit(a=[0.0, 10.0], b=[5.0])``."""
    return pl.DataFrame(
        {
            'unit': [unit for unit, run in values.items() for _ in run],
            'bp': [k for run in values.values() for k in range(len(run))],
            'value': [value for run in values.values() for value in run],
        }
    )


def _per_unit_loads(bp_y_of_b: list[float]) -> dict:
    """[`PER_UNIT`][]'s three loads, a's curve that of [`_three_loads`][] and b's run through *bp_y_of_b*."""
    return {
        'snapshot': [0, 1, 2],
        'unit': ['a', 'b'],
        'bp': [0, 1, 2, 3],
        'load': [5.0, 15.0, 25.0],
        'bp_x': _by_unit(a=[0.0, 10.0, 20.0, 30.0], b=[0.0, 10.0, 20.0, 30.0]),
        'bp_y': _by_unit(a=[0.0, 10.0, 30.0, 60.0], b=bp_y_of_b),
    }


def _one_load(**tables: pl.DataFrame) -> dict:
    """One snapshot at a load of 5, over two units and three breakpoints, with *tables*."""
    return {'snapshot': [0], 'unit': ['a', 'b'], 'bp': [0, 1, 2], 'load': [5.0], **tables}


#: b's three points, whose third runs backwards and bends the wrong way.
BACKWARDS_PAST_TWO = {
    'bp_x': _by_unit(a=[0.0, 10.0, 20.0], b=[5.0, 15.0, 1.0]),
    'bp_y': _by_unit(a=[0.0, 10.0, 30.0], b=[25.0, 60.0, 500.0]),
}

#: b's three points, convex and increasing.
THREE_EACH = {
    'bp_x': _by_unit(a=[0.0, 10.0, 20.0], b=[5.0, 15.0, 40.0]),
    'bp_y': _by_unit(a=[0.0, 10.0, 30.0], b=[25.0, 60.0, 200.0]),
}


class TestContract:
    class TestACostBoundedBelowByTheSegmentLines:
        def test_the_cost_lands_on_the_curve_and_both_lanes_agree(self):
            """Under minimisation the epigraph binds, so each snapshot's cost is the curve read at its load."""
            with differential(LP_LINES, _three_loads(), lp=True) as run:
                metrics = run.relational.metrics()
                assert (metrics.columns, metrics.rows) == (9, 18), (
                    'p, op_cost and running at three snapshots, and six rows a snapshot'
                )
                assert run.result.objective == pytest.approx(70.0, rel=1e-9, abs=1e-9), '5 + 20 + 45'
                assert in_coordinate_order(run.result.primal('op_cost')) == pytest.approx(
                    [5.0, 20.0, 45.0], rel=1e-9, abs=1e-9
                ), 'each cost is the curve at its load'

        @pytest.mark.parametrize(
            ('patch', 'sources', 'says'),
            [
                pytest.param(
                    {},
                    {'bp_y': [0.0, 30.0, 50.0, 60.0]},
                    'exact only for a convex curve',
                    id='a-cost-bounded-below-by-a-concave-curve',
                ),
                pytest.param(
                    {
                        'piecewise.cost_curve.links': {'p': ['p', 'bp_x'], 'op_cost': ['op_cost', 'bp_y', '<=']},
                        'objective.sense': 'maximize',
                    },
                    {},
                    'exact only for a concave curve',
                    id='a-yield-bounded-above-by-a-convex-curve',
                ),
            ],
        )
        def test_the_curvature_the_sign_states_is_required(self, patch, sources, says):
            """Lines through the breakpoints of a curve bent against its sign lie on the wrong side of it, so a cost bounded below by a concave curve, or a yield bounded above by a convex one, is refused rather than cut silently."""
            both_lanes_refuse(override(spec_mapping(LP_LINES), **patch), _three_loads() | sources, says)

        def test_breakpoints_that_do_not_increase_are_refused(self):
            """The repeated breakpoint repeats its cost, so it bends neither way and only the check on the run refuses it."""
            repeated = {'bp_x': [0.0, 10.0, 10.0, 30.0], 'bp_y': [0.0, 10.0, 10.0, 60.0]}
            both_lanes_refuse(LP_LINES, _three_loads() | repeated, 'requires strictly increasing breakpoints')

        def test_the_bounded_link_may_be_written_first(self):
            """Which link is the x of the curve is the sign, not the position in `links:`, so the chords still run against `bp_x`."""
            spec = override(
                spec_mapping(LP_LINES),
                **{'piecewise.cost_curve.links': {'op_cost': ['op_cost', 'bp_y', '>='], 'p': ['p', 'bp_x']}},
            )
            with differential(spec, _three_loads()) as run:
                assert run.result.objective == pytest.approx(70.0, rel=1e-9, abs=1e-9), 'the curve as written x first'

    class TestACurveOfOneBreakpoint:
        def test_a_one_breakpoint_curve_is_refused_rather_than_dropped(self):
            """A curve of one point has no segment and `lp` would leave the cost on its bound; the refusal names the methods that take it (#1121)."""
            refused = both_lanes_refuse(LP_LINES, _one_point(), 'needs at least two breakpoints')
            assert 'adjacency' in refused

    class TestEachCurveOfABlock:
        """A block of curves, one per unit, each checked and narrowed on its own."""

        def test_each_curve_of_a_block_is_checked_on_its_own(self):
            """A concave curve hidden among convex ones is refused on its own account, and the refusal names it."""
            refused = both_lanes_refuse(
                PER_UNIT, _per_unit_loads([0.0, 30.0, 50.0, 60.0]), 'exact only for a convex curve'
            )
            assert 'unit=b' in refused

        def test_a_block_of_convex_curves_has_nothing_to_refuse(self):
            """A block of convex curves, one per unit, has nothing to refuse."""
            with differential(PER_UNIT, _per_unit_loads([0.0, 10.0, 30.0, 60.0])) as run:
                assert run.result.objective == pytest.approx(50.0, rel=1e-9, abs=1e-9), (
                    'the two units carry half of each load each'
                )

        @pytest.mark.parametrize(
            ('spec', 'sources'),
            [
                pytest.param(
                    RAGGED_BY_VALUES,
                    _one_load(
                        bp_x=_by_unit(a=[0.0, 10.0, 20.0], b=[5.0, 15.0]),
                        bp_y=_by_unit(a=[0.0, 10.0, 30.0], b=[25.0, 60.0]),
                    ),
                    id='values-parameter-with-two-points',
                ),
                pytest.param(
                    RAGGED_BY_MASK,
                    _one_load(**THREE_EACH, runs_to=_by_unit(a=[True, True, True], b=[True, True])),
                    id='boolean-mask-with-two-points',
                ),
            ],
        )
        def test_a_ragged_curve_of_two_points_is_one_segment(self, spec, sources):
            """Two points is one segment, and that is enough."""
            with differential(spec, sources) as run:
                assert run.result.objective == pytest.approx(25.0, rel=1e-9, abs=1e-9), (
                    "b's curve starts at (5, 25), so b carries the load"
                )

        @pytest.mark.parametrize(
            ('spec', 'sources'),
            [
                pytest.param(
                    RAGGED_BY_VALUES,
                    _one_load(
                        bp_x=_by_unit(a=[0.0, 10.0, 20.0], b=[5.0]), bp_y=_by_unit(a=[0.0, 10.0, 30.0], b=[25.0])
                    ),
                    id='values-parameter',
                ),
                pytest.param(
                    RAGGED_BY_MASK,
                    _one_load(**THREE_EACH, runs_to=_by_unit(a=[True, True, True], b=[True])),
                    id='boolean-mask',
                ),
            ],
        )
        def test_a_ragged_curve_down_to_one_point_is_refused(self, spec, sources):
            """The count that decides is the curve's, not the dimension's, and a condition marks it in a table that may be dense; the refusal names the curve that is short."""
            refused = both_lanes_refuse(spec, sources, 'needs at least two breakpoints')
            assert 'unit=b' in refused

        def test_values_past_the_condition_are_not_part_of_the_curve(self):
            """The third point of `b` runs backwards and bends the wrong way, and the condition leaves it unread."""
            sources = _one_load(**BACKWARDS_PAST_TWO, runs_to=_by_unit(a=[True, True, True], b=[True, True]))
            with differential(RAGGED_BY_MASK, sources) as run:
                assert run.result.objective == pytest.approx(25.0, rel=1e-9, abs=1e-9), (
                    "b's curve starts at (5, 25), so b carries the load"
                )


class TestRefusals:
    class TestACostBoundedBelowByTheSegmentLines:
        def test_a_curve_that_bends_the_wrong_way_twice_is_named_at_its_first_bend(self):
            """Of two wrong bends, at bp=1 and bp=2, the refusal names bp=1, on every build (#1124, #2296)."""
            spec = override(spec_mapping(LP_LINES), **{'variables.p.bounds.upper': 3000000.0})
            sources = {
                'snapshot': [0, 1, 2],
                'bp': [0, 1, 2, 3],
                'load': [500000.0, 1500000.0, 2500000.0],
                'bp_x': [0.0, 1000000.0, 2000000.0, 3000000.0],
                'bp_y': [0.0, 1000000.0, 1999000.0, 2997000.0],
            }
            refused = both_lanes_refuse(spec, sources, 'exact only for a convex curve')
            assert re.search(r'Not so at bp=1\.?$', refused), refused


class TestEdgeCases:
    class TestACostBoundedBelowByTheSegmentLines:
        def test_a_curve_that_does_not_start_at_the_origin(self):
            """The first breakpoint has no predecessor and writes no row; the ray from the origin through it would force 30 for 13."""
            sources = _three_loads() | {
                'bp': [0, 1, 2],
                'load': [1.0, 2.0, 3.0],
                'bp_x': [1.0, 2.0, 3.0],
                'bp_y': [10.0, 11.0, 13.0],
            }
            with differential(LP_LINES, sources) as run:
                assert run.result.objective == pytest.approx(34.0, rel=1e-9, abs=1e-9), '10 + 11 + 13'

        def test_a_convex_curve_that_falls_is_still_convex(self):
            """Convexity is the slopes rising, whatever their sign; each load sits on a breakpoint of a falling curve."""
            sources = _three_loads() | {'load': [0.0, 10.0, 30.0], 'bp_y': [60.0, 30.0, 10.0, 0.0]}
            with differential(LP_LINES, sources) as run:
                assert run.result.objective == pytest.approx(90.0, rel=1e-9, abs=1e-9), '60 + 30 + 0'

    class TestACurveOfOneBreakpoint:
        @pytest.mark.parametrize('method', ['adjacency', 'sos2', 'convex'], ids=str)
        def test_a_one_breakpoint_curve_is_that_point_under_the_weight_methods(self, method):
            """One weight, forced to 1, puts both links on the only breakpoint there is, the number `lp` refuses to give rather than leave the cost on its bound."""
            spec = override(
                spec_mapping(LP_LINES),
                **{
                    'piecewise.cost_curve.method': method,
                    'piecewise.cost_curve.links': {'p': ['p', 'bp_x'], 'op_cost': ['op_cost', 'bp_y']},
                },
            )
            with differential(spec, _one_point()) as run:
                assert run.result.objective == pytest.approx(75.0, rel=1e-9, abs=1e-9), '25 at each of three snapshots'
