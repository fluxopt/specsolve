"""``method: lp`` beside ``method: convex``, and a curve handed over as a path.

The curve itself, its one-point and ragged shapes and each refusal are in ``frozen/piecewise_lp.yaml``.
"""

from __future__ import annotations

from pathlib import Path

import polars as pl
import pytest

import specsolve as sps
from specsolve.errors import DataError
from tests.conftest import expanded, override, raw_of
from tests.differential import RTOL, both_lanes_refuse
from tests.oracle import specsolve_linopy

#: Dispatch whose cost is bounded below by the segment lines of a convex curve.
SPEC = Path(__file__).parent / 'frozen' / 'models' / 'piecewise_lp_lines.yaml'

#: Slopes 1, 2 then 3 — convex, and strictly increasing in x.
BREAKPOINTS_X = [0.0, 10.0, 20.0, 30.0]
BREAKPOINTS_Y = [0.0, 10.0, 30.0, 60.0]
SNAPSHOTS = [0, 1, 2]
LOAD = [5.0, 15.0, 25.0]


class TestItIsTheSameModel:
    def test_lp_and_convex_reach_one_optimum(self):
        """Under minimisation both formulations of one convex curve are exact, so their objectives are one number."""
        hull = override(
            raw_of(SPEC),
            **{
                'piecewise.cost_curve.method': 'convex',
                'piecewise.cost_curve.links': {'p': ['p', 'bp_x'], 'op_cost': ['op_cost', 'bp_y']},
            },
        )

        with (
            sps.solve(expanded(raw_of(SPEC)), _relational()) as lines,
            sps.solve(expanded(hull), _relational()) as weights,
        ):
            assert lines.objective == pytest.approx(weights.objective, rel=RTOL)

    def test_the_domain_rows_hold_the_output_inside_the_curve(self):
        """A load past the last breakpoint is infeasible rather than read off the last slope extended."""
        with sps.solve(expanded(raw_of(SPEC)), _relational(load=[5.0, 15.0, 45.0])) as result:
            assert not result.is_ok, 'a load past the last breakpoint is outside the curve, not on its last slope'


class TestWhatItCosts:
    def test_the_saving_is_columns_paid_for_in_rows(self):
        """`lp` declares no weight per breakpoint, and writes a row per segment plus two holding the domain instead."""
        sizes = {}
        for method, links in (
            ('convex', {'p': ['p', 'bp_x'], 'op_cost': ['op_cost', 'bp_y']}),
            ('lp', {'p': ['p', 'bp_x'], 'op_cost': ['op_cost', 'bp_y', '>=']}),
        ):
            spec = override(
                raw_of(SPEC),
                **{'piecewise.cost_curve.method': method, 'piecewise.cost_curve.links': links},
            )
            built = sps.build(expanded(spec), _relational())
            sizes[method] = built.metrics()
            built.close()

        weights = len(SNAPSHOTS) * len(BREAKPOINTS_X)
        assert sizes['convex'].columns - sizes['lp'].columns == weights, (
            f'lp declares no weights, so it is exactly the {weights} lambda columns lighter'
        )
        assert sizes['lp'].rows > sizes['convex'].rows, 'and it pays for them in rows — this is a trade, not a free win'


class TestTheCurvatureThatMakesItExact:
    @pytest.mark.parametrize(
        ('sign', 'sense', 'ys', 'wanted'),
        [
            pytest.param(
                '>=', 'minimize', [0.0, 30.0, 50.0, 60.0], 'convex', id='a-cost-bounded-below-by-a-concave-curve'
            ),
            pytest.param('<=', 'maximize', BREAKPOINTS_Y, 'concave', id='a-yield-bounded-above-by-a-convex-curve'),
        ],
    )
    def test_the_curvature_the_sign_states_is_required(self, sign, sense, ys, wanted):
        """Lines through a curve that bends the other way cut the feasible region, so the solve would be optimal and wrong."""
        links = {'p': ['p', 'bp_x'], 'op_cost': ['op_cost', 'bp_y', sign]}
        spec = override(raw_of(SPEC), **{'piecewise.cost_curve.links': links, 'objective.sense': sense})

        with pytest.raises(DataError, match=f'exact only for a {wanted} curve'):
            sps.solve(expanded(spec), _relational(ys=ys))

    def test_a_concave_curve_is_refused_whatever_the_breakpoints_are_measured_in(self):
        """A curve concave by 3000 cost units over an x in millions is refused, which a tolerance carrying no x passes (#1124)."""
        xs = [0.0, 1e6, 2e6, 3e6]
        concave = [0.0, 1e6, 2e6 - 1000.0, 3e6 - 3000.0]
        stretched = override(raw_of(SPEC), **{'variables.p.bounds.upper': 3e6})

        with pytest.raises(DataError, match='exact only for a convex curve'):
            sps.build(expanded(stretched), _relational(load=[5e5, 1.5e6, 2.5e6], xs=xs, ys=concave))

    def test_a_curve_bound_to_a_path_is_checked_like_one_in_memory(self, tmp_path):
        """A concave curve handed over as parquet is refused on both lanes; unchecked it gives 155 for 110 (#1123)."""
        concave = [0.0, 30.0, 50.0, 60.0]
        sources = _relational(ys=concave)
        for name in ('bp_x', 'bp_y'):
            sources[name].write_parquet(tmp_path / f'{name}.parquet')
            sources[name] = tmp_path / f'{name}.parquet'

        for lane in (sps.build, specsolve_linopy.build):
            with pytest.raises(DataError, match='exact only for a convex curve'):
                lane(expanded(raw_of(SPEC)), sources)

    def test_a_curve_that_bends_the_wrong_way_twice_is_refused_at_the_first_breakpoint(self):
        """Twenty builds on each lane name `bp=1`; the refusal named `bp=1` on one build and `bp=2` on another (#2296)."""
        stretched = override(raw_of(SPEC), **{'variables.p.bounds.upper': 3e6})
        sources = _relational(
            load=[5e5, 1.5e6, 2.5e6], xs=[0.0, 1e6, 2e6, 3e6], ys=[0.0, 1e6, 2e6 - 1000.0, 3e6 - 3000.0]
        )

        named = {
            both_lanes_refuse(stretched, sources, 'exact only for a convex curve').rpartition('Not so at ')[2]
            for _ in range(20)
        }

        assert named == {'bp=1'}, 'the curve bends the wrong way at bp=1 and bp=2, and bp=1 comes first'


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
