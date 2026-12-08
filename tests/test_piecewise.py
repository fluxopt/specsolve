"""Piecewise curves a lane cannot read, and a gate that is absent, on generated loads against a numpy interpolation.

The breakpoint guards, the curves narrowed by a `where:` and the `lp` method's own cases are in ``frozen/piecewise.yaml``
and ``frozen/piecewise_lp.yaml``.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import yaml as pyyaml

import specsolve as sps
from specsolve.errors import DataError, SpecsolveError
from tests.conftest import expanded, override, primal_by_coordinate, raw_of, schema_of
from tests.oracle import pd, specsolve_linopy
from tests.piecewise_models import NONCONVEX_YAML

CONVEX = override(raw_of(NONCONVEX_YAML), **{'piecewise.cost_curve.method': 'convex'})


@pytest.fixture
def nonconvex_inputs():
    """A concave curve and a load that reaches into it, so the chord undercuts the curve and the binaries bear load."""
    rng = np.random.default_rng(13)
    bp_x = pd.Series([0.0, 40.0, 100.0], index=pd.RangeIndex(3, name='bp'))
    bp_y = pd.Series([0.0, 30.0, 55.0], index=pd.RangeIndex(3, name='bp'))
    load = pd.Series(rng.uniform(5, 95, 12).round(2), index=pd.RangeIndex(12, name='snapshot'))
    return {'load': load, 'bp_x': bp_x, 'bp_y': bp_y, 'snapshot': load.index, 'bp': bp_x.index}


class TestACurveTheLanesCannotRead:
    def test_a_curve_left_as_written_backwards_or_short_is_refused(self, nonconvex_inputs, tmp_path):
        """Unexpanded, labelled backwards (#1122) or a `{label: value}` short of a breakpoint."""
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

    def test_a_load_past_the_last_breakpoint_is_outside_an_lp_curve(self):
        """The domain rows hold the output inside the curve rather than reading it off the last slope extended."""
        lines = expanded(raw_of(Path(__file__).parent / 'frozen' / 'models' / 'piecewise_lp_lines.yaml'))
        sources = {'snapshot': [0, 1, 2], 'bp': [0, 1, 2, 3], 'load': [5.0, 15.0, 45.0]}
        sources |= {'bp_x': [0.0, 10.0, 20.0, 30.0], 'bp_y': [0.0, 10.0, 30.0, 60.0]}
        with sps.solve(lines, sources) as result:
            assert not result.is_ok, 'a load past the last breakpoint has no point on the curve'


class TestAGateThatIsAbsent:
    @pytest.mark.parametrize(
        'missing_zero',
        [
            pytest.param(False, id='ungated-where-the-gate-does-not-exist'),
            pytest.param(True, id='a-gate-declaring-missing-zero-pins-the-curve-off'),
        ],
    )
    def test_a_gate_that_does_not_exist_leaves_the_curve_ungated_unless_it_says_it_is_zero(
        self, nonconvex_inputs, missing_zero
    ):
        """The weights sum to 1 where the gate does not exist, as with no `activity:`, or to 0 under `missing: 0` (#1158)."""
        gate = {'dims': ['snapshot'], 'domain': 'binary', 'where': 'gate_rows'} | (
            {'missing': 0} if missing_zero else {}
        )
        raw = override(
            raw_of(NONCONVEX_YAML),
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
        data = nonconvex_inputs | {'on_flag': pd.Series(on, index=index), 'gate_rows': pd.Series(exists, index=index)}
        model = sps.build(expanded(raw), data)
        omitted = [c for c in model.diagnostics().omissions['constraint'] if c.startswith('cost_curve')]
        assert not omitted, 'every coordinate gets a convexity row, gated by the variable or ungated'
        cost = primal_by_coordinate(model.solve(), 'op_cost', 'snapshot')
        expected = {s: float(np.interp(data['load'][s], data['bp_x'], data['bp_y'])) * on[s] for s in range(12)}
        assert cost == pytest.approx(expected, abs=1e-6), 'the curve holds where it is on, and nowhere else'
