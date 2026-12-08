"""`cases:` on both lanes, where a test reads a row's activity or a lane on its own.

A region's value at the coordinates it claims, its data, its divisors and a read of a region that claims nothing are
in ``frozen/cases.yaml``.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

import specsolve as sps
from tests.differential import RTOL, differential
from tests.models import cases_tables
from tests.oracle import specsolve_linopy

MODELS = Path(__file__).parent / 'frozen' / 'models'
CAPPED_BY_REGION = yaml.safe_load((MODELS / 'cases_capped_by_region.yaml').read_text())
CARRIED_IN = yaml.safe_load((MODELS / 'cases_carried_in.yaml').read_text())


def _carried_sources(switchable, before, load_at_first=90.0):
    return cases_tables(
        {
            't': [0, 1, 2, 3],
            'g': ['base', 'peak'],
            'switchable': {'g': ['base', 'peak'], 'value': switchable},
            'before': {'g': ['base', 'peak'], 'value': before},
            'cap': {'g': ['base', 'peak'], 'value': [80.0, 60.0]},
            'step': {'g': ['base', 'peak'], 'value': [40.0, 35.0]},
            'first_step': {'g': ['base', 'peak'], 'value': [70.0, 55.0]},
            'cost': {'g': ['base', 'peak'], 'value': [12.0, 45.0]},
            'load': {'t': [0, 1, 2, 3], 'value': [load_at_first, 60.0, 60.0, 60.0]},
        }
    )


class TestWhatARegionClaimsAndReads:
    """A region is asked for data only at the coordinates it claims."""

    def test_each_region_carries_the_coordinates_it_claims(self):
        sources = cases_tables(
            {
                't': [0, 1, 2, 3],
                'flag': {'t': [0, 1, 2, 3], 'value': [True, False, True, False]},
                'hi': {'t': [0, 2], 'value': [40.0, 60.0]},
                'cost': {'t': [0, 1, 2, 3], 'value': [1.0, 1.0, 1.0, 1.0]},
            }
        )
        with differential(CAPPED_BY_REGION, sources, lp=True, outputs=frozenset({'activity'})) as run:
            assert run.oracle == pytest.approx(110.0, rel=RTOL), 'the flagged steps cap at 40 and 60, the rest at 5'
            caps = run.result.activity('under_cap').sort('t')
            assert list(caps.get_column('value')) == [40.0, 5.0, 60.0, 5.0], (
                'a region reaches its own coordinates and the otherwise carries the rest, in t order'
            )

    @pytest.mark.parametrize(
        ('always', 'load_at_first', 'objective'),
        [
            pytest.param(False, 90.0, 4890.0, id='the-otherwise-shift-is-empty-at-the-first-position'),
            pytest.param(True, 70.0, 3990.0, id='a-true-scalar-condition-leaves-the-otherwise-nothing'),
        ],
    )
    def test_a_region_that_claims_no_coordinate_does_not_unmake_the_row(self, always, load_at_first, objective):
        """An `otherwise` that claims nothing, or whose bare `shift` is empty at t == 0, restricts no row."""
        spec = CARRIED_IN
        sources = _carried_sources([False, True], [1.0, 0.0], load_at_first)
        if always:
            spec = CARRIED_IN | {
                'parameters': CARRIED_IN['parameters'] | {'everywhere': {'dims': [], 'dtype': 'bool'}},
                'expressions': {
                    'carried': {
                        'dims': ['t', 'g'],
                        'cases': {'always': {'when': 'everywhere', 'expression': 1}},
                        'otherwise': 'shift(on, along=t, offset=1)',
                    }
                },
            }
            sources |= cases_tables({'everywhere': {'value': [True]}})
        with differential(spec, sources, outputs=frozenset({'activity'})) as run:
            rows = run.result.activity('ramp')
            assert rows.height == 8, 'every (t, g) coordinate has a ramp row, the first position included'
            assert sorted(set(rows.get_column('t'))) == [0, 1, 2, 3], 't == 0 is built like any other position'
            assert int((run.model.constraints['ramp'].labels == -1).sum()) == 0, (
                'the linopy lane leaves no ramp row absent either'
            )
            assert run.oracle == pytest.approx(objective, rel=RTOL), (
                'with `always`, carried is 1 everywhere, so the first position is pinned to step rather than first_step'
            )

    def test_a_region_binding_tighter_makes_the_model_infeasible_on_both_lanes(self):
        """`boundary` holds a unit that was already on to `step`, so neither lane, asked alone, can meet the load."""
        sources = _carried_sources([False, True], [1.0, 1.0])
        path = MODELS / 'cases_carried_in.yaml'

        relational = sps.solve(path, sources, solver_name='highs').objective
        linopy_lane = specsolve_linopy.build(path, dict(sources))
        linopy_lane.solve(solver_name='highs', output_flag=False)

        assert relational != relational, 'the relational lane reports no objective — peak is pinned to step 35'
        assert linopy_lane.objective.value != linopy_lane.objective.value, (
            'and the linopy lane reaches the same infeasibility'
        )
