"""A model with no objective is a feasibility problem on both lanes and in the file it writes.

What an objective sums, and a feasibility problem that cannot be met, are in ``frozen/objective.yaml``.
"""

from __future__ import annotations

from pathlib import Path

import pytest

import specsolve as sps
from tests.oracle import specsolve_linopy

FEASIBILITY = Path(__file__).parent / 'frozen' / 'models' / 'objective_feasibility.yaml'


class TestWhatAnObjectiveSums:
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
