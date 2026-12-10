"""Activity: the value of a constraint row's terms, read back after a solve, at a mixed-integer incumbent too.

The value is the solver's own, so a CSR recomputation agreeing with it checks matrix, handoff, solve and read-back.
"""

from __future__ import annotations

import numpy as np
import pytest

import specsolve as sps
from specsolve.errors import NoSolutionError, SpecsolveError
from tests.differential import differential
from tests.models import ACTIVITY_ONLY, ACTIVITY_RTOL
from tests.oracle import pd  # through the guard: a bare import would beat it


class TestWhatAnActivityIs:
    def test_activity_matches_the_linopy_lane(self, dispatch_yaml, dispatch_inputs):
        """The linopy lane has no accessor, so its half is ``lhs`` evaluated at the solution."""
        data = dispatch_inputs
        with differential(dispatch_yaml, data, outputs=ACTIVITY_ONLY) as run:
            oracle = run.model.constraints['power_balance'].lhs.solution
            expected = pd.Series(np.asarray(oracle), index=np.asarray(oracle.indexes['snapshot'])).sort_index()
            actual = run.result.activity('power_balance').sort('snapshot')['value'].to_numpy()
            assert actual == pytest.approx(expected.to_numpy(), rel=ACTIVITY_RTOL)

    def test_equality_row_activity_equals_rhs(self, dispatch_yaml, dispatch_table_inputs):
        """On an `==` row activity equals the constant up to solver tolerance, by construction."""
        data = dispatch_table_inputs
        with sps.solve(dispatch_yaml, data, outputs=ACTIVITY_ONLY) as sol:
            got = sol.activity('power_balance').sort('snapshot')['value'].to_numpy()
            assert got == pytest.approx(data['load'].sort('snapshot')['value'].to_numpy(), rel=ACTIVITY_RTOL), (
                'an == row holds at the solution, so its activity is its constant — a residual check, not a bug'
            )

            with pytest.raises(SpecsolveError, match='unknown constraint'):
                sol.activity('zzz')


class TestWhereThereIsNoneToRead:
    def test_infeasible_solve_refuses_activity(self, dispatch_yaml, dispatch_inputs):
        """No values at all is the refusal `primal` shares — same class, same gate."""
        data = dispatch_inputs
        data = dict(data, load=pd.Series(1e6, index=data['snapshot']))  # more than every generator together

        with sps.solve(dispatch_yaml, data, outputs=ACTIVITY_ONLY) as result:
            assert not result.has_primal
            with pytest.raises(NoSolutionError, match='cannot read the activity'):
                result.activity('power_balance')
