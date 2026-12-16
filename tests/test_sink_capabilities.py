"""The capability descriptor's own arithmetic, and what each sink declares; the probe modules tie it to each library."""

from __future__ import annotations

import pytest

from specsolve._sinks import SOLVERS, WRITERS
from specsolve._sinks.capabilities import CAPABILITIES


class TestWhatEachSinkDeclares:
    @pytest.mark.parametrize(
        ('sink', 'capability', 'takes'),
        [
            pytest.param('highs', 'sos', False, id='highs-has-no-set-concept'),
            pytest.param('highs', 'quadratic_objective', True, id='highs-takes-a-convex-hessian'),
            pytest.param('highs', 'nonconvex_quadratic_objective', False, id='highs-refuses-a-nonconvex-one'),
            pytest.param('highs', 'quadratic_constraint', False, id='highs-has-no-quadratic-row-at-all'),
            pytest.param('gurobi', 'sos', True, id='gurobi-branches-on-a-set'),
            pytest.param('gurobi', 'quadratic_objective', True, id='gurobi-passes-a-hessian'),
            pytest.param('gurobi', 'nonconvex_quadratic_objective', True, id='gurobi-goes-spatial'),
            pytest.param('gurobi', 'quadratic_constraint', True, id='gurobi-takes-a-quadratic-row'),
        ],
    )
    def test_the_shipped_solver_table(self, sink, capability, takes):
        """What each sink can ingest **as shipped**, not what its library can."""
        assert (capability in SOLVERS[sink].capabilities.supports) is takes

    def test_only_highs_excludes_a_combination(self):
        """Gurobi's column has no exclusion, which is what makes it the sink a refusal can name."""
        assert SOLVERS['highs'].capabilities.excludes == (frozenset({'quadratic_objective', 'integrality'}),)
        assert SOLVERS['gurobi'].capabilities.excludes == ()

    def test_the_lp_writer_carries_what_it_writes(self):
        """What the format declares is the writer's, not the reader's: HiGHS parses neither set nor quadratic row."""
        capabilities = WRITERS['.lp'].capabilities
        assert capabilities.supports == set(CAPABILITIES) - {'lazy_rows'}, (
            'every section the language can reach is emitted now, and a file holds no search to add rows during'
        )
        assert 'quadratic_constraint' in capabilities.supports, 'the section this branch taught it to write'
        assert capabilities.excludes == ()
