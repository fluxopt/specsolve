"""What only the ``gurobi`` sink does, on models small enough for the licence in gurobipy's wheel; all skip without it.

The two quadratic models HiGHS refuses and Gurobi solves are in ``frozen/gurobi_sink.yaml``.
"""

from __future__ import annotations

import polars as pl
import pytest

import specsolve as sps
from tests.models import MIP, QP

gurobipy = pytest.importorskip('gurobipy', reason='the gurobi sink needs the [gurobi] extra')


class TestWhatGurobiTakesAndAnswers:
    def test_a_pushed_quadratic_objective_replaces_rather_than_accumulates(self) -> None:
        """``setMObjective`` replaces the whole objective, so an update passes the linear cost again too."""
        scaled = QP.spec | {
            'parameters': {'need': {'dims': []}, 'toll': {'dims': ['g']}, 'wear': {'dims': []}},
            'objective': {'sense': 'minimize', 'expression': 'sum(p * p * wear + p * q + q * q + q * toll, over=g)'},
        }
        soft = QP.sources | {'wear': pl.DataFrame({'value': [1.0]})}
        stiff = QP.sources | {'wear': pl.DataFrame({'value': [4.0]})}

        with sps.build(scaled, soft) as model:
            first = model.solve(solver_name='gurobi').objective
            model.update(stiff)
            pushed = model.solve(solver_name='gurobi').objective
            assert model.metrics().solver_instances == 1, 'the pattern did not move, so the coefficients are pushed'

        assert pushed != pytest.approx(first), 'a stiffer model is a different answer'
        with sps.solve(scaled, stiff, solver_name='gurobi') as fresh:
            assert pushed == pytest.approx(fresh.objective), (
                'an update answers what a fresh build answers — a quadratic part left unreplaced would '
                'report the old curvature, and one accumulated would report both'
            )


class TestOptionsLoadingAndDisposal:
    def test_solver_options_reach_gurobi(self) -> None:
        """Verbatim, in Gurobi's own vocabulary — ``TimeLimit``, not HiGHS' ``time_limit``."""
        with sps.solve(*MIP.inputs, solver_options={'TimeLimit': 0.0}, solver_name='gurobi') as result:
            assert result.termination_condition == 'time_limit'
        with pytest.raises(gurobipy.GurobiError, match='no_such_parameter'):
            sps.solve(*MIP.inputs, solver_options={'no_such_parameter': 1}, solver_name='gurobi')
