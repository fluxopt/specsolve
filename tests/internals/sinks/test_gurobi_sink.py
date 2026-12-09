"""What only the ``gurobi`` sink does, on models small enough for the licence in gurobipy's wheel; all skip without it."""

from __future__ import annotations

import builtins
from typing import Any

import polars as pl
import pytest

import specsolve as sps
from specsolve._sinks import gurobi as gurobi_sink
from specsolve._sinks.gurobi import Gurobi
from tests.models import LP, MIP, QP

gurobipy = pytest.importorskip('gurobipy', reason='the gurobi sink needs the [gurobi] extra')


def _mid_load(*args: Any) -> None:
    raise RuntimeError('mid-load')


class TestWhatOnlyGurobiDoes:
    def test_a_pushed_quadratic_objective_replaces_rather_than_accumulates(self) -> None:
        """``setMObjective`` replaces the whole objective, so an update passes the linear cost again too."""
        scaled = QP.spec | {
            'parameters': {'need': {'dims': []}, 'toll': {'dims': ['g']}, 'wear': {'dims': []}},
            'objective': {'sense': 'minimize', 'expression': 'sum(p * p * wear + p * q + q * q + q * toll, over=g)'},
        }
        stiff = QP.sources | {'wear': pl.DataFrame({'value': [4.0]})}
        with sps.build(scaled, QP.sources | {'wear': pl.DataFrame({'value': [1.0]})}) as model:
            first = model.solve(solver_name='gurobi').objective
            pushed = model.update(stiff).solve(solver_name='gurobi').objective
            assert model.metrics().solver_instances == 1, 'the pattern did not move, so the coefficients are pushed'
        assert pushed != pytest.approx(first), 'a stiffer model is a different answer'
        with sps.solve(scaled, stiff, solver_name='gurobi') as fresh:
            assert pushed == pytest.approx(fresh.objective), 'neither the old curvature nor both are reported'

    def test_options_go_on_the_environment_and_reach_the_solve_verbatim(self) -> None:
        """Options go where a licence parameter has to; Gurobi refuses one it does not know, in its words."""
        with sps.build(*MIP.inputs) as model, Gurobi(model._built.tables, solver_options={'TimeLimit': 5.0}) as solver:
            assert (solver.handle.Params.TimeLimit, solver.handle.SolCount) == (5.0, 0), 'loaded with them, unsolved'
        with sps.solve(*MIP.inputs, solver_options={'TimeLimit': 0.0}, solver_name='gurobi') as result:
            assert result.termination_condition == 'time_limit'
        with pytest.raises(gurobipy.GurobiError, match='no_such_parameter'):
            sps.solve(*MIP.inputs, solver_options={'no_such_parameter': 1}, solver_name='gurobi')

    @pytest.mark.parametrize('step', ['_loaded', '_completed'], ids=['before-the-model', 'after-the-model'])
    def test_a_load_that_fails_releases_its_environment_and_its_model(self, monkeypatch, step: str) -> None:
        """Both are disposed before the error leaves, not left to the collector with the licence they hold."""
        events: list[str] = []
        loaded: list[Any] = []
        real_env, real_loaded = gurobipy.Env, gurobi_sink._loaded

        class Env(real_env):  # type: ignore[misc, valid-type]
            def dispose(self) -> None:
                events.append('env disposed')
                super().dispose()

        monkeypatch.setattr(gurobipy, 'Env', Env)

        def keep(*args: Any) -> Any:
            loaded.append(real_loaded(*args))
            return loaded[-1]

        monkeypatch.setattr(gurobi_sink, '_loaded', keep)
        monkeypatch.setattr(gurobi_sink, step, _mid_load)
        with sps.build(*MIP.inputs) as model:
            try:
                Gurobi(model._built.tables)
            except RuntimeError:
                events.append('error left')
        assert events[:2] == ['env disposed', 'error left'], 'gurobipy disposes again at dealloc, but too late'
        for held in loaded:
            with pytest.raises(gurobipy.GurobiError, match='freed'):
                held.getAttr('NumVars')

    def test_the_missing_extra_is_named(self) -> None:
        """A caller without gurobipy is told both halves of the extra, since the absent one is as often scipy."""
        real_import = builtins.__import__

        def refuse(name: str, *args: Any, **kwargs: Any) -> Any:
            if name in {'gurobipy', 'scipy.sparse'}:
                raise ModuleNotFoundError(f'No module named {name!r}')
            return real_import(name, *args, **kwargs)

        with sps.build(*LP.inputs) as model, pytest.MonkeyPatch.context() as patch:
            patch.setattr(builtins, '__import__', refuse)
            with pytest.raises(ModuleNotFoundError, match=r'\[gurobi\] extra \(gurobipy, scipy\)'):
                model.solve(solver_name='gurobi')

    def test_a_model_with_no_set_and_no_quadratic_row_never_reads_the_variable_list(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Only an SOS and a quadratic row need ``getVars``, which costs a large linear model more than its load."""

        def refused(*args: Any) -> None:
            raise AssertionError('a linear model reached the step that reads the variable list')

        monkeypatch.setattr(gurobi_sink, '_add_sets', refused)
        monkeypatch.setattr(gurobi_sink, '_add_quadratic_rows', refused)
        with sps.build(*MIP.inputs) as model, Gurobi(model._built.tables) as loaded:
            assert loaded.handle.NumVars == model._built.tables.column_count
