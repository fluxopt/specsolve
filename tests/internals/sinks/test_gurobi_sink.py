"""What only the ``gurobi`` sink does, on models small enough for the licence in gurobipy's wheel; all skip without it.

The two quadratic models HiGHS refuses and Gurobi solves are in ``frozen/gurobi_sink.yaml``.
"""

from __future__ import annotations

import builtins
import gc
from typing import Any

import polars as pl
import pytest
import yaml

import specsolve as sps
from specsolve._sinks import gurobi as gurobi_sink
from specsolve._sinks.gurobi import Gurobi
from tests.models import LP, MAX, MIP, QP

gurobipy = pytest.importorskip('gurobipy', reason='the gurobi sink needs the [gurobi] extra')


def _mid_load(*args: Any) -> None:
    raise RuntimeError('mid-load')


class TestWhatGurobiTakesAndAnswers:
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

    def test_a_linear_model_never_reads_the_variable_list_or_rebuilds_the_objective(self, monkeypatch) -> None:
        """Only a set and a quadratic row need ``getVars``, and only a quadratic part calls ``setMObjective``."""

        def refused(*args: Any) -> None:
            raise AssertionError('a linear model reached a step only a set or a quadratic part needs')

        for step in ('_add_sets', '_add_quadratic_rows', '_set_quadratic'):
            monkeypatch.setattr(gurobi_sink, step, refused)
        with sps.build(*LP.inputs) as model:
            model.solve(solver_name='gurobi').close()
            model.update(LP.sources)
            model.solve(solver_name='gurobi').close()
            assert model.metrics().solver_instances == 1, 'nothing moved, so the second solve pushed'
            assert model._solver.handle.NumVars == model._built.tables.column_count

    def test_an_infeasible_model_with_a_quadratic_row_has_no_dual_ray(self) -> None:
        """Gurobi refuses ``FarkasDual`` on a model with a quadratic row, asked or not, and the sink says ``None``."""
        spec = yaml.safe_load("""
        dimensions: {g: {dtype: str}}
        variables: {p: {dims: [g], bounds: {lower: 0, upper: 1}}, q: {dims: [g], bounds: {lower: 0, upper: 1}}}
        constraints: {cap: {dims: [], expression: 'sum(p, over=g) >= 5'}, coupled: {dims: [g], expression: p * q <= 1}}
        objective: {sense: minimize, expression: 'sum(p + q, over=g)'}
        """)
        with sps.build(spec, {'g': ['a', 'b']}) as model:
            tables = model._built.tables
            with Gurobi(tables, solver_options={'InfUnbdInfo': 1}) as sink:
                assert sink.run(tables).status.termination_condition == 'infeasible'
                assert sink._dual_ray() is None


class TestOptionsLoadingAndDisposal:
    def test_constructing_gurobi_loads_the_model_with_its_options_and_stops(self) -> None:
        """What `bench/` measures, with options on the environment where a licence parameter has to go."""
        with sps.build(*MIP.inputs) as model:
            tables = model._built.tables
            with Gurobi(tables, solver_options={'TimeLimit': 5.0}) as solver:
                m = solver.handle
                assert (m.NumVars, m.NumConstrs) == (tables.column_count, tables.row_count), (
                    'every column and row reached the solver'
                )
                assert m.NumIntVars == tables.cols.filter(pl.col('vtype') != 'continuous').height
                assert m.ModelSense == gurobipy.GRB.MAXIMIZE
                assert m.SolCount == 0
                assert m.Params.TimeLimit == 5.0
        with sps.build(*MAX.inputs) as model, Gurobi(model._built.tables) as solver:
            assert solver.handle.ObjCon == pytest.approx(5.0), 'the constant rides on the model, not the answer'
        with sps.solve(*MIP.inputs, solver_options={'TimeLimit': 0.0}, solver_name='gurobi') as result:
            assert result.termination_condition == 'time_limit', "verbatim, in Gurobi's own vocabulary"
        with pytest.raises(gurobipy.GurobiError, match='no_such_parameter'):
            sps.solve(*MIP.inputs, solver_options={'no_such_parameter': 1}, solver_name='gurobi')

    @pytest.mark.parametrize('closed', [pytest.param(True, id='close'), pytest.param(False, id='dropped')])
    def test_a_released_solver_disposes_the_model_the_caller_still_holds(self, closed: bool) -> None:
        """``close()`` is the release and is idempotent, and a solver dropped without it disposes its model too."""
        with sps.build(*MIP.inputs) as model:
            solver = Gurobi(model._built.tables)
            m = solver.handle
            if closed:
                solver.close()
                solver.close()
            else:
                del solver
                gc.collect()
            with pytest.raises(gurobipy.GurobiError, match='freed'):
                _ = m.NumVars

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
