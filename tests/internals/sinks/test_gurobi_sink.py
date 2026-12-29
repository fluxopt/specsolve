"""What only the ``gurobi`` sink does, on models small enough for the licence in gurobipy's wheel; all skip without it."""

from __future__ import annotations

import gc
import importlib.util
from typing import Any

import polars as pl
import pytest
from mathspec import override

import specsolve as sps
from specsolve._names import InternalColumn
from specsolve._sinks import gurobi as gurobi_sink
from specsolve._sinks.gurobi import Gurobi
from tests.models import LP, MAX, MIP, QP, QUADRATIC_ROW, SOS_DATA, sos_spec

gurobipy = pytest.importorskip('gurobipy', reason='the gurobi sink needs the [gurobi] extra')

#: `QP` with the weight of the squares of ``p`` in the data.
SCALED = override(
    QP.spec,
    [
        {
            'parameters': {'need': {'dims': []}, 'toll': {'dims': ['g']}, 'wear': {'dims': []}},
            'objective': {
                'sense': 'minimize',
                'expression': 'sum(p * p * wear + p * q + q * q + q * toll, over=g)',
            },
        }
    ],
)


def _mid_load(*args: Any, **kwargs: Any) -> None:
    raise RuntimeError('mid-load')


class TestContract:
    class TestWhatOnlyGurobiDoes:
        def test_options_go_on_the_environment_and_reach_the_solve_verbatim(self) -> None:
            """Options go where a licence parameter has to; Gurobi refuses one it does not know, in its words."""
            with (
                sps.build(*MIP.inputs) as model,
                Gurobi(model._built.tables, solver_options={'TimeLimit': 5.0}) as solver,
            ):
                assert (solver.handle.Params.TimeLimit, solver.handle.SolCount) == (5.0, 0), (
                    'loaded with them, unsolved'
                )
            with sps.solve(*MIP.inputs, solver_options={'TimeLimit': 0.0}, solver_name='gurobi') as result:
                assert result.termination_condition == 'time_limit'
            with pytest.raises(gurobipy.GurobiError, match='no_such_parameter'):
                sps.solve(*MIP.inputs, solver_options={'no_such_parameter': 1}, solver_name='gurobi')


class TestRefusals:
    class TestWhatOnlyGurobiDoes:
        def test_the_missing_extra_is_named(self) -> None:
            """A caller without scipy is told both halves of the extra, since the absent one is as often scipy as gurobipy."""
            real_find_spec = importlib.util.find_spec

            def absent(name: str, *args: Any, **kwargs: Any) -> Any:
                return None if name == 'scipy' else real_find_spec(name, *args, **kwargs)

            with sps.build(*LP.inputs) as model, pytest.MonkeyPatch.context() as patch:
                patch.setattr(importlib.util, 'find_spec', absent)
                with pytest.raises(ModuleNotFoundError, match=r'\[gurobi\] extra \(gurobipy, scipy\)'):
                    model.solve(solver_name='gurobi')


class TestEdgeCases:
    class TestWhatOnlyGurobiDoes:
        def test_a_pushed_quadratic_objective_replaces_rather_than_accumulates(self) -> None:
            """``setMObjective`` replaces the whole objective, so an update passes the linear cost again too."""
            stiff = QP.sources | {'wear': pl.DataFrame({'value': [4.0]})}
            with sps.build(SCALED, QP.sources | {'wear': pl.DataFrame({'value': [1.0]})}) as model:
                first = model.solve(solver_name='gurobi').objective
                pushed = model.update(stiff).solve(solver_name='gurobi').objective
                assert model.metrics().solver_instances == 1, 'the pattern did not move, so the coefficients are pushed'
            assert pushed != pytest.approx(first), 'a stiffer model is a different answer'
            with sps.solve(SCALED, stiff, solver_name='gurobi') as fresh:
                assert pushed == pytest.approx(fresh.objective), 'neither the old curvature nor both are reported'

        @pytest.mark.parametrize(
            ('owner', 'step'),
            [('gurobipy', 'loadModel'), ('sink', '_completed')],
            ids=['before-the-model', 'after-the-model'],
        )
        def test_a_load_that_fails_releases_its_environment_and_its_model(
            self, monkeypatch, owner: str, step: str
        ) -> None:
            """Both are disposed before the error leaves, not left to the collector with the licence they hold."""
            events: list[str] = []
            loaded: list[Any] = []
            real_env, real_load = gurobipy.Env, gurobipy.loadModel

            class Env(real_env):  # type: ignore[misc, valid-type]
                def dispose(self) -> None:
                    events.append('env disposed')
                    super().dispose()

            monkeypatch.setattr(gurobipy, 'Env', Env)

            def keep(*args: Any, **kwargs: Any) -> Any:
                loaded.append(real_load(*args, **kwargs))
                return loaded[-1]

            monkeypatch.setattr(gurobipy, 'loadModel', keep)
            monkeypatch.setattr(gurobipy if owner == 'gurobipy' else gurobi_sink, step, _mid_load)
            with sps.build(sos_spec(2), SOS_DATA) as model:
                try:
                    Gurobi(model._built.tables)
                except RuntimeError:
                    events.append('error left')
            assert events[:2] == ['env disposed', 'error left'], 'gurobipy disposes again at dealloc, but too late'
            for held in loaded:
                with pytest.raises(gurobipy.GurobiError, match='freed'):
                    held.getAttr('NumVars')

        def test_a_model_with_no_set_and_no_quadratic_row_never_reads_the_variable_list(
            self,
            monkeypatch: pytest.MonkeyPatch,
        ) -> None:
            """Only an SOS and a quadratic row need ``getVars``, which costs a large linear model more than its load."""

            def refused(*args: Any) -> None:
                raise AssertionError('a linear model reached the step that reads the variable list')

            monkeypatch.setattr(gurobi_sink, '_completed', refused)
            with sps.build(*MIP.inputs) as model, Gurobi(model._built.tables) as loaded:
                assert loaded.handle.NumVars == model._built.tables.column_count

        def test_a_push_into_a_linear_model_leaves_the_objective_to_the_costs(
            self, monkeypatch: pytest.MonkeyPatch
        ) -> None:
            """``setMObjective`` rebuilds the whole objective, so a model with no quadratic part never calls it."""

            def refused(*args: Any) -> None:
                raise AssertionError('a push into a linear model rebuilt the objective')

            monkeypatch.setattr(gurobipy.Model, 'setMObjective', refused)
            with sps.build(*LP.inputs) as model:
                model.solve(solver_name='gurobi').close()
                model.update(LP.sources)
                model.solve(solver_name='gurobi').close()
                assert model.metrics().solver_instances == 1, (
                    'nothing moved, so the second solve pushed into the loaded model'
                )

        def test_an_infeasible_model_with_a_quadratic_row_has_no_dual_ray(self) -> None:
            """Gurobi refuses ``FarkasDual`` on a model with a quadratic row, asked or not, and the sink says ``None``."""
            spec = override(QUADRATIC_ROW.spec, [{'constraints': {'cap': {'expression': 'sum(p, over=g) >= 25'}}}])
            with sps.build(spec, QUADRATIC_ROW.sources) as model:
                tables = model._built.tables
                with Gurobi(tables, solver_options={'InfUnbdInfo': 1}) as sink:
                    assert sink.run(tables).status.termination_condition == 'infeasible'
                    assert sink._dual_ray() is None

        def test_the_objective_constant_rides_on_the_model_not_the_answer(self) -> None:
            """Gurobi has ``ObjCon``, so the constant is part of the model it holds, not a number kept beside it."""
            with sps.build(*MAX.inputs) as model, Gurobi(model._built.tables) as solver:
                assert solver.handle.ObjCon == pytest.approx(5.0), 'the objective constant of MAX is 5'

        def test_constructing_gurobi_loads_the_model_and_stops(self) -> None:
            """What `bench/` measures is the handoff with no search behind it: what was loaded, not what was solved."""
            with sps.build(*MIP.inputs) as model:
                tables = model._built.tables
                with Gurobi(tables) as solver:
                    m = solver.handle
                    assert (m.NumVars, m.NumConstrs) == (tables.column_count, tables.row_count), (
                        'every column and row loaded'
                    )
                    assert m.NumIntVars == tables.cols.filter(pl.col(InternalColumn.DOMAIN) != 'continuous').height
                    assert m.ModelSense == gurobipy.GRB.MAXIMIZE
                    assert m.SolCount == 0

        def test_a_dropped_solver_disposes_the_model_it_holds(self) -> None:
            """Dropping a `Gurobi` without ``close()`` disposes its model, even one the caller still holds."""
            with sps.build(*MIP.inputs) as model:
                solver = Gurobi(model._built.tables)
                m = solver.handle
                del solver
                gc.collect()
                with pytest.raises(gurobipy.GurobiError, match='freed'):
                    _ = m.NumVars

        def test_close_disposes_a_model_the_caller_still_holds(self) -> None:
            """``close()`` is the release, not a hint to the collector — and it is idempotent."""
            with sps.build(*MIP.inputs) as model:
                solver = Gurobi(model._built.tables)
                m = solver.handle
                solver.close()
                solver.close()
                with pytest.raises(gurobipy.GurobiError, match='freed'):
                    _ = m.NumVars

        @pytest.mark.parametrize('values', [pytest.param([4.0, 7.0], id='one'), pytest.param([3.0, 15.0], id='all')])
        def test_new_costs_leave_the_pairs_of_a_quadratic_objective_where_they_are(
            self, monkeypatch: pytest.MonkeyPatch, values: list[float]
        ) -> None:
            """``setMObjective`` sends every pair and every cost again, where a cost is one attribute of its column."""

            def refused(*args: Any) -> None:
                raise AssertionError('new costs rebuilt the objective')

            monkeypatch.setattr(gurobipy.Model, 'setMObjective', refused)
            new = pl.DataFrame({'g': ['a', 'b'], 'value': values})
            sources = QP.sources | {'wear': pl.DataFrame({'value': [1.0]})}
            with sps.build(SCALED, sources) as model:
                first = model.solve(solver_name='gurobi').objective
                pushed = model.update({'toll': new}).solve(solver_name='gurobi').objective
                assert model.metrics().solver_instances == 1, 'the costs went into the loaded model'
            assert pushed != pytest.approx(first), 'dearer columns are a different answer'
            with sps.solve(SCALED, sources | {'toll': new}, solver_name='gurobi') as fresh:
                assert pushed == pytest.approx(fresh.objective), 'the pairs stayed and the costs are the new ones'
