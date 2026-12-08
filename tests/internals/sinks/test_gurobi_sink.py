"""What only the ``gurobi`` sink does, on models small enough for the licence in gurobipy's wheel; all skip without it, from the inside: these tests patch a function or read a private name."""

from __future__ import annotations

import builtins
import gc
from typing import Any

import polars as pl
import pytest

import specsolve as sps
from specsolve._sinks import gurobi as gurobi_sink
from specsolve._sinks.gurobi import Gurobi
from tests.models import LP, MAX, MIP, SOS_DATA, sos_spec

gurobipy = pytest.importorskip('gurobipy', reason='the gurobi sink needs the [gurobi] extra')


class TestWhatGurobiTakesAndAnswers:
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

        monkeypatch.setattr(gurobi_sink, '_set_quadratic', refused)
        with sps.build(*LP.inputs) as model:
            model.solve(solver_name='gurobi').close()
            model.update(LP.sources)
            model.solve(solver_name='gurobi').close()
            assert model.metrics().solver_instances == 1, (
                'nothing moved, so the second solve pushed into the loaded model'
            )

    def test_an_infeasible_model_with_a_quadratic_row_has_no_dual_ray(self) -> None:
        """Gurobi refuses ``FarkasDual`` on a model with a quadratic row, asked or not, and the sink says ``None``."""
        spec = {
            'dimensions': {'g': {'dtype': 'str'}},
            'variables': {
                'p': {'dims': ['g'], 'bounds': {'lower': 0, 'upper': 1}},
                'q': {'dims': ['g'], 'bounds': {'lower': 0, 'upper': 1}},
            },
            'constraints': {
                'cap': {'dims': [], 'expression': 'sum(p, over=g) >= 5'},
                'coupled': {'dims': ['g'], 'expression': 'p * q <= 1'},
            },
            'objective': {'sense': 'minimize', 'expression': 'sum(p + q, over=g)'},
        }
        with sps.build(spec, {'g': ['a', 'b']}) as model:
            tables = model._built.tables
            with Gurobi(tables, solver_options={'InfUnbdInfo': 1}) as sink:
                assert sink.run(tables).status.termination_condition == 'infeasible'
                assert sink._dual_ray() is None

    def test_the_objective_constant_rides_on_the_model_not_the_answer(self) -> None:
        """Gurobi has ``ObjCon``, so the constant is part of the model it holds, not a number kept beside it."""
        with sps.build(*MAX.inputs) as model, Gurobi(model._built.tables) as solver:
            assert solver.handle.ObjCon == pytest.approx(5.0)


class TestOptionsLoadingAndDisposal:
    def test_solver_options_land_on_the_environment(self) -> None:
        """Options land on the environment, where a licence parameter has to go, and the model sees them as defaults."""
        with (
            sps.build(*MIP.inputs) as model,
            Gurobi(model._built.tables, solver_options={'TimeLimit': 5.0}) as solver,
        ):
            assert solver.handle.Params.TimeLimit == 5.0

    def test_constructing_gurobi_loads_the_model_and_stops(self) -> None:
        """What `bench/` measures is the handoff with no search behind it: what was loaded, not what was solved."""
        with sps.build(*MIP.inputs) as model:
            tables = model._built.tables
            with Gurobi(tables) as solver:
                m = solver.handle
                assert (m.NumVars, m.NumConstrs) == (tables.column_count, tables.row_count)
                assert m.NumIntVars == tables.cols.filter(pl.col('vtype') != 'continuous').height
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

    @pytest.mark.parametrize(
        ('owner', 'step'),
        [(gurobipy, 'loadModel'), (gurobi_sink, '_completed')],
        ids=['before-the-model', 'after-the-model'],
    )
    def test_a_load_that_fails_releases_its_environment(
        self, monkeypatch: pytest.MonkeyPatch, owner: Any, step: str
    ) -> None:
        """An environment started for a load that raises is disposed before the error leaves, not at collection."""
        events: list[str] = []
        real_env = gurobipy.Env

        class Env(real_env):  # type: ignore[misc, valid-type]
            def dispose(self) -> None:
                events.append('env disposed')
                super().dispose()

        monkeypatch.setattr(gurobipy, 'Env', Env)
        monkeypatch.setattr(owner, step, lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError('mid-load')))
        with sps.build(sos_spec(2), SOS_DATA) as model:
            try:
                Gurobi(model._built.tables)
            except RuntimeError:
                events.append('error left')
        assert events[:2] == ['env disposed', 'error left'], (
            'the environment is disposed before the error reaches the caller; gurobipy disposes again at dealloc'
        )

    def test_a_load_that_fails_after_the_model_exists_frees_the_model(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """A model loaded before the failure is freed too, not left to the collector with the licence it holds."""
        loaded: list[Any] = []
        real_load = gurobipy.loadModel

        def keep(*args: Any, **kwargs: Any) -> Any:
            loaded.append(real_load(*args, **kwargs))
            return loaded[-1]

        monkeypatch.setattr(gurobipy, 'loadModel', keep)
        monkeypatch.setattr(gurobi_sink, '_completed', lambda *args: (_ for _ in ()).throw(RuntimeError('mid-load')))
        with sps.build(sos_spec(2), SOS_DATA) as model, pytest.raises(RuntimeError):
            Gurobi(model._built.tables)
        with pytest.raises(gurobipy.GurobiError, match='freed'):
            loaded[0].getAttr('NumVars')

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
