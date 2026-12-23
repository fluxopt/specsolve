"""What only the ``gurobi`` sink does, on models small enough for the licence in gurobipy's wheel; all skip without it."""

from __future__ import annotations

import gc
import importlib.util
from typing import Any

import numpy as np
import polars as pl
import pytest
from mathspec import override

import specsolve as sps
from specsolve._names import InternalColumn
from specsolve._sinks import gurobi as gurobi_sink
from specsolve._sinks.gurobi import Gurobi
from tests.helpers import named_spec
from tests.models import LP, MAX, MIP, QP, QUADRATIC_ROW, SOS_DATA, sos_spec

gurobipy = pytest.importorskip('gurobipy', reason='the gurobi sink needs the [gurobi] extra')


def _mid_load(*args: Any, **kwargs: Any) -> None:
    raise RuntimeError('mid-load')


#: Built 40 columns by 30 rows, so that every coefficient moving is past the count sent one by one.
BLEND = named_spec('blend')


def _blended() -> dict[str, Any]:
    rng = np.random.default_rng(2478)
    i, r = pl.DataFrame({'i': range(40)}), pl.DataFrame({'r': range(30)})
    drawn = {
        'cap': (i, 8.0, 12.0),
        'low': (i, 0.1, 0.2),
        'price': (i, 1.0, 3.0),
        'need': (r, 50.0, 90.0),
        'use': (i.join(r, how='cross'), 0.1, 1.0),
    }
    tables = {name: at.with_columns(value=rng.uniform(lo, hi, at.height)) for name, (at, lo, hi) in drawn.items()}
    return {'i': list(range(40)), 'r': list(range(30)), **tables}


BLENDED = _blended()


def _scaled(name: str, count: int | None, by: float = 1.1) -> pl.DataFrame:
    """The table *name* with its first *count* values, or every one, times *by*."""
    table = BLENDED[name]
    first = pl.int_range(pl.len()) < (table.height if count is None else count)
    return table.with_columns(pl.when(first).then(pl.col('value') * by).otherwise('value').alias('value'))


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
            scaled = override(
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
            stiff = QP.sources | {'wear': pl.DataFrame({'value': [4.0]})}
            with sps.build(scaled, QP.sources | {'wear': pl.DataFrame({'value': [1.0]})}) as model:
                first = model.solve(solver_name='gurobi').objective
                pushed = model.update(stiff).solve(solver_name='gurobi').objective
                assert model.metrics().solver_instances == 1, 'the pattern did not move, so the coefficients are pushed'
            assert pushed != pytest.approx(first), 'a stiffer model is a different answer'
            with sps.solve(scaled, stiff, solver_name='gurobi') as fresh:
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

    class TestTheNumbersAnUpdateSends:
        @pytest.mark.parametrize('few', [True, False], ids=['a-few', 'every-one'])
        @pytest.mark.parametrize(
            ('name', 'attribute'), [('cap', 'UB'), ('low', 'LB'), ('price', 'Obj'), ('need', 'RHS'), ('use', None)]
        )
        def test_each_kind_reaches_gurobi_as_a_fresh_load_has_it(
            self, monkeypatch: pytest.MonkeyPatch, name: str, attribute: str | None, few: bool
        ) -> None:
            """A few numbers go by object, many as the whole vector, and many coefficients in a new load."""
            sent: list[tuple[str, int]] = []
            real_set, real_change = gurobipy.Model.setAttr, gurobipy.Model.chgCoeff
            monkeypatch.setattr(
                gurobipy.Model, 'setAttr', lambda *args: sent.append((args[1], len(args))) or real_set(*args)
            )
            monkeypatch.setattr(
                gurobipy.Model, 'chgCoeff', lambda *args: sent.append(('coefficient', 0)) or real_change(*args)
            )
            moved = {name: _scaled(name, 2 if few else None)}
            with sps.build(BLEND, BLENDED) as model, sps.build(BLEND, BLENDED | moved) as fresh:
                solver, _ = model._handoff('gurobi', None)
                handle = solver.handle
                sent.clear()
                assert model.update(moved)._handoff('gurobi', None)[0] is solver, 'the numbers went to the same solver'
                want = fresh._handoff('gurobi', None)[0].handle
                for x in ('Obj', 'LB', 'UB', 'RHS'):
                    np.testing.assert_allclose(solver.handle.getAttr(x), want.getAttr(x), rtol=1e-12, err_msg=x)
                assert abs(solver.handle.getA() - want.getA()).max() < 1e-12, 'the matrices are one'
                sent = [call for call in sent if call[0] != 'ObjCon']
                if attribute:
                    assert sent == [(attribute, 4 if few else 3)], 'one call, by object for a few and whole for many'
                elif few:
                    assert sent == [('coefficient', 0)] * 2, 'one call per coefficient, and nothing beside them'
                else:
                    assert solver.handle is not handle, 'the model was loaded again'

        def test_a_matrix_that_moved_is_solved_from_the_basis_it_had(self) -> None:
            """A new load has no basis of its own, so the old one's is set; without a solve there is none to set."""
            with sps.build(BLEND, BLENDED) as model:
                model.solve(solver_name='gurobi')
                solver, _ = model._handoff('gurobi', None)
                old = solver.handle
                cold = old.IterCount
                model.update({'use': _scaled('use', None, by=1.0001)}).solve(solver_name='gurobi')
                assert solver.handle is not old, 'the model was loaded again'
                assert solver.handle.IterCount < cold / 4, f'warm, where a cold solve took {cold:g} iterations'
                assert model.metrics().solver_instances == 1, 'and it is one solver still'
                with pytest.raises(gurobipy.GurobiError, match='freed'):
                    old.getAttr('NumVars')

        def test_a_discrete_matrix_that_moved_starts_from_the_solution_it_had(self) -> None:
            """A MIP has no basis, so its last solution is the start."""
            whole = override(BLEND, [{'variables': {'x': {'domain': 'integer'}}}])
            with sps.build(whole, BLENDED) as model:
                model.solve(solver_name='gurobi')
                solver, _ = model._handoff('gurobi', None)
                last = solver.handle.getAttr('X')
                model.update({'use': _scaled('use', None, by=1.0001)})._handoff('gurobi', None)
                assert solver.handle.getAttr('Start') == last, 'the new model starts at the old solution'

        def test_closing_after_a_new_load_disposes_the_model_loaded_last(self) -> None:
            with sps.build(BLEND, BLENDED) as model:
                solver, _ = model._handoff('gurobi', None)
                model.update({'use': _scaled('use', None)})._handoff('gurobi', None)
                last = solver.handle
            with pytest.raises(gurobipy.GurobiError, match='freed'):
                last.getAttr('NumVars')

        def test_a_bound_moves_after_a_new_load(self) -> None:
            """The objects of the model before are not the new one's."""
            with sps.build(BLEND, BLENDED) as model:
                model.update({'cap': _scaled('cap', 2)})._handoff('gurobi', None)
                for change in ({'cap': _scaled('cap', 3)}, {'use': _scaled('use', None)}, {'cap': _scaled('cap', 1)}):
                    solver, _ = model.update(change)._handoff('gurobi', None)
                want = _scaled('cap', 1)['value'].to_list()
                assert solver.handle.getAttr('UB') == pytest.approx(want), 'the bounds given last'
