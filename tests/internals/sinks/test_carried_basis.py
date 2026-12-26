"""A solver loaded again after an update starts from the basis the one before it ended on, laid on by coordinate."""

from __future__ import annotations

import gc
import weakref
from typing import Any

import numpy as np
import polars as pl
import pytest
from mathspec import override

import specsolve as sps
from specsolve._engine import readback
from specsolve._sinks import SOLVERS
from specsolve._sinks.gurobi import Gurobi
from specsolve._sinks.solver import AT_LOWER, AT_UPPER, BASIC, SUPERBASIC, Solver, carried, seated
from tests.helpers import SIMPLEX_ITERATIONS, named_spec

MASKED = named_spec('update_masked')
GENERATORS = [f'g{i}' for i in range(5)]
SNAPSHOTS = list(range(30))


def masked_sources(
    snapshots: list[int] = SNAPSHOTS, generators: list[str] = GENERATORS, seed: int = 0
) -> dict[str, Any]:
    """Data for `update_masked` in which a coordinate has the same numbers whichever others there are, so an optimum is unique and labels may go and come."""
    rng = np.random.default_rng(seed)
    whole = [(t, f'g{g}') for t in range(60) for g in range(8)]

    def by_both(low: float, high: float) -> pl.DataFrame:
        table = pl.DataFrame(whole, schema=['t', 'g'], orient='row')
        table = table.with_columns(pl.Series('value', rng.uniform(low, high, len(whole))))
        return table.filter(pl.col('t').is_in(snapshots) & pl.col('g').is_in(generators))

    on = by_both(-0.3, 1.0)
    need = pl.DataFrame({'t': range(60), 'value': rng.uniform(-3.0, 20.0, 60)}).filter(pl.col('t').is_in(snapshots))
    return {
        't': snapshots,
        'g': generators,
        'on': on,
        'cap': by_both(1.0, 5.0),
        'eff': by_both(0.5, 1.0),
        'cost': by_both(1.0, 30.0),
        'need': need,
        'fuel': pl.DataFrame({'g': generators, 'value': [25.0 + int(g[1:]) for g in generators]}),
    }


def _flipped(sources: dict[str, Any], name: str, every: int) -> dict[str, Any]:
    """*sources* with parameter *name* negated at every *every*th coordinate, which gives some rows or columns and takes others."""
    at = pl.int_range(pl.len()) % every == 0
    return {name: sources[name].with_columns(pl.when(at).then(-pl.col('value')).otherwise('value').alias('value'))}


def _zeroed(sources: dict[str, Any], name: str, every: int) -> dict[str, Any]:
    """*sources* with parameter *name* at zero at every *every*th coordinate."""
    at = pl.int_range(pl.len()) % every == 0
    return {name: sources[name].with_columns(pl.when(at).then(0.0).otherwise('value').alias('value'))}


def _any_change(rng: np.random.Generator, now: dict[str, Any]) -> dict[str, Any]:
    """New sources for a model attached to *now*: a mask flipped, coefficients at zero, other labels, every number new, or one of each parameter."""
    every = int(rng.integers(5, 30))
    match rng.choice(['mask', 'zero', 'labels', 'numbers', 'few']):
        case 'mask':
            return _flipped(now, str(rng.choice(['on', 'need', 'eff'])), every)
        case 'zero':
            return _zeroed(now, 'eff', every)
        case 'labels':
            first, some = int(rng.integers(0, 10)), sorted(rng.choice(8, 5, replace=False).tolist())
            return masked_sources(list(range(first, first + 28)), [f'g{g}' for g in some])
        case 'numbers':
            return masked_sources(now['t'], now['g'], seed=every)
    grown = pl.when(pl.int_range(pl.len()) == every).then(pl.col('value') * 1.7).otherwise('value').alias('value')
    return {name: now[name].with_columns(grown) for name in ('cap', 'cost', 'eff', 'fuel', 'need')}


BASE = masked_sources()

#: What an update changes, each of them the number of the columns or rows.
CHANGES = {
    'columns-lost-and-gained': _flipped(BASE, 'on', 9),
    'rows-lost': _flipped(BASE, 'need', 7),
    'columns-and-rows': _flipped(BASE, 'on', 9) | _flipped(BASE, 'need', 7),
    'labels-lost-at-the-end': masked_sources(SNAPSHOTS[:-2]),
    'labels-lost-at-the-start': masked_sources(SNAPSHOTS[2:]),
    'labels-gained': masked_sources([*SNAPSHOTS, 30, 31]),
    'a-window-that-moves': masked_sources([*SNAPSHOTS[3:], 30, 31, 32]),
    'a-label-gained-at-the-start': masked_sources(generators=['g7', *GENERATORS]),
    'a-label-gained-at-the-start-and-every-coefficient': (more := masked_sources(generators=['g7', *GENERATORS]))
    | {'eff': more['eff'].with_columns(pl.col('value') * 1.01)},
    'columns-and-every-number': _flipped(BASE, 'on', 9)
    | {n: BASE[n].with_columns(pl.col('value') * 1.01) for n in ('cost', 'eff', 'cap')},
}
#: The ones that, there or back, only add columns and rows, which the loaded solver takes.
ADDS_ONE_WAY = {
    'rows-lost',
    'labels-lost-at-the-end',
    'labels-lost-at-the-start',
    'labels-gained',
    'a-label-gained-at-the-start',
}


def _answers_alike(got: Any, want: Any) -> None:
    """Two results of one model with a unique optimum, by coordinate: primal, activity and duals."""
    assert got.objective == pytest.approx(want.objective), 'another optimum than a fresh build reaches'
    for reader, names in (
        ('primal', ('p', 'short', 'unit')),
        ('dual', ('meet', 'burn')),
        ('activity', ('meet', 'burn')),
    ):
        for name in names:
            mine, theirs = (getattr(result, reader)(name) for result in (got, want))
            keys = [c for c in theirs.columns if c != 'value']
            assert mine.select(keys).equals(theirs.select(keys)), f'{name} is read at other coordinates'
            np.testing.assert_allclose(mine['value'], theirs['value'], atol=1e-6, err_msg=f'{name} differs')


def _iterations(model: Any) -> int:
    """The simplex iterations of *model*'s last solve."""
    return SIMPLEX_ITERATIONS[model._solver.name](model._solver)


#: Without presolve, which solves a model this small alone, so the iterations say where the simplex began.
NO_PRESOLVE = {'highs': {'presolve': 'off'}, 'gurobi': {'Presolve': 0}, 'xpress': {'PRESOLVE': 0}}


class TestContract:
    class TestALoadStartsFromTheBasisBefore:
        @pytest.mark.parametrize('case', CHANGES)
        def test_an_update_answers_what_a_fresh_build_answers(self, solver_name, case):
            """There and back: a start changes how a solver gets to the optimum, never which one."""
            change = CHANGES[case]
            with (
                sps.build(MASKED, BASE) as model,
                sps.build(MASKED, BASE) as before,
                sps.build(MASKED, BASE | change) as after,
            ):
                model.solve(solver_name=solver_name)
                for sources, fresh in ((change, after), ({name: BASE[name] for name in change}, before)):
                    got = model.update(sources).solve(solver_name=solver_name, outputs={'activity'})
                    _answers_alike(got, fresh.solve(solver_name=solver_name, outputs={'activity'}))
                loads = 2 if case in ADDS_ONE_WAY else 3
                assert model.metrics().solver_instances == loads, (
                    'a row or column lost loads a new solver, added ones do not'
                )

        @pytest.mark.parametrize('change', CHANGES.values(), ids=CHANGES)
        def test_the_next_solve_takes_fewer_iterations_than_one_from_nothing(self, solver_name, change):
            options = NO_PRESOLVE[solver_name]
            with sps.build(MASKED, BASE) as model, sps.build(MASKED, BASE | change) as fresh:
                model.solve(solver_name=solver_name, solver_options=options)
                model.update(change).solve(solver_name=solver_name, solver_options=options)
                fresh.solve(solver_name=solver_name, solver_options=options)
                carried, cold = _iterations(model), _iterations(fresh)
            most = cold * 0.6 if solver_name == 'highs' or 't' in change else cold
            assert carried < most, f'{carried} iterations from the basis before, {cold} from nothing'


class TestEdgeCases:
    class TestALoadStartsFromTheBasisBefore:
        @pytest.mark.parametrize(
            'change',
            [
                *(pytest.param(change, id=case) for case, change in CHANGES.items()),
                pytest.param(_zeroed(BASE, 'eff', 11), id='coefficients-lost'),
                pytest.param({'t': SNAPSHOTS[::-1]}, id='labels-in-another-order'),
                pytest.param(_flipped(BASE, 'on', 9) | _zeroed(BASE, 'cap', 4), id='columns-and-bounds-that-meet'),
            ],
        )
        def test_it_is_the_basis_an_answer_given_lays(self, change):
            """`start=` with the answer joins on labels, and lays the same statuses."""
            with sps.build(MASKED, BASE) as model:
                answer, was = model.solve(outputs={'basis'}), model._built
                basis = model._solver.basis()
                now = model.update(change)._built
                got = carried(basis, readback.earlier_indices(was, now), now.tables)
                want = readback.matched_start(now, answer, 'highs')
            np.testing.assert_array_equal(got.columns, want.columns)
            np.testing.assert_array_equal(got.rows, want.rows)

        @pytest.mark.parametrize('seed', range(4))
        def test_a_change_undone_before_a_solve_leaves_the_optimal_basis(self, solver_name, seed, monkeypatch):
            """Three random updates back to the sources solved last, so each status is on its own column or row again."""
            monkeypatch.setattr(Solver, 'take', lambda self, tables, earlier: False)
            rng = np.random.default_rng(seed)
            with sps.build(MASKED, BASE) as model:
                model.solve(solver_name=solver_name)
                now = dict(BASE)
                for _ in range(3):
                    change = _any_change(rng, now)
                    now |= change
                    model.update(change)
                model.update(BASE | {'t': SNAPSHOTS[::-1]}).solve(solver_name=solver_name)
                assert model.metrics().solver_instances == 2, 'the model was loaded again'
                assert _iterations(model) == 0, 'the basis given is the optimal one'

        def test_a_solver_that_took_added_columns_hands_the_basis_on_in_the_models_order(
            self, solver_name, monkeypatch
        ):
            """It holds the columns of `g5` after all others, and the model has those of `short` and `unit` after them."""
            more = masked_sources(generators=[*GENERATORS, 'g5'])
            grown = {
                name: pl.concat([BASE[name], more[name].filter(pl.col('g') == 'g5')])
                for name in ('on', 'cap', 'eff', 'cost', 'fuel')
            }
            with sps.build(MASKED, BASE) as model:
                model.solve(solver_name=solver_name)
                model.update(grown | {'g': more['g']}).solve(solver_name=solver_name)
                assert model.metrics().solver_instances == 1, 'the loaded solver took the added columns'
                monkeypatch.setattr(Solver, 'take', lambda self, tables, earlier: False)
                model.update(_flipped(BASE | grown, 'on', 9))
                model.update({'on': grown['on']}).solve(solver_name=solver_name)
                assert model.metrics().solver_instances == 2, 'the model was loaded again'
                assert _iterations(model) == 0, 'the basis given is the optimal one'

        @pytest.mark.parametrize(
            ('second', 'instances'),
            [
                pytest.param({'start': None}, 2, id='told-to-start-from-nothing'),
                pytest.param({'solver_options': {}}, 2, id='other-options'),
            ],
        )
        def test_a_solve_told_otherwise_begins_from_nothing(self, solver_name, second, instances):
            """`start=None`, or options the last solve did not have, which a timing may be there to compare."""
            options = {'solver_options': NO_PRESOLVE[solver_name]}
            change = _flipped(BASE, 'on', 9)
            with sps.build(MASKED, BASE) as model, sps.build(MASKED, BASE | change) as fresh:
                model.solve(solver_name=solver_name, **options)
                model.update(change).solve(solver_name=solver_name, **options | second)
                fresh.solve(solver_name=solver_name, **options | second)
                assert model.metrics().solver_instances == instances
                assert _iterations(model) == _iterations(fresh), 'the solve takes the steps a fresh one takes'

        def test_another_solver_begins_from_nothing(self, solver_name):
            """The basis one solver ended on is not handed to a solver of another name."""
            first = next((name for name in SOLVERS if name != solver_name and SOLVERS[name].is_available()), None)
            if first is None:
                pytest.skip('one solver alone is installed here')
            change = _flipped(BASE, 'on', 9)
            with sps.build(MASKED, BASE) as model, sps.build(MASKED, BASE | change) as fresh:
                model.solve(solver_name=first)
                model.update(change).solve(solver_name=solver_name)
                fresh.solve(solver_name=solver_name)
                assert isinstance(model._solver, SOLVERS[solver_name]), 'the solver asked for runs'
                assert _iterations(model) == _iterations(fresh), 'the solve takes the steps a fresh one takes'

        @pytest.mark.parametrize(
            'solver_name',
            [
                'highs',
                pytest.param(
                    'gurobi', marks=pytest.mark.skipif(not Gurobi.is_available(), reason='gurobi is not installed here')
                ),
            ],
        )
        def test_a_quadratic_objective_answers_what_a_fresh_build_answers(self, solver_name):
            """Its basis is carried where the solver leaves one, and never changes the answer."""
            spec = override(
                MASKED, [{'objective': {'expression': 'sum(cost * p) + sum(short * short) + sum(20 * unit)'}}]
            )
            change = _flipped(BASE, 'on', 9)
            with sps.build(spec, BASE) as model, sps.build(spec, BASE | change) as fresh:
                model.solve(solver_name=solver_name)
                got = model.update(change).solve(solver_name=solver_name)
                want = fresh.solve(solver_name=solver_name)
            assert got.objective == pytest.approx(want.objective, rel=1e-5), 'a fresh build answers alike'

        def test_a_model_made_discrete_is_solved_as_one_and_back(self, solver_name):
            """`unit` counts in whole numbers and has no column at first; a search leaves no basis to carry on from."""
            spec = override(MASKED, [{'variables': {'unit': {'domain': 'integer', 'where': 'fuel < 100'}}}])
            some = BASE | {'fuel': BASE['fuel'].with_columns(pl.col('value') - 15.0)}
            none = {'fuel': some['fuel'].with_columns(value=pl.lit(100.0))}
            with sps.build(spec, some | none) as model, sps.build(spec, some) as fresh:
                first = model.solve(solver_name=solver_name)
                got = model.update({'fuel': some['fuel']}).solve(solver_name=solver_name)
                assert model._solver.basis() is None, 'a discrete model has no basis'
                want = fresh.solve(solver_name=solver_name)
                assert got.objective == pytest.approx(want.objective, rel=1e-4), 'a fresh build answers alike'
                back = model.update(none).solve(solver_name=solver_name)
                assert back.objective == pytest.approx(first.objective), 'an LP again, with the optimum it had'

        @pytest.mark.parametrize('of', ['columns', 'rows'])
        def test_a_model_that_had_none_starts_all_the_same(self, solver_name, of):
            """Nothing is carried onto columns or rows that had none before."""
            name = {'columns': 'on', 'rows': 'need'}[of]
            none = {name: BASE[name].with_columns(value=pl.lit(-1.0))}
            with sps.build(MASKED, BASE | none) as model, sps.build(MASKED, BASE) as fresh:
                model.solve(solver_name=solver_name)
                got = model.update({name: BASE[name]}).solve(solver_name=solver_name, outputs={'activity'})
                _answers_alike(got, fresh.solve(solver_name=solver_name, outputs={'activity'}))

        def test_a_closed_solver_has_no_basis(self, solver_name):
            with sps.build(MASKED, BASE) as model:
                model.solve(solver_name=solver_name)
                solver = model._solver
                assert solver.basis() is not None, 'the solve left one'
                solver.close()
                assert solver.basis() is None

        def test_a_closed_model_keeps_nothing_of_the_one_its_solver_had(self):
            """An update leaves the build the solver was given until the next solve, and `close` lets go of it."""
            with sps.build(MASKED, BASE) as model:
                model.solve()
                released = weakref.ref(model._built.tables.rows)
                model.update(_flipped(BASE, 'need', 7))
                model.close()
                gc.collect()
                assert released() is None, "the earlier model's rows are still reachable"

        def test_the_basis_read_off_highs_is_the_one_it_reports(self):
            """`getBasicVariables` and the values say what `getBasis` says, one Python object per status; with fuel to spare the row of `g0` is slack, so basic."""
            ample = pl.when(pl.col('g') == 'g0').then(1000.0).otherwise('value').alias('value')
            with sps.build(MASKED, BASE | {'fuel': BASE['fuel'].with_columns(ample)}) as model:
                solver, _ = model._handoff('highs', None)
                read = solver.run(model._built.tables, basis=True).basis
                reported = solver.handle.getBasis()
                codes = np.array([AT_LOWER, BASIC, AT_UPPER, SUPERBASIC, SUPERBASIC])
                columns, rows = (codes[[s.value for s in side]] for side in (reported.col_status, reported.row_status))
                want = seated(model._built.tables, columns, rows)
            np.testing.assert_array_equal(read.columns, want.columns)
            np.testing.assert_array_equal(read.rows, want.rows)
            assert set(want.rows) == {BASIC, AT_LOWER, AT_UPPER}, 'a slack row, and a binding one of each comparison'
