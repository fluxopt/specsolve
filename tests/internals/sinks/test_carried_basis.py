"""A solver loaded again after an update, or whose window moved, starts from the basis the last solve ended on, laid on by coordinate.

That it ends on a fresh build's optimum is ``tests/test_update.py``.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import polars as pl
import pytest

import specsolve as sps
from specsolve._engine import readback
from specsolve._sinks import SOLVERS
from specsolve._sinks.solver import AT_LOWER, AT_UPPER, BASIC, SUPERBASIC, Solver, carried, seated
from tests.helpers import SIMPLEX_ITERATIONS, named_spec
from tests.models import MASKED, MASKED_GENERATORS, MASKED_SNAPSHOTS, masked_sources

BASE = masked_sources()


def _flipped(sources: dict[str, Any], name: str, every: int) -> dict[str, Any]:
    """*sources* with parameter *name* negated at every *every*th coordinate, which gives some rows or columns and takes others."""
    at = pl.int_range(pl.len()) % every == 0
    return {name: sources[name].with_columns(pl.when(at).then(-pl.col('value')).otherwise('value').alias('value'))}


def _zeroed(sources: dict[str, Any], name: str, every: int) -> dict[str, Any]:
    """*sources* with parameter *name* at zero at every *every*th coordinate."""
    at = pl.int_range(pl.len()) % every == 0
    return {name: sources[name].with_columns(pl.when(at).then(0.0).otherwise('value').alias('value'))}


def _any_change(rng: np.random.Generator, now: dict[str, Any]) -> dict[str, Any]:
    """New sources for a model attached to *now*: a mask flipped, coefficients at zero, other labels, or one new number in each parameter."""
    every = int(rng.integers(5, 30))
    match rng.choice(['mask', 'zero', 'labels', 'few']):
        case 'mask':
            return _flipped(now, str(rng.choice(['on', 'need', 'eff'])), every)
        case 'zero':
            return _zeroed(now, 'eff', every)
        case 'labels':
            first, some = int(rng.integers(0, 10)), sorted(rng.choice(8, 5, replace=False).tolist())
            return masked_sources(list(range(first, first + 28)), [f'g{g}' for g in some])
    grown = pl.when(pl.int_range(pl.len()) == every).then(pl.col('value') * 1.7).otherwise('value').alias('value')
    return {name: now[name].with_columns(grown) for name in ('cap', 'cost', 'eff', 'fuel', 'need')}


#: What an update changes, each of them the number of the columns or rows.
CHANGES = [
    pytest.param(_flipped(BASE, 'on', 9), id='columns-lost-and-gained'),
    pytest.param(_flipped(BASE, 'need', 7), id='rows-lost-and-gained'),
    pytest.param(_flipped(BASE, 'on', 9) | _flipped(BASE, 'need', 7), id='columns-and-rows'),
    pytest.param(masked_sources(MASKED_SNAPSHOTS[:-2]), id='labels-lost-at-the-end'),
    pytest.param(masked_sources(MASKED_SNAPSHOTS[2:]), id='labels-lost-at-the-start'),
    pytest.param(masked_sources([*MASKED_SNAPSHOTS, 30, 31]), id='labels-gained'),
    pytest.param(masked_sources([*MASKED_SNAPSHOTS[3:], 30, 31, 32]), id='a-window-that-moves'),
    pytest.param(masked_sources(generators=['g7', *MASKED_GENERATORS]), id='a-label-gained-at-the-start'),
    pytest.param(
        _flipped(BASE, 'on', 9) | {n: BASE[n].with_columns(pl.col('value') * 1.01) for n in ('cost', 'eff', 'cap')},
        id='columns-and-every-number',
    ),
]


def _iterations(model: Any) -> int:
    """The simplex iterations of *model*'s last solve."""
    return SIMPLEX_ITERATIONS[model._solver.name](model._solver)


def _window(hours: list[int], numbers_of: list[int] | None = None) -> dict[str, Any]:
    """The sources of ``update_window`` over *hours*, with the numbers of the hours *numbers_of*."""
    units, rng = ['a', 'b', 'c'], np.random.default_rng(0)
    need, cost = rng.uniform(1.0, 5.0, 200), rng.uniform(1.0, 9.0, (200, 3))
    of = hours if numbers_of is None else numbers_of
    return {
        't': hours,
        'g': units,
        'need': pl.DataFrame({'t': hours, 'value': need[of]}),
        'cost': pl.DataFrame({'t': np.repeat(hours, 3), 'g': units * len(hours), 'value': cost[of].ravel()}),
        'cap': dict.fromkeys(units, 2.5),
        'budget': 1000.0,
    }


#: Without presolve, which solves a model this small alone, so the iterations say where the simplex began.
NO_PRESOLVE = {'highs': {'presolve': 'off'}, 'gurobi': {'Presolve': 0}, 'xpress': {'PRESOLVE': 0}}


class TestContract:
    class TestALoadStartsFromTheBasisBefore:
        @pytest.mark.parametrize('change', CHANGES)
        def test_the_next_solve_takes_fewer_iterations_than_one_from_nothing(self, solver_name, change):
            options = NO_PRESOLVE[solver_name]
            with sps.build(MASKED.spec, BASE) as model, sps.build(MASKED.spec, BASE | change) as fresh:
                model.solve(solver_name=solver_name, solver_options=options)
                model.update(change).solve(solver_name=solver_name, solver_options=options)
                fresh.solve(solver_name=solver_name, solver_options=options)
                carried, cold = _iterations(model), _iterations(fresh)
            most = cold * 0.6 if solver_name == 'highs' or 't' in change else cold
            assert carried < most, f'{carried} iterations from the basis before, {cold} from nothing'

    class TestAWindowThatMovesTakesItsBasisAlong:
        @pytest.mark.parametrize(
            ('hours', 'numbers_of', 'most'),
            [
                pytest.param([*range(1, 41)], None, 0.2, id='by-an-hour'),
                pytest.param([*range(39, -1, -1)], None, 0.0, id='the-same-hours-backwards'),
                pytest.param([*range(100, 140)], [*range(40)], 0.0, id='to-other-hours-with-the-same-numbers'),
            ],
        )
        def test_the_solver_that_stays_goes_on_from_the_basis_of_each_hour(self, solver_name, hours, numbers_of, most):
            """An hour both windows have keeps its own statuses, and a new one takes those of the hour in its place (#2507)."""
            options, change = NO_PRESOLVE[solver_name], _window(hours, numbers_of)
            spec = named_spec('update_window')
            with sps.build(spec, _window([*range(40)])) as model, sps.build(spec, change) as fresh:
                model.solve(solver_name=solver_name, solver_options=options)
                answer = model.update(change).solve(solver_name=solver_name, solver_options=options)
                want = fresh.solve(solver_name=solver_name, solver_options=options)
                assert model.metrics().solver_instances == 1, 'the solver stays loaded'
                assert answer.objective == pytest.approx(want.objective), 'to the last bits'
                moved, cold = _iterations(model), _iterations(fresh)
            assert moved <= most * cold, f'{moved} iterations after the move, {cold} from nothing'


class TestEdgeCases:
    class TestALoadStartsFromTheBasisBefore:
        @pytest.mark.parametrize(
            'change',
            [
                *CHANGES,
                pytest.param(_zeroed(BASE, 'eff', 11), id='coefficients-lost'),
                pytest.param({'t': MASKED_SNAPSHOTS[::-1]}, id='labels-in-another-order'),
                pytest.param(_flipped(BASE, 'on', 9) | _zeroed(BASE, 'cap', 4), id='columns-and-bounds-that-meet'),
            ],
        )
        def test_it_is_the_basis_an_answer_given_lays(self, change):
            """`start=` with the answer joins on labels, and lays the same statuses."""
            with sps.build(MASKED.spec, BASE) as model:
                answer, was = model.solve(outputs={'basis'}), model._built
                basis = model._solver.basis()
                now = model.update(change)._built
                got = carried(basis, readback.earlier_indices(was, now), now.tables)
                want = readback.matched_start(now, answer, 'highs')
            np.testing.assert_array_equal(got.columns, want.columns)
            np.testing.assert_array_equal(got.rows, want.rows)

        @pytest.mark.parametrize('seed', range(2))
        def test_a_change_undone_before_a_solve_leaves_the_optimal_basis(self, solver_name, seed, monkeypatch):
            """Three random updates back to the sources solved last, so each status is on its own column or row again."""
            monkeypatch.setattr(Solver, 'take', lambda self, tables, earlier: False)
            rng = np.random.default_rng(seed)
            with sps.build(MASKED.spec, BASE) as model:
                model.solve(solver_name=solver_name)
                now = dict(BASE)
                for _ in range(3):
                    change = _any_change(rng, now)
                    now |= change
                    model.update(change)
                model.update(BASE | {'t': MASKED_SNAPSHOTS[::-1]}).solve(solver_name=solver_name)
                assert model.metrics().solver_instances == 2, 'the model was loaded again'
                assert _iterations(model) == 0, 'the basis given is the optimal one'

        def test_a_solver_that_took_added_columns_hands_the_basis_on_in_the_models_order(
            self, solver_name, monkeypatch
        ):
            """It holds the columns of `g5` after all others, and the model has those of `short` and `unit` after them."""
            more = masked_sources(generators=[*MASKED_GENERATORS, 'g5'])
            grown = {
                name: pl.concat([BASE[name], more[name].filter(pl.col('g') == 'g5')])
                for name in ('on', 'cap', 'eff', 'cost', 'fuel')
            }
            with sps.build(MASKED.spec, BASE) as model:
                model.solve(solver_name=solver_name)
                model.update(grown | {'g': more['g']}).solve(solver_name=solver_name)
                assert model.metrics().solver_instances == 1, 'the loaded solver took the added columns'
                monkeypatch.setattr(Solver, 'take', lambda self, tables, earlier: False)
                model.update(_flipped(BASE | grown, 'on', 9))
                model.update({'on': grown['on']}).solve(solver_name=solver_name)
                assert model.metrics().solver_instances == 2, 'the model was loaded again'
                assert _iterations(model) == 0, 'the basis given is the optimal one'

        @pytest.mark.parametrize(
            'second', [{'start': None}, {'solver_options': {}}], ids=['start-none', 'other-options']
        )
        def test_a_solve_told_otherwise_begins_from_nothing(self, solver_name, second):
            """`start=None`, or options the last solve did not have, which a timing may be there to compare."""
            options = {'solver_options': NO_PRESOLVE[solver_name]}
            change = _flipped(BASE, 'on', 9)
            with sps.build(MASKED.spec, BASE) as model, sps.build(MASKED.spec, BASE | change) as fresh:
                model.solve(solver_name=solver_name, **options)
                model.update(change).solve(solver_name=solver_name, **options | second)
                fresh.solve(solver_name=solver_name, **options | second)
                assert _iterations(model) == _iterations(fresh), 'the solve takes the steps a fresh one takes'

        def test_another_solver_begins_from_nothing(self, solver_name):
            """The basis one solver ended on is not handed to a solver of another name."""
            first = next((name for name in SOLVERS if name != solver_name and SOLVERS[name].is_available()), None)
            if first is None:
                pytest.skip('one solver alone is installed here')
            change = _flipped(BASE, 'on', 9)
            with sps.build(MASKED.spec, BASE) as model, sps.build(MASKED.spec, BASE | change) as fresh:
                model.solve(solver_name=first)
                model.update(change).solve(solver_name=solver_name)
                fresh.solve(solver_name=solver_name)
                assert isinstance(model._solver, SOLVERS[solver_name]), 'the solver asked for runs'
                assert _iterations(model) == _iterations(fresh), 'the solve takes the steps a fresh one takes'

        def test_a_closed_solver_has_no_basis(self, solver_name):
            with sps.build(MASKED.spec, BASE) as model:
                model.solve(solver_name=solver_name)
                solver = model._solver
                assert solver.basis() is not None, 'the solve left one'
                solver.close()
                assert solver.basis() is None

        def test_the_basis_read_off_highs_is_the_one_it_reports(self):
            """`getBasicVariables` and the values say what `getBasis` says, one Python object per status; with fuel to spare the row of `g0` is slack, so basic."""
            ample = pl.when(pl.col('g') == 'g0').then(1000.0).otherwise('value').alias('value')
            with sps.build(MASKED.spec, BASE | {'fuel': BASE['fuel'].with_columns(ample)}) as model:
                solver, _ = model._handoff('highs', None)
                read = solver.run(model._built.tables, basis=True).basis
                reported = solver.handle.getBasis()
                codes = np.array([AT_LOWER, BASIC, AT_UPPER, SUPERBASIC, SUPERBASIC])
                columns, rows = (codes[[s.value for s in side]] for side in (reported.col_status, reported.row_status))
                want = seated(model._built.tables, columns, rows)
            np.testing.assert_array_equal(read.columns, want.columns)
            np.testing.assert_array_equal(read.rows, want.rows)
            assert set(want.rows) == {BASIC, AT_LOWER, AT_UPPER}, 'a slack row, and a binding one of each comparison'

    class TestAWindowThatMovesTakesItsBasisAlong:
        def test_a_model_that_also_gains_rows_and_columns_keeps_its_basis_as_it_is(self, solver_name):
            """The years take other labels, which no row or column has, while the hours gain one."""
            spec = named_spec(
                'update_window',
                {
                    'dimensions': {'y': {'dtype': 'int'}},
                    'parameters': {'budget': {'dims': ['y']}},
                    'constraints': {'within': {'expression': 'sum(p) <= sum(budget, over=y)'}},
                },
            )
            before = _window([*range(40)]) | {'y': [1, 2], 'budget': {1: 400.0, 2: 600.0}}
            after = _window([*range(41)]) | {'y': [3, 4], 'budget': {3: 400.0, 4: 600.0}}
            with sps.build(spec, before) as model, sps.build(spec, after) as fresh:
                model.solve(solver_name=solver_name)
                answer = model.update(after).solve(solver_name=solver_name)
                want = fresh.solve(solver_name=solver_name)
                assert model.metrics().solver_instances == 1, 'the solver takes the added rows and columns'
            assert answer.objective == pytest.approx(want.objective), 'to the last bits'

        @pytest.mark.parametrize('stays', [True, False], ids=['solver-kept', 'solver-loaded-again'])
        def test_a_solve_told_to_begin_from_nothing_does(self, solver_name, stays, monkeypatch):
            if not stays:
                monkeypatch.setattr(Solver, 'take', lambda self, tables, earlier: False)
            options, change = {'solver_options': NO_PRESOLVE[solver_name]}, _window([*range(1, 41)])
            spec = named_spec('update_window')
            with sps.build(spec, _window([*range(40)])) as model, sps.build(spec, change) as fresh:
                model.solve(solver_name=solver_name, **options)
                model.update(change).solve(solver_name=solver_name, start=None, **options)
                fresh.solve(solver_name=solver_name, **options)
                assert _iterations(model) == _iterations(fresh), 'the solve takes the steps a fresh one takes'
