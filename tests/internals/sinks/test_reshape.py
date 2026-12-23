"""Rows and columns that come and go on a loaded solver: what it holds after is what a fresh load holds, and its basis stays."""

from __future__ import annotations

import gc
import weakref
from typing import Any

import numpy as np
import polars as pl
import pytest
from mathspec import override

import specsolve as sps
from specsolve._sinks import SOLVERS
from specsolve._sinks.reshaping import renamed, taken
from tests.helpers import SIMPLEX_ITERATIONS, named_spec

MASKED = named_spec('update_masked')
GENERATORS = [f'g{i}' for i in range(5)]
SNAPSHOTS = list(range(30))

#: The members that delete and add rows and columns on a loaded model.
RESHAPES = [
    pytest.param(name, marks=pytest.mark.skipif(not member.is_available(), reason=f'{name} is not installed here'))
    for name, member in SOLVERS.items()
    if member.reshapes
]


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

#: What an update changes, each of them the number of the loaded model's columns or rows, or the places of its coefficients.
CHANGES = [
    pytest.param(_flipped(BASE, 'on', 9), id='columns-lost-and-gained'),
    pytest.param(_flipped(BASE, 'need', 7), id='rows-lost-and-gained'),
    pytest.param(_flipped(BASE, 'on', 9) | _flipped(BASE, 'need', 7), id='columns-and-rows'),
    pytest.param(_zeroed(BASE, 'eff', 11), id='coefficients-lost'),
    pytest.param(masked_sources(SNAPSHOTS[:-2]), id='labels-lost-at-the-end'),
    pytest.param(masked_sources(SNAPSHOTS[2:]), id='labels-lost-at-the-start'),
    pytest.param(masked_sources([*SNAPSHOTS, 30, 31]), id='labels-gained'),
    pytest.param(masked_sources([*SNAPSHOTS[3:], 30, 31, 32]), id='a-window-that-moves'),
    pytest.param(masked_sources(generators=['g7', *GENERATORS]), id='a-label-gained-at-the-start'),
    pytest.param(
        _flipped(BASE, 'on', 9) | {n: BASE[n].with_columns(pl.col('value') * 1.01) for n in ('cost', 'eff', 'cap')},
        id='columns-and-every-number',
    ),
]


def _held(solver: Any) -> dict[str, np.ndarray]:
    """The model *solver* has loaded, read back off its library, each index the tables'."""
    h = solver.handle
    if solver.name == 'highs':
        lp = h.getLp()
        a, matrix = lp.a_matrix_, np.zeros((lp.num_row_, lp.num_col_))
        by_row = 'Row' in str(a.format_)
        owners = np.repeat(np.arange(lp.num_row_ if by_row else lp.num_col_), np.diff(a.start_))
        matrix[(owners, a.index_) if by_row else (a.index_, owners)] = a.value_
        columns = {'cost': lp.col_cost_, 'lb': lp.col_lower_, 'ub': lp.col_upper_}
        columns['integral'] = [int(kind) for kind in lp.integrality_] or [0] * lp.num_col_
        rows = {'lower': lp.row_lower_, 'upper': lp.row_upper_}
    else:
        matrix = h.getA().toarray()
        columns = {name: h.getAttr(name) for name in ('Obj', 'LB', 'UB')}
        columns['integral'] = [kind != 'C' for kind in h.getAttr('VType')]
        rows = {'constant': h.getAttr('RHS'), 'sense': [ord(sense) for sense in h.getAttr('Sense')]}
    at_columns, at_rows = solver._column_order.in_solver, solver._row_order.in_solver
    return (
        {name: np.asarray(taken(values, at_columns), dtype=float) for name, values in columns.items()}
        | {name: np.asarray(taken(values, at_rows), dtype=float) for name, values in rows.items()}
        | {'matrix': taken(taken(matrix, at_rows).T, at_columns).T}
    )


def _holds_what_a_fresh_load_does(model: Any, fresh: Any, solver_name: str) -> None:
    """The solver of *model* against one loaded with *fresh*."""
    solver, _ = model._handoff(solver_name, None)
    with SOLVERS[solver_name](fresh._built.tables) as loaded:
        got, want = _held(solver), _held(loaded)
    for name, values in want.items():
        assert got[name].shape == values.shape, f'{name} has another shape than in a fresh load'
        np.testing.assert_allclose(got[name], values, rtol=1e-11, err_msg=f'{name} differs from a fresh load')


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


class TestContract:
    class TestALoadedSolverTakesOtherRowsAndColumns:
        @pytest.mark.parametrize('change', CHANGES)
        def test_an_update_answers_what_a_fresh_build_answers_on_any_solver(self, solver_name, change):
            """There and back: a solver that reshapes is loaded once, and any other three times."""
            with (
                sps.build(MASKED, BASE) as model,
                sps.build(MASKED, BASE) as before,
                sps.build(MASKED, BASE | change) as after,
            ):
                model.solve(solver_name=solver_name)
                for sources, fresh in ((change, after), ({name: BASE[name] for name in change}, before)):
                    got = model.update(sources).solve(solver_name=solver_name, outputs={'activity'})
                    _answers_alike(got, fresh.solve(solver_name=solver_name, outputs={'activity'}))
                assert model.metrics().solver_instances == (1 if SOLVERS[solver_name].reshapes else 3), (
                    'a solver is loaded again only where its library cannot reshape a loaded model'
                )

        @pytest.mark.parametrize('solver_name', RESHAPES)
        @pytest.mark.parametrize('change', CHANGES)
        def test_the_next_solve_starts_from_the_basis_it_had(self, solver_name, change):
            """The columns and rows both models have keep their status, so the solve takes fewer iterations than one from nothing."""
            with sps.build(MASKED, BASE) as model, sps.build(MASKED, BASE | change) as fresh:
                options = {'presolve': 'off'} if solver_name == 'highs' else {'Presolve': 0}
                model.solve(solver_name=solver_name, solver_options=options)
                model.update(change).solve(solver_name=solver_name, solver_options=options)
                fresh.solve(solver_name=solver_name, solver_options=options)
                kept, cold = (SIMPLEX_ITERATIONS[solver_name](m._solver) for m in (model, fresh))
                assert model.metrics().solver_instances == 1, 'the solver kept its load'
                most = cold / 2 if solver_name == 'highs' or 't' in change else cold
                assert kept < most, f'{kept} iterations from the basis it had, {cold} from nothing'


class TestEdgeCases:
    class TestALoadedSolverTakesOtherRowsAndColumns:
        @pytest.mark.parametrize('solver_name', RESHAPES)
        @pytest.mark.parametrize('seed', range(4))
        def test_any_changes_in_turn_leave_what_a_fresh_load_holds(self, solver_name, seed):
            """Masks, labels, zeros and numbers change at random, one to three updates before a solve; the numbers alone, in place or all at once, land on the right index."""
            rng = np.random.default_rng(seed)
            now, reordered = dict(BASE), 0
            with sps.build(MASKED, now) as model:
                for _ in range(12):
                    for _ in range(rng.integers(1, 4)):
                        change = _any_change(rng, now)
                        now |= change
                        model.update(change)
                    with sps.build(MASKED, now) as fresh:
                        _holds_what_a_fresh_load_does(model, fresh, solver_name)
                        got = model.solve(solver_name=solver_name, outputs={'activity'})
                        _answers_alike(got, fresh.solve(solver_name=solver_name, outputs={'activity'}))
                    reordered += model._solver._column_order.in_tables is not None
                assert reordered > 3, 'the changes reached solvers that hold a column at another index than the tables'
                assert model.metrics().solver_instances <= 2, 'the solver was carried through the changes'

        @pytest.mark.parametrize('solver_name', RESHAPES)
        def test_a_model_made_discrete_is_solved_as_one_and_back(self, solver_name):
            """`unit` counts in whole numbers and has no column at first, so the loaded model turns discrete when one comes."""
            spec = override(MASKED, [{'variables': {'unit': {'domain': 'integer', 'where': 'fuel < 100'}}}])
            some = BASE | {'fuel': BASE['fuel'].with_columns(pl.col('value') - 15.0)}
            none = {'fuel': some['fuel'].with_columns(value=pl.lit(100.0))}
            with sps.build(spec, some | none) as model, sps.build(spec, some) as fresh:
                model.solve(solver_name=solver_name)
                got = model.update({'fuel': some['fuel']}).solve(solver_name=solver_name)
                assert got.objective == pytest.approx(fresh.solve(solver_name=solver_name).objective), (
                    'a fresh build answers alike'
                )
                unit = got.primal('unit')['value']
                assert model._solver._is_discrete, 'values to start from are now a start for a search'
                assert unit.sum() > 0 and unit.to_list() == pytest.approx(unit.round().to_list()), (
                    'whole units, and some'
                )
                _holds_what_a_fresh_load_does(model, fresh, solver_name)
                back = model.update(none).solve(solver_name=solver_name)
                assert back.dual('meet').height, 'an LP again, so it has prices'
                assert not model._solver._is_discrete, 'and values to start from are a start for a simplex'
                assert model.metrics().solver_instances == 1, 'one solver took every model'

        @pytest.mark.parametrize('solver_name', RESHAPES)
        @pytest.mark.parametrize('of', ['answer', 'values'])
        def test_a_start_lands_on_its_own_columns(self, solver_name, of):
            """An answer to the reshaped model starts it at its optimum, though the solver has its columns in another order."""
            change = masked_sources(generators=['g7', *GENERATORS])
            with sps.build(MASKED, BASE) as model, sps.build(MASKED, change) as fresh:
                model.solve(solver_name=solver_name)
                model.update(change)
                want = fresh.solve(solver_name=solver_name, outputs={'basis'})
                assert SIMPLEX_ITERATIONS[solver_name](fresh._solver) > 0, 'without a start the solve has work to do'
                solver, _ = model._handoff(solver_name, None)
                assert solver._column_order.in_tables is not None, 'the new label is first in the tables and last here'
                if of == 'answer':
                    model.solve(solver_name=solver_name, start=want)
                    assert SIMPLEX_ITERATIONS[solver_name](model._solver) == 0, 'the answer given is the optimal one'
                    return
                values = np.arange(float(model._built.tables.column_count))
                given = []
                solver._start = given.append
                solver.start(values)
                np.testing.assert_array_equal(taken(given[0], solver._column_order.in_solver), values)

        @pytest.mark.parametrize('solver_name', RESHAPES)
        def test_the_basis_of_a_reshaped_model_starts_a_fresh_one_at_the_optimum(self, solver_name):
            """The statuses are read at the columns and rows of the tables, so another solver takes them as its own."""
            change = masked_sources(generators=['g7', *GENERATORS]) | _flipped(BASE, 'need', 7)
            with sps.build(MASKED, BASE) as model, sps.build(MASKED, BASE | change) as fresh:
                model.solve(solver_name=solver_name)
                answer = model.update(change).solve(solver_name=solver_name, outputs={'basis'})
                orders = (model._solver._column_order, model._solver._row_order)
                assert all(order.in_tables is not None for order in orders), 'the solver numbers both otherwise'
                fresh.solve(solver_name=solver_name, start=answer)
                assert SIMPLEX_ITERATIONS[solver_name](fresh._solver) == 0, 'the answer given is the optimal one'

        @pytest.mark.parametrize('solver_name', RESHAPES)
        def test_what_makes_a_reshaped_model_infeasible_is_named_at_its_coordinates(self, solver_name):
            """The subsystem and the dual ray are read at the rows and columns of the tables, not at the solver's."""
            spec = override(MASKED, [{'variables': {'short': {'bounds': {'upper': 0}}}}])
            enough = BASE | {'need': BASE['need'].with_columns(pl.col('value') / 100)}
            change = masked_sources(generators=['g7', *GENERATORS])
            change['need'] = enough['need'].with_columns(
                pl.when(pl.col('t') == 17).then(500.0).otherwise('value').alias('value')
            )
            options = {'InfUnbdInfo': 1} if solver_name == 'gurobi' else {'presolve': 'off'}
            with sps.build(spec, enough) as model:
                assert model.solve(solver_name=solver_name, solver_options=options).status == 'ok'
                result = model.update(change).solve(solver_name=solver_name, solver_options=options)
                assert model.metrics().solver_instances == 1, 'the solver kept its load'
                assert model._solver._column_order.in_tables is not None, 'its columns are in another order'
                found = model.infeasible_subsystem()
                assert found.constraints['meet']['t'].to_list() == [17], 'the one snapshot nothing can serve'
                assert set(found.upper['p']['t'].to_list()) == {17}, 'the caps of that snapshot'
                ray = result.dual_ray('meet').filter(pl.col('value').abs() > 1e-9)
                assert ray['t'].to_list() == [17], 'the ray weighs that row alone'

        @pytest.mark.parametrize('solver_name', RESHAPES)
        def test_the_lower_bounds_that_make_a_reshaped_model_infeasible_are_named_too(self, solver_name):
            """`g1` would have to run below zero, so the subsystem is its fuel and the floors of its own columns."""
            change = masked_sources(generators=['g7', *GENERATORS])
            less = pl.when(pl.col('g') == 'g1').then(-46.0).otherwise('value').alias('value')
            with sps.build(MASKED, BASE) as model:
                model.solve(solver_name=solver_name)
                model.update(change | {'fuel': change['fuel'].with_columns(less)}).solve(solver_name=solver_name)
                assert model.metrics().solver_instances == 1, 'the solver kept its load'
                found = model.infeasible_subsystem()
                assert found.constraints['burn']['g'].to_list() == ['g1'], 'the one generator short of fuel'
                assert set(found.lower['p']['g'].to_list()) == {'g1'}, 'the floors of that generator'

        def test_a_closed_model_keeps_nothing_of_the_one_its_solver_had(self):
            """An update leaves the build the solver was given until the next solve, and `close` lets go of it."""
            with sps.build(MASKED, BASE) as model:
                model.solve()
                released = weakref.ref(model._built.tables.rows)
                model.update(_flipped(BASE, 'need', 7))
                model.close()
                gc.collect()
                assert released() is None, "the earlier model's rows are still reachable"

        @pytest.mark.parametrize(
            ('patch', 'change'),
            [
                pytest.param(
                    {'objective': {'expression': 'sum(cost * p) + sum(short * short) + sum(20 * unit)'}},
                    _flipped(BASE, 'on', 9),
                    id='a-quadratic-objective',
                ),
                pytest.param({}, {'t': SNAPSHOTS[::-1]}, id='labels-in-another-order'),
                pytest.param({}, masked_sources(list(range(30, 58)), ['g5', 'g6', 'g7']), id='no-row-in-common'),
            ],
        )
        def test_what_cannot_be_reshaped_loads_again(self, patch, change):
            """A quadratic part is not carried over, rows that change places are not moved, and nothing in common leaves nothing to keep."""
            spec = override(MASKED, [patch]) if patch else MASKED
            with sps.build(spec, BASE) as model, sps.build(spec, BASE | change) as fresh:
                model.solve()
                got = model.update(change).solve()
                assert got.objective == pytest.approx(fresh.solve().objective, rel=1e-5), 'a fresh build answers alike'
                assert model.metrics().solver_instances == 2, 'the solver was loaded again'

        def test_a_coefficient_highs_drops_is_warned_of_when_it_comes_with_a_column(self):
            """HiGHS drops a coefficient at or below 1e-12 on an added column as on a load, and says so."""
            tiny = {
                'eff': BASE['eff'].with_columns(
                    pl.when(pl.int_range(pl.len()) == 0).then(1e-13).otherwise('value').alias('value')
                )
            }
            off, on = (
                BASE
                | tiny
                | {
                    'on': BASE['on'].with_columns(
                        pl.when(pl.int_range(pl.len()) == 0).then(v).otherwise('value').alias('value')
                    )
                }
                for v in (0.0, 1.0)
            )
            with sps.build(MASKED, off) as model:
                model.solve()
                with pytest.warns(sps.errors.SpecsolveWarning, match='HiGHS drops 1 constraint coefficient'):
                    model.update({'on': on['on']}).solve()
                assert model.metrics().solver_instances == 1, 'the column was added to the loaded solver'

        def test_an_index_without_an_order_is_its_own(self):
            """Where the solver and the tables number alike there is nothing to rename."""
            indices = np.array([2, 0])
            assert renamed(indices, None) is indices
            assert renamed(indices, np.array([5, 6, 7])).tolist() == [7, 5], 'each index, renamed in place'
