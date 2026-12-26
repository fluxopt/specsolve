"""A model that gains constraint rows: the loaded solver takes the new rows after its own, and each answer is a fresh build's."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import numpy as np
import polars as pl
import pytest
from polars.testing import assert_frame_equal

import specsolve as sps
from specsolve._names import InternalColumn
from specsolve._sinks import SOLVERS
from tests.helpers import named_spec
from tests.models import SHORT

CUTS = named_spec('update_cuts')
GENERATORS, BRANCHES = ['wind', 'gas'], ['dry', 'wet']

#: Each cut's constant and its slope on each generator, by branch: every cut after the first moves the optimum, and
#: no two of them tie there, so a warm solve and a cold one end on one vertex with one set of prices.
CONST = {'dry': [200.0, 120.0, 80.0, 70.0], 'wet': [150.0, 100.0, 70.0, 66.0]}
SLOPE = {
    'wind': {'dry': [4.0, 1.6, 0.5, 0.2], 'wet': [4.0, 1.7, 0.6, 0.3]},
    'gas': {'dry': [2.0, 1.0, 0.4, 0.1], 'wet': [2.0, 1.2, 0.3, 0.2]},
}

BASE: dict[str, Any] = {
    'generator': GENERATORS,
    'branch': BRANCHES,
    'invest': pl.DataFrame({'generator': GENERATORS, 'value': [3.0, 5.0]}),
    'need': pl.DataFrame({'branch': BRANCHES, 'value': [40.0, 30.0]}),
    'spare': pl.DataFrame({'generator': GENERATORS, 'value': [5.0, 10.0]}),
}

#: What each solver counts of the simplex's work in its last solve.
ITERATIONS = {
    'highs': lambda handle: handle.getInfo().simplex_iteration_count,
    'gurobi': lambda handle: handle.IterCount,
    'xpress': lambda handle: handle.attributes.simplexiter,
}


def _cuts(*labels: int, const: dict[str, list[float]] = CONST, wind: float = 1.0) -> dict[str, Any]:
    """The cut tables at *labels*, each cut's numbers its label's, with every slope on wind scaled by *wind*.

    A cut is labelled with a word, which each build numbers anew.
    """
    slopes = [
        (branch, f'cut {cut}', generator, SLOPE[generator][branch][cut] * (wind if generator == 'wind' else 1.0))
        for branch in BRANCHES
        for cut in labels
        for generator in GENERATORS
    ]
    return {
        'cut': [f'cut {cut}' for cut in labels],
        'cut_const': pl.DataFrame(
            [(branch, f'cut {cut}', const[branch][cut]) for branch in BRANCHES for cut in labels],
            schema=['branch', 'cut', 'value'],
            orient='row',
        ),
        'cut_slope': pl.DataFrame(slopes, schema=['branch', 'cut', 'generator', 'value'], orient='row'),
    }


def _values(name: str, *values: float) -> dict[str, pl.DataFrame]:
    """`BASE`'s table *name* with new numbers at the coordinates it had."""
    return {name: BASE[name].with_columns(pl.Series('value', list(values)))}


def _same_answer(got: Any, fresh: Any, spec: Any, where: str) -> None:
    """*got* answers as *fresh*: the optimum, and by coordinate each value, price, activity and basis status."""
    assert got.objective == pytest.approx(fresh.objective, rel=1e-9), f'{where}: another optimum'
    for name in spec.program.variables:
        assert_frame_equal(got.primal(name), fresh.primal(name), abs_tol=1e-7)
        assert_frame_equal(got.variable_basis(name), fresh.variable_basis(name))
    for name in spec.program.constraints:
        assert_frame_equal(got.dual(name), fresh.dual(name), abs_tol=1e-7)
        assert_frame_equal(got.activity(name), fresh.activity(name), abs_tol=1e-7)
        assert_frame_equal(got.constraint_basis(name), fresh.constraint_basis(name))


def _fresh(spec: Any, data: dict[str, Any], solver_name: str, **options: Any) -> Any:
    return sps.solve(spec, data, solver_name=solver_name, outputs={'activity', 'basis'}, **options)


class TestContract:
    class TestAModelThatGainsRows:
        def test_each_new_cut_goes_onto_the_loaded_solver_and_answers_as_a_fresh_build(self, solver_name):
            """A cut's rows land among the rows of its constraint, and the solver takes them last and is read back in the build's order."""
            with sps.build(CUTS, BASE | _cuts(0)) as model:
                last = model.solve(solver_name=solver_name).objective
                for count in (2, 3, 4):
                    cuts = _cuts(*range(count))
                    got = model.update(cuts).solve(solver_name=solver_name, outputs={'activity', 'basis'})
                    with _fresh(CUTS, BASE | cuts, solver_name) as fresh:
                        _same_answer(got, fresh, CUTS, f'{count} cuts')
                    assert got.objective > last + 1.0, 'each cut moves the optimum, or the rows it added prove nothing'
                    last = got.objective
                assert model.metrics().solver_instances == 1, 'every cut went onto the solver that was loaded'

        @pytest.mark.parametrize('builds', [False, True], ids=['numbers alone', 'with a build'])
        @pytest.mark.parametrize(
            'change',
            [
                pytest.param(_values('spare', 30.0, 20.0), id='a constant of a row after the new ones'),
                pytest.param(_values('need', 90.0, 30.0), id='a constant of a row before the new ones'),
                pytest.param(
                    _cuts(0, 1, 2, const={'dry': [200.0, 120.0, 95.0], 'wet': [150.0, 130.0, 70.0]}),
                    id='constants of the new rows',
                ),
                pytest.param(_cuts(0, 1, 2, wind=0.5), id='coefficients of the new rows'),
            ],
        )
        def test_new_numbers_after_new_rows_reach_the_rows_they_are_for(self, change, builds, solver_name):
            """A number goes to its row's place in the solver, which is not its place in the build once rows were added."""
            grown = _cuts(0, 1, 2)
            change = change | ({'generator': GENERATORS} if builds else {})
            with sps.build(CUTS, BASE | _cuts(0)) as model:
                model.solve(solver_name=solver_name)
                before = model.update(grown).solve(solver_name=solver_name).objective
                got = model.update(change).solve(solver_name=solver_name, outputs={'activity', 'basis'})
                with _fresh(CUTS, BASE | grown | change, solver_name) as fresh:
                    _same_answer(got, fresh, CUTS, 'after the new numbers')
                assert abs(got.objective - before) > 1.0, 'the change moves the optimum, or it proves nothing'
                assert model.metrics().solver_instances == 1, 'the numbers went onto the solver that was loaded'

        def test_two_updates_that_add_rows_before_one_solve_go_onto_the_loaded_solver(self, solver_name):
            """The solver is told its rows as the build it was handed placed them, however many builds came since."""
            with sps.build(CUTS, BASE | _cuts(0)) as model:
                model.solve(solver_name=solver_name)
                model.update(_cuts(0, 1))
                got = model.update(_cuts(0, 1, 2)).solve(solver_name=solver_name, outputs={'activity', 'basis'})
                with _fresh(CUTS, BASE | _cuts(0, 1, 2), solver_name) as fresh:
                    _same_answer(got, fresh, CUTS, 'after two updates')
                assert model.metrics().solver_instances == 1, 'both updates went onto the solver that was loaded'
                assert model._earlier is None, 'the handoff lets go of where the earlier build placed its rows'

        def test_a_basis_given_after_new_rows_starts_the_solve_at_its_end(self, solver_name):
            """A basis comes by coordinate and is laid on the solver's own rows, so the optimal one leaves the simplex no work."""
            with sps.build(CUTS, BASE | _cuts(0)) as model:
                model.solve(solver_name=solver_name)
                model.update(_cuts(0, 1, 2))
                ended = model.solve(solver_name=solver_name, outputs={'basis'})
                model.solve(solver_name=solver_name, start=None)
                cold = ITERATIONS[solver_name](model._solver.handle)
                assert cold > 0, 'the model makes the simplex work, or a start is unobservable'

                again = model.solve(solver_name=solver_name, start=ended)
                assert ITERATIONS[solver_name](model._solver.handle) == 0, 'the optimal basis reached other rows'
                assert again.objective == pytest.approx(ended.objective), 'the optimum the basis ended on'
                assert model.metrics().solver_instances == 1, 'one solver took the rows and each start'

        def test_an_infeasible_model_names_the_rows_it_gained_by_coordinate(self, solver_name):
            """The subsystem and the ray come back by the build's rows: a new cut, and the two rows the solver has before it."""
            spec = named_spec(
                'update_cuts',
                {
                    'variables': {'theta': {'bounds': {'lower': 0, 'upper': 10}}},
                    'constraints': {'reserve': {'expression': 'cap <= spare'}},
                },
            )
            mild = {'dry': [5.0, 5.0], 'wet': [5.0, 100.0]}
            base = BASE | _values('need', 4.0, 3.0)
            options: dict[str, Any] = {'solver_name': solver_name, 'solver_options': SHORT.options[solver_name]}
            with (
                sps.build(spec, base | _cuts(0, const=mild)) as model,
                sps.build(spec, base | _cuts(0, 1, const=mild)) as fresh,
            ):
                assert model.solve(**options).termination_condition == 'optimal'
                got = model.update(_cuts(0, 1, const=mild)).solve(**options)
                want = fresh.solve(**options)
                assert got.termination_condition == want.termination_condition == 'infeasible'
                assert model.metrics().solver_instances == 1, 'the cut went onto the solver that was loaded'

                weights = [
                    answer.dual_ray('optimality_cut').filter(cut='cut 1', branch='wet').item(0, 'value')
                    for answer in (got, want)
                ]
                for name in spec.program.constraints:
                    ray = got.dual_ray(name).with_columns(pl.col('value') * weights[1] / weights[0])
                    assert_frame_equal(ray, want.dual_ray(name), abs_tol=1e-9)
                found, expected = model.infeasible_subsystem(), fresh.infeasible_subsystem()
                assert str(found) == str(expected), 'a fresh build names the same rows and bounds'
                assert found.constraints['optimality_cut'].rows() == [('wet', 'cut 1', 100.0)], (
                    'the cut that cannot hold'
                )

        @pytest.mark.parametrize(
            'patch',
            [
                pytest.param({'variables': {'cap': {'domain': 'integer'}}}, id='whole capacities'),
                pytest.param(
                    {'constraints': {'budget': {'dims': [], 'expression': 'sum(cap, over=generator) <= 150'}}},
                    id='a constraint over no dimension',
                ),
            ],
        )
        def test_a_model_of_another_shape_gains_rows_on_the_loaded_solver(self, patch, solver_name):
            """A cut is taken beside a discrete column, and beside a row that no coordinate tells from another."""
            spec = named_spec('update_cuts', patch)
            with sps.build(spec, BASE | _cuts(0)) as model:
                model.solve(solver_name=solver_name)
                got = model.update(_cuts(0, 1, 2)).solve(solver_name=solver_name)
                with sps.solve(spec, BASE | _cuts(0, 1, 2), solver_name=solver_name) as fresh:
                    assert got.objective == pytest.approx(fresh.objective, rel=1e-9), 'the optimum of a fresh build'
                    assert_frame_equal(got.primal('cap'), fresh.primal('cap'), abs_tol=1e-6)
                assert model.metrics().solver_instances == 1, 'the cuts went onto the solver that was loaded'

        @pytest.mark.parametrize(
            ('before', 'after', 'instances'),
            [
                pytest.param(0.0, 1.0, 1, id='it comes with the cuts'),
                pytest.param(1.0, 0.0, 2, id='it goes as the cuts come'),
            ],
        )
        def test_a_row_over_no_dimension_beside_new_cuts_answers_as_a_fresh_build(
            self, before, after, instances, solver_name
        ):
            """A constraint over no dimension has no coordinate to compare, so its one row is new or gone whole."""
            spec = named_spec(
                'update_cuts',
                {
                    'parameters': {'limited': {'dims': []}},
                    'constraints': {
                        'budget': {'dims': [], 'where': 'limited > 0', 'expression': 'sum(cap, over=generator) <= 150'}
                    },
                },
            )
            with sps.build(spec, BASE | _cuts(0) | {'limited': before}) as model:
                model.solve(solver_name=solver_name)
                data = _cuts(0, 1, 2) | {'limited': after}
                got = model.update(data).solve(solver_name=solver_name, outputs={'activity', 'basis'})
                with _fresh(spec, BASE | data, solver_name) as fresh:
                    _same_answer(got, fresh, spec, 'after the row over no dimension moved')
                assert model.metrics().solver_instances == instances, 'rows are added to a solver and never taken off'

        @pytest.mark.parametrize(
            'change',
            [
                pytest.param({'branch': BRANCHES[::-1]} | _cuts(0, 1, 2), id='the branches in another order'),
                pytest.param(_cuts(1, 2, 3), id='a cut dropped as others are added'),
            ],
        )
        def test_labels_that_move_beside_new_rows_answer_as_a_fresh_build(self, change, solver_name):
            """Which rows are new is a claim the solver checks, and no answer is read by it."""
            with sps.build(CUTS, BASE | _cuts(0, 1)) as model:
                model.solve(solver_name=solver_name)
                got = model.update(change).solve(solver_name=solver_name, outputs={'activity', 'basis'})
                with _fresh(CUTS, BASE | change, solver_name) as fresh:
                    _same_answer(got, fresh, CUTS, 'after the labels moved')


class TestEdgeCases:
    class TestWhenAModelThatGainedRowsIsLoadedAgain:
        @pytest.mark.parametrize(
            ('patch', 'first', 'sent', 'then'),
            [
                pytest.param(
                    {'variables': {'idle': {'dims': ['cut'], 'bounds': {'lower': 0, 'upper': 1}}}},
                    (0,),
                    None,
                    (0, 1),
                    id='a column added with the rows',
                ),
                pytest.param({}, (0,), {'wind': 0.5}, (0, 1), id='coefficients sent by index before'),
            ],
        )
        def test_a_model_the_solver_cannot_grow_to_is_loaded_again(self, patch, first, sent, then, solver_name):
            """Only rows added to the rows as loaded go onto a loaded solver."""
            spec = named_spec('update_cuts', patch)
            with sps.build(spec, BASE | _cuts(*first)) as model:
                model.solve(solver_name=solver_name)
                if sent is not None:
                    model.update({'cut_slope': _cuts(*first, **sent)['cut_slope']}).solve(solver_name=solver_name)
                    assert model.metrics().solver_instances == 1, 'the coefficients went onto the loaded solver'
                got = model.update(_cuts(*then)).solve(solver_name=solver_name)
                with sps.solve(spec, BASE | _cuts(*then), solver_name=solver_name) as fresh:
                    assert got.objective == pytest.approx(fresh.objective, rel=1e-9), 'the optimum of a fresh build'
                    assert_frame_equal(got.primal('cap'), fresh.primal('cap'), abs_tol=1e-7)
                assert model.metrics().solver_instances == 2, 'the solver kept a model it could not grow to'

        def test_other_options_beside_new_rows_load_the_model_again(self, solver_name):
            """Options are recorded at the load, so new rows still go to a solver told the same ones."""
            options = {'highs': {'presolve': 'off'}, 'gurobi': {'Presolve': 0}, 'xpress': {'presolve': 0}}[solver_name]
            with sps.build(CUTS, BASE | _cuts(0)) as model:
                model.solve(solver_name=solver_name)
                got = model.update(_cuts(0, 1)).solve(solver_name=solver_name, solver_options=options)
                with sps.solve(CUTS, BASE | _cuts(0, 1), solver_name=solver_name) as fresh:
                    assert got.objective == pytest.approx(fresh.objective, rel=1e-9), 'the optimum of a fresh build'
                assert model.metrics().solver_instances == 2, 'new rows went to a solver loaded with other options'

        def test_a_model_with_a_quadratic_row_that_gains_rows_is_loaded_again(self):
            """A quadratic row is numbered by its place after the linear ones, which a new linear row would move."""
            pytest.importorskip('gurobipy', reason='only the gurobi sink takes a quadratic constraint')
            spec = named_spec(
                'update_cuts',
                {'constraints': {'curb': {'dims': ['generator'], 'expression': 'cap * cap <= 10000'}}},
            )
            with sps.build(spec, BASE | _cuts(0)) as model:
                model.solve(solver_name='gurobi')
                got = model.update(_cuts(0, 1, 2)).solve(solver_name='gurobi')
                with sps.solve(spec, BASE | _cuts(0, 1, 2), solver_name='gurobi') as fresh:
                    assert got.objective == pytest.approx(fresh.objective, rel=1e-6), 'the optimum of a fresh build'
                assert model.metrics().solver_instances == 2, 'a model with a quadratic row was kept as rows were added'

        def test_a_build_that_adds_no_row_asks_no_solver_to_take_one(self, monkeypatch, solver_name):
            """A build with other rows and no more of them is compared once and loaded, with nothing cut out of it first."""
            asked: list[Any] = []
            monkeypatch.setattr(SOLVERS[solver_name], 'grows', lambda self, *given: asked.append(given))
            with sps.build(CUTS, BASE | _cuts(0, 1)) as model:
                model.solve(solver_name=solver_name)
                model.update(_cuts(1, 2)).solve(solver_name=solver_name)
                model.update(_cuts(2)).solve(solver_name=solver_name)
                assert not asked, 'a solver was asked to take rows from a build that added none'
                assert model.metrics().solver_instances == 2, 'other cuts are new numbers, and fewer cuts a load'

        def test_a_model_closed_before_its_new_rows_are_handed_over_lets_go_of_the_earlier_ones(self):
            """Where the earlier build placed its rows is kept for the next handoff alone."""
            model = sps.build(CUTS, BASE | _cuts(0))
            model.solve()
            model.update(_cuts(0, 1))
            assert model._earlier is not None, 'the build kept where the loaded rows were placed'
            model.close()
            assert model._earlier is None, 'a closed model pins a build it no longer has'

    class TestWhatASolverDoesWithANewRow:
        def test_a_coefficient_moved_in_its_last_bits_beside_new_rows_stays_the_one_highs_has(self):
            """What the solver was not sent is still compared with what it has, so two moves below the tolerance add up to one above it."""
            first, both = 1.0 + 6e-13, 1.0 + 1.2e-12

            def cuts(*labels: int, by: float) -> dict[str, Any]:
                cuts = _cuts(*labels)
                scaled = (
                    pl.when(cut='cut 0', branch='dry', generator='gas').then(pl.col('value') * by).otherwise('value')
                )
                return cuts | {'cut_slope': cuts['cut_slope'].with_columns(value=scaled)}

            def loaded(model: Any) -> float:
                lp = model._solver.handle.getLp()
                return max(value for value in lp.a_matrix_.value_ if 1.9 < abs(value) < 2.1)

            with sps.build(CUTS, BASE | _cuts(0)) as model:
                model.solve()
                model.update(cuts(0, 1, by=first)).solve()
                assert loaded(model) == 2.0, 'a move in the last bits is not sent, as before any row was added'
                model.update(cuts(0, 1, by=both) | {'generator': GENERATORS}).solve()
                assert loaded(model) == 2.0 * both, 'the second move was compared with a number HiGHS never had'
                assert model.metrics().solver_instances == 1, 'each number went onto the solver that was loaded'

        def test_a_new_row_that_raises_part_way_closes_and_drops_the_solver(self, monkeypatch, solver_name):
            """A solver whose new rows stopped part-way holds a model nobody built, so it is closed once and the next solve loads one."""
            member = SOLVERS[solver_name]
            close, closed = member.close, []

            def stop(self, tables, added):
                raise KeyboardInterrupt

            def counted(self):
                closed.append(self)
                close(self)

            with sps.build(CUTS, BASE | _cuts(0)) as model:
                model.solve(solver_name=solver_name)
                with monkeypatch.context() as patched:
                    patched.setattr(member, '_append', stop)
                    patched.setattr(member, 'close', counted)
                    with pytest.raises(KeyboardInterrupt):
                        model.update(_cuts(0, 1)).solve(solver_name=solver_name)
                assert len(closed) == 1, 'the solver the new rows stopped on was closed once'
                got = model.solve(solver_name=solver_name)
                with sps.solve(CUTS, BASE | _cuts(0, 1), solver_name=solver_name) as fresh:
                    assert got.objective == pytest.approx(fresh.objective, rel=1e-9), 'the optimum of a fresh build'
                assert model.metrics().solver_instances == 2, 'the solve after the stop loaded the model'

        def test_highs_passed_the_model_whole_after_new_rows_holds_its_rows_in_the_builds_order(self, monkeypatch):
            """A model passed whole stands in the build's order, so nothing read after it crosses to the order the rows were added in."""
            import highspy

            def cuts(count: int, gas: float) -> dict[str, Any]:
                at = [(branch, f'cut {cut:02}', cut) for branch in BRANCHES for cut in range(count)]
                slopes = [
                    (branch, label, generator, (4.0 if generator == 'wind' else gas) / (cut + 1))
                    for branch, label, cut in at
                    for generator in GENERATORS
                ]
                return {
                    'cut': [f'cut {cut:02}' for cut in range(count)],
                    'cut_const': pl.DataFrame(
                        [(branch, label, 200.0 - 2 * cut - 30 * (branch == 'wet')) for branch, label, cut in at],
                        schema=['branch', 'cut', 'value'],
                        orient='row',
                    ),
                    'cut_slope': pl.DataFrame(slopes, schema=['branch', 'cut', 'generator', 'value'], orient='row'),
                }

            whole, passed = highspy.Highs.passModel, []
            monkeypatch.setattr(
                highspy.Highs, 'passModel', lambda self, *model: passed.append(1) or whole(self, *model)
            )
            flat = {'cut_slope': cuts(60, 0.0)['cut_slope']}
            with sps.build(CUTS, BASE | cuts(59, 2.0)) as model:
                model.solve()
                model.update(cuts(60, 2.0)).solve()
                handle = model._solver.handle
                basis = [handle.getBasis().row_status[row] for row in model._solver._solver_rows.tolist()]
                passed.clear()
                model.update(flat)._handoff('highs', None)
                assert len(passed) == 1, 'the 120 coefficients that left the matrix went as the whole model'
                assert handle.getBasis().row_status == basis, (
                    'each row has the status it had, at its place in the build'
                )
                got = model.solve(outputs={'activity'})
                with sps.solve(CUTS, BASE | cuts(60, 2.0) | flat, outputs={'activity'}) as fresh:
                    assert got.objective == pytest.approx(fresh.objective, rel=1e-9), 'another optimum'
                    for name in CUTS.program.constraints:
                        assert_frame_equal(got.activity(name), fresh.activity(name), abs_tol=1e-7)
                        assert_frame_equal(got.dual(name), fresh.dual(name), abs_tol=1e-7)
                assert model.metrics().solver_instances == 1, 'the solver stayed loaded'

        def test_highs_warns_of_a_coefficient_it_drops_from_a_new_row(self):
            """HiGHS drops a value at or below its cut from a row it is given later as from one it loads."""
            tiny = _cuts(0, 1)
            tiny['cut_slope'] = tiny['cut_slope'].with_columns(
                value=pl.when(cut='cut 1', branch='wet', generator='gas').then(5e-13).otherwise('value')
            )
            with sps.build(CUTS, BASE | _cuts(0)) as model:
                model.solve()
                with pytest.warns(sps.errors.SpecsolveWarning, match=r'drops 1 constraint coefficient.*5e-13.*1e-12'):
                    model.update(tiny).solve()
                assert model.metrics().solver_instances == 1, 'the row went onto the solver that was loaded'

    class TestSomeRowsOfTheTables:
        @pytest.mark.parametrize('chosen', [pytest.param([0, 3, 4, 9], id='some rows'), pytest.param([], id='no row')])
        def test_the_rows_chosen_say_of_each_what_the_whole_tables_say(self, chosen):
            """Rows chosen keep their sense, constant and coefficients, a row the build listed none for among them."""
            with sps.build(CUTS, BASE | _cuts(0, 1, 2)) as model:
                built = model._built.tables
            whole = replace(built, rows=built.rows.filter(pl.col(InternalColumn.ROW) != 3))
            mask = np.isin(np.arange(whole.row_count), chosen)
            rows, starts, columns, values = whole.chosen_rows(mask, np.inf)

            assert len(starts) == len(chosen) + 1, 'one row for each row chosen'
            for name in ('sense', 'constant'):
                assert getattr(rows, name).tolist() == getattr(whole.dense_rows(np.inf), name)[chosen].tolist(), name
            for number, row in enumerate(chosen):
                want, _ = whole.row_chunk(row, row + 1)
                got = pl.DataFrame(
                    {
                        InternalColumn.COL: columns[starts[number] : starts[number + 1]],
                        InternalColumn.COEFFICIENT: values[starts[number] : starts[number + 1]],
                    }
                )
                assert_frame_equal(got, want.select(got.columns), check_dtypes=False)

        @pytest.mark.parametrize(
            'unlisted',
            [pytest.param(-1, id='every row listed'), pytest.param(0, id='a row the build listed none for')],
        )
        def test_the_structure_over_some_rows_is_that_of_a_build_of_them_alone(self, unlisted):
            """Tables without some rows are told from a build that never had them by nothing a solver is loaded with."""
            spec, both = named_spec('update_cuts', {'constraints': {'reserve': {'expression': 'cap <= spare'}}}), []
            for labels in ((0, 1, 2), (0, 1)):
                with sps.build(spec, BASE | _cuts(*labels)) as model:
                    tables, cut = model._built.tables, model._built.constraints['optimality_cut']
                    kept = np.ones(tables.row_count, dtype=np.bool_)
                    kept[cut.start : cut.start + cut.height] = (cut.table.collect()['cut'] != 'cut 2').to_numpy()
                both.append((replace(tables, rows=tables.rows.filter(pl.col(InternalColumn.ROW) != unlisted)), kept))
            (more, kept), (fewer, every) = both

            assert every.all(), 'the smaller build has no row of the cut left out'
            assert more.structure_over(kept) == fewer.structure, 'the rows left are the smaller build, to a solver'
            assert more.structure_over(None) == more.structure != fewer.structure, 'the whole tables are their own'
