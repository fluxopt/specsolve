"""A quadratic constraint, which the linopy lane cannot build: the optimum done by hand, and who refuses one.

Two encodings and a residual stand in for the second lane.
"""

from __future__ import annotations

import polars as pl
import pytest
from mathspec import override

import specsolve as sps
from specsolve._sinks import SOLVERS
from specsolve.errors import SpecsolveError
from tests.helpers import in_coordinate_order
from tests.models import QUADRATIC_ROW

#: Gurobi is the one sink that takes a quadratic row, so every test but the ones that ask who refuses it skips without.
GUROBI = pytest.mark.skipif(
    not SOLVERS['gurobi'].is_available(), reason='a quadratic constraint has no other solver sink'
)

#: A spatial branch-and-bound stops on ``MIPGap`` (1e-4 relative by default), so two searches may end on different
#: vertices of one optimal face. Wide enough for that, and two orders inside the ~30% that separates the models here.
SEARCHED = 1e-2


def _read_back(path) -> float:
    """The written LP file, solved by Gurobi's own parser: the second encoding."""
    import gurobipy

    with gurobipy.Env(params={'OutputFlag': 0}) as env:
        found = gurobipy.read(str(path), env=env)
        try:
            found.optimize()
            assert found.Status == gurobipy.GRB.OPTIMAL, f'the written file solved to status {found.Status}'
            assert found.NumQConstrs, 'the file carried no quadratic constraint at all'
            return float(found.ObjVal)
        finally:
            found.dispose()


class TestContract:
    class TestTheOptimumDoneByHandAndWhoRefusesIt:
        @GUROBI
        def test_the_optimum_is_the_one_done_by_hand(self):
            """The product is fixed, so the sum is least where the factors are equal; two encodings may share a misreading, arithmetic not."""
            with sps.solve(*QUADRATIC_ROW.inputs, solver_name='gurobi') as result:
                assert result.objective == pytest.approx(8.0, rel=1e-6, abs=1e-9), 'p = q = 2 on each generator'

        @GUROBI
        def test_the_optimum_sits_at_equal_factors(self):
            """The factors are 2 each, to a looser tolerance than the objective, since the search closes a gap and not a point."""
            with sps.solve(*QUADRATIC_ROW.inputs, solver_name='gurobi') as result:
                assert in_coordinate_order(result.primal('p')) == pytest.approx([2.0, 2.0], rel=1e-3, abs=1e-9), (
                    'p is 2 on each generator'
                )
                assert in_coordinate_order(result.primal('q')) == pytest.approx([2.0, 2.0], rel=1e-3, abs=1e-9), (
                    'and so is q'
                )

        def test_highs_refuses_it_before_the_load_and_names_who_takes_it(self):
            """A sink with no quadratic row refuses the model before the load, and names the sink that takes one."""
            with pytest.raises(SpecsolveError, match='no such concept') as refused:
                sps.solve(*QUADRATIC_ROW.inputs).close()
            assert 'gurobi' in str(refused.value)

        def test_a_bare_check_stays_silent_about_all_of_it(self):
            """Whether a model is in the language does not depend on the solver, and this one is."""
            sps.check(QUADRATIC_ROW.spec)


class TestRefusals:
    @GUROBI
    class TestWhereTheRowsLandAndWhatThatBuys:
        def test_asking_for_prices_on_a_nonconvex_row_says_which_option_did_it(self):
            """Convexity is data, so the refusal comes at the solve, and it names the option the caller set rather than a solver error."""
            spec = override(
                QUADRATIC_ROW.spec,
                [{'constraints': {'cap': None, 'coupled': {'dims': ['g'], 'expression': 'p * p + q * q >= floor'}}}],
            )
            with pytest.raises(SpecsolveError, match=r'not convex.*QCPDual'):
                sps.solve(spec, QUADRATIC_ROW.sources, solver_name='gurobi', solver_options={'QCPDual': 1}).close()

        def test_an_infeasible_model_of_quadratic_rows_alone_reads_back_with_no_dual_ray(self):
            """Gurobi computes no Farkas dual beside a quadratic row, so reading the ray raises rather than giving none."""
            alone = override(
                QUADRATIC_ROW.spec,
                [{'constraints': {'cap': None, 'coupled': {'dims': ['g'], 'expression': 'p * q >= floor'}}}],
            )
            with sps.solve(
                alone, {**QUADRATIC_ROW.sources, 'floor': pl.DataFrame({'value': [200.0]})}, solver_name='gurobi'
            ) as result:
                assert result.termination_condition == 'infeasible', 'p·q tops out at 100 under the bounds of 10'
                with pytest.raises(SpecsolveError, match='ray'):
                    result.dual_ray('coupled')

        def test_a_quadratic_row_has_no_price_unless_the_caller_asks(self):
            """``QCPDual`` puts the solve on the convex path, so prices are read only where the caller set it."""
            with sps.solve(*QUADRATIC_ROW.inputs, solver_name='gurobi') as silent:
                with pytest.raises(SpecsolveError, match='QCPDual'):
                    silent.dual('coupled')
                assert silent.is_ok, 'and the answer itself is unaffected'

            with sps.solve(*QUADRATIC_ROW.inputs, solver_name='gurobi', solver_options={'QCPDual': 1}) as priced:
                assert priced.dual('coupled')['value'].to_list() == pytest.approx([0.5, 0.5], rel=1e-6), (
                    'the price of relaxing p·q >= 4 at p = q = 2'
                )

        @pytest.mark.parametrize(
            'expression',
            [
                pytest.param('p * p - q * q <= floor', id='constraint-Q-not-PSD'),
                pytest.param('p * p >= q + floor', id='Q-matrix-is-not-positive-semi-definite'),
            ],
        )
        def test_quadratic_prices_on_a_row_that_is_not_convex_are_refused_by_name(self, expression):
            """Gurobi words the refusal two ways, and each reaches the caller as the advice to drop QCPDual (#2425)."""
            spec = override(
                QUADRATIC_ROW.spec,
                [
                    {
                        'constraints': {'cap': None, 'coupled': {'dims': ['g'], 'expression': expression}},
                        'objective': {'sense': 'maximize', 'expression': 'sum(p + q, over=g)'},
                    }
                ],
            )
            options = {'QCPDual': 1, 'NonConvex': 0}
            with pytest.raises(SpecsolveError, match='Drop QCPDual'):
                sps.solve(spec, QUADRATIC_ROW.sources, solver_name='gurobi', solver_options=options).close()

        def test_any_other_gurobi_refusal_reaches_the_caller_as_gurobi_raised_it(self):
            """A quadratic equality is refused under another code, which the advice to drop QCPDual does not answer (#2425)."""
            import gurobipy

            spec = override(
                QUADRATIC_ROW.spec,
                [{'constraints': {'cap': None, 'coupled': {'dims': ['g'], 'expression': 'p * q == floor'}}}],
            )
            options = {'QCPDual': 1, 'NonConvex': 0}
            with pytest.raises(gurobipy.GurobiError, match='equality'):
                sps.solve(spec, QUADRATIC_ROW.sources, solver_name='gurobi', solver_options=options).close()


class TestEdgeCases:
    @GUROBI
    class TestARowWhosePairsAllCancel:
        @pytest.mark.parametrize(
            ('expression', 'termination'),
            [
                pytest.param('p * q * weight + p >= floor', 'optimal', id='a-linear-term-beside-the-cancelled-pairs'),
                pytest.param('p * q * weight >= floor', 'infeasible', id='nothing-beside-them-so-0-ge-floor'),
            ],
        )
        def test_a_quadratic_row_whose_pairs_all_cancel_reaches_gurobi(self, expression, termination):
            """A row whose every pair is zero is still a row the sink loads, by its linear term, or with nothing beside it as 0 >= floor, which is infeasible rather than a row short."""
            spec = override(
                QUADRATIC_ROW.spec,
                [
                    {
                        'parameters': {'floor': {'dims': []}, 'weight': {'dims': ['g']}},
                        'constraints': {'cap': None, 'coupled': {'dims': ['g'], 'expression': expression}},
                    }
                ],
            )
            sources = QUADRATIC_ROW.sources | {'weight': pl.DataFrame({'g': ['a', 'b'], 'value': [1.0, 0.0]})}
            with sps.solve(spec, sources, solver_name='gurobi') as result:
                assert result.termination_condition == termination

    @GUROBI
    class TestTheReplacementOracle:
        @pytest.mark.parametrize(
            'expression',
            [
                pytest.param('p * q >= floor', id='a-bare-product'),
                pytest.param('p * q + p >= floor', id='a-product-beside-a-linear-term'),
                pytest.param('p * q >= floor - p', id='terms-on-both-sides'),
                pytest.param('2 * p * q >= floor', id='a-coefficient-on-the-product'),
                pytest.param('p * p + q * q <= 40', id='a-convex-region'),
            ],
        )
        def test_the_two_encodings_reach_one_optimum(self, expression, tmp_path):
            """``addMQConstr`` and the written text read back share only the tables, so an encoding error is two numbers."""
            varied = override(QUADRATIC_ROW.spec, [{'constraints': {'coupled': {'expression': expression}}}])
            with sps.solve(varied, QUADRATIC_ROW.sources, solver_name='gurobi') as direct:
                assert direct.is_ok
                path = tmp_path / 'model.lp'
                sps.write(varied, QUADRATIC_ROW.sources, path)
                assert _read_back(path) == pytest.approx(direct.objective, rel=1e-6), (
                    'the written file and the direct handoff are the same model by two routes; a '
                    'disagreement is an encoding error in one of them'
                )

    @GUROBI
    class TestWhereTheRowsLandAndWhatThatBuys:
        @pytest.mark.parametrize('expression', [pytest.param('p * p + q * q >= floor', id='it-solves-by-default')])
        def test_asking_for_prices_on_a_nonconvex_row_says_which_option_did_it(self, expression):
            """A nonconvex region solves by default, since spatial branch-and-bound needs no parameter."""
            spec = override(
                QUADRATIC_ROW.spec,
                [{'constraints': {'cap': None, 'coupled': {'dims': ['g'], 'expression': expression}}}],
            )
            with sps.solve(spec, QUADRATIC_ROW.sources, solver_name='gurobi') as result:
                assert result.objective == pytest.approx(4.0, rel=1e-6, abs=1e-9), 'p = q = 2 on one generator alone'

        def test_a_quadratic_row_is_structure_whole_and_a_update_reloads(self):
            """Nothing replaces part of a quadratic row, so any change to one reloads, unlike the pushed objective."""
            weighted = override(
                QUADRATIC_ROW.spec,
                [
                    {
                        'parameters': {'floor': {'dims': []}, 'weight': {'dims': ['g']}},
                        'constraints': {
                            'cap': None,
                            'coupled': {'dims': ['g'], 'expression': 'p * q * weight >= floor'},
                        },
                    }
                ],
            )
            both = {**QUADRATIC_ROW.sources, 'weight': pl.DataFrame({'g': ['a', 'b'], 'value': [1.0, 1.0]})}
            heavier = {**QUADRATIC_ROW.sources, 'weight': pl.DataFrame({'g': ['a', 'b'], 'value': [2.0, 2.0]})}
            dropped = {**QUADRATIC_ROW.sources, 'weight': pl.DataFrame({'g': ['a', 'b'], 'value': [1.0, 0.0]})}

            for moved in (heavier, dropped, {**both, 'floor': pl.DataFrame({'value': [9.0]})}):
                with sps.build(weighted, both) as model:
                    first = model.solve(solver_name='gurobi').objective
                    model.update(moved)
                    again = model.solve(solver_name='gurobi').objective
                    assert model.metrics().solver_instances == 2, (
                        'anything about a quadratic row is a model to load again'
                    )
                    with sps.solve(weighted, moved, solver_name='gurobi') as fresh:
                        assert again == pytest.approx(fresh.objective, rel=SEARCHED, nan_ok=True), (
                            'an update answers what a fresh build answers — a coefficient or a right-hand '
                            'side left behind would answer the model before it'
                        )
                    assert again != pytest.approx(first, rel=SEARCHED), 'and the answer really did move'

        def test_a_quadratic_rows_constant_updated_on_its_own_reaches_the_solver(self):
            """An update of nothing but a quadratic row's constant loads the model again, with the new one."""
            with sps.build(QUADRATIC_ROW.spec, QUADRATIC_ROW.sources) as model:
                assert model.solve(solver_name='gurobi').objective == pytest.approx(8.0, rel=SEARCHED), (
                    'p = q = 2 on each generator'
                )
                model.update({'floor': pl.DataFrame({'value': [6.25]})})
                assert model.solve(solver_name='gurobi').objective == pytest.approx(10.0, rel=SEARCHED), (
                    'p = q = 2.5 on each generator, where the row before asked for 2'
                )
                assert model.metrics().solver_instances == 2, 'a sink loads a quadratic row whole'

        def test_a_linear_rows_constant_beside_a_quadratic_row_is_pushed(self):
            """A linear row's constant beside a quadratic row is pushed, one value per linear row."""
            capped = override(
                QUADRATIC_ROW.spec,
                [
                    {
                        'parameters': {'limit': {'dims': []}},
                        'constraints': {'cap': {'expression': 'sum(p, over=g) <= limit'}},
                        'objective': {'sense': 'maximize'},
                    }
                ],
            )
            loose = {**QUADRATIC_ROW.sources, 'limit': pl.DataFrame({'value': [9.0]})}
            tight = {**QUADRATIC_ROW.sources, 'limit': pl.DataFrame({'value': [7.0]})}
            with sps.build(capped, loose) as model:
                model.solve(solver_name='gurobi').close()
                model.update(tight)
                pushed = model.solve(solver_name='gurobi')
                assert model.metrics().solver_instances == 1, (
                    "only the linear rows' constants moved, so they are pushed"
                )
                with sps.solve(capped, tight, solver_name='gurobi') as fresh:
                    assert pushed.objective == pytest.approx(fresh.objective, rel=SEARCHED), (
                        'a pushed constant answers what a fresh build answers'
                    )
                pushed.close()
