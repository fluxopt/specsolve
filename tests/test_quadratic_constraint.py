"""A quadratic constraint, which the linopy lane cannot build: two encodings and a residual stand in for it.

The optimum done by hand and the refusals are in ``frozen/quadratic_constraint.yaml``.
"""

from __future__ import annotations

import polars as pl
import pytest

import specsolve as sps
from specsolve.errors import SpecsolveError
from tests.models import QUADRATIC_CONSTRAINT_RTOL, QUADRATIC_ROW, quadratic_constraint_spec

gurobipy = pytest.importorskip('gurobipy', reason='a quadratic constraint has no other solver sink')

#: A spatial branch-and-bound stops on ``MIPGap`` (1e-4 relative by default), so two searches may end on different
#: vertices of one optimal face. Wide enough for that, and two orders inside the ~30% that separates the models here.
SEARCHED = 1e-2


def _read_back(path) -> float:
    """The written LP file, solved by Gurobi's own parser: the second encoding."""
    with gurobipy.Env(params={'OutputFlag': 0}) as env:
        found = gurobipy.read(str(path), env=env)
        try:
            found.optimize()
            assert found.Status == gurobipy.GRB.OPTIMAL, f'the written file solved to status {found.Status}'
            assert found.NumQConstrs, 'the file carried no quadratic constraint at all'
            return float(found.ObjVal)
        finally:
            found.dispose()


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
        varied = quadratic_constraint_spec(
            constraints={**QUADRATIC_ROW.spec['constraints'], 'coupled': {'dims': ['g'], 'expression': expression}}
        )
        with sps.solve(varied, QUADRATIC_ROW.sources, solver_name='gurobi') as direct:
            assert direct.is_ok
            path = tmp_path / 'model.lp'
            sps.write(varied, QUADRATIC_ROW.sources, path)
            assert _read_back(path) == pytest.approx(direct.objective, rel=QUADRATIC_CONSTRAINT_RTOL), (
                'the written file and the direct handoff are the same model by two routes; a '
                'disagreement is an encoding error in one of them'
            )


class TestWhereTheRowsLandAndWhatThatBuys:
    def test_an_infeasible_model_of_quadratic_rows_alone_reads_back_with_no_dual_ray(self):
        """Gurobi computes no Farkas dual beside a quadratic row, so reading the ray raises rather than giving none."""
        alone = quadratic_constraint_spec(constraints={'coupled': QUADRATIC_ROW.spec['constraints']['coupled']})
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
            assert priced.dual('coupled')['value'].to_list() == pytest.approx(
                [0.5, 0.5], rel=QUADRATIC_CONSTRAINT_RTOL
            ), 'the price of relaxing p·q >= 4 at p = q = 2'

    @pytest.mark.parametrize(
        'expression',
        [
            pytest.param('p * p - q * q <= floor', id='constraint-Q-not-PSD'),
            pytest.param('p * p >= q + floor', id='Q-matrix-is-not-positive-semi-definite'),
        ],
    )
    def test_quadratic_prices_on_a_row_that_is_not_convex_are_refused_by_name(self, expression):
        """Gurobi words the refusal two ways, and each reaches the caller as the advice to drop QCPDual (#2425)."""
        spec = quadratic_constraint_spec(
            constraints={'coupled': {'dims': ['g'], 'expression': expression}},
            objective={'sense': 'maximize', 'expression': 'sum(p + q, over=g)'},
        )
        options = {'QCPDual': 1, 'NonConvex': 0}
        with pytest.raises(SpecsolveError, match='Drop QCPDual'):
            sps.solve(spec, QUADRATIC_ROW.sources, solver_name='gurobi', solver_options=options).close()

    def test_any_other_gurobi_refusal_reaches_the_caller_as_gurobi_raised_it(self):
        """A quadratic equality is refused under another code, which the advice to drop QCPDual does not answer (#2425)."""
        spec = quadratic_constraint_spec(constraints={'coupled': {'dims': ['g'], 'expression': 'p * q == floor'}})
        options = {'QCPDual': 1, 'NonConvex': 0}
        with pytest.raises(gurobipy.GurobiError, match='equality'):
            sps.solve(spec, QUADRATIC_ROW.sources, solver_name='gurobi', solver_options=options).close()

    def test_a_quadratic_row_is_structure_whole_and_a_update_reloads(self):
        """Nothing replaces part of a quadratic row, so any change to one reloads, unlike the pushed objective."""
        weighted = quadratic_constraint_spec(
            parameters={'floor': {'dims': []}, 'weight': {'dims': ['g']}},
            constraints={'coupled': {'dims': ['g'], 'expression': 'p * q * weight >= floor'}},
        )
        both = {**QUADRATIC_ROW.sources, 'weight': pl.DataFrame({'g': ['a', 'b'], 'value': [1.0, 1.0]})}
        heavier = {**QUADRATIC_ROW.sources, 'weight': pl.DataFrame({'g': ['a', 'b'], 'value': [2.0, 2.0]})}
        dropped = {**QUADRATIC_ROW.sources, 'weight': pl.DataFrame({'g': ['a', 'b'], 'value': [1.0, 0.0]})}

        for moved in (heavier, dropped, {**both, 'floor': pl.DataFrame({'value': [9.0]})}):
            with sps.build(weighted, both) as model:
                first = model.solve(solver_name='gurobi').objective
                model.update(moved)
                again = model.solve(solver_name='gurobi').objective
                assert model.metrics().solver_instances == 2, 'anything about a quadratic row is a model to load again'
                with sps.solve(weighted, moved, solver_name='gurobi') as fresh:
                    assert again == pytest.approx(fresh.objective, rel=SEARCHED, nan_ok=True), (
                        'an update answers what a fresh build answers — a coefficient or a right-hand '
                        'side left behind would answer the model before it'
                    )
                assert again != pytest.approx(first, rel=SEARCHED), 'and the answer really did move'

    def test_a_linear_rows_constant_beside_a_quadratic_row_is_pushed(self):
        """A linear row's constant beside a quadratic row is pushed, one value per linear row."""
        capped = quadratic_constraint_spec(
            parameters={'floor': {'dims': []}, 'limit': {'dims': []}},
            constraints={
                **QUADRATIC_ROW.spec['constraints'],
                'cap': {'dims': [], 'expression': 'sum(p, over=g) <= limit'},
            },
            objective={'sense': 'maximize', 'expression': 'sum(p + q, over=g)'},
        )
        loose = {**QUADRATIC_ROW.sources, 'limit': pl.DataFrame({'value': [9.0]})}
        tight = {**QUADRATIC_ROW.sources, 'limit': pl.DataFrame({'value': [7.0]})}
        with sps.build(capped, loose) as model:
            model.solve(solver_name='gurobi').close()
            model.update(tight)
            pushed = model.solve(solver_name='gurobi')
            assert model.metrics().solver_instances == 1, "only the linear rows' constants moved, so they are pushed"
            with sps.solve(capped, tight, solver_name='gurobi') as fresh:
                assert pushed.objective == pytest.approx(fresh.objective, rel=SEARCHED), (
                    'a pushed constant answers what a fresh build answers'
                )
            pushed.close()


class TestWhatCannotBuildOne:
    def test_the_linopy_lane_refuses_it_in_the_languages_own_words(self, tmp_path):
        """The linopy lane accepts the model and refuses it before linopy is asked, in words that name the construct."""
        import yaml as pyyaml

        from tests.linopy_lane.loader import OracleCannotBuildError
        from tests.oracle import specsolve_linopy

        path = tmp_path / 'spec.yaml'
        path.write_text(pyyaml.safe_dump(QUADRATIC_ROW.spec))
        with pytest.raises(OracleCannotBuildError, match='linopy lane cannot build'):
            specsolve_linopy.build(path, QUADRATIC_ROW.sources)
