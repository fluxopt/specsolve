"""A quadratic constraint, which the linopy lane cannot build: two encodings and a residual stand in for it.

The optimum done by hand and the refusals are in ``frozen/quadratic_constraint.yaml``.
"""

from __future__ import annotations

from dataclasses import replace

import polars as pl
import pytest

import specsolve as sps
from specsolve._names import COL_L, COL_R
from specsolve.errors import SpecsolveError
from tests.conftest import recomputed_row_values
from tests.models import QUADRATIC_ROW

gurobipy = pytest.importorskip('gurobipy', reason='a quadratic constraint has no other solver sink')

RTOL = 1e-6

#: A spatial branch-and-bound stops on ``MIPGap`` (1e-4 relative by default), so two searches may end on different
#: vertices of one optimal face. Wide enough for that, and two orders inside the ~30% that separates the models here.
SEARCHED = 1e-2


def spec(**patch) -> dict:
    return {**QUADRATIC_ROW.spec, **patch}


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
        varied = spec(
            constraints={**QUADRATIC_ROW.spec['constraints'], 'coupled': {'dims': ['g'], 'expression': expression}}
        )
        with sps.solve(varied, QUADRATIC_ROW.sources, solver_name='gurobi') as direct:
            assert direct.is_ok
            path = tmp_path / 'model.lp'
            sps.write(varied, QUADRATIC_ROW.sources, path)
            assert _read_back(path) == pytest.approx(direct.objective, rel=RTOL), (
                'the written file and the direct handoff are the same model by two routes; a '
                'disagreement is an encoding error in one of them'
            )

    def test_the_activity_is_the_whole_left_hand_side(self):
        """The activity is `xᵀQx + Ax` recomputed: 4 for ``p·q >= 4``, where ``Ax`` alone is 0."""
        with sps.build(*QUADRATIC_ROW.inputs) as model:
            result = model.solve(solver_name='gurobi', outputs={'activity'})
            recomputed = recomputed_row_values(model._built, result)
            indexed = model._built.constraints['coupled']
            reported = result.activity('coupled')['value'].to_numpy()
            assert reported == pytest.approx(recomputed[indexed.start : indexed.start + indexed.height], rel=RTOL)
            assert reported == pytest.approx([4.0, 4.0], rel=RTOL), 'the row binds, and its value is the product'


def _coefficients(expression: str, sources=None) -> pl.DataFrame:
    """The quadratic stream of a model whose row is *expression*."""
    varied = spec(constraints={'coupled': {'dims': ['g'], 'expression': expression}})
    with sps.build(varied, dict(sources or QUADRATIC_ROW.sources)) as model:
        return model._built.tables.qmatrix


class TestWhereTheRowsLandAndWhatThatBuys:
    def test_quadratic_entries_take_the_tail_of_the_label_space(self):
        """Quadratic rows are contiguous at the tail however the file orders them, so every read-back is a slice."""
        first = spec(
            constraints={
                'coupled': {'dims': ['g'], 'expression': 'p * q >= floor'},
                'cap': {'dims': [], 'expression': 'sum(p, over=g) <= 9'},
            }
        )
        with sps.build(first, QUADRATIC_ROW.sources) as model:
            tables = model._built.tables
            assert model._built.constraints['cap'].start == 0, 'the linear entry is built first'
            assert [row for row, _ in tables.quadratic_rows()] == [1, 2], (
                'the quadratic rows are the tail, however the file was written'
            )
            assert tables.linear_row_count == 1

    def test_an_infeasible_model_of_quadratic_rows_alone_reads_back_with_no_dual_ray(self):
        """Gurobi computes no Farkas dual beside a quadratic row, so reading the ray raises rather than giving none."""
        alone = spec(constraints={'coupled': QUADRATIC_ROW.spec['constraints']['coupled']})
        with sps.solve(
            alone, {**QUADRATIC_ROW.sources, 'floor': pl.DataFrame({'value': [200.0]})}, solver_name='gurobi'
        ) as result:
            assert result.termination_condition == 'infeasible', 'p·q tops out at 100 under the bounds of 10'
            with pytest.raises(SpecsolveError, match='ray'):
                result.dual_ray('coupled')

    def test_a_quadratic_row_keeps_its_own_pair_when_a_row_before_it_is_not_built(self):
        """A row with no term closes up the rows of its entry, and every quadratic coefficient moves with its row."""
        sparse = {
            'dimensions': {'g': {'dtype': 'str'}},
            'parameters': {'k': {'dims': ['g'], 'missing': 0}},
            'variables': {'p': {'dims': ['g'], 'bounds': {'lower': 0, 'upper': 10}}},
            'constraints': {'quad': {'dims': ['g'], 'expression': 'k * p * p <= 10'}},
            'objective': {'sense': 'maximize', 'expression': 'sum(p, over=g)'},
        }
        sources = {'g': ['a', 'b', 'c'], 'k': pl.DataFrame({'g': ['b', 'c'], 'value': [1.0, 4.0]})}
        with sps.build(sparse, sources) as model:
            assert model._built.tables.qmatrix.rows() == [(0, 1, 1, 1.0), (1, 2, 2, 4.0)], (
                'row b holds p_b² at 1 and row c holds p_c² at 4, each on its new row'
            )
            assert model.solve(solver_name='gurobi').objective == pytest.approx(10 + 10**0.5 + 2.5**0.5, rel=1e-3), (
                'p_a is free to its bound, and p_b and p_c stop where their own rows bind'
            )

    def test_a_quadratic_row_has_no_price_unless_the_caller_asks(self):
        """``QCPDual`` puts the solve on the convex path, so prices are read only where the caller set it."""
        with sps.solve(*QUADRATIC_ROW.inputs, solver_name='gurobi') as silent:
            with pytest.raises(SpecsolveError, match='QCPDual'):
                silent.dual('coupled')
            assert silent.is_ok, 'and the answer itself is unaffected'

        with sps.solve(*QUADRATIC_ROW.inputs, solver_name='gurobi', solver_options={'QCPDual': 1}) as priced:
            assert priced.dual('coupled')['value'].to_list() == pytest.approx([0.5, 0.5], rel=RTOL), (
                'the price of relaxing p·q >= 4 at p = q = 2'
            )

    def test_a_pair_in_a_row_is_stored_once_whichever_order_it_was_written(self):
        """``q · p`` and ``p · q`` are one coefficient of one row, in the upper triangle, as the LP file writes it."""
        written = _coefficients('p * q >= floor')
        reversed_ = _coefficients('q * p >= floor')
        assert written.equals(reversed_), 'the order the factors were written in is not part of the model'
        assert (written[COL_L] <= written[COL_R]).all(), 'a pair is ordered by column index'

    def test_a_quadratic_row_is_structure_whole_and_a_update_reloads(self):
        """Nothing replaces part of a quadratic row, so any change to one reloads, unlike the pushed objective."""
        weighted = spec(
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

    def test_a_linear_right_hand_side_beside_a_quadratic_row_is_pushed(self):
        """A linear right-hand side beside a quadratic row is pushed, one value per linear row."""
        capped = spec(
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
            assert model.metrics().solver_instances == 1, 'only a linear right-hand side moved, so it is pushed'
            with sps.solve(capped, tight, solver_name='gurobi') as fresh:
                assert pushed.objective == pytest.approx(fresh.objective, rel=SEARCHED), (
                    'a pushed right-hand side answers what a fresh build answers'
                )
            pushed.close()

    def test_the_pair_a_row_holds_is_structure_even_at_the_same_coefficient(self):
        """No data change reaches this, so the tables are edited: a coefficient at another column changes the digest."""
        with sps.build(*QUADRATIC_ROW.inputs) as model:
            tables = model._built.tables
            assert tables.qmatrix.height, 'the model under test carries a quadratic row'
            moved = replace(tables, qmatrix=tables.qmatrix.with_columns(pl.col(COL_R) + 1))
            assert moved.structure != tables.structure, (
                'the same coefficient on a different pair is a different row, and a digest that '
                'missed it would push new numbers onto a solver holding the old constraint'
            )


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

    def test_the_highs_handoff_refuses_one_even_when_reached_directly(self):
        """Constructing `Highs` is past the capability check, and would load the linear rows as another model."""
        from specsolve._sinks.highs import Highs

        with (
            sps.build(*QUADRATIC_ROW.inputs) as model,
            pytest.raises(SpecsolveError, match='no quadratic-constraint concept'),
        ):
            Highs(model._built.tables)
