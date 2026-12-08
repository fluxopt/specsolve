"""A quadratic constraint, which the linopy lane cannot build: two encodings and a residual stand in for it, from the inside: these tests patch a function or read a private name.

The optimum done by hand and the refusals are in ``frozen/quadratic_constraint.yaml``.
"""

from __future__ import annotations

from dataclasses import replace

import polars as pl
import pytest
import yaml as pyyaml

import specsolve as sps
from specsolve._names import COL_L, COL_R
from specsolve._sinks.highs import Highs
from specsolve.errors import SpecsolveError
from tests.conftest import recomputed_row_values
from tests.fixtures import raw_of
from tests.models import QUADRATIC_CONSTRAINT_RTOL, QUADRATIC_ROW, quadratic_constraint_spec

gurobipy = pytest.importorskip('gurobipy', reason='a quadratic constraint has no other solver sink')

#: A spatial branch-and-bound stops on ``MIPGap`` (1e-4 relative by default), so two searches may end on different
#: vertices of one optimal face. Wide enough for that, and two orders inside the ~30% that separates the models here.
SEARCHED = 1e-2

#: `weight` scales the product, so a change to it moves the quadratic row itself.
WEIGHTED = quadratic_constraint_spec(
    parameters={'floor': {'dims': []}, 'weight': {'dims': ['g']}},
    constraints={'coupled': {'dims': ['g'], 'expression': 'p * q * weight >= floor'}},
)
#: `limit` caps the linear row beside the quadratic one.
CAPPED = quadratic_constraint_spec(
    parameters={'floor': {'dims': []}, 'limit': {'dims': []}},
    constraints={**QUADRATIC_ROW.spec['constraints'], 'cap': {'dims': [], 'expression': 'sum(p, over=g) <= limit'}},
    objective={'sense': 'maximize', 'expression': 'sum(p + q, over=g)'},
)


def _coupled(expression: str) -> dict:
    return quadratic_constraint_spec(
        constraints={**QUADRATIC_ROW.spec['constraints'], 'coupled': {'dims': ['g'], 'expression': expression}}
    )


def _weights(*values: float) -> dict:
    return {**QUADRATIC_ROW.sources, 'weight': pl.DataFrame({'g': ['a', 'b'], 'value': list(values)})}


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
    @pytest.mark.parametrize('expression', [
        pytest.param('p * q >= floor', id='a-bare-product'),
        pytest.param('p * q + p >= floor', id='a-product-beside-a-linear-term'),
        pytest.param('p * q >= floor - p', id='terms-on-both-sides'),
        pytest.param('2 * p * q >= floor', id='a-coefficient-on-the-product'),
        pytest.param('p * p + q * q <= 40', id='a-convex-region'),
    ])  # fmt: skip
    def test_the_two_encodings_reach_one_optimum(self, expression, tmp_path):
        """``addMQConstr`` and the written text read back share only the tables, so an encoding error is two numbers."""
        with sps.solve(_coupled(expression), QUADRATIC_ROW.sources, solver_name='gurobi') as direct:
            assert direct.is_ok
            sps.write(_coupled(expression), QUADRATIC_ROW.sources, tmp_path / 'model.lp')
            assert _read_back(tmp_path / 'model.lp') == pytest.approx(
                direct.objective, rel=QUADRATIC_CONSTRAINT_RTOL
            ), 'the written file and the direct handoff are the same model by two routes'

    def test_a_solve_reads_back_the_value_of_every_term_a_price_only_where_asked_and_no_ray(self):
        """The activity is `xᵀQx + Ax`, 4 for ``p·q >= 4``; ``QCPDual`` is asked for, and Gurobi has no Farkas dual here."""
        with sps.solve(*QUADRATIC_ROW.inputs, solver_name='gurobi') as silent:
            with pytest.raises(SpecsolveError, match='QCPDual'):
                silent.dual('coupled')
            assert silent.is_ok, 'and the answer itself is unaffected'
        with sps.build(*QUADRATIC_ROW.inputs) as model:
            priced = model.solve(solver_name='gurobi', outputs={'activity'}, solver_options={'QCPDual': 1})
            indexed = model._built.constraints['coupled']
            reported = priced.activity('coupled')['value'].to_numpy()
            recomputed = recomputed_row_values(model._built, priced)[indexed.start : indexed.start + indexed.height]
            assert reported == pytest.approx(recomputed, rel=QUADRATIC_CONSTRAINT_RTOL), 'the value of all its terms'
            assert reported == pytest.approx([4.0, 4.0], rel=QUADRATIC_CONSTRAINT_RTOL), 'the row binds at the product'
            assert priced.dual('coupled')['value'].to_list() == pytest.approx(
                [0.5, 0.5], rel=QUADRATIC_CONSTRAINT_RTOL
            ), 'the price of relaxing p·q >= 4 at p = q = 2'
        alone = quadratic_constraint_spec(constraints={'coupled': QUADRATIC_ROW.spec['constraints']['coupled']})
        floor = {**QUADRATIC_ROW.sources, 'floor': pl.DataFrame({'value': [200.0]})}
        with sps.solve(alone, floor, solver_name='gurobi') as result:
            assert result.termination_condition == 'infeasible', 'p·q tops out at 100 under the bounds of 10'
            with pytest.raises(SpecsolveError, match='ray'):
                result.dual_ray('coupled')


class TestWhereTheRowsLandAndWhatThatBuys:
    def test_a_quadratic_row_is_at_the_tail_stored_once_per_pair_and_part_of_the_structure(self):
        """Quadratic rows are the tail however the file orders them, ``q·p`` is ``p·q``, and a moved pair changes the digest."""
        coupled_first = quadratic_constraint_spec(
            constraints={'coupled': QUADRATIC_ROW.spec['constraints']['coupled'], **QUADRATIC_ROW.spec['constraints']}
        )
        with sps.build(coupled_first, QUADRATIC_ROW.sources) as model:
            tables = model._built.tables
            assert model._built.constraints['cap'].start == 0, 'the linear entry is built first'
            assert [row for row, _ in tables.quadratic_rows()] == [1, 2], 'the quadratic rows are the tail'
            assert tables.linear_row_count == 1
            moved = replace(tables, qmatrix=tables.qmatrix.with_columns(pl.col(COL_R) + 1))
            assert moved.structure != tables.structure, (
                'the same coefficient on a different pair is a different row, and a digest that '
                'missed it would push new numbers onto a solver holding the old constraint'
            )
        pairs = []
        for expression in ('p * q >= floor', 'q * p >= floor'):
            with sps.build(_coupled(expression), QUADRATIC_ROW.sources) as model:
                pairs.append(model._built.tables.qmatrix)
        assert pairs[0].equals(pairs[1]), 'the order the factors were written in is not part of the model'
        assert (pairs[0][COL_L] <= pairs[0][COL_R]).all(), 'a pair is in the upper triangle, as the LP file writes it'

    def test_a_quadratic_row_keeps_its_own_pair_beside_a_row_with_no_term(self):
        """A row the data leaves with no term is built, and every quadratic coefficient stays on its own row."""
        sparse = raw_of("""
        dimensions: {g: {dtype: str}}
        parameters: {k: {dims: [g], missing: 0}}
        variables: {p: {dims: [g], bounds: {lower: 0, upper: 10}}}
        constraints: {quad: {dims: [g], expression: k * p * p <= 10}}
        objective: {sense: maximize, expression: 'sum(p, over=g)'}
        """)
        sources = {'g': ['a', 'b', 'c'], 'k': pl.DataFrame({'g': ['b', 'c'], 'value': [1.0, 4.0]})}
        with sps.build(sparse, sources) as model:
            assert model._built.tables.qmatrix.rows() == [(1, 1, 1, 1.0), (2, 2, 2, 4.0)], (
                'row a holds no pair, row b holds p_b² at 1 and row c holds p_c² at 4'
            )
            assert model.solve(solver_name='gurobi').objective == pytest.approx(10 + 10**0.5 + 2.5**0.5, rel=1e-3), (
                'p_a is free to its bound, and p_b and p_c stop where their own rows bind'
            )

    @pytest.mark.parametrize(
        ('spec', 'first', 'then', 'instances'),
        [
            pytest.param(WEIGHTED, _weights(1.0, 1.0), _weights(2.0, 2.0), 2, id='a-heavier-product-reloads'),
            pytest.param(WEIGHTED, _weights(1.0, 1.0), _weights(1.0, 0.0), 2, id='a-dropped-product-reloads'),
            pytest.param(WEIGHTED, _weights(1.0, 1.0), _weights(1.0, 1.0) | {'floor': 9.0}, 2, id='a-quadratic-rows-constant-reloads'),
            pytest.param(CAPPED, QUADRATIC_ROW.sources | {'limit': 9.0}, QUADRATIC_ROW.sources | {'limit': 7.0}, 1,
                         id='a-linear-rows-constant-beside-it-is-pushed'),
        ],
    )  # fmt: skip
    def test_an_update_answers_what_a_fresh_build_answers(self, spec, first, then, instances):
        """Nothing replaces part of a quadratic row, so any change to one reloads; a linear row's constant is pushed."""
        with sps.build(spec, first) as model:
            before = model.solve(solver_name='gurobi').objective
            model.update(then)
            again = model.solve(solver_name='gurobi').objective
            assert model.metrics().solver_instances == instances, 'a reload is a second solver instance'
        with sps.solve(spec, then, solver_name='gurobi') as fresh:
            assert again == pytest.approx(fresh.objective, rel=SEARCHED, nan_ok=True), (
                'a coefficient or a constant left behind would answer the model before it'
            )
        assert again != pytest.approx(before, rel=SEARCHED), 'and the answer really did move'


class TestWhatCannotBuildOne:
    def test_neither_highs_nor_the_linopy_lane_builds_one(self, tmp_path):
        """`Highs` reached past the capability check would load the linear rows as another model, and linopy has no such row."""
        from tests.linopy_lane.loader import OracleCannotBuildError
        from tests.oracle import specsolve_linopy

        with (
            sps.build(*QUADRATIC_ROW.inputs) as model,
            pytest.raises(SpecsolveError, match='no quadratic-constraint concept'),
        ):
            Highs(model._built.tables)
        path = tmp_path / 'spec.yaml'
        path.write_text(pyyaml.safe_dump(QUADRATIC_ROW.spec))
        with pytest.raises(OracleCannotBuildError, match='linopy lane cannot build'):
            specsolve_linopy.build(path, QUADRATIC_ROW.sources)
