"""A quadratic constraint, which the linopy lane cannot build: two encodings and a residual stand in for it, from the inside: these tests patch a function or read a private name."""

from __future__ import annotations

from dataclasses import replace

import polars as pl
import pytest

import specsolve as sps
from specsolve._names import InternalColumn
from specsolve.errors import SpecsolveError
from tests.conftest import recomputed_row_values
from tests.models import QUADRATIC_CONSTRAINT_RTOL, QUADRATIC_ROW, quadratic_constraint_spec

gurobipy = pytest.importorskip('gurobipy', reason='a quadratic constraint has no other solver sink')


class TestTheReplacementOracle:
    def test_the_activity_is_the_value_of_all_its_terms(self):
        """The activity is `xᵀQx + Ax` recomputed: 4 for ``p·q >= 4``, where ``Ax`` alone is 0."""
        with sps.build(*QUADRATIC_ROW.inputs) as model:
            result = model.solve(solver_name='gurobi', outputs={'activity'})
            recomputed = recomputed_row_values(model._built, result)
            indexed = model._built.constraints['coupled']
            reported = result.activity('coupled')['value'].to_numpy()
            assert reported == pytest.approx(
                recomputed[indexed.start : indexed.start + indexed.height], rel=QUADRATIC_CONSTRAINT_RTOL
            )
            assert reported == pytest.approx([4.0, 4.0], rel=QUADRATIC_CONSTRAINT_RTOL), (
                'the row binds, and its value is the product'
            )


def _coefficients(expression: str, sources=None) -> pl.DataFrame:
    """The quadratic stream of a model whose row is *expression*."""
    varied = quadratic_constraint_spec(constraints={'coupled': {'dims': ['g'], 'expression': expression}})
    with sps.build(varied, dict(sources or QUADRATIC_ROW.sources)) as model:
        return model._built.tables.qmatrix


class TestWhereTheRowsLandAndWhatThatBuys:
    def test_quadratic_entries_take_the_tail_of_the_label_space(self):
        """Quadratic rows are contiguous at the tail however the file orders them, so every read-back is a slice."""
        first = quadratic_constraint_spec(
            constraints={
                'coupled': {'dims': ['g'], 'expression': 'p * q >= floor'},
                'cap': {'dims': [], 'expression': 'sum(p, over=g) <= 9'},
            }
        )
        with sps.build(first, QUADRATIC_ROW.sources) as model:
            tables = model._built.tables
            assert model._built.constraints['cap'].start == 0, 'the linear entry is built first'
            assert list(range(tables.linear_row_count, tables.row_count)) == [1, 2], (
                'the quadratic rows are the tail, however the file was written'
            )
            assert tables.linear_row_count == 1

    def test_a_quadratic_row_keeps_its_own_pair_beside_a_row_with_no_term(self):
        """A row the data leaves with no term is built, and every quadratic coefficient stays on its own row."""
        sparse = {
            'dimensions': {'g': {'dtype': 'str'}},
            'parameters': {'k': {'dims': ['g'], 'missing': 0}},
            'variables': {'p': {'dims': ['g'], 'bounds': {'lower': 0, 'upper': 10}}},
            'constraints': {'quad': {'dims': ['g'], 'expression': 'k * p * p <= 10'}},
            'objective': {'sense': 'maximize', 'expression': 'sum(p, over=g)'},
        }
        sources = {'g': ['a', 'b', 'c'], 'k': pl.DataFrame({'g': ['b', 'c'], 'value': [1.0, 4.0]})}
        with sps.build(sparse, sources) as model:
            assert model._built.tables.qmatrix.rows() == [(1, 1, 1, 1.0), (2, 2, 2, 4.0)], (
                'row a holds no pair, row b holds p_b² at 1 and row c holds p_c² at 4'
            )
            assert model.solve(solver_name='gurobi').objective == pytest.approx(10 + 10**0.5 + 2.5**0.5, rel=1e-3), (
                'p_a is free to its bound, and p_b and p_c stop where their own rows bind'
            )

    def test_a_pair_in_a_row_is_stored_once_whichever_order_it_was_written(self):
        """``q · p`` and ``p · q`` are one coefficient of one row, in the upper triangle, as the LP file writes it."""
        written = _coefficients('p * q >= floor')
        reversed_ = _coefficients('q * p >= floor')
        assert written.equals(reversed_), 'the order the factors were written in is not part of the model'
        assert (written[InternalColumn.SMALLER_COL] <= written[InternalColumn.LARGER_COL]).all(), (
            'a pair is ordered by column index'
        )

    def test_the_pair_a_row_holds_is_structure_even_at_the_same_coefficient(self):
        """No data change reaches this, so the tables are edited: a coefficient at another column changes the digest."""
        with sps.build(*QUADRATIC_ROW.inputs) as model:
            tables = model._built.tables
            assert tables.qmatrix.height, 'the model under test carries a quadratic row'
            moved = replace(tables, qmatrix=tables.qmatrix.with_columns(pl.col(InternalColumn.LARGER_COL) + 1))
            assert moved.structure != tables.structure, (
                'the same coefficient on a different pair is a different row, and a digest that '
                'missed it would push new numbers onto a solver holding the old constraint'
            )


class TestWhatCannotBuildOne:
    def test_the_highs_handoff_refuses_one_even_when_reached_directly(self):
        """Constructing `Highs` is past the capability check, and would load the linear rows as another model."""
        from specsolve._sinks.highs import Highs

        with (
            sps.build(*QUADRATIC_ROW.inputs) as model,
            pytest.raises(SpecsolveError, match='no quadratic-constraint concept'),
        ):
            Highs(model._built.tables)
