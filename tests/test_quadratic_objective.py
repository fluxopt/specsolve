"""A quadratic objective in what the engine hands a sink: one coefficient a pair, sorted, pushed or reloaded.

The optima both lanes and the LP file reach, and the refusals, are in ``frozen/quadratic_objective.yaml``.
"""

from __future__ import annotations

import polars as pl
import pytest

import specsolve as sps
from specsolve._names import COEFF, COL_L, COL_R
from specsolve.errors import SpecsolveError
from tests.differential import differential
from tests.models import QUADRATIC_COST


def spec(expression: str, **patch) -> dict:
    """``QUADRATIC_COST.spec`` with another objective."""
    return {**QUADRATIC_COST.spec, 'objective': {'sense': 'minimize', 'expression': expression}, **patch}


def quad_of(expression: str, sources=None) -> pl.DataFrame:
    """The quadratic stream as a sink is handed it, left unsorted so the order contract is what a test sees."""
    with sps.build(spec(expression), dict(sources or QUADRATIC_COST.sources)) as model:
        return model._built.tables.quad


class TestTheFormTheEngineHandsOver:
    """One coefficient per unordered pair, summed, sorted, and never a zero."""

    def test_a_pair_is_stored_once_whichever_order_it_was_written(self):
        """``x·y`` and ``y·x`` are one coefficient, since the LP section would carry two rows as the term twice."""
        written = quad_of('sum(p * q, over=g)')
        reversed_ = quad_of('sum(q * p, over=g)')
        assert written.equals(reversed_), 'the order the factors were written in is not part of the model'
        assert (written[COL_L] <= written[COL_R]).all(), 'a pair is ordered by column index'

    def test_the_same_pair_twice_is_summed_rather_than_repeated(self):
        """``p·p + p·p`` is one row of ``2p²``, since a sink scatters by pair and would keep the last write."""
        once = quad_of('sum(p * p, over=g)')
        twice = quad_of('sum(p * p + p * p, over=g)')
        assert twice.height == once.height, 'a repeated pair collapses to one row'
        assert twice[COEFF].to_list() == pytest.approx([2 * c for c in once[COEFF].to_list()])

    def test_the_stream_leaves_sorted_whatever_order_the_terms_were_written_in(self):
        """Naming the higher-numbered variable first must not arrive unsorted, or `structure` reads a moved pattern."""
        backwards = quad_of('sum(q * q, over=g) + sum(p * p, over=g)')
        assert backwards[COL_L].to_list() == [0, 1, 2, 3], (
            'the quadratic stream leaves in (col_l, col_r) order however the expression was written'
        )

    def test_a_zero_quadratic_coefficient_states_nothing_and_is_dropped(self):
        """As in the matrix, absence already says zero, and a stored one costs the solver a Hessian coefficient."""
        zeroed = {**QUADRATIC_COST.sources, 'weight': pl.DataFrame({'g': ['a', 'b'], 'value': [0.0, 3.0]})}
        assert quad_of('sum(p * p * weight, over=g)', zeroed).height == 1

    def test_the_lp_section_doubles_every_coefficient(self, tmp_path):
        """The format divides the section by two and a consistent doubling survives a round trip, so the text is read."""
        path = tmp_path / 'model.lp'
        sps.write(spec('sum(p * p + p * q * weight, over=g)'), QUADRATIC_COST.sources, path)
        section = path.read_text().split('+ [')[1].split('] / 2')[0]
        assert '+2.0 x0 ^ 2' in section, 'a squared column doubles, and is spelled ^ 2 rather than x0 * x0'
        assert '+2.0 x0 * x2' in section, 'so does a cross term — uniformly, unlike the Hessian it is written from'


class TestAbsenceShapeOperatorsAndTheDegreeCeiling:
    """A quadratic term is absent, moved and reloaded by the rules every other term follows."""

    def test_a_quadratic_term_is_absent_where_either_factor_is(self):
        """A `where:` on one factor only makes the presence a conjunction: the term vanishes where ``q`` does."""
        masked = spec('sum(p * p + p * q + q * q, over=g)')
        masked['variables'] = {
            **QUADRATIC_COST.spec['variables'],
            'q': {**QUADRATIC_COST.spec['variables']['q'], 'where': 'weight > 2'},
        }
        with differential(masked, QUADRATIC_COST.sources, lp=True):
            pass

        with sps.build(masked, QUADRATIC_COST.sources) as model:
            pairs = model._built.tables.quad
            assert pairs.filter(pl.col(COL_L) != pl.col(COL_R)).height == 1, (
                "the cross term exists only where 'q' does — one coordinate of two"
            )

    def test_absence_under_a_quadratic_term_reaches_its_siblings(self):
        """Where ``q`` is absent the sum takes neither the product nor the lone ``p`` beside it."""
        masked = spec('sum(p * q + p, over=g)')
        masked['variables'] = {
            **QUADRATIC_COST.spec['variables'],
            'q': {**QUADRATIC_COST.spec['variables']['q'], 'where': 'weight > 2'},
        }
        with sps.build(masked, QUADRATIC_COST.sources) as model:
            objective = model._built.tables.obj
            assert objective.height == 1, (
                "the lone 'p' survives only where 'q' does — a quadratic term is absent wherever "
                'either of its factors is, and that absence reaches the terms summed beside it'
            )

    def test_a_pattern_that_moves_reloads_the_solver_rather_than_pushing(self):
        """Zeroing a weight drops its pair, which is a different Hessian pattern and so a model to load again."""
        tight = {**QUADRATIC_COST.sources, 'need': pl.DataFrame({'value': [24.0]})}
        zeroed = {**tight, 'weight': pl.DataFrame({'g': ['a', 'b'], 'value': [0.0, 3.0]})}
        with sps.build(spec('sum(p * p * weight, over=g)'), tight) as model:
            model.solve()
            model.update(zeroed)
            model.solve()
            assert model.metrics().solver_instances == 2, 'a pair that vanished is a model to load again'


class TestWhatTheSinksDoWithIt:
    """What a solver refuses, and what it is pushed."""

    def test_a_nonconvex_objective_is_refused_at_the_solve_and_still_writes(self, tmp_path):
        """HiGHS finds the curvature at the run; its error code must not reach the caller, and the file still writes."""
        concave = spec('-sum(p * p, over=g)')

        with (
            pytest.raises(SpecsolveError, match='not positive semidefinite'),
            sps.build(concave, QUADRATIC_COST.sources) as model,
        ):
            model.solve()

        path = tmp_path / 'nonconvex.lp'
        sps.write(concave, QUADRATIC_COST.sources, path)
        assert '-2.0 x0 ^ 2' in path.read_text(), 'the writer has no opinion about curvature'

    def test_a_moved_quadratic_coefficient_is_pushed_rather_than_reloaded(self):
        """The pattern is structure and the values are not: the answer moves and the solver is loaded once."""
        heavier = {**QUADRATIC_COST.sources, 'weight': pl.DataFrame({'g': ['a', 'b'], 'value': [4.0, 12.0]})}
        tight = {**QUADRATIC_COST.sources, 'need': pl.DataFrame({'value': [24.0]})}
        tighter = {**heavier, 'need': pl.DataFrame({'value': [24.0]})}

        with sps.build(spec('sum(p * p * weight, over=g)'), tight) as model:
            first = model.solve().objective
            model.update(tighter)
            second = model.solve().objective
            assert second == pytest.approx(4 * first), 'four times the curvature at the same optimum'
            assert model.metrics().solver_instances == 1, (
                'a coefficient that moved must not reload the solver — only the Hessian pattern is '
                'structure, and this one did not move'
            )
            assert model.metrics().solves == 2
