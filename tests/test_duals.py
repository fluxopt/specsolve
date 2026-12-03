"""Duals: the shadow price read-back, and the two models that have none.

The differential test compares values, not just presence: a sign convention
that disagreed with linopy would be a silently wrong answer. A MILP has no dual
solution and an infeasible solve has no valid one, and zeros for either would
look like an answer.
"""

from __future__ import annotations

import re

import numpy as np
import polars as pl
import pytest

import specsolve as sps
from specsolve.errors import NoSolutionError, SpecsolveError
from tests.differential import differential
from tests.models import COMMITMENT_YAML, INTEGER_NO_ROWS, KNAPSACK, MIP, Model
from tests.oracle import pd  # through the guard: a bare import would beat it

DUAL_RTOL = 1e-9


RAMP_BLOCK = {
    'dimensions': {'t': {'dtype': 'int', 'ordered': True}},
    'parameters': {'lim': {'dims': ['t']}},
    'variables': {'p': {'dims': ['t'], 'bounds': {'lower': 0, 'upper': 100}}},
    'constraints': {
        'ramp_up': {'dims': ['t'], 'expression': "p - shift(p, along=t, offset=1, edge='wrap') <= lim"},
        'ramp_down': {'dims': ['t'], 'expression': "shift(p, along=t, offset=1, edge='wrap') - p <= lim"},
    },
    'objective': {'sense': 'maximize', 'expression': 'sum(p, over=t)'},
}


#: One row, "p is at least 2 + b", written each way round, with how raising `b`
#: moves the row's right side against its left: `+1` where it raises
#: `rhs - lhs`, `-1` where it lowers it.
WRITTEN = [
    pytest.param('p >= 2 + b', 1, id='b-on-the-right'),
    pytest.param('2 + b <= p', -1, id='b-on-the-left'),
    pytest.param('-p <= -2 - b', -1, id='negated'),
    pytest.param('p - b >= 2', 1, id='b-moved-to-the-left'),
    pytest.param('p == 2 + b', 1, id='an-equality'),
    pytest.param('2 + b == p', -1, id='an-equality-the-other-way-round'),
]


def _floor_model(row: str, sense: str) -> dict[str, object]:
    return {
        'dimensions': {'snapshot': {'dtype': 'int', 'ordered': True}},
        'parameters': {'b': {'dims': ['snapshot']}},
        'variables': {'p': {'dims': ['snapshot'], 'bounds': {'lower': 0}}},
        'constraints': {'floor': {'dims': ['snapshot'], 'expression': row}},
        'objective': {'sense': sense, 'expression': 'sum(3 * p)' if sense == 'minimize' else 'sum(-3 * p)'},
    }


class TestWhatADualIs:
    def test_dual_matches_the_linopy_lane(self, dispatch_yaml, dispatch_inputs):
        """The price at each snapshot, both lanes, same sign and same magnitude."""
        data = dispatch_inputs

        with differential(dispatch_yaml, data) as run:
            got = run.result.dual('power_balance')

            assert got.columns == ['snapshot', 'value']
            assert got.height == len(data['snapshot'])

            oracle = run.model.constraints['power_balance'].dual
            expected = pd.Series(np.asarray(oracle), index=np.asarray(oracle.indexes['snapshot']))
            actual = got.sort('snapshot')['value'].to_numpy()

            assert actual == pytest.approx(expected.sort_index().to_numpy(), rel=DUAL_RTOL)

            assert set(np.round(actual, 6)) <= set(np.round(data['cost'].to_numpy(), 6)), (
                'a price is what the marginal unit costs: with distinct costs and a binding balance, '
                'every dual sits on one of the generator costs'
            )

    def test_dual_respects_the_where_condition(self, dispatch_yaml, dispatch_inputs):
        """Duals are a label join, so a row a condition leaves out is absent — never a zero."""
        data = dispatch_inputs
        trimmed = dict(data, snapshot=data['snapshot'][:12], load=data['load'].iloc[:12])

        with differential(dispatch_yaml, trimmed) as run:
            got = run.result.dual('power_balance')
            assert got.height == 12
            assert sorted(got['snapshot'].to_list()) == list(range(12))

    @pytest.mark.parametrize('sense', ['minimize', 'maximize'])
    @pytest.mark.parametrize(('row', 'moves'), WRITTEN)
    def test_a_dual_is_the_rate_of_the_optimum_in_its_rows_right_side(
        self, solver_name: str, row: str, moves: int, sense: str
    ) -> None:
        """The sign mathspec defines `dual(c)` with: read `lhs <= rhs` as `lhs <= rhs + d`, and the dual is the rate in `d`.

        The same for every comparator and under either sense, so which side a
        term is written on decides the sign. A finite difference in `b` is that
        rate times how `b` moves the right side, and the row binds, so the
        difference is exact.
        """
        step = 1e-3

        def solved(b: float) -> tuple[float, float]:
            sources = {'snapshot': pl.DataFrame({'snapshot': [0]}), 'b': pl.DataFrame({'snapshot': [0], 'value': [b]})}
            with sps.solve(_floor_model(row, sense), sources, solver_name) as answer:
                return answer.objective, answer.dual('floor')['value'].item()

        objective, dual = solved(1.0)
        rate = (solved(1.0 + step)[0] - objective) / step
        assert dual == pytest.approx(moves * rate, abs=1e-6), (
            f'{row} under {sense}: the dual is {dual}, and the optimum moves {rate} per unit of b'
        )


class TestWhereThereIsNoneToRead:
    def test_milp_refuses_duals_and_names_the_variable(self, commitment_inputs):
        """Integrality is decidable from the program, so the message says which.

        A deliberate divergence from the linopy lane (#78): linopy returns zeros for
        the duals of this model, a plausible number with no signal attached.
        """
        data = commitment_inputs

        with differential(COMMITMENT_YAML, data) as run:
            with pytest.raises(SpecsolveError) as excinfo:
                run.result.dual('balance')

            message = str(excinfo.value)
            assert 'mixed-integer' in message
            assert "'u'" in message, 'the refusal should name the non-continuous variable'
            assert len(run.result.primal('u')) > 0, 'the primal is still perfectly readable — only duals are undefined'

    def test_infeasible_solve_refuses_duals(self, dispatch_yaml, dispatch_inputs):
        """No values at all is the *other* refusal: `NoSolutionError`, the one `primal` shares."""
        data = dispatch_inputs
        data = dict(data, load=pd.Series(1e6, index=data['snapshot']))  # more than every generator together

        with sps.solve(dispatch_yaml, data) as result:
            assert not result.has_primal
            assert result.termination_condition == 'infeasible'

            with pytest.raises(NoSolutionError, match='cannot read the dual'):
                result.dual('power_balance')
            with pytest.raises(NoSolutionError):  # the same refusal, same class, for the primal
                result.primal('p')

    @pytest.mark.parametrize(
        ('asked', 'expected'),
        [
            pytest.param(
                'ramp',
                'but 2 begin with it — ramp_down, ramp_up',
                id='a-family-name-where-nearest-match-would-imply-the-sibling-is-absent',
            ),
            pytest.param('ramp_dwn', "unknown constraint 'ramp_dwn'. Did you mean 'ramp_down'?", id='a-typo'),
            pytest.param('zzz', 'Declared: ramp_down, ramp_up.', id='nothing-like-it'),
        ],
    )
    def test_reading_back_an_unknown_name_says_what_was_built(self, asked, expected):
        """A name that was never built is refused with the names that were.

        One name can expand into several (a `piecewise:` block, a rule split into
        ``x`` and ``x_initial``), so a caller can ask for one that was never built.
        The message is one line: a ``KeyError`` prints the repr of its argument,
        so a newline would reach the reader as a literal ``\\n``.
        """
        import polars as pl

        sources = {'t': [0, 1, 2], 'lim': pl.DataFrame({'t': [0, 1, 2], 'value': [10.0, 10.0, 10.0]})}
        with sps.solve(RAMP_BLOCK, sources) as sol, pytest.raises(KeyError, match=re.escape(expected)):
            sol.dual(asked)

    @pytest.mark.parametrize('model', [MIP, KNAPSACK, INTEGER_NO_ROWS], ids=str)
    def test_a_mixed_integer_model_prices_nothing(self, model: Model, solver_name: str) -> None:
        """A solver refuses the read or hands back a vector, and neither is a price.

        Gurobi hands back an empty dual vector for a model with no rows, which was
        read as prices: the objective's coefficients.
        """
        (variable,) = model.spec['variables']
        with sps.solve(*model.inputs, solver_name, outputs={'reduced_cost'}) as result:
            assert result.has_primal, 'the values are there, only the prices are not'
            with pytest.raises(SpecsolveError, match='mixed-integer model'):
                result.reduced_cost(variable)
            for row in model.spec.get('constraints', {}):
                with pytest.raises(SpecsolveError, match='mixed-integer model'):
                    result.dual(row)
