"""What a solve reads back per entry: the activity, the slack, the duals, the reduced costs and the basis.

Each is checked against an oracle: linopy, a finite difference of the optimum, or a vertex worked out by hand.
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

import numpy as np
import polars as pl
import pytest

import specsolve as sps
from specsolve.errors import NoSolutionError, SpecsolveError
from tests.conftest import sweep_shapes
from tests.differential import differential
from tests.models import (
    ACTIVITY_RTOL,
    BASIS_ONLY,
    INFEASIBLE,
    INTEGER_NO_ROWS,
    KNAPSACK,
    MIP,
    QUADRATIC_ROW,
    REDUCED_COST_CASES,
    REDUCED_COST_G,
    REDUCED_COST_ONLY,
    REDUCED_COST_RTOL,
    REDUCED_COST_SOURCES,
    VERTEX,
    Model,
    reduced_cost_objective,
    reduced_cost_spec,
    slack_spec,
)

if TYPE_CHECKING:
    from pathlib import Path

DUAL_RTOL = 1e-9

#: How each solver's own status names an infeasible stop, which the refusal quotes.
INFEASIBLE_AS_THE_SOLVER_SAYS_IT = {'highs': 'Infeasible', 'gurobi': 'INFEASIBLE', 'xpress': 'INFEASIBLE'}

#: One row, "p is at least 2 + b", written each way round, with how raising `b`
#: moves the row's right side against its left: `+1` where it raises
#: `rhs - lhs`, `-1` where it lowers it.
DUAL_ROWS = [
    pytest.param('p >= 2 + b', 1, id='b-on-the-right'),
    pytest.param('2 + b <= p', -1, id='b-on-the-left'),
    pytest.param('-p <= -2 - b', -1, id='negated'),
    pytest.param('p - b >= 2', 1, id='b-moved-to-the-left'),
    pytest.param('p == 2 + b', 1, id='an-equality'),
    pytest.param('2 + b == p', -1, id='an-equality-the-other-way-round'),
]

#: ``x`` is pushed down onto its floor of 1, ``y`` is fixed at 2, the cap of 4
#: is 3 away and the sum's floor of 0 is 3 away.
SLACK_BY_HAND = {'floor': 0.0, 'cap': 3.0, 'fixed': 0.0, 'loose': 3.0}

#: The columns and rows of ``VERTEX`` worked out by hand, its ``loose`` row renamed ``x`` after a variable.
BASIS_COLUMNS = {'x': 'basic', 'y': 'basic', 'z': 'fixed', 'w': 'basic', 'u': 'at_upper'}
BASIS_ROWS = {'cap': 'at_upper', 'floor': 'at_lower', 'fixed': 'fixed', 'x': 'basic'}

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

#: By hand: minimizing, ``b`` is capped and ``c`` marginal at 3; maximizing, ``b`` and ``c`` are capped and ``a`` marginal at 1.
AT_A_TOTAL_OF_9 = {'minimize': [-2.0, -1.0, 0.0], 'maximize': [0.0, 1.0, 2.0]}

INTEGER_RC = reduced_cost_spec('minimize', 'sum(p, over=g) >= total', domain='integer')


def _floor_model(row: str, sense: str) -> dict[str, object]:
    return {
        'dimensions': {'snapshot': {'dtype': 'int', 'ordered': True}},
        'parameters': {'b': {'dims': ['snapshot']}},
        'variables': {'p': {'dims': ['snapshot'], 'bounds': {'lower': 0}}},
        'constraints': {'floor': {'dims': ['snapshot'], 'expression': row}},
        'objective': {'sense': sense, 'expression': 'sum(3 * p)' if sense == 'minimize' else 'sum(-3 * p)'},
    }


class TestWhatEachReaderReads:
    @pytest.mark.parametrize('snapshots', [pytest.param(48, id='every-snapshot'), pytest.param(12, id='trimmed')])
    def test_the_activity_and_the_dual_match_the_linopy_lane(self, dispatch_yaml, dispatch_inputs, snapshots):
        """linopy's half is ``lhs`` at the solution and the row's dual; a row the data leaves out is absent, never 0."""
        data = dict(dispatch_inputs, snapshot=dispatch_inputs['snapshot'][:snapshots])
        data['load'] = dispatch_inputs['load'].iloc[:snapshots]
        with differential(dispatch_yaml, data, outputs=frozenset({'activity'})) as run:
            dual = run.result.dual('power_balance').sort('snapshot')
            assert dual.columns == ['snapshot', 'value'], 'a dual is tidy over the constraint dimensions'
            assert dual['snapshot'].to_list() == list(range(snapshots)), 'one row per snapshot the data has'
            oracle = run.model.constraints['power_balance']
            assert dual['value'].to_numpy() == pytest.approx(np.asarray(oracle.dual), rel=DUAL_RTOL), 'linopy dual'
            assert set(np.round(dual['value'].to_numpy(), 6)) <= set(np.round(data['cost'].to_numpy(), 6)), (
                'with distinct costs and a binding balance, every dual sits on one of the generator costs'
            )
            activity = run.result.activity('power_balance').sort('snapshot')['value'].to_numpy()
            assert activity == pytest.approx(np.asarray(oracle.lhs.solution), rel=ACTIVITY_RTOL), 'lhs at solution'
            assert activity == pytest.approx(data['load'].to_numpy(), rel=ACTIVITY_RTOL), (
                'an == row holds at the solution, so its activity is its constant'
            )

    @pytest.mark.parametrize('sense', ['minimize', 'maximize'])
    @pytest.mark.parametrize(('row', 'moves'), DUAL_ROWS)
    def test_a_dual_is_the_rate_of_the_optimum_in_its_rows_right_side(
        self, solver_name: str, row: str, moves: int, sense: str
    ) -> None:
        """`dual(c)` is the rate in `d` where `lhs <= rhs` reads `lhs <= rhs + d`, for every comparator and sense."""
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

    @pytest.mark.parametrize(('sense', 'balance'), REDUCED_COST_CASES)
    def test_the_reduced_cost_is_what_the_objective_pays_per_unit_of_binding_bound(
        self, solver_name: str, sense: str, balance: str
    ) -> None:
        """Raise a binding bound by a step and the objective moves by the reduced cost; by hand at two totals."""
        step = 1e-3
        model_spec = reduced_cost_spec(sense, balance)
        with sps.solve(model_spec, REDUCED_COST_SOURCES, solver_name=solver_name, outputs=REDUCED_COST_ONLY) as answer:
            base = answer.objective
            primal = answer.primal('p')['value'].to_list()
            reduced = answer.reduced_cost('p')['value'].to_list()
        assert reduced == pytest.approx([-1.0, 0.0, 1.0], abs=REDUCED_COST_RTOL), (
            '`b` is marginal at a price of 2, so `a` at its bound is worth 1 less and `c` 1 more'
        )

        floor, cap = REDUCED_COST_SOURCES['floor']['value'].to_list(), REDUCED_COST_SOURCES['cap']['value'].to_list()
        for i, (x, rc) in enumerate(zip(primal, reduced, strict=True)):
            binding = 'cap' if x == pytest.approx(cap[i]) else 'floor' if x == pytest.approx(floor[i]) else None
            if binding is None:
                continue
            moved = REDUCED_COST_SOURCES[binding].with_columns(
                pl.when(pl.col('g') == REDUCED_COST_G[i]).then(pl.col('value') + step).otherwise('value')
            )
            rate = (
                reduced_cost_objective(model_spec, {**REDUCED_COST_SOURCES, binding: moved}, solver_name) - base
            ) / step
            assert rc == pytest.approx(rate, rel=REDUCED_COST_RTOL, abs=REDUCED_COST_RTOL), (
                f"{REDUCED_COST_G[i]}'s {binding} moves the objective at its reduced cost"
            )

        high = {**REDUCED_COST_SOURCES, 'total': pl.DataFrame({'value': [9.0]})}
        with sps.solve(model_spec, high, solver_name=solver_name, outputs=REDUCED_COST_ONLY) as answer:
            table = answer.reduced_cost('p')
        assert table.columns == ['g', 'value'], 'the primal table shape: the dimensions, then the value'
        assert table['g'].to_list() == REDUCED_COST_G, 'rows come back in label order'
        assert table['value'].to_list() == pytest.approx(AT_A_TOTAL_OF_9[sense], abs=REDUCED_COST_RTOL), (
            'at a total of 9 a second generator meets its cap and the marginal one moves, so every reduced cost moves'
        )

    def test_a_quadratic_row_contributes_its_gradient_weighted_by_its_dual(self) -> None:
        """``p·q >= 4`` holds both columns strictly inside their bounds, so each reduced cost is zero."""
        pytest.importorskip('gurobipy', reason='a quadratic constraint has no other solver sink')
        with sps.solve(
            *QUADRATIC_ROW.inputs, solver_name='gurobi', solver_options={'QCPDual': 1}, outputs=REDUCED_COST_ONLY
        ) as answer:
            for name in ('p', 'q'):
                assert answer.reduced_cost(name)['value'].to_list() == pytest.approx([0.0, 0.0], abs=1e-3), (
                    f'{name} is interior on both generators; 1e-3 is the barrier the QCP stops at'
                )

    @pytest.mark.parametrize(
        ('rows', 'domain', 'expected'),
        [
            pytest.param(
                {'floor': 'x >= 1', 'cap': 'x <= 4', 'fixed': 'y == 2', 'loose': 'x + y >= 0'},
                'continuous',
                SLACK_BY_HAND,
                id='variables-on-the-left',
            ),
            pytest.param(
                {'floor': '1 <= x', 'cap': '4 >= x', 'fixed': '2 == y', 'loose': '0 <= x + y'},
                'continuous',
                SLACK_BY_HAND,
                id='variables-on-the-right',
            ),
            pytest.param(
                {'floor': 'x - 1 >= 0', 'cap': '0 >= x - 4', 'fixed': 'y - 2 == 0', 'loose': '-x <= y'},
                'continuous',
                SLACK_BY_HAND,
                id='constants-moved-across',
            ),
            pytest.param(
                {'floor': 'x >= 1.5', 'cap': 'x <= 4'},
                'integer',
                {'floor': 0.5, 'cap': 2.0},
                id='an-integer-incumbent-x-at-2',
            ),
        ],
    )
    def test_the_slack_is_the_distance_to_binding_however_the_row_is_written(
        self, solver_name: str, rows, domain: str, expected: dict[str, float]
    ) -> None:
        """Like the activity, and unlike a dual, the slack exists at a mixed-integer incumbent too."""
        with sps.solve(slack_spec(rows, domain), {}, solver_name=solver_name, outputs={'slack'}) as answer:
            got = {name: answer.slack(name)['value'].item() for name in rows}
        assert got == pytest.approx(expected, abs=1e-9), 'a binding row reads zero, a loose one how far it is'

    def test_every_sink_reads_the_same_basis_and_an_archive_keeps_both_halves(
        self, solver_name: str, tmp_path: Path
    ) -> None:
        """A constraint may share a variable's name, so the two halves of a basis lie in directories of their own."""
        constraints = {('x' if name == 'loose' else name): row for name, row in VERTEX.spec['constraints'].items()}
        spec = {**VERTEX.spec, 'constraints': constraints}
        with sps.solve(spec, {}, solver_name=solver_name, outputs=BASIS_ONLY, archive=tmp_path / 'case') as answer:
            columns = {name: answer.variable_basis(name)['value'].item() for name in BASIS_COLUMNS}
            rows = {name: answer.constraint_basis(name)['value'].item() for name in BASIS_ROWS}
            dtype = answer.variable_basis('x')['value'].dtype
        assert columns == BASIS_COLUMNS, 'the columns of the vertex worked out by hand'
        assert rows == BASIS_ROWS, 'a binding row reads the side its constant bounds, a loose one basic'
        assert dtype == pl.Enum(['basic', 'at_lower', 'at_upper', 'fixed', 'superbasic']), 'the five words, in order'

        archived = sps.read_archive(tmp_path / 'case')
        assert isinstance(archived, sps.types.Result)
        for answer in (sps.scan_archive(tmp_path / 'case'), archived):
            assert answer.variable_basis('x')['value'].item() == 'basic', 'the variable x is inside its bounds'
            assert answer.constraint_basis('x')['value'].item() == 'basic', 'the constraint x is not binding'
        catalog = pl.read_parquet(tmp_path / 'case' / 'catalog.parquet').filter(pl.col('name') == 'x')
        assert {'answer/variable_basis/x.parquet', 'answer/constraint_basis/x.parquet'} <= set(catalog['path']), (
            'the catalog names each half of the basis at its own path'
        )


class TestWhereThereIsNoneToRead:
    @pytest.mark.parametrize(
        ('reader', 'name'),
        [
            pytest.param('primal', 'p', id='primal'),
            pytest.param('dual', 'meet', id='dual'),
            pytest.param('activity', 'meet', id='activity'),
            pytest.param('reduced_cost', 'p', id='reduced-cost'),
        ],
    )
    def test_a_solve_that_left_no_values_refuses_every_reader_in_the_solvers_wording(
        self, solver_name: str, reader: str, name: str
    ) -> None:
        """HiGHS returns a full-length vector of zeros whatever the status, so handing it back would read as an answer."""
        with sps.solve(*INFEASIBLE.inputs, solver_name, outputs={'activity', 'reduced_cost'}) as result:
            assert (result.status, result.termination_condition) == ('warning', 'infeasible')
            assert not result.is_ok, 'an infeasible stop is not ok'
            assert not result.has_primal, 'and left no values'
            assert result.objective != result.objective, 'nan, not 0.0'
            said = INFEASIBLE_AS_THE_SOLVER_SAYS_IT[solver_name]
            wording = (
                rf"cannot read the {reader.replace('_', ' ')} of '{name}': the solve terminated 'infeasible' \({said}\)"
            )
            with pytest.raises(NoSolutionError, match=wording):
                getattr(result, reader)(name)

    @pytest.mark.parametrize(
        ('reader', 'asked', 'expected'),
        [
            pytest.param(
                'dual',
                'ramp',
                'but 2 begin with it — ramp_down, ramp_up',
                id='a-family-name-where-nearest-match-would-imply-the-sibling-is-absent',
            ),
            pytest.param('dual', 'ramp_dwn', "unknown constraint 'ramp_dwn'. Did you mean 'ramp_down'?", id='a-typo'),
            pytest.param('dual', 'zzz', 'Declared: ramp_down, ramp_up.', id='nothing-like-it'),
            pytest.param('activity', 'zzz', "unknown constraint 'zzz'", id='an-activity'),
            pytest.param('reduced_cost', 'ramp_up', "unknown variable 'ramp_up'. Declared: p.", id='a-reduced-cost'),
        ],
    )
    def test_reading_back_an_unknown_name_says_what_was_built(self, reader, asked, expected):
        """A name that was never built is refused with the names that were, in one line."""
        sources = {'t': [0, 1, 2], 'lim': pl.DataFrame({'t': [0, 1, 2], 'value': [10.0, 10.0, 10.0]})}
        with (
            sps.solve(RAMP_BLOCK, sources, outputs={'activity', 'reduced_cost'}) as sol,
            pytest.raises(KeyError, match=re.escape(expected)),
        ):
            getattr(sol, reader)(asked)

    @pytest.mark.parametrize('model', [MIP, KNAPSACK, INTEGER_NO_ROWS], ids=str)
    def test_a_mixed_integer_model_prices_nothing_and_names_the_variable(self, model: Model, solver_name: str) -> None:
        """A solver refuses the read or hands back a vector, and neither is a price; integrality is decidable (#78)."""
        (variable,) = model.spec['variables']
        refusal = f"mixed-integer model: '{variable}' is not continuous"
        with sps.solve(*model.inputs, solver_name, outputs=REDUCED_COST_ONLY) as result:
            assert result.primal(variable).height > 0, 'the values are there, only the prices are not'
            with pytest.raises(SpecsolveError, match=refusal):
                result.reduced_cost(variable)
            for row in model.spec.get('constraints', {}):
                with pytest.raises(SpecsolveError, match=refusal):
                    result.dual(row)

    def test_an_archived_integer_answer_gives_the_duals_reason_to_every_reader(self, tmp_path: Path) -> None:
        """The reason is archived once, and the reduced costs and the bridges read it back."""
        with sps.solve(INTEGER_RC, REDUCED_COST_SOURCES, outputs=REDUCED_COST_ONLY, archive=tmp_path) as live:
            assert not (tmp_path / 'answer' / 'reduced_cost').exists(), 'nothing to write where there are no duals'
            answers = (live, sps.read_archive(tmp_path))
            for answer in answers:
                with pytest.raises(SpecsolveError, match='mixed-integer'):
                    answer.reduced_cost('p')
            pytest.importorskip(
                'xarray', reason='specsolve does not install xarray, and the floors environment has none'
            )
            for answer in answers:
                with pytest.raises(SpecsolveError, match='mixed-integer'):
                    answer.to_dataset(kind='reduced_cost')

    @pytest.mark.parametrize('swept', sweep_shapes('in-memory', 'archiving', 'archived'))
    def test_an_integer_sweep_gives_the_duals_reason(self, tmp_path: Path, swept) -> None:
        scenarios = {**REDUCED_COST_SOURCES, 'total': pl.DataFrame({'scenario': ['low', 'high'], 'value': [5.0, 9.0]})}
        sweep = swept(tmp_path, INTEGER_RC, scenarios, sps.EachLabel('scenario'), outputs=REDUCED_COST_ONLY)
        with pytest.raises(SpecsolveError, match='mixed-integer'):
            sweep.reduced_cost('p')
