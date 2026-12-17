"""What a solve and a model read back: per-entry values, an evaluated expression, a built row, an infeasible subsystem."""

from __future__ import annotations

import datetime
import re
from typing import TYPE_CHECKING, Any

import polars as pl
import pytest

import specsolve as sps
from specsolve._sinks import SOLVERS
from specsolve.errors import LanguageError, NoSolutionError, SpecsolveError
from tests.conftest import (
    DISPATCH_SPEC,
    EXPRESSION_READER_SPEC,
    expanded,
    expression_reader_sources,
    override,
    sweep_shapes,
)
from tests.models import (
    BASIS_ONLY,
    INFEASIBLE,
    INFEASIBLE_SUBSYSTEM_SHORT,
    INFEASIBLE_SUBSYSTEM_SOURCES,
    INTEGER_NO_ROWS,
    KNAPSACK,
    MIP,
    QUADRATIC_ROW,
    REDUCED_COST_CASES,
    REDUCED_COST_G,
    REDUCED_COST_ONLY,
    REDUCED_COST_RTOL,
    REDUCED_COST_SOURCES,
    ROW_READER_COMMITMENT,
    ROW_READER_COMMITMENT_DATA,
    SHORT,
    SOS_DATA,
    VERTEX,
    Model,
    reduced_cost_spec,
    slack_spec,
    sos_spec,
)

if TYPE_CHECKING:
    from pathlib import Path

    from specsolve.types import ConstraintRow, Output

#: How each solver's own status names an infeasible stop, which the refusal quotes.
INFEASIBLE_AS_THE_SOLVER_SAYS_IT = {'highs': 'Infeasible', 'gurobi': 'INFEASIBLE', 'xpress': 'INFEASIBLE'}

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

INTEGER_RC = reduced_cost_spec('minimize', 'sum(p, over=g) >= total', domain='integer')

SLACK: frozenset[Output] = frozenset({'slack'})


#: A row beside the set, so a solver has a row to hand back a dual for.
SOS_ROW = {'constraints': {'total': {'dims': [], 'expression': 'sum(take) <= 100'}}}


@pytest.fixture(params=['gurobi', 'xpress'])
def set_solver(request: pytest.FixtureRequest) -> str:
    """Each solver that keeps a set as a set, where it is installed."""
    if not SOLVERS[request.param].is_available():
        pytest.skip(f'{request.param} is not installed here')
    return request.param


#: Two scenarios. At a total of 5 ``b`` is marginal at a price of 2; at 9 ``b``
#: is capped and ``c`` is marginal at 3, so every generator's reduced cost moves.
SCENARIOS = {**REDUCED_COST_SOURCES, 'total': pl.DataFrame({'scenario': ['low', 'high'], 'value': [5.0, 9.0]})}
BY_HAND = {'low': [-1.0, 0.0, 1.0], 'high': [-2.0, -1.0, 0.0]}
AXIS = sps.EachLabel('scenario')
SHAPES = sweep_shapes('in-memory', 'archiving', 'archived')


# --- evaluate ---


#: The module's model with a flag on the snapshot that peaks, which no entry reads.
PEAKED = {
    **EXPRESSION_READER_SPEC,
    'parameters': {
        **EXPRESSION_READER_SPEC['parameters'],
        'peak': {'dims': ['snapshot'], 'dtype': 'bool', 'missing': False},
    },
}


@pytest.fixture(scope='module')
def archive(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return tmp_path_factory.mktemp('expression_reader') / 'case'


@pytest.fixture(scope='module')
def result(archive: Path) -> sps.types.Result:
    """One solve for the whole module, archived, so every read also proves the readers outlive the solve."""
    data = expression_reader_sources() | {'peak': pl.DataFrame({'snapshot': [0, 1, 2], 'value': [False, True, False]})}
    return sps.solve(PEAKED, data, archive=archive)


EVALUATE_SPEC = {
    'dimensions': {
        'snapshot': {'dtype': 'int', 'ordered': True},
        'generator': {'dtype': 'str'},
        'node': {'dtype': 'str'},
    },
    'parameters': {
        'dispatch': {'dims': ['snapshot', 'generator']},
        'cost': {'dims': ['generator']},
    },
    'relations': {'bus': {'key': 'generator', 'values': 'node'}},
    'expressions': {
        'cost_by_gen': 'dispatch * cost',
        'total_cost': 'sum(dispatch * cost)',
        'served': 'sum(dispatch, over=generator)',
        'by_node': 'sum(dispatch, over=generator, by=bus[node])',
    },
}

EVALUATE_GENERATORS = ['wind', 'gas']


def evaluate_sources() -> dict[str, object]:
    return {
        'snapshot': [0, 1, 2],
        'generator': EVALUATE_GENERATORS,
        'node': ['n1', 'n2'],
        'cost': pl.DataFrame({'generator': EVALUATE_GENERATORS, 'value': [1.0, 50.0]}),
        'dispatch': pl.DataFrame(
            {
                'snapshot': [0, 0, 1, 1, 2, 2],
                'generator': EVALUATE_GENERATORS * 3,
                'value': [10.0, 2.0, 20.0, 3.0, 5.0, 7.0],
            }
        ),
        'bus': pl.DataFrame({'generator': EVALUATE_GENERATORS, 'node': ['n1', 'n2']}),
    }


def evaluate_on_the_spec(expression: str | dict) -> pl.DataFrame:
    return sps.evaluate(EVALUATE_SPEC, evaluate_sources(), expression)


# --- a built row ---


ROW_DATA = {
    'generator': pl.DataFrame({'generator': ['wind', 'gas']}),
    'p_max': pl.DataFrame({'generator': ['wind', 'gas'], 'value': [40.0, 200.0]}),
    'cost': pl.DataFrame({'generator': ['wind', 'gas'], 'value': [1.0, 50.0]}),
    'snapshot': pl.DataFrame({'snapshot': [0, 1, 2, 3]}),
    'load': pl.DataFrame({'snapshot': [0, 1, 2, 3], 'value': [80.0, 60.0, 100.0, 45.0]}),
}

_HOUR = datetime.datetime(2026, 1, 1, 1)

#: A coefficient and a constant that ``%g``'s six significant digits cannot tell apart from their neighbours.
PRECISE: dict[str, Any] = {
    'dimensions': {'t': {'dtype': 'int', 'ordered': True}, 'g': {'dtype': 'str'}},
    'parameters': {'cost': {'dims': ['g']}, 'load': {'dims': ['t']}},
    'variables': {'p': {'dims': ['t', 'g'], 'bounds': {'lower': 0}}},
    'constraints': {'balance': {'dims': ['t'], 'expression': 'sum(p * cost, over=g) >= load'}},
    'objective': {'sense': 'minimize', 'expression': 'sum(p)'},
}

PRECISE_DATA = {
    't': [0],
    'g': ['a', 'b'],
    'cost': pl.DataFrame({'g': ['a', 'b'], 'value': [1.0000001, 12345678.0]}),
    'load': pl.DataFrame({'t': [0], 'value': [12345678.9]}),
}


def _terms(row: ConstraintRow) -> list[tuple[str, str, float]]:
    return list(row.terms.iter_rows())


# --- the infeasible subsystem ---


#: ``2 * sum(u) == 3`` has a real solution and no integer one.
ODD = {
    'dimensions': {'tech': {'dtype': 'str'}},
    'variables': {'u': {'dims': ['tech'], 'domain': 'integer', 'bounds': {'lower': 0, 'upper': 10}}},
    'constraints': {
        'odd': {'dims': [], 'expression': 'sum(2 * u, over=tech) == 3'},
        'spare': {'dims': ['tech'], 'expression': 'u <= 9'},
    },
    'objective': {'sense': 'minimize', 'expression': 'sum(u)'},
}

#: ``p``, at 5 or more, kept under ``q``, at 1 or less: a row and a bound on each side.
BOTH_SIDES = {
    'variables': {
        'p': {'dims': [], 'bounds': {'lower': 5, 'upper': 10}},
        'q': {'dims': [], 'bounds': {'lower': 0, 'upper': 1}},
    },
    'constraints': {'under': {'dims': [], 'expression': 'p - q <= 0'}},
    'objective': {'sense': 'minimize', 'expression': 'p + q'},
}


class TestContract:
    class TestWhatEachReaderReads:
        @pytest.mark.parametrize('sense', ['minimize', 'maximize'])
        @pytest.mark.parametrize(
            ('row', 'moves'),
            [
                pytest.param('p >= 2 + b', 1, id='b-on-the-right'),
                pytest.param('2 + b <= p', -1, id='b-on-the-left'),
                pytest.param('-p <= -2 - b', -1, id='negated'),
                pytest.param('p - b >= 2', 1, id='b-moved-to-the-left'),
                pytest.param('p == 2 + b', 1, id='an-equality'),
                pytest.param('2 + b == p', -1, id='an-equality-the-other-way-round'),
            ],
        )
        def test_a_dual_is_the_rate_of_the_optimum_in_its_rows_right_side(
            self, solver_name: str, row: str, moves: int, sense: str
        ) -> None:
            """`dual(c)` is the rate in `d` where `lhs <= rhs` reads `lhs <= rhs + d`, for every comparator and sense.

            ``moves`` is how raising `b` moves the row's right side against its left: `+1` where it raises `rhs - lhs`.
            """
            model = {
                'dimensions': {'snapshot': {'dtype': 'int', 'ordered': True}},
                'parameters': {'b': {'dims': ['snapshot']}},
                'variables': {'p': {'dims': ['snapshot'], 'bounds': {'lower': 0}}},
                'constraints': {'floor': {'dims': ['snapshot'], 'expression': row}},
                'objective': {'sense': sense, 'expression': 'sum(3 * p)' if sense == 'minimize' else 'sum(-3 * p)'},
            }

            def solved(b: float) -> tuple[float, float]:
                sources = {
                    'snapshot': pl.DataFrame({'snapshot': [0]}),
                    'b': pl.DataFrame({'snapshot': [0], 'value': [b]}),
                }
                with sps.solve(model, sources, solver_name=solver_name) as answer:
                    return answer.objective, answer.dual('floor')['value'].item()

            objective, dual = solved(1.0)
            rate = (solved(1.001)[0] - objective) / 0.001
            assert dual == pytest.approx(moves * rate, abs=1e-6), f'{row} under {sense}: the optimum moves at the dual'

        @pytest.mark.parametrize(('sense', 'balance'), REDUCED_COST_CASES)
        def test_the_reduced_cost_is_what_the_objective_pays_per_unit_of_binding_bound(
            self, solver_name: str, sense: str, balance: str
        ) -> None:
            """By hand: ``b`` is marginal at a price of 2, so ``a`` at its bound is worth 1 less and ``c`` 1 more."""
            with sps.solve(
                reduced_cost_spec(sense, balance),
                REDUCED_COST_SOURCES,
                solver_name=solver_name,
                outputs=REDUCED_COST_ONLY,
            ) as answer:
                table = answer.reduced_cost('p')
            assert table.columns == ['g', 'value'], 'the primal table shape: the dimensions, then the value'
            assert table['g'].to_list() == REDUCED_COST_G, 'rows come back in label order'
            assert table['value'].to_list() == pytest.approx([-1.0, 0.0, 1.0], abs=REDUCED_COST_RTOL), (
                'however the balance is written, `b` is marginal at a price of 2'
            )

        @pytest.mark.parametrize(('sense', 'balance'), REDUCED_COST_CASES)
        def test_a_binding_bound_moved_a_step_moves_the_objective_by_its_reduced_cost(
            self, solver_name: str, sense: str, balance: str
        ) -> None:
            """Raise each generator's binding bound by a step, and the objective rises by the reduced cost times it."""
            step = 1e-3
            model_spec = reduced_cost_spec(sense, balance)

            def objective(sources: dict) -> float:
                with sps.solve(model_spec, sources, solver_name=solver_name, outputs=REDUCED_COST_ONLY) as answer:
                    return answer.objective

            with sps.solve(
                model_spec, REDUCED_COST_SOURCES, solver_name=solver_name, outputs=REDUCED_COST_ONLY
            ) as answer:
                base = answer.objective
                primal = answer.primal('p')['value'].to_list()
                reduced = answer.reduced_cost('p')['value'].to_list()
            floor, cap = (
                REDUCED_COST_SOURCES['floor']['value'].to_list(),
                REDUCED_COST_SOURCES['cap']['value'].to_list(),
            )
            for i, (x, rc) in enumerate(zip(primal, reduced, strict=True)):
                binding = 'cap' if x == pytest.approx(cap[i]) else 'floor' if x == pytest.approx(floor[i]) else None
                if binding is None:
                    assert rc == pytest.approx(0.0, abs=REDUCED_COST_RTOL), (
                        f'{REDUCED_COST_G[i]} is between its bounds, so no bound prices it'
                    )
                    continue
                moved = REDUCED_COST_SOURCES[binding].with_columns(
                    pl.when(pl.col('g') == REDUCED_COST_G[i]).then(pl.col('value') + step).otherwise('value')
                )
                rate = (objective({**REDUCED_COST_SOURCES, binding: moved}) - base) / step
                assert rc == pytest.approx(rate, rel=REDUCED_COST_RTOL, abs=REDUCED_COST_RTOL), (
                    f"{REDUCED_COST_G[i]}'s {binding} moves the objective at its reduced cost"
                )

        @pytest.mark.parametrize(
            ('rows', 'domain', 'expected'),
            [
                pytest.param(
                    {'floor': 'x >= 1', 'cap': 'x <= 4', 'fixed': 'y == 2', 'loose': 'x + y >= 0'},
                    'continuous',
                    {'floor': 0.0, 'cap': 3.0, 'fixed': 0.0, 'loose': 3.0},
                    id='variables-on-the-left',
                ),
                pytest.param(
                    {'floor': '1 <= x', 'cap': '4 >= x', 'fixed': '2 == y', 'loose': '0 <= x + y'},
                    'continuous',
                    {'floor': 0.0, 'cap': 3.0, 'fixed': 0.0, 'loose': 3.0},
                    id='variables-on-the-right',
                ),
                pytest.param(
                    {'floor': 'x - 1 >= 0', 'cap': '0 >= x - 4', 'fixed': 'y - 2 == 0', 'loose': '-x <= y'},
                    'continuous',
                    {'floor': 0.0, 'cap': 3.0, 'fixed': 0.0, 'loose': 3.0},
                    id='constants-moved-across',
                ),
                pytest.param(
                    {'floor': 'x >= 1.5', 'cap': 'x <= 4'}, 'integer', {'floor': 0.5, 'cap': 2.0}, id='integer'
                ),
            ],
        )
        def test_the_slack_is_the_distance_to_binding_however_the_row_is_written(
            self, solver_name: str, rows: dict[str, str], domain: str, expected: dict[str, float]
        ) -> None:
            """Unlike a dual, the slack exists at a mixed-integer incumbent too."""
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
                assert {name: answer.variable_basis(name)['value'].item() for name in BASIS_COLUMNS} == BASIS_COLUMNS
                assert {name: answer.constraint_basis(name)['value'].item() for name in BASIS_ROWS} == BASIS_ROWS
                assert answer.variable_basis('x')['value'].dtype == pl.Enum(
                    ['basic', 'at_lower', 'at_upper', 'fixed', 'superbasic']
                ), 'the five words, in order'
            archived = sps.read_archive(tmp_path / 'case')
            assert (archived.variable_basis('x').item(0, 'value'), archived.constraint_basis('x').item(0, 'value')) == (
                'basic',
                'basic',
            ), 'the variable x and the constraint x each read back their own half'

        def test_an_integer_answer_has_a_slack(self) -> None:
            """Like the activity, and unlike a dual, the slack exists at any incumbent."""
            rows = {'floor': 'x >= 1.5', 'cap': 'x <= 4'}
            with sps.solve(slack_spec(rows, domain='integer'), {}, outputs=SLACK) as answer:
                assert answer.primal('x')['value'].item() == pytest.approx(2.0), 'the first integer above the floor'
                assert answer.slack('floor')['value'].item() == pytest.approx(0.5), 'half a unit above a floor of 1.5'
                assert answer.slack('cap')['value'].item() == pytest.approx(2.0), 'two below a cap of 4'

    class TestWhereThereIsNoneToRead:
        def test_a_set_written_out_is_integrality_and_the_dual_message_names_it(self) -> None:
            """Written out, a set is binaries the file never declared, and the ordinary message names them."""
            result = sps.solve(expanded(sos_spec(1)), SOS_DATA)
            with pytest.raises(SpecsolveError, match="mixed-integer model: 'pick_seg'"):
                result.dual('pick_pick')

        @pytest.mark.parametrize('rows', [pytest.param({}, id='no-rows'), pytest.param(SOS_ROW, id='one-row')])
        def test_a_set_kept_as_a_set_has_no_duals_and_the_message_names_it(self, set_solver: str, rows: dict) -> None:
            """A solver that branches on the set prices nothing, though Gurobi hands back a dual vector."""
            with (
                sps.solve(sos_spec(2) | rows, SOS_DATA, solver_name=set_solver, outputs={'reduced_cost'}) as result,
                pytest.raises(SpecsolveError, match="mixed-integer model: 'pick' is a special-ordered set"),
            ):
                result.reduced_cost('take')

        def test_a_model_kept_as_sets_ends_on_no_basis(self, set_solver: str) -> None:
            """Xpress counted only integer columns as mixed-integer and read its trivial basis off a set as the answer's."""
            with (
                sps.solve(sos_spec(2) | SOS_ROW, SOS_DATA, solver_name=set_solver, outputs={'basis'}) as result,
                pytest.raises(SpecsolveError, match='ended on no basis'),
            ):
                result.variable_basis('take')

        def test_a_solve_that_left_no_values_refuses_every_reader_in_the_solvers_wording(
            self, solver_name: str
        ) -> None:
            """HiGHS returns a full-length vector of zeros whatever the status, so handing it back would read as an answer."""
            with sps.solve(*INFEASIBLE.inputs, solver_name=solver_name, outputs={'activity', 'reduced_cost'}) as result:
                assert (result.status, result.termination_condition) == ('warning', 'infeasible'), (
                    "an infeasible stop is a warning, in the solver's wording"
                )
                assert not result.is_ok, 'an infeasible stop is not ok'
                assert not result.has_primal, 'and left no values'
                assert result.objective != result.objective, 'nan, not 0.0'
                said = INFEASIBLE_AS_THE_SOLVER_SAYS_IT[solver_name]
                for reader, name in [('primal', 'p'), ('dual', 'meet'), ('activity', 'meet'), ('reduced_cost', 'p')]:
                    wording = (
                        f"the {reader.replace('_', ' ')} of '{name}': the solve terminated 'infeasible' \\({said}\\)"
                    )
                    with pytest.raises(NoSolutionError, match=wording):
                        getattr(result, reader)(name)

        @pytest.mark.parametrize(
            ('reader', 'asked', 'expected'),
            [
                pytest.param('dual', 'ramp', 'but 2 begin with it — ramp_down, ramp_up', id='a-family-name'),
                pytest.param(
                    'dual', 'ramp_dwn', "unknown constraint 'ramp_dwn'. Did you mean 'ramp_down'?", id='a-typo'
                ),
                pytest.param('dual', 'zzz', 'Declared: ramp_down, ramp_up.', id='nothing-like-it'),
                pytest.param(
                    'reduced_cost', 'ramp_up', "unknown variable 'ramp_up'. Declared: p.", id='a-reduced-cost'
                ),
                pytest.param('primal', 'nope', "unknown variable 'nope'", id='a-primal'),
                pytest.param('activity', 'zzz', "unknown constraint 'zzz'", id='an-activity'),
            ],
        )
        def test_reading_back_an_unknown_name_says_what_was_built(self, reader: str, asked: str, expected: str) -> None:
            """One type for every unknown name, as a sweep raises, and its message printed as written (#2388)."""
            sources = {'t': [0, 1, 2], 'lim': pl.DataFrame({'t': [0, 1, 2], 'value': [10.0, 10.0, 10.0]})}
            with (
                sps.solve(RAMP_BLOCK, sources, outputs={'reduced_cost', 'activity'}) as sol,
                pytest.raises(SpecsolveError, match=re.escape(expected)) as raised,
            ):
                getattr(sol, reader)(asked)
            assert not isinstance(raised.value, KeyError), 'not a KeyError, whose str quotes the message'
            assert str(raised.value).startswith('unknown '), 'the message as written, unquoted'

        def test_an_integer_answer_gives_the_duals_reason_archived_and_swept(self, tmp_path: Path) -> None:
            """Integrality is decidable, so the reason is archived once and every read names the variable (#78)."""
            scenarios = {
                **REDUCED_COST_SOURCES,
                'total': pl.DataFrame({'scenario': ['low', 'high'], 'value': [5.0, 9.0]}),
            }
            sweep = sps.solve_over(INTEGER_RC, scenarios, sps.EachLabel('scenario'), outputs=REDUCED_COST_ONLY)
            with pytest.raises(SpecsolveError, match='mixed-integer'):
                sweep.reduced_cost('p')
            with sps.solve(
                INTEGER_RC, REDUCED_COST_SOURCES, outputs=REDUCED_COST_ONLY, archive=tmp_path / 'one'
            ) as live:
                assert live.primal('p').height > 0, 'the values are there, only the prices are not'
                with pytest.raises(SpecsolveError, match="mixed-integer model: 'p' is not continuous"):
                    live.reduced_cost('p')
            assert not (tmp_path / 'one' / 'answer' / 'reduced_cost').exists(), 'nothing to write without duals'
            archived = sps.read_archive(tmp_path / 'one')
            with pytest.raises(SpecsolveError, match='mixed-integer'):
                archived.reduced_cost('p')
            pytest.importorskip('xarray', reason='specsolve does not install xarray')
            with pytest.raises(SpecsolveError, match='mixed-integer'):
                archived.to_dataset(kind='reduced_cost')

        @pytest.mark.parametrize('model', [MIP, KNAPSACK, INTEGER_NO_ROWS], ids=str)
        def test_a_mixed_integer_model_prices_nothing(self, model: Model, solver_name: str) -> None:
            """A solver refuses the read or hands back a vector, and neither is a price."""
            (variable,) = model.spec['variables']
            with sps.solve(*model.inputs, solver_name=solver_name, outputs={'reduced_cost'}) as result:
                assert result.has_primal, 'the values are there, only the prices are not'
                with pytest.raises(SpecsolveError, match='mixed-integer model'):
                    result.reduced_cost(variable)
                for row in model.spec.get('constraints', {}):
                    with pytest.raises(SpecsolveError, match='mixed-integer model'):
                        result.dual(row)

    class TestTheReducedCostsOfASweep:
        @pytest.mark.parametrize('swept', SHAPES)
        def test_a_sweep_reads_each_slices_reduced_costs(self, tmp_path: Path, swept) -> None:
            sweep = swept(
                tmp_path,
                reduced_cost_spec('minimize', 'sum(p, over=g) >= total'),
                SCENARIOS,
                AXIS,
                outputs=REDUCED_COST_ONLY,
            )
            for (scenario,), table in sweep.reduced_cost('p').partition_by('scenario', as_dict=True).items():
                assert table['value'].to_list() == pytest.approx(BY_HAND[scenario], abs=REDUCED_COST_RTOL), (
                    f'slice {scenario!r} is priced at its own marginal generator'
                )

        @pytest.mark.parametrize('swept', SHAPES)
        def test_an_integer_sweep_gives_the_duals_reason(self, tmp_path: Path, swept) -> None:
            sweep = swept(
                tmp_path,
                reduced_cost_spec('minimize', 'sum(p, over=g) >= total', domain='integer'),
                SCENARIOS,
                AXIS,
                outputs=REDUCED_COST_ONLY,
            )
            with pytest.raises(SpecsolveError, match='mixed-integer'):
                sweep.reduced_cost('p')

    class TestWhatEvaluateReads:
        def test_a_name_or_an_expression_reads_its_value_at_the_solution(
            self, result: sps.types.Result, archive: Path
        ) -> None:
            """A declared name reads its value, `cases:` reads where no string can say, and evaluate archives neither."""
            declared = result.evaluate('total_gen')
            assert declared.columns == ['snapshot', 'value'], 'the dimensions sorted by name, then the value'
            assert dict(zip(declared['snapshot'], declared['value'], strict=True)) == pytest.approx(
                {0: 50.0, 1: 120.0, 2: 80.0}
            ), 'balance pins total_gen to load'

            cases = result.evaluate(
                {'dims': ['snapshot'], 'cases': {'busy': {'when': 'peak', 'expression': 'total_gen'}}, 'otherwise': 0}
            )
            assert dict(zip(cases['snapshot'], cases['value'], strict=True)) == pytest.approx(
                {0: 0.0, 1: 120.0, 2: 0.0}
            ), '`cases:` holds only where peak does, which no single string can say, and otherwise supplies the rest'

            written = {p.stem for p in (archive / 'answer' / 'expression').glob('*.parquet')}
            assert written == set(EXPRESSION_READER_SPEC['expressions']), 'an archive holds only the declared names'

        def test_a_name_the_model_does_not_declare_is_refused_rather_than_read_as_a_gap(
            self, result: sps.types.Result
        ) -> None:
            """A read reaches the solved model's own entries and no further, so a new parameter is named as missing."""
            with pytest.raises(LanguageError, match='co2_rate'):
                result.evaluate('sum(p * co2_rate, over=generator)')

        def test_an_unknown_name_is_refused_as_a_name_the_model_does_not_declare(self, result):
            with pytest.raises(LanguageError, match='nope'):
                result.evaluate('nope')

        def test_an_entry_of_degree_two_reads_the_primal_squared(self, result):
            """The language holds an entry the math never reads to no degree, and by a read every variable is a number."""
            primal = result.primal('p')
            want = (
                primal.with_columns(pl.col('value') ** 2)
                .group_by('snapshot')
                .agg(pl.col('value').sum())
                .sort('snapshot')
            )
            got = result.evaluate('squared')
            assert got['snapshot'].to_list() == want['snapshot'].to_list(), 'one row per snapshot, in label order'
            assert got['value'].to_list() == pytest.approx(want['value'].to_list()), (
                'p * p at the solution is each primal squared, summed over generators'
            )

        def test_a_declared_name_and_the_body_it_stands_for_read_one_value(self, result):
            """`evaluate` substitutes a declared name where it stands, so the name and its body are one expression."""
            declared = result.evaluate('total_gen')
            written = result.evaluate('sum(p, over=generator)')
            assert declared.equals(result.evaluate('total_gen')), (
                'a declared name is served by the reader that holds it'
            )
            assert written.equals(declared), (
                "the body reads what the name reads, the name being the body's own spelling"
            )

        def test_an_expression_the_file_never_declared_reads_what_the_primal_implies(self, result):
            external = (
                result.primal('p')
                .join(expression_reader_sources()['cost'].rename({'value': 'cost'}), on='generator')
                .group_by('snapshot')
                .agg((pl.col('value') * pl.col('cost') * 2).sum().alias('value'))
                .sort('snapshot')
            )
            table = result.evaluate('sum(p * cost * 2, over=generator)')
            assert table.columns == ['snapshot', 'value'], (
                'an evaluated table is (dimensions…, value), like a declared one'
            )
            assert table.sort('snapshot').equals(external), (
                'an expression nothing declared is evaluated at the same primal a declared one is'
            )

        def test_a_mapping_is_the_other_form_the_language_writes_an_expression_in(self, result):
            """A bare string and a mapping are `ExpressionBlock`'s two written forms, so `evaluate` takes both."""
            assert result.evaluate({'expression': 'sum(p, over=generator)'}).equals(result.evaluate('total_gen'))

    class TestOffAnArchive:
        @pytest.mark.parametrize(
            'expression',
            [
                pytest.param('sum(p * p_max, over=generator)', id='over-a-parameter'),
                pytest.param('dual(balance) * total_gen', id='a-dual-times-an-expression'),
            ],
        )
        def test_evaluate_off_an_archive_reads_the_archived_solution(
            self, result: sps.types.Result, expression_reader_archived: Path, expression: str, tmp_path: Path
        ) -> None:
            """Read whole, or scanned with its tables left on disk, an archive rebuilds the model at the archived primal."""
            live = result.evaluate(expression)
            keys = live.columns[:-1]
            for opened in (
                sps.read_archive(expression_reader_archived),
                sps.scan_archive(expression_reader_archived, into=tmp_path / 'unpacked'),
            ):
                assert opened.evaluate(expression).sort(keys).equals(live.sort(keys)), (
                    'the archived primal reads as live'
                )

        @pytest.mark.parametrize(
            'expression',
            [
                pytest.param('sum(p * p_max, over=generator)', id='over-a-parameter'),
                pytest.param('sum(p * p, over=generator)', id='nonlinear'),
                pytest.param('dual(balance)', id='a-dual'),
                pytest.param('dual(balance) * total_gen', id='a-dual-times-an-expression'),
            ],
        )
        def test_evaluate_off_an_archive_read_whole_reads_the_archived_solution(
            self, result, expression_reader_archived, expression
        ):
            """A quantity the file never named reads off an archive read whole, at the values the solve left."""
            read_back = sps.read_archive(expression_reader_archived).evaluate(expression)
            live = result.evaluate(expression)
            keys = live.columns[:-1]
            assert read_back.sort(keys).equals(live.sort(keys)), (
                'an archived evaluate rebuilds the model and reads the archived primal, so it matches the live answer'
            )

    class TestWhatAnExpressionReads:
        def test_a_grouped_sum_relabels_through_a_relation(self):
            table = evaluate_on_the_spec('by_node').sort('snapshot', 'node')
            assert table.columns == ['node', 'snapshot', 'value'], (
                'sum(over=generator, by=bus[node]) replaces generator with the node it maps to, '
                'and the dimensions sort by name'
            )
            got = {(s, n): v for n, s, v in table.iter_rows()}
            assert got == pytest.approx(
                {(0, 'n1'): 10.0, (0, 'n2'): 2.0, (1, 'n1'): 20.0, (1, 'n2'): 3.0, (2, 'n1'): 5.0, (2, 'n2'): 7.0}
            ), 'each generator sits alone on its node, so the grouped value is its own dispatch'

    class TestWhatARowSays:
        def test_a_row_is_its_terms_its_comparison_and_its_constant_on_the_current_build(self) -> None:
            """A model too wrong to solve is the one whose rows need reading, so no solve is required, and none survives a close."""
            with sps.build(DISPATCH_SPEC, ROW_DATA) as model:
                assert model.metrics().solves == 0, 'nothing has been solved, and the row still reads'
                row = model.row('balance', snapshot=2)
                assert model.row('balance', snapshot=0).constant == 80.0
                moved = {**ROW_DATA, 'load': pl.DataFrame({'snapshot': [0, 1, 2, 3], 'value': [7.0, 7.0, 7.0, 7.0]})}
                assert model.update(moved).row('balance', snapshot=0).constant == 7.0, 'read off the current build'
            assert _terms(row) == [('p', 'generator=wind, snapshot=2', 1.0), ('p', 'generator=gas, snapshot=2', 1.0)], (
                'a term per generator'
            )
            assert (row.sense, row.constant) == ('==', 100.0), 'the constant is the bound value, not the parameter name'
            with pytest.raises(SpecsolveError, match="no built model to read 'balance' out of"):
                model.row('balance', snapshot=0)

        def test_a_row_spanning_two_entries_names_both_with_the_coefficient_the_data_produced(self) -> None:
            """``p <= p_max * u``: the row holds the coefficient the data produced; a variable left absent leaves a shorter row."""
            with sps.build(ROW_READER_COMMITMENT, ROW_READER_COMMITMENT_DATA) as model:
                by_name = model.row('commit', g='gas', t=1)
                row = model.row('commit', t=1, g='gas')
                wind = model.row('commit', t=0, g='wind').terms
            assert _terms(row) == [('p', 'g=gas, t=1', 1.0), ('u', 'g=gas, t=1', -200.0)], 'p - p_max*u <= 0'
            assert (row.sense, row.constant) == ('<=', 0.0), 'the bound row reads p - p_max*u <= 0'
            assert dict(zip(wind['variable'], wind['coefficient'], strict=True))['u'] == -40.0, "wind's own bound"
            assert repr(row) == str(row) == 'commit[g=gas, t=1]: +1 p[g=gas, t=1] -200 u[g=gas, t=1] <= 0', 'one line'
            assert str(by_name) == str(row), 'one row, one spelling, whatever order its coordinate was given in'
            assert list(row.coordinate) == ['g', 't'], "the dimensions sorted by name, not the call's order"

            spec = override(ROW_READER_COMMITMENT, **{'variables.p.where': 'p_max > 100'})
            with sps.build(spec, ROW_READER_COMMITMENT_DATA) as model:
                row = model.row('balance', t=0)
            assert _terms(row) == [('p', 'g=gas, t=0', 1.0)], 'wind is absent from p, so the balance row lost its term'

    class TestWhatARowReadRefuses:
        @pytest.mark.parametrize(
            ('name', 'coordinate', 'refused', 'says'),
            [
                pytest.param(
                    'commit', {'t': 0, 'g': 'wind'}, SpecsolveError, 'built no row', id='a-row-a-where-removed'
                ),
                pytest.param('commit', {'t': 0}, SpecsolveError, 'declared over', id='a-partial-coordinate'),
                pytest.param('nope', {'t': 0, 'g': 'wind'}, SpecsolveError, 'balance', id='an-unknown-constraint'),
                pytest.param(
                    'commit',
                    {'t': '0', 'g': 'wind'},
                    SpecsolveError,
                    'Int64, and .* not one of its labels',
                    id='a-string',
                ),
                pytest.param(
                    'commit', {'t': 0, 'g': 1}, SpecsolveError, 'Enum.* not one of its labels', id='an-integer'
                ),
                pytest.param(
                    'commit', {'t': 0, 'g': 'nope'}, SpecsolveError, 'Enum.* not one of its labels', id='a-stranger'
                ),
            ],
        )
        def test_a_row_that_is_not_one_row_is_refused_in_our_own_words(
            self, name: str, coordinate: dict[str, object], refused: type[Exception], says: str
        ) -> None:
            """A legal coordinate with no row, a partial one, an unknown name (#2388) and a label the dimension cannot hold, told in our words."""
            spec = override(ROW_READER_COMMITMENT, **{'constraints.commit.where': 'p_max > 100'})
            with sps.build(spec, ROW_READER_COMMITMENT_DATA) as model, pytest.raises(refused, match=says):
                model.row(name, **coordinate)

    class TestWhatTheSubsystemNames:
        def test_the_subsystem_is_the_row_and_the_bounds_that_conflict_in_the_last_solve(
            self, solver_name: str
        ) -> None:
            """Snapshot 1 asks 200 of two technologies capped at 100 and 50; new numbers move the conflict with them.

            Every table is its dimensions and ``value``: a sense is one per constraint, and a side is which table (#2376).
            """
            with sps.build(INFEASIBLE_SUBSYSTEM_SHORT, INFEASIBLE_SUBSYSTEM_SOURCES) as model:
                assert model.solve(solver_name=solver_name).termination_condition == 'infeasible'
                found = model.infeasible_subsystem()
                model.update({'demand': pl.DataFrame({'snapshot': [0, 1], 'value': [200.0, 60.0]})})
                model.solve(solver_name=solver_name)
                assert model.metrics().solver_instances == 1, 'only numbers moved, so the solver kept the model'
                moved = model.infeasible_subsystem()

            assert list(found.constraints) == ['balance'], (
                'ramp and its 1000 are slack, so only the balance row conflicts'
            )
            assert found.constraints['balance'].to_dicts() == [{'snapshot': 1, 'value': 200.0}], (
                'snapshot 0 asks 60, which either technology delivers, so it is not in the subsystem'
            )
            assert found.senses == {'balance': '=='}, 'one sense per constraint'
            assert not found.lower, 'no lower bound: the shortfall is on the upper side'
            assert list(found.upper) == ['p'], 'p is the only variable'
            assert found.upper['p'].to_dicts() == [
                {'snapshot': 1, 'tech': 'gas', 'value': 100.0},
                {'snapshot': 1, 'tech': 'wind', 'value': 50.0},
            ], 'both caps at snapshot 1, in label order'
            tables = [*found.constraints.values(), *found.lower.values(), *found.upper.values()]
            assert all(table.columns[-1] == 'value' for table in tables), 'value is the last column of every table'
            assert all(not column.startswith('specsolve_') for table in tables for column in table.columns), (
                'no reserved column reaches a caller'
            )
            assert str(found).splitlines() == [
                'balance[snapshot=1] == 200',
                'p[snapshot=1, tech=gas] <= 100 (upper bound)',
                'p[snapshot=1, tech=wind] <= 50 (upper bound)',
            ], 'one line per member, constraints first, then lower bounds, then upper bounds, each at its coordinate'
            assert moved.constraints['balance'].to_dicts() == [{'snapshot': 0, 'value': 200.0}], (
                'the shortfall moved to 0'
            )

        def test_a_discrete_model_names_the_row_where_the_solver_finds_one(self, solver_name: str) -> None:
            """Integrality is what makes ``odd`` fail, and no sink reports it: the row is the whole report."""
            with sps.build(ODD, {'tech': pl.DataFrame({'tech': ['gas', 'wind']})}) as model:
                assert model.solve(solver_name=solver_name).termination_condition == 'infeasible'
                try:
                    found = model.infeasible_subsystem()
                except SpecsolveError as refused:
                    assert solver_name == 'highs', f'{solver_name} searches with integrality, so it finds the row'
                    assert 'gurobi' in str(refused), 'the refusal names a sink that does find one'
                    return
            assert list(found.constraints) == ['odd'], 'spare is slack'
            assert found.constraints['odd'].to_dicts() == [{'value': 3.0}], 'a scalar row, no dims'
            assert found.senses == {'odd': '=='}, 'its sense stands beside it, once'


class TestRefusals:
    class TestWhereThereIsNoneToRead:
        @pytest.mark.parametrize('archived', [pytest.param(False, id='live'), pytest.param(True, id='archived')])
        def test_an_integer_answer_bridged_to_xarray_gives_the_duals_reason(
            self, tmp_path: Path, archived: bool
        ) -> None:
            """A bridge reads every name the output holds, and a mixed-integer answer holds none."""
            pytest.importorskip(
                'xarray', reason='specsolve does not install xarray, and the floors environment has none'
            )
            integer = reduced_cost_spec('minimize', 'sum(p, over=g) >= total', domain='integer')
            with sps.solve(
                integer, REDUCED_COST_SOURCES, outputs=REDUCED_COST_ONLY, archive=tmp_path / 'case'
            ) as answer:
                read = sps.read_archive(tmp_path / 'case') if archived else answer
                with pytest.raises(SpecsolveError, match='mixed-integer'):
                    read.to_dataset(kind='reduced_cost')

    class TestWhatEvaluateReads:
        def test_a_dual_on_a_solve_that_left_none_is_refused_by_name(self):
            """An integer variable leaves no duals, so the entry reading one is refused and every other entry reads."""
            result = sps.solve(
                override(EXPRESSION_READER_SPEC, **{'variables.p.domain': 'integer'}), expression_reader_sources()
            )
            with pytest.raises(SpecsolveError, match='duals are undefined'):
                result.evaluate('price')
            assert result.evaluate('spend').height == 3, 'the refusal is per entry, not per result'


class TestEdgeCases:
    class TestWhatEachReaderReads:
        def test_a_quadratic_row_contributes_its_gradient_weighted_by_its_dual(self) -> None:
            """``p·q >= 4`` holds both columns strictly inside their bounds, so each reduced cost is zero."""
            pytest.importorskip('gurobipy', reason='a quadratic constraint has no other solver sink')
            with sps.solve(
                *QUADRATIC_ROW.inputs, solver_name='gurobi', solver_options={'QCPDual': 1}, outputs=REDUCED_COST_ONLY
            ) as answer:
                for name in ('p', 'q'):
                    assert answer.reduced_cost(name)['value'].to_list() == pytest.approx([0.0, 0.0], abs=1e-3), (
                        f'{name} is interior; 1e-3 is the barrier the QCP stops at'
                    )

        def test_a_constraint_named_as_a_variable_keeps_its_own_basis(self, tmp_path: Path) -> None:
            """A constraint may share a variable's name, so the two halves of a basis lie in directories of their own."""
            constraints = {('x' if name == 'loose' else name): row for name, row in VERTEX.spec['constraints'].items()}
            spec = {**VERTEX.spec, 'constraints': constraints}
            sps.solve(spec, {}, outputs=BASIS_ONLY, archive=tmp_path / 'case')
            loaded = sps.scan_archive(tmp_path / 'case')
            archived = sps.read_archive(tmp_path / 'case')
            assert isinstance(archived, sps.types.Result)
            catalog = pl.read_parquet(tmp_path / 'case' / 'catalog.parquet').filter(pl.col('name') == 'x')

            for answer in (loaded, archived):
                assert answer.variable_basis('x')['value'].item() == 'basic', 'the variable x is inside its bounds'
                assert answer.constraint_basis('x')['value'].item() == 'basic', 'the constraint x is not binding'
            assert {'answer/variable_basis/x.parquet', 'answer/constraint_basis/x.parquet'} <= set(catalog['path']), (
                'the catalog names each half of the basis at its own path'
            )

    class TestHowARowPrints:
        @pytest.mark.parametrize(
            ('dim', 'dtype', 'labels', 'at', 'printed'),
            [
                pytest.param('t', 'int', [0, 1], 1, 'demand[t=1]: +1 p[t=1] >= 20', id='int'),
                pytest.param('t', 'str', ['a', 'b'], 'b', 'demand[t=b]: +1 p[t=b] >= 20', id='str'),
                pytest.param(
                    't',
                    'datetime',
                    [_HOUR - datetime.timedelta(hours=1), _HOUR],
                    _HOUR,
                    'demand[t=2026-01-01 01:00:00]: +1 p[t=2026-01-01 01:00:00] >= 20',
                    id='datetime',
                ),
                pytest.param('t', 'float', [0.5, 1e-07], 1e-07, 'demand[t=1e-7]: +1 p[t=1e-7] >= 20', id='float'),
                pytest.param(
                    'name',
                    'str',
                    ['wind', 'gas'],
                    'gas',
                    'demand[name=gas]: +1 p[name=gas] >= 20',
                    id='a-dim-called-name',
                ),
            ],
        )
        def test_a_term_prints_its_coordinate_as_the_row_prints_its_own(
            self, dim: str, dtype: str, labels: list[object], at: object, printed: str
        ) -> None:
            """One way of writing a coordinate; ``name`` is a legal dimension, so the constraint's name is positional."""
            spec = {
                'dimensions': {dim: {'dtype': dtype, 'ordered': True}},
                'parameters': {'need': {'dims': [dim]}},
                'variables': {'p': {'dims': [dim], 'bounds': {'lower': 0, 'upper': 10}}},
                'constraints': {'demand': {'dims': [dim], 'expression': 'p >= need'}},
                'objective': {'sense': 'minimize', 'expression': 'sum(p)'},
            }
            sources = {dim: pl.DataFrame({dim: labels}), 'need': pl.DataFrame({dim: labels, 'value': [5.0, 20.0]})}
            with sps.build(spec, sources) as model:
                assert str(model.row('demand', **{dim: at})) == printed

        def test_a_row_too_wide_to_spell_out_summarises_instead_of_truncating(self) -> None:
            """Twelve terms of three hundred are arbitrary, so a wide row prints each entry's count and span, or its one magnitude."""
            generators = [f'g{i}' for i in range(300)]
            spec = {
                'dimensions': {'t': {'dtype': 'int', 'ordered': True}, 'g': {'dtype': 'str'}},
                'parameters': {'cost': {'dims': ['g']}, 'load': {'dims': ['t']}},
                'variables': {
                    'p': {'dims': ['t', 'g'], 'bounds': {'lower': 0, 'upper': 100}},
                    'slack': {'dims': ['t'], 'bounds': {'lower': 0, 'upper': 9}},
                },
                'constraints': {
                    'balance': {'dims': ['t'], 'expression': 'sum(p * cost, over=g) + slack * 1000 >= load'}
                },
                'objective': {'sense': 'minimize', 'expression': 'sum(p)'},
            }
            data = {
                't': [0],
                'g': generators,
                'cost': pl.DataFrame({'g': generators, 'value': [0.001 * (i + 1) for i in range(300)]}),
                'load': pl.DataFrame({'t': [0], 'value': [5.0]}),
            }
            with sps.build(spec, data) as model:
                row = model.row('balance', t=0)
            assert row.terms.height == 301, 'the table keeps every term whatever the line does'
            assert str(row) == 'balance[t=0]: 301 terms — p: 300 (|coef| 0.001…0.3), slack: 1 (|coef| 1000) >= 5'

        def test_an_entry_whose_coefficients_are_all_one_says_so_once(self) -> None:
            """A single magnitude prints as itself, not as a range against itself."""
            generators = [f'g{i}' for i in range(30)]
            data = {
                'generator': generators,
                'p_max': pl.DataFrame({'generator': generators, 'value': [10.0] * 30}),
                'cost': pl.DataFrame({'generator': generators, 'value': [1.0] * 30}),
                'snapshot': pl.DataFrame({'snapshot': [0]}),
                'load': pl.DataFrame({'snapshot': [0], 'value': [5.0]}),
            }
            with sps.build(DISPATCH_SPEC, data) as model:
                assert str(model.row('balance', snapshot=0)) == 'balance[snapshot=0]: 30 terms — p: 30 (|coef| 1) == 5'

        def test_a_row_prints_every_digit_no_zero_term_and_no_empty_bracket(self) -> None:
            """``%g`` rounds at six digits; a zero coefficient is pruned, not ``+0``; a scalar is ``z``, not ``z[]``."""
            with sps.build(PRECISE, PRECISE_DATA) as model:
                assert str(model.row('balance', t=0)) == (
                    'balance[t=0]: +1.0000001 p[g=a, t=0] +12345678 p[g=b, t=0] >= 12345678.9'
                ), 'every digit the data carried survives, and a whole coefficient still reads as linopy prints it'
            zeroed = {**PRECISE_DATA, 'cost': pl.DataFrame({'g': ['a', 'b'], 'value': [0.0, 2.0]})}
            with sps.build(PRECISE, zeroed) as model:
                assert _terms(model.row('balance', t=0)) == [('p', 'g=b, t=0', 2.0)], 'a zero coefficient is not a term'

            spec = {
                'dimensions': {'g': {'dtype': 'str'}},
                'variables': {
                    'p': {'dims': ['g'], 'bounds': {'lower': 0}},
                    'z': {'dims': [], 'bounds': {'lower': 0}},
                },
                'constraints': {'total': {'dims': [], 'expression': 'sum(p, over=g) + z <= 10'}},
                'objective': {'sense': 'minimize', 'expression': 'sum(p) + z'},
            }
            with sps.build(spec, {'g': ['wind', 'gas']}) as model:
                assert str(model.row('total')) == 'total: +1 p[g=wind] +1 p[g=gas] +1 z <= 10'

    class TestWhatTheSubsystemNames:
        def test_two_rows_that_conflict_with_no_bound_between_them(self, solver_name: str) -> None:
            """A conflict no bound takes part in, which HiGHS's default search, a check of bounds alone, misses."""
            with sps.build(*SHORT.inputs) as model:
                model.solve(solver_name=solver_name)
                found = model.infeasible_subsystem()
            assert {name: table.to_dicts() for name, table in found.constraints.items()} == {
                'demand': [{'snapshot': 0, 'value': 3.0}],
                'limit': [{'snapshot': 0, 'value': 1.0}],
            }, 'snapshot 0 asks at least 3 and at most 1; snapshot 1 is slack'
            assert found.senses == {'demand': '>=', 'limit': '<='}, 'each constraint compares its own way'
            assert not found.lower, "p's lower bound of zero is not needed for the conflict"
            assert not found.upper, 'p has no upper bound'

        def test_a_lower_and_an_upper_bound_come_back_in_their_own_tables(self, solver_name: str) -> None:
            """``p`` at least 5 cannot stay under ``q`` at most 1: the row, p's lower bound and q's upper bound (#2376)."""
            with sps.build(BOTH_SIDES, {}) as model:
                assert model.solve(solver_name=solver_name).termination_condition == 'infeasible'
                found = model.infeasible_subsystem()
            assert found.senses == {'under': '<='}, 'the one row, compared its declared way'
            assert {name: table.to_dicts() for name, table in found.lower.items()} == {'p': [{'value': 5.0}]}, (
                "p's floor, in the lower table"
            )
            assert {name: table.to_dicts() for name, table in found.upper.items()} == {'q': [{'value': 1.0}]}, (
                "q's cap, in the upper table"
            )
            assert str(found).splitlines() == ['under <= 0', 'p >= 5 (lower bound)', 'q <= 1 (upper bound)'], (
                'the row, then the lower bound, then the upper bound'
            )

        @pytest.mark.parametrize('dim', ['sense', 'constant', 'bound'])
        def test_a_dimension_may_be_named_like_a_column_the_subsystem_once_wrote(self, dim: str) -> None:
            """Three words the tables once wrote beside the dimensions; a dimension of that name collided with them (#2376)."""
            spec = {
                'dimensions': {dim: {'dtype': 'int', 'ordered': True}},
                'parameters': {'need': {'dims': [dim]}},
                'variables': {'p': {'dims': [dim], 'bounds': {'lower': 0, 'upper': 1}}},
                'constraints': {'demand': {'dims': [dim], 'expression': 'p >= need'}},
                'objective': {'sense': 'minimize', 'expression': 'sum(p)'},
            }
            sources = {dim: pl.DataFrame({dim: [0, 1]}), 'need': pl.DataFrame({dim: [0, 1], 'value': [3.0, 0.0]})}
            with sps.build(spec, sources) as model:
                model.solve()
                found = model.infeasible_subsystem()
            assert found.constraints['demand'].to_dicts() == [{dim: 0, 'value': 3.0}], 'the row at 0'
            assert found.upper['p'].to_dicts() == [{dim: 0, 'value': 1.0}], 'the cap at 0'
            assert str(found).splitlines() == [f'demand[{dim}=0] >= 3', f'p[{dim}=0] <= 1 (upper bound)'], (
                'the dimension prints as a coordinate'
            )
