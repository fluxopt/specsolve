"""The solve outcome, and linopy as its oracle.

`_answer/status.py` and each solver sink copy linopy's status vocabulary, and these tests import linopy and compare.
"""

from __future__ import annotations

from typing import Any

import polars as pl
import pytest

import specsolve as sps
from specsolve._sinks import SOLVERS
from specsolve.errors import NoSolutionError
from specsolve.types import Record
from tests.models import INFEASIBLE, LP, MIP

#: How each solver's own status names an infeasible stop, which the refusal quotes.
INFEASIBLE_AS_THE_SOLVER_SAYS_IT = {'highs': 'Infeasible', 'gurobi': 'INFEASIBLE', 'xpress': 'INFEASIBLE'}


class TestWhatTheTwoAxesMean:
    def test_an_infeasible_solve_reports_both_axes_and_a_nan_objective(self):
        with sps.solve(*INFEASIBLE.inputs) as result:
            assert result.status == 'warning'
            assert result.termination_condition == 'infeasible'
            assert not result.is_ok
            assert result.objective != result.objective, 'nan, not 0.0'

    def test_reading_results_without_a_solution_raises_in_the_solvers_wording(self, solver_name: str) -> None:
        """HiGHS returns a full-length vector of zeros whatever the status, so
        handing it back would be indistinguishable from an answer."""
        wording = rf"'infeasible' \({INFEASIBLE_AS_THE_SOLVER_SAYS_IT[solver_name]}\)"
        with sps.solve(*INFEASIBLE.inputs, solver_name=solver_name) as result:
            with pytest.raises(NoSolutionError, match=wording):
                result.primal('p')
            with pytest.raises(NoSolutionError, match=wording):
                result.dual('meet')

    def test_a_solve_that_left_no_values_archives_the_record_and_no_tables(self, tmp_path):
        sps.solve(*INFEASIBLE.inputs, archive=tmp_path / 'infeasible')
        out = tmp_path / 'infeasible' / 'answer'
        assert sorted(path.name for path in out.iterdir()) == [
            'format.json',
            'metrics.parquet',
            'record.parquet',
        ], 'the record, its cost and the layout it is in; no values, so no primal/, dual/ or expression/'
        record = pl.read_parquet(out / 'record.parquet')
        assert record.row(0, named=True)['termination_condition'] == 'infeasible'
        assert record['objective'].to_list() == [None], 'no objective was reached, so the column holds none'

    @pytest.mark.parametrize('case', [LP, MIP, INFEASIBLE], ids=str)
    def test_a_result_hands_back_the_row_its_archive_writes(self, case, tmp_path):
        """`result.record` is the record as a value, so reading it needs no archive and no parquet."""
        with sps.solve(*case.inputs, archive=tmp_path / case.name) as result:
            record = result.record
        written = Record(**pl.read_parquet(tmp_path / case.name / 'answer' / 'record.parquet').row(0, named=True))
        assert record == written._replace(specsolve_run=None), 'the property and the file are one row'
        assert sps.read_archive(tmp_path / case.name).record == written, (
            'and a result read back hands back the row it was read from'
        )
        assert (record.objective is None) == (not record.has_primal), 'null where nothing was reached, never nan'

    def test_a_case_that_reached_no_objective_does_not_poison_the_others(self, tmp_path):
        """A directory per case is a table, and in a table an absent number is null."""
        for name, case in (('solved', LP), ('unsolved', INFEASIBLE)):
            sps.solve(*case.inputs, archive=tmp_path / name)

        table = pl.read_parquet(tmp_path / '*' / 'answer' / 'record.parquet')
        assert table['objective'].null_count() == 1, 'one of the two cases reached no objective'
        assert table['objective'].is_nan().sum() == 0, 'and it is written as no value rather than as nan'
        assert table['objective'].mean() == table.filter('has_primal')['objective'].item(), (
            'so the mean over the cases is the mean over the ones that solved'
        )


@pytest.fixture(scope='module')
def knapsack():
    """A MIP big enough that HiGHS does not finish it instantly."""
    import random

    random.seed(0)
    n = 60
    weights = [random.randint(10**6, 2 * 10**6) for _ in range(n)]
    spec = {
        'dimensions': {'i': {'dtype': 'int'}, 'one': {'dtype': 'int'}},
        'parameters': {'w': {'dims': ['i']}, 'cap': {'dims': ['one']}},
        'variables': {'x': {'dims': ['i'], 'domain': 'binary'}},
        'constraints': {'budget': {'dims': ['one'], 'expression': 'sum(x * w, over=i) <= cap'}},
        'objective': {'sense': 'maximize', 'expression': 'sum(x * w, over=i)'},
    }
    sources = {
        'i': list(range(n)),
        'one': [0],
        'w': pl.DataFrame({'i': list(range(n)), 'value': [float(v) for v in weights]}),
        'cap': pl.DataFrame({'one': [0], 'value': [float(sum(weights) // 2)]}),
    }
    return spec, sources


class TestSolverOptionsAndTheIncumbentQuestion:
    def test_solver_options_reach_the_solver(self, knapsack):
        """Forwarded verbatim, the way linopy's are: without `time_limit=0` this model solves to optimality."""
        spec, sources = knapsack
        with sps.solve(spec, sources, solver_options={'time_limit': 0.0}) as result:
            assert result.termination_condition == 'time_limit'
        with sps.solve(spec, sources) as result:
            assert result.termination_condition == 'optimal'

    def test_highs_takes_a_thread_count_after_a_solve_that_used_another(self):
        """A solve given a thread count runs at it, whatever count an earlier solve in the process used (#2424)."""
        for threads in (1, 2, 1):
            with sps.solve(*LP.inputs, solver_options={'threads': threads}) as result:
                assert result.termination_condition == 'optimal', f'threads={threads}: {result.solver_wording}'

    def test_a_time_limit_with_no_incumbent_is_ok_but_unreadable(self, knapsack):
        """A MIP stopped before any feasible point rolls up to `ok`, and `has_primal` carries the solver's verdict."""
        spec, sources = knapsack
        with sps.solve(spec, sources, solver_options={'time_limit': 0.0}) as result:
            assert result.is_ok, "linopy's rollup says the run was not an error"
            assert not result.has_primal, 'but nothing was found'
            assert result.objective != result.objective, 'nan, not 0.0'
            with pytest.raises(NoSolutionError, match='time_limit'):
                result.primal('x')

    def test_an_optimal_solve_is_both_ok_and_readable(self, knapsack):
        spec, sources = knapsack
        with sps.solve(spec, sources) as result:
            assert result.is_ok
            assert result.has_primal
            assert result.primal('x')['value'].sum() > 0


def _knapsack_with_a_constant(knapsack, sense: str) -> tuple[dict[str, Any], dict[str, Any]]:
    """The knapsack with `+ 1e9` in its objective, which one sink adds outside the solver and two inside.

    Larger than the objective itself, so a bound that left the constant out misses by more than any tolerance.
    """
    spec, sources = knapsack
    objective = {'sense': sense, 'expression': f'{"" if sense == "maximize" else "-"}sum(x * w, over=i) + 1000000000'}
    return {**spec, 'objective': objective}, sources


def _toll_market() -> tuple[dict[str, Any], dict[str, Any]]:
    """Forty labels, each a nonconvex quadratic where `toll < 0.25`, and one linear row: no column is an integer."""
    import random

    random.seed(0)
    labels = list(range(40))
    spec = {
        'dimensions': {'g': {'dtype': 'int'}},
        'parameters': {'toll': {'dims': ['g']}},
        'variables': {
            'p': {'dims': ['g'], 'bounds': {'lower': 0, 'upper': 10}},
            'q': {'dims': ['g'], 'bounds': {'lower': 0, 'upper': 10}},
        },
        'constraints': {'cap': {'dims': [], 'expression': f'sum(p + q, over=g) <= {8 * len(labels)}'}},
        'objective': {'sense': 'maximize', 'expression': 'sum(p * q - toll * p * p - q * q, over=g)'},
    }
    toll = pl.DataFrame({'g': labels, 'value': [random.uniform(0.05, 0.5) for _ in labels]})
    return spec, {'g': labels, 'toll': toll}


def _market_split() -> tuple[dict[str, Any], dict[str, Any]]:
    """Three equalities over thirty binaries: a solution is rare, so a solve stopped at its root has none yet."""
    import random

    random.seed(1)
    m, n = 3, 30
    a = [[random.randint(0, 99) for _ in range(n)] for _ in range(m)]
    spec = {
        'dimensions': {'i': {'dtype': 'int'}, 'k': {'dtype': 'int'}},
        'parameters': {'a': {'dims': ['k', 'i']}, 'rhs': {'dims': ['k']}, 'c': {'dims': ['i']}},
        'variables': {'x': {'dims': ['i'], 'domain': 'binary'}},
        'constraints': {'split': {'dims': ['k'], 'expression': 'sum(a * x, over=i) == rhs'}},
        'objective': {'sense': 'maximize', 'expression': 'sum(c * x, over=i)'},
    }
    sources = {
        'i': list(range(n)),
        'k': list(range(m)),
        'a': pl.DataFrame(
            {
                'k': [k for k in range(m) for _ in range(n)],
                'i': list(range(n)) * m,
                'value': [float(v) for r in a for v in r],
            }
        ),
        'rhs': pl.DataFrame({'k': list(range(m)), 'value': [float(sum(r) // 2) for r in a]}),
        'c': pl.DataFrame({'i': list(range(n)), 'value': [float(random.randint(1, 50)) for _ in range(n)]}),
    }
    return spec, sources


class TestWhatAnAnswerKeepsOfTheSearch:
    """The bound a search proved and its gap, kept only where the solve defines them."""

    @pytest.mark.parametrize('sense', ['maximize', 'minimize'])
    @pytest.mark.parametrize('solver_name', sorted(SOLVERS))
    def test_a_mixed_integer_solve_records_the_bound_it_proved_and_its_gap(
        self, knapsack, solver_name: str, sense: str
    ):
        """The bound is the solver's own, on the objective the record holds, constant included."""
        pytest.importorskip({'highs': 'highspy', 'gurobi': 'gurobipy', 'xpress': 'xpress'}[solver_name])
        with sps.solve(*_knapsack_with_a_constant(knapsack, sense), solver_name=solver_name) as result:
            record = result.record
        assert record.termination_condition == 'optimal'
        assert record.objective is not None
        assert record.dual_bound is not None
        proved = record.dual_bound >= record.objective if sense == 'maximize' else record.dual_bound <= record.objective
        assert proved or record.dual_bound == pytest.approx(record.objective, rel=1e-9), (
            'a bound lies on the far side of the objective it bounds'
        )
        assert record.dual_bound == pytest.approx(record.objective, rel=1e-3), (
            'an optimal solve closes the gap to within its default tolerance, so a bound off by the constant shows'
        )
        assert record.optimality_gap == pytest.approx(
            abs(record.objective - record.dual_bound) / abs(record.objective)
        ), 'one formula, over the two numbers the record holds'

    @pytest.mark.parametrize('solver_name', sorted(SOLVERS))
    def test_a_linear_solve_records_no_bound_and_no_gap(self, solver_name: str):
        """An LP solved to optimality has no branch-and-bound, so no solver-proved bound distinct from its objective."""
        pytest.importorskip({'highs': 'highspy', 'gurobi': 'gurobipy', 'xpress': 'xpress'}[solver_name])
        with sps.solve(*LP.inputs, solver_name=solver_name) as result:
            assert (result.record.dual_bound, result.record.optimality_gap) == (None, None), (
                'null on a model with no integers'
            )

    @pytest.mark.parametrize(
        ('objective', 'dual_bound', 'has_primal', 'expected'),
        [
            pytest.param(100.0, 90.0, True, (90.0, 0.1), id='a-gap'),
            pytest.param(0.0, -1.0, True, (-1.0, None), id='a-zero-objective-has-no-relative-gap'),
            pytest.param(float('nan'), 90.0, False, (90.0, None), id='a-bound-and-no-incumbent'),
            pytest.param(100.0, None, True, (None, None), id='no-bound-reported'),
        ],
    )
    def test_the_record_computes_the_gap_from_the_bound(
        self, objective: float, dual_bound: float | None, has_primal: bool, expected: tuple[float | None, float | None]
    ):
        record = Record.of('optimal', objective, has_primal=has_primal, solved_at=None, dual_bound=dual_bound)
        assert (record.dual_bound, record.optimality_gap) == pytest.approx(expected), (
            'no gap without a bound, or without an objective to divide by'
        )

    @pytest.mark.parametrize(
        ('options', 'condition'),
        [
            pytest.param({'NodeLimit': 5}, 'terminated_by_limit', id='stopped-at-a-node-limit'),
            pytest.param({'MIPGap': 0.05}, 'optimal', id='optimal-within-a-gap'),
        ],
    )
    def test_a_continuous_model_that_is_not_convex_records_the_bound_gurobi_proved(
        self, options, condition: str
    ) -> None:
        """Gurobi searches a nonconvex model spatially, though no column is an integer, and proves a bound."""
        pytest.importorskip('gurobipy')
        with sps.solve(*_toll_market(), solver_name='gurobi', solver_options=options) as result:
            record = result.record
        assert (record.termination_condition, record.has_primal) == (condition, True), 'a solution, from a search'
        assert record.dual_bound is not None, 'the search proved a bound'
        assert record.dual_bound > record.objective, 'a maximum bounded from above, short of closing the gap'
        assert record.optimality_gap == pytest.approx((record.dual_bound - record.objective) / abs(record.objective)), (
            'the gap between the two numbers the record holds'
        )

    @pytest.mark.parametrize(
        ('solver_name', 'options'),
        [
            pytest.param('highs', {'mip_max_nodes': 1}, id='highs'),
            pytest.param('gurobi', {'NodeLimit': 0, 'Heuristics': 0}, id='gurobi'),
        ],
    )
    def test_a_solve_stopped_before_its_first_solution_keeps_the_bound_it_proved(self, solver_name: str, options):
        """The root relaxation bounds the optimum before any solution, so a limit there leaves a bound and no gap."""
        pytest.importorskip({'highs': 'highspy', 'gurobi': 'gurobipy'}[solver_name])
        with sps.solve(*_market_split(), solver_name=solver_name, solver_options=options) as result:
            record = result.record
        assert (record.termination_condition, record.has_primal) == ('terminated_by_limit', False), (
            'stopped at the root'
        )
        assert record.dual_bound is not None, 'the root bound survives the stop'
        assert record.optimality_gap is None, 'no objective to measure it against'

    @pytest.mark.parametrize('solver_name', sorted(SOLVERS))
    def test_an_infeasible_mixed_integer_solve_records_no_bound(self, solver_name: str):
        """Read anyway, HiGHS reports 0.0 and Xpress -1e40 here: finite numbers that bound nothing."""
        pytest.importorskip({'highs': 'highspy', 'gurobi': 'gurobipy', 'xpress': 'xpress'}[solver_name])
        spec = {
            'dimensions': {'i': {'dtype': 'int'}},
            'variables': {'x': {'dims': ['i'], 'domain': 'integer', 'bounds': {'lower': 0, 'upper': 10}}},
            'constraints': {'odd': {'dims': [], 'expression': '2 * sum(x) == 3'}},
            'objective': {'sense': 'minimize', 'expression': 'sum(x)'},
        }
        with sps.solve(spec, {'i': [0, 1]}, solver_name=solver_name) as result:
            record = result.record
        assert (record.termination_condition, record.dual_bound) == ('infeasible', None), (
            'no bound on what has no optimum'
        )

    def test_highs_solving_only_the_relaxation_records_no_bound(self):
        """`solve_relaxation=True` skips the MIP search, and HiGHS leaves `mip_dual_bound` at 0 then."""
        spec = {
            'dimensions': {'i': {'dtype': 'int'}},
            'variables': {'x': {'dims': ['i'], 'domain': 'integer', 'bounds': {'lower': 0, 'upper': 10}}},
            'objective': {'sense': 'maximize', 'expression': 'sum(x)'},
        }
        with sps.solve(spec, {'i': [0]}, solver_name='highs', solver_options={'solve_relaxation': True}) as result:
            record = result.record
        assert (record.objective, record.dual_bound, record.optimality_gap) == (10.0, None, None), (
            'the relaxation reached the optimum, and proved no bound a search would have'
        )
