"""The solve outcome and the record it leaves, with linopy as the oracle of its vocabulary."""

from __future__ import annotations

import inspect
import random
import re
import time
from dataclasses import replace
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, NamedTuple

import highspy
import numpy as np
import polars as pl
import pytest
from mathspec import override

import specsolve as sps
from specsolve._answer import STATUS_TO_TERMINATION_CONDITIONS, SolveStatus
from specsolve._answer.records import _column_types
from specsolve._sinks import SOLVERS
from specsolve._sinks.capabilities import Capabilities
from specsolve._sinks.gurobi import _CONDITION_OF_GUROBI_STATUS
from specsolve._sinks.highs import _CONDITION_OF_HIGHS_STATUS
from specsolve._sinks.solver import Loaded, SolutionVectors, SolveAnswer, Solver
from specsolve._sinks.xpress import _CONDITION_OF_SOL_STATUS
from specsolve.errors import NoSolutionError
from specsolve.types import Metrics, Record
from tests.helpers import named_spec
from tests.models import HARD_KNAPSACK, INFEASIBLE, INFEASIBLE_MIP, INTEGER_NO_ROWS, KNAPSACK, LP, MIP

if TYPE_CHECKING:
    from pathlib import Path

    from mathspec import Spec

    from specsolve._sinks.tables import SinkTables
    from tests.models import Model

LIBRARY = {'highs': 'highspy', 'gurobi': 'gurobipy', 'xpress': 'xpress'}


def _market_split() -> tuple[Spec, dict[str, Any]]:
    """Three equalities over thirty binaries: a solution is rare, so a solve stopped at its root has none yet."""
    random.seed(1)
    m, n = 3, 30
    a = pl.DataFrame([{'k': k, 'i': i, 'value': float(random.randint(0, 99))} for k in range(m) for i in range(n)])
    spec = named_spec('solve_status_market_split')
    rhs = a.group_by('k', maintain_order=True).agg(pl.col('value').sum() // 2)
    c = pl.DataFrame({'i': list(range(n)), 'value': [float(random.randint(1, 50)) for _ in range(n)]})
    return spec, {'i': list(range(n)), 'k': list(range(m)), 'a': a, 'rhs': rhs, 'c': c}


#: Where the gurobi sink's status map departs from linopy's, and why.
_LINOPY_DIVERGENCES = {
    10: 'SOLUTION_LIMIT stopped early after n incumbents; linopy calls it optimal',
    16: 'WORK_LIMIT is a limit, not a solver failure; linopy calls it internal_solver_error',
    17: 'MEM_LIMIT is the resource_interrupt linopy itself maps kMemoryLimit to on HiGHS',
}


class _Answering(Solver):
    """A library that answers every question, whatever the solve concluded, so only `Solver.run` holds the rules.

    It records each question it is asked.
    """

    name = 'answering'
    requires = ()
    capabilities = Capabilities(supports=frozenset({'integrality', 'sos'}))
    unavailable_message = ''
    lp_values = MappingProxyType({'complete': 'used', 'partial': 'refused'})
    recorded_options = frozenset()

    def __init__(self, tables: SinkTables, status: SolveStatus, bound: float) -> None:
        self.asked: list[str] = []
        self._status, self._bound = status, bound
        super().__init__(tables)

    def _zeros(self, asked: str, length: int) -> pl.Series:
        self.asked.append(asked)
        return pl.zeros(length, dtype=pl.Float64, eager=True)

    def _load(self, tables: SinkTables) -> Loaded:
        return Loaded(None, lambda: None)

    def _push(self, tables: SinkTables, rows: np.ndarray, cols: np.ndarray, values: np.ndarray) -> None:
        pass

    def _start(self, given: Any) -> None:
        pass

    def _solve(self, tables: SinkTables) -> SolveStatus:
        return self._status

    def _solution(self, tables: SinkTables, *, dual: bool, basis: bool) -> SolutionVectors:
        self.asked.append('solution')
        read = SolutionVectors(
            0.0,
            self._zeros('primal', self._column_count),
            self._zeros('activity', self._row_count),
            self._zeros('dual', self._row_count) if dual else None,
        )
        if not basis:
            return read
        self.asked.append('basis')
        return replace(
            read,
            column_basis=np.zeros(self._column_count, dtype=np.int8),
            row_basis=np.zeros(self._row_count, dtype=np.int8),
        )

    def _dual_bound(self, tables: SinkTables) -> float | None:
        self.asked.append('dual_bound')
        return self._bound

    def _dual_ray(self) -> pl.Series:
        return self._zeros('dual_ray', self._row_count)

    def infeasible_subsystem(self) -> None:
        return None


def _answered(case: Model, status: SolveStatus, bound: float = 90.0) -> SolveAnswer:
    """What `Solver.run` hands back from `_Answering` over *case*, with a basis asked for."""
    with sps.build(*case.inputs) as model:
        tables = model._built.tables
        return _Answering(tables, status, bound).run(tables, basis=True)


#: What every solve that left a primal is read for.
_SOLUTION = {'solution', 'primal', 'activity'}


_NO_PRIMAL = {'has_primal': False}


def _toll_market() -> tuple[Spec, dict[str, Any]]:
    """Forty labels, each a nonconvex quadratic where `toll < 0.25`, and one linear row: no column is an integer."""
    import random

    random.seed(0)
    labels = list(range(40))
    spec = named_spec('solve_status_toll_market')
    toll = pl.DataFrame({'g': labels, 'value': [random.uniform(0.05, 0.5) for _ in labels]})
    return spec, {'g': labels, 'toll': toll}


def _knapsack_with_a_constant(knapsack, sense: str) -> tuple[Spec, dict[str, Any]]:
    """The knapsack with `+ 1e9` in its objective, which one sink adds outside the solver and two inside.

    Larger than the objective itself, so a bound that left the constant out misses by more than any tolerance.
    """
    spec, sources = knapsack
    objective = {'sense': sense, 'expression': f'{"" if sense == "maximize" else "-"}sum(x * w, over=i) + 1000000000'}
    return override(spec, [{'objective': objective}]), sources


def knapsack():
    """A MIP big enough that HiGHS does not finish it instantly."""
    import random

    random.seed(0)
    n = 60
    weights = [random.randint(10**6, 2 * 10**6) for _ in range(n)]
    sources = {
        'i': list(range(n)),
        'one': [0],
        'w': pl.DataFrame({'i': list(range(n)), 'value': [float(v) for v in weights]}),
        'cap': pl.DataFrame({'one': [0], 'value': [float(sum(weights) // 2)]}),
    }
    return MIP.spec, sources


class TestContract:
    class TestLinopyAsTheOracleForTheVocabulary:
        def test_every_word_a_sink_reports_is_linopys_and_rolls_up_as_linopy_does(self) -> None:
            """``ok`` means values worth reading, not optimality: a run stopped at a time limit still has an incumbent."""
            every = set().union(*STATUS_TO_TERMINATION_CONDITIONS.values())
            assert set(_CONDITION_OF_SOL_STATUS.values()) <= every, (
                'the xpress sink adds to linopy, never contradicts it'
            )
            assert 'internal_solver_error' in every, 'the condition the second axis reports is linopy vocabulary'
            assert set(_CONDITION_OF_GUROBI_STATUS.values()) <= every, 'a gurobi divergence stays inside the vocabulary'
            ok = {c: SolveStatus(c).is_ok for c in ('optimal', 'time_limit', 'suboptimal', 'infeasible', 'unbounded')}
            assert ok == dict.fromkeys(ok, True) | {'infeasible': False, 'unbounded': False}, 'an incumbent is ok'

            constants = pytest.importorskip('linopy.constants')
            theirs = {
                status.value: {condition.value for condition in conditions}
                for status, conditions in constants.STATUS_TO_TERMINATION_CONDITION_MAP.items()
            }
            assert {k: set(v) for k, v in STATUS_TO_TERMINATION_CONDITIONS.items()} == theirs

    class TestTheRecordOfASolve:
        def test_a_result_hands_back_the_row_its_archive_writes_and_an_absent_objective_is_null(
            self, tmp_path: Path
        ) -> None:
            """`result.record` is the record as a value; where nothing was reached the objective is null, never nan (#2386)."""
            with sps.solve(*INFEASIBLE.inputs, archive=tmp_path / 'case') as result:
                record = result.record
            written = Record(**pl.read_parquet(tmp_path / 'case' / 'answer' / 'record.parquet').row(0, named=True))
            assert record == written, 'the property and the file are one row'
            assert sps.read_archive(tmp_path / 'case').record == written, 'and a read reads it back'
            assert (record.objective, record.has_primal) == (None, False), 'null where nothing was reached'
            assert sorted(p.name for p in (tmp_path / 'case' / 'answer').iterdir()) == [
                'format.json',
                'metrics.parquet',
                'record.parquet',
            ], 'the record, its cost and the layout it is in; no values, so no primal/, dual/ or expression/'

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
            self, objective: float, dual_bound: float | None, has_primal: bool, expected: tuple
        ) -> None:
            record = Record.of('optimal', objective, has_primal=has_primal, solved_at=None, dual_bound=dual_bound)
            assert (record.dual_bound, record.optimality_gap) == pytest.approx(expected), (
                'no bound or objective, no gap'
            )

        @pytest.mark.parametrize('case', [LP, MIP, INFEASIBLE], ids=str)
        def test_a_result_hands_back_the_row_its_archive_writes(self, case, tmp_path):
            """`result.record` is the record as a value, so reading it needs no archive and no parquet."""
            with sps.solve(*case.inputs, archive=tmp_path / case.name) as result:
                record = result.record
            written = Record(**pl.read_parquet(tmp_path / case.name / 'answer' / 'record.parquet').row(0, named=True))
            assert record == written, 'the property and the file are one row'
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

    class TestWhatAnAnswerKeepsOfTheSearch:
        """The bound a search proved and its gap, kept only where the solve defines them."""

        @pytest.mark.parametrize('sense', ['maximize', 'minimize'])
        def test_a_mixed_integer_solve_records_the_bound_it_proved_and_its_gap(self, sense: str) -> None:
            """The bound is the solver's own, on the objective the record holds, its `+ 1e9` constant included."""
            sign = '' if sense == 'maximize' else '-'
            objective = {'sense': sense, 'expression': f'{sign}sum(take * worth) + 1000000000'}
            with sps.solve(override(KNAPSACK.spec, [{'objective': objective}]), HARD_KNAPSACK) as result:
                record = result.record
            assert record.termination_condition == 'optimal'
            assert record.objective is not None
            assert record.dual_bound is not None, 'the search proved a bound'
            proved = (
                record.dual_bound >= record.objective if sense == 'maximize' else record.dual_bound <= record.objective
            )
            assert proved or record.dual_bound == pytest.approx(record.objective, rel=1e-9), 'the bound lies beyond'
            assert record.dual_bound == pytest.approx(record.objective, rel=1e-3), (
                'a bound off by the 1e9 constant shows'
            )
            assert record.optimality_gap == pytest.approx(
                abs(record.objective - record.dual_bound) / abs(record.objective)
            ), 'one formula, over the two numbers the record holds'

        @pytest.mark.parametrize('sense', ['maximize', 'minimize'])
        @pytest.mark.parametrize('solver_name', sorted(SOLVERS))
        def test_a_mixed_integer_solve_on_each_solver_records_the_bound_it_proved_and_its_gap(
            self, solver_name: str, sense: str
        ):
            """The bound is the solver's own, on the objective the record holds, constant included."""
            pytest.importorskip({'highs': 'highspy', 'gurobi': 'gurobipy', 'xpress': 'xpress'}[solver_name])
            with sps.solve(*_knapsack_with_a_constant(knapsack(), sense), solver_name=solver_name) as result:
                record = result.record
            assert record.termination_condition == 'optimal'
            assert record.objective is not None
            assert record.dual_bound is not None
            proved = (
                record.dual_bound >= record.objective if sense == 'maximize' else record.dual_bound <= record.objective
            )
            assert proved or record.dual_bound == pytest.approx(record.objective, rel=1e-9), (
                'a bound lies on the far side of the objective it bounds'
            )
            assert record.dual_bound == pytest.approx(record.objective, rel=1e-3), (
                'an optimal solve closes the gap to within its default tolerance, so a bound off by the constant shows'
            )
            assert record.optimality_gap == pytest.approx(
                abs(record.objective - record.dual_bound) / abs(record.objective)
            ), 'one formula, over the two numbers the record holds'

        @pytest.mark.parametrize(
            ('model', 'solver_name', 'options', 'termination', 'objective'),
            [
                *(
                    pytest.param(LP.inputs, s, None, 'optimal', 140.0, id=f'a-linear-solve-on-{s}')
                    for s in sorted(LIBRARY)
                ),
                pytest.param(INFEASIBLE_MIP.inputs, 'highs', None, 'infeasible', None, id='infeasible-mip'),
                pytest.param(
                    INTEGER_NO_ROWS.inputs, 'highs', {'solve_relaxation': True}, 'optimal', 20.0, id='relaxation'
                ),
            ],
        )
        def test_a_solve_with_no_search_records_no_bound_and_no_gap(
            self, model: tuple, solver_name: str, options: dict | None, termination: str, objective: float | None
        ) -> None:
            """No branch-and-bound: read anyway, HiGHS reports 0.0 and Xpress -1e40, finite numbers that bound nothing."""
            pytest.importorskip(LIBRARY[solver_name])
            with sps.solve(*model, solver_name=solver_name, solver_options=options) as result:
                record = result.record
            assert (record.termination_condition, record.dual_bound, record.optimality_gap) == (
                termination,
                None,
                None,
            ), 'a run with no search proves no bound and no gap'
            assert record.objective == pytest.approx(objective), 'the objective reached, or none where there is none'

        def test_a_search_stopped_before_a_solution_keeps_its_bound_and_no_gap(self) -> None:
            """Options are forwarded verbatim; a root relaxation bounds the optimum before any solution, which is unreadable."""
            with sps.solve(*_market_split(), solver_options={'mip_max_nodes': 1}) as result:
                record = result.record
                assert result.is_ok, "linopy's rollup says a run stopped by a limit was not an error"
                with pytest.raises(NoSolutionError, match='terminated_by_limit'):
                    result.primal('x')
            assert (record.termination_condition, record.has_primal) == ('terminated_by_limit', False), (
                'a limit stops the search before any solution'
            )
            assert record.dual_bound is not None, 'the search proved a bound'
            assert record.optimality_gap is None, 'no objective to measure it against'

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
            assert record.optimality_gap == pytest.approx(
                (record.dual_bound - record.objective) / abs(record.objective)
            ), 'the gap between the two numbers the record holds'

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

    class TestSolverOptionsAndTheIncumbentQuestion:
        def test_solver_options_reach_the_solver(self):
            """Forwarded verbatim, the way linopy's are: without `time_limit=0` this model solves to optimality."""
            spec, sources = knapsack()
            with sps.solve(spec, sources, solver_options={'time_limit': 0.0}) as result:
                assert result.termination_condition == 'time_limit'
            with sps.solve(spec, sources) as result:
                assert result.termination_condition == 'optimal'

        def test_a_time_limit_with_no_incumbent_is_ok_but_unreadable(self):
            """A MIP stopped before any feasible point rolls up to `ok`, and `has_primal` carries the solver's verdict."""
            spec, sources = knapsack()
            with sps.solve(spec, sources, solver_options={'time_limit': 0.0}) as result:
                assert result.is_ok, "linopy's rollup says the run was not an error"
                assert not result.has_primal, 'but nothing was found'
                assert result.objective != result.objective, 'nan, not 0.0'
                with pytest.raises(NoSolutionError, match='time_limit'):
                    result.primal('x')

        def test_an_optimal_solve_is_both_ok_and_readable(self):
            spec, sources = knapsack()
            with sps.solve(spec, sources) as result:
                assert result.is_ok
                assert result.has_primal
                assert result.primal('x')['value'].sum() > 0


class TestEdgeCases:
    class TestLinopyAsTheOracleForTheVocabulary:
        @pytest.mark.parametrize(
            ('solver', 'ours', 'divergences'),
            [
                pytest.param('Highs', _CONDITION_OF_HIGHS_STATUS, {}, id='highs'),
                pytest.param('Gurobi', _CONDITION_OF_GUROBI_STATUS, _LINOPY_DIVERGENCES, id='gurobi'),
                pytest.param('Xpress', _CONDITION_OF_SOL_STATUS, {}, id='xpress'),
            ],
        )
        def test_a_sinks_mapping_is_linopys_but_for_the_divergences_it_declares(
            self, solver: str, ours: dict, divergences: dict
        ) -> None:
            """linopy's ``CONDITION_MAP`` is a local inside a method, so its literal is evaluated where linopy wrote it."""
            solvers = pytest.importorskip('linopy.solvers')
            literal = re.search(
                r'CONDITION_MAP[^=]*= (\{.*?\n\s*\})', inspect.getsource(getattr(solvers, solver)), re.DOTALL
            )
            assert literal, (
                f'linopy no longer spells {solver}.CONDITION_MAP as a dict literal — re-verify the copy by hand'
            )
            try:
                theirs = eval(literal.group(1), vars(solvers))
            except AttributeError:
                pytest.skip(f'the {solver} library is not installed here')
            code = (lambda key: key.name) if isinstance(next(iter(ours)), str) else int
            theirs = {code(key): getattr(value, 'value', value) for key, value in theirs.items()}
            assert {k: v for k, v in theirs.items() if k not in divergences} == {
                k: v for k, v in ours.items() if k not in divergences
            }, f'the {solver} copy no longer matches linopy'
            assert all(ours[k] != theirs[k] for k in divergences), 'linopy now agrees on a divergence: drop it'

    class TestTheRecordOfASolve:
        def test_a_record_column_that_names_no_written_type_is_refused_at_import(self) -> None:
            """The schema is derived from `Record`, so a column added to it cannot skip declaring one."""

            class Unwritable(NamedTuple):
                when: bytes

            with pytest.raises(sps.errors.SpecsolveError, match='_column_types'):
                _column_types(Unwritable)

            for row_type in (Record, Metrics):
                assert tuple(_column_types(row_type)) == row_type._fields, f'{row_type.__name__} derives all its own'

    class TestWhatAnAnswerKeepsOfTheSearch:
        """The bound a search proved and its gap, kept only where the solve defines them."""

        @pytest.mark.parametrize(
            ('case', 'status', 'kept'),
            [
                pytest.param(
                    LP, SolveStatus('optimal'), {'dual', 'basis', 'dual_bound'}, id='an-lp-keeps-prices-and-basis'
                ),
                pytest.param(MIP, SolveStatus('optimal'), {'dual_bound'}, id='a-discrete-model-has-no-prices-or-basis'),
                pytest.param(
                    LP, SolveStatus('infeasible', has_primal=False), {'dual_ray'}, id='an-infeasible-stop-has-a-ray'
                ),
            ],
        )
        def test_an_answer_carries_only_what_the_solve_defines(
            self, case: Model, status: SolveStatus, kept: set[str]
        ) -> None:
            """Read anyway, Gurobi hands back an empty dual vector for a mixed-integer model with no rows, Xpress a
            trivial basis after branching on a set, and a basis read after a solve that left no primal describes nothing."""
            answer = _answered(case, status)
            carried = {
                field for field in ('dual', 'basis', 'dual_ray', 'dual_bound') if getattr(answer, field) is not None
            }
            assert carried == kept, 'the answer carries what the solve defines, whatever the library answered'

        @pytest.mark.parametrize(
            ('case', 'status', 'basis', 'asked'),
            [
                pytest.param(LP, SolveStatus('optimal'), True, _SOLUTION | {'dual', 'basis', 'dual_bound'}, id='an-lp'),
                pytest.param(
                    LP, SolveStatus('optimal'), False, _SOLUTION | {'dual', 'dual_bound'}, id='no-basis-asked-for'
                ),
                pytest.param(MIP, SolveStatus('optimal'), True, _SOLUTION | {'dual_bound'}, id='a-discrete-model'),
                pytest.param(
                    MIP, SolveStatus('time_limit'), True, _SOLUTION | {'dual_bound'}, id='a-limit-on-a-solution'
                ),
                pytest.param(
                    MIP, SolveStatus('time_limit', **_NO_PRIMAL), True, {'dual_bound'}, id='a-limit-before-a-solution'
                ),
                pytest.param(LP, SolveStatus('infeasible', **_NO_PRIMAL), True, {'dual_ray'}, id='an-infeasible-lp'),
                pytest.param(
                    MIP, SolveStatus('infeasible', **_NO_PRIMAL), True, {'dual_ray'}, id='an-infeasible-discrete-model'
                ),
                pytest.param(MIP, SolveStatus('unbounded', **_NO_PRIMAL), True, set(), id='an-unbounded-stop'),
                pytest.param(
                    MIP, SolveStatus('internal_solver_error', **_NO_PRIMAL), True, set(), id='a-solve-that-errored'
                ),
            ],
        )
        def test_a_solver_is_asked_only_for_what_the_answer_may_carry(
            self, case: Model, status: SolveStatus, basis: bool, asked: set[str]
        ) -> None:
            """A reader that is never called has nothing to get wrong."""
            with sps.build(*case.inputs) as model:
                tables = model._built.tables
                solver = _Answering(tables, status, 90.0)
                solver.run(tables, basis=basis)
            assert set(solver.asked) == asked, 'a reader the status and the model rule out is never called'

        @pytest.mark.parametrize(
            ('status', 'reported', 'kept'),
            [
                pytest.param(SolveStatus('optimal'), 90.0, 90.0, id='a-finite-bound'),
                pytest.param(SolveStatus('time_limit', has_primal=False), 90.0, 90.0, id='a-limit-before-a-solution'),
                pytest.param(SolveStatus('optimal'), float('inf'), None, id='no-bound-proved-yet'),
                pytest.param(SolveStatus('optimal'), float('nan'), None, id='a-nan-bound'),
                pytest.param(SolveStatus('infeasible', has_primal=False), 0.0, None, id='after-an-infeasible-stop'),
            ],
        )
        def test_an_answer_keeps_a_bound_only_where_it_bounds_something(
            self, status: SolveStatus, reported: float, kept: float | None
        ) -> None:
            answer = _answered(MIP, status, reported)
            assert answer.dual_bound == kept, 'a number that bounds nothing reads as no bound, never as 0, inf or nan'

        @pytest.mark.parametrize('solver_name', sorted(SOLVERS))
        def test_an_infeasible_mixed_integer_solve_records_no_bound(self, solver_name: str):
            """Read anyway, HiGHS reports 0.0 and Xpress -1e40 here: finite numbers that bound nothing."""
            pytest.importorskip({'highs': 'highspy', 'gurobi': 'gurobipy', 'xpress': 'xpress'}[solver_name])
            spec = named_spec(
                'over_g',
                {
                    'variables': {'x': {'domain': 'integer'}},
                    'constraints': {'odd': {'dims': [], 'expression': '2 * sum(x) == 3'}},
                },
            )
            with sps.solve(spec, {'g': ['a', 'b']}, solver_name=solver_name) as result:
                record = result.record
            assert (record.termination_condition, record.dual_bound) == ('infeasible', None), (
                'no bound on what has no optimum'
            )

    class TestSolverOptionsAndTheIncumbentQuestion:
        def test_highs_takes_a_thread_count_after_a_solve_that_used_another(self):
            """A solve given a thread count runs at it, whatever count an earlier solve in the process used (#2424)."""
            for threads in (1, 2, 1):
                with sps.solve(*LP.inputs, solver_options={'threads': threads}) as result:
                    assert result.termination_condition == 'optimal', f'threads={threads}: {result.solver_wording}'

        @pytest.mark.parametrize(
            ('inputs', 'options'),
            [
                pytest.param(LP.inputs, {}, id='linear'),
                pytest.param(KNAPSACK.inputs, {'solve_relaxation': True}, id='relaxation'),
            ],
        )
        def test_a_highs_time_limit_is_for_each_solve_rather_than_for_all_of_them(self, inputs: tuple, options: dict):
            """HiGHS counts every solve of one solver against its limit, so a kept solver stopped solving (#2486)."""
            limit = 0.5
            with sps.build(*inputs) as model:
                model.solve(solver_options={'time_limit': limit, **options}).close()
                handle = model._solver.handle
                while handle.getRunTime() <= limit:
                    handle.clearSolver()
                    handle.run()
                for _ in range(2):
                    with model.solve(start=None, solver_options={'time_limit': limit, **options}) as result:
                        assert result.termination_condition == 'optimal', "earlier solves took none of this one's time"
                _, stops_at = handle.getOptionValue('time_limit')
                assert stops_at <= handle.getRunTime() + limit, 'a solve gets the limit given, and no more'
                assert model.metrics().solver_instances == 1, 'the solver was kept, so its clock ran on'
                handle.setOptionValue('time_limit', limit)
                handle.clearSolver()
                handle.run()
                assert handle.getModelStatus() == highspy.HighsModelStatus.kTimeLimit, (
                    'HiGHS now limits each run by itself, so `_limit_the_next_run` lengthens the limit: drop it'
                )

        @pytest.mark.parametrize('start', [pytest.param('previous', id='carried-on'), pytest.param(None, id='cold')])
        @pytest.mark.parametrize(
            ('solver_name', 'options'),
            [
                pytest.param('highs', {'mip_max_nodes': 1}, id='highs'),
                pytest.param('gurobi', {'NodeLimit': 0, 'Heuristics': 0}, id='gurobi'),
                pytest.param('xpress', {'maxnode': 1, 'heuremphasis': 0}, id='xpress'),
            ],
        )
        def test_a_model_whose_search_stopped_at_a_limit_is_solved_again(
            self, solver_name: str, options: dict, start: str | None
        ) -> None:
            """Xpress holds a stopped search presolved and refused every change to it, so the next solve raised (#2487)."""
            pytest.importorskip(LIBRARY[solver_name])
            spec, sources = _market_split()
            with sps.build(spec, sources) as model:
                model.solve(solver_name=solver_name, solver_options=options).close()
                for factor in (2.0, 3.0):
                    model.update({'c': sources['c'].with_columns(pl.col('value') * factor)})
                    with model.solve(solver_name=solver_name, solver_options=options, start=start) as result:
                        assert not result.has_primal, 'the search is stopped again before its first solution'
                assert model.metrics().solver_instances == 1, 'the solver was kept, so it is the stopped one'

        def test_a_highs_time_limit_does_not_grow_with_each_search(self):
            """A search for integers has a clock of its own, so the time earlier solves took is not added to its limit."""
            limit = 0.2
            with sps.build(*_market_split()) as model:
                for _ in range(4):
                    start = time.perf_counter()
                    with model.solve(start=None, solver_options={'time_limit': limit}) as result:
                        took = time.perf_counter() - start
                        assert result.termination_condition == 'time_limit', 'the search is long enough to be stopped'
            assert took < 5 * limit, (
                f'the fourth search took {took:.2f} s, where one that adds the clock takes 8 limits'
            )
