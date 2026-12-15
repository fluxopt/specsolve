"""The solve outcome and the record it leaves, with linopy as the oracle of its vocabulary."""

from __future__ import annotations

import inspect
import random
import re
from typing import TYPE_CHECKING, Any, NamedTuple

import polars as pl
import pytest

import specsolve as sps
from specsolve._answer import STATUS_TO_TERMINATION_CONDITIONS, SolveStatus
from specsolve._answer.records import _column_types
from specsolve._sinks.gurobi import _CONDITION_OF_GUROBI_STATUS
from specsolve._sinks.highs import _CONDITION_OF_HIGHS_STATUS
from specsolve._sinks.xpress import _CONDITION_OF_SOL_STATUS
from specsolve.errors import NoSolutionError
from specsolve.types import Metrics, Record
from tests.models import HARD_KNAPSACK, INFEASIBLE, INFEASIBLE_MIP, INTEGER_NO_ROWS, KNAPSACK, LP

if TYPE_CHECKING:
    from pathlib import Path

LIBRARY = {'highs': 'highspy', 'gurobi': 'gurobipy', 'xpress': 'xpress'}


def _market_split() -> tuple[dict[str, Any], dict[str, Any]]:
    """Three equalities over thirty binaries: a solution is rare, so a solve stopped at its root has none yet."""
    random.seed(1)
    m, n = 3, 30
    a = pl.DataFrame([{'k': k, 'i': i, 'value': float(random.randint(0, 99))} for k in range(m) for i in range(n)])
    spec = {
        'dimensions': {'i': {'dtype': 'int'}, 'k': {'dtype': 'int'}},
        'parameters': {'a': {'dims': ['k', 'i']}, 'rhs': {'dims': ['k']}, 'c': {'dims': ['i']}},
        'variables': {'x': {'dims': ['i'], 'domain': 'binary'}},
        'constraints': {'split': {'dims': ['k'], 'expression': 'sum(a * x, over=i) == rhs'}},
        'objective': {'sense': 'maximize', 'expression': 'sum(c * x, over=i)'},
    }
    rhs = a.group_by('k', maintain_order=True).agg(pl.col('value').sum() // 2)
    c = pl.DataFrame({'i': list(range(n)), 'value': [float(random.randint(1, 50)) for _ in range(n)]})
    return spec, {'i': list(range(n)), 'k': list(range(m)), 'a': a, 'rhs': rhs, 'c': c}


#: Where the gurobi sink's status map departs from linopy's, and why.
_LINOPY_DIVERGENCES = {
    10: 'SOLUTION_LIMIT stopped early after n incumbents; linopy calls it optimal',
    16: 'WORK_LIMIT is a limit, not a solver failure; linopy calls it internal_solver_error',
    17: 'MEM_LIMIT is the resource_interrupt linopy itself maps kMemoryLimit to on HiGHS',
}


class TestLinopyAsTheOracleForTheVocabulary:
    def test_every_word_a_sink_reports_is_linopys_and_rolls_up_as_linopy_does(self) -> None:
        """``ok`` means values worth reading, not optimality: a run stopped at a time limit still has an incumbent."""
        every = set().union(*STATUS_TO_TERMINATION_CONDITIONS.values())
        assert set(_CONDITION_OF_SOL_STATUS.values()) <= every, 'the xpress sink adds to linopy, never contradicts it'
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
        assert literal, f'linopy no longer spells {solver}.CONDITION_MAP as a dict literal — re-verify the copy by hand'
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
    def test_a_result_hands_back_the_row_its_archive_writes_and_an_absent_objective_is_null(
        self, tmp_path: Path
    ) -> None:
        """`result.record` is the record as a value; where nothing was reached the objective is null, never nan (#2386)."""
        with sps.solve(*INFEASIBLE.inputs, archive=tmp_path / 'case') as result:
            record = result.record
        written = Record(**pl.read_parquet(tmp_path / 'case' / 'answer' / 'record.parquet').row(0, named=True))
        assert record == written._replace(specsolve_run=None), 'the property and the file are one row'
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
        assert (record.dual_bound, record.optimality_gap) == pytest.approx(expected), 'no bound or objective, no gap'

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

    @pytest.mark.parametrize('sense', ['maximize', 'minimize'])
    def test_a_mixed_integer_solve_records_the_bound_it_proved_and_its_gap(self, sense: str) -> None:
        """The bound is the solver's own, on the objective the record holds, its `+ 1e9` constant included."""
        sign = '' if sense == 'maximize' else '-'
        objective = {'sense': sense, 'expression': f'{sign}sum(take * worth) + 1000000000'}
        with sps.solve({**KNAPSACK.spec, 'objective': objective}, HARD_KNAPSACK) as result:
            record = result.record
        assert record.termination_condition == 'optimal'
        assert record.objective is not None
        assert record.dual_bound is not None, 'the search proved a bound'
        proved = record.dual_bound >= record.objective if sense == 'maximize' else record.dual_bound <= record.objective
        assert proved or record.dual_bound == pytest.approx(record.objective, rel=1e-9), 'the bound lies beyond'
        assert record.dual_bound == pytest.approx(record.objective, rel=1e-3), 'a bound off by the 1e9 constant shows'
        assert record.optimality_gap == pytest.approx(
            abs(record.objective - record.dual_bound) / abs(record.objective)
        ), 'one formula, over the two numbers the record holds'

    @pytest.mark.parametrize(
        ('model', 'solver_name', 'options', 'termination', 'objective'),
        [
            *(pytest.param(LP.inputs, s, None, 'optimal', 140.0, id=f'a-linear-solve-on-{s}') for s in sorted(LIBRARY)),
            pytest.param(INFEASIBLE_MIP.inputs, 'highs', None, 'infeasible', None, id='infeasible-mip'),
            pytest.param(INTEGER_NO_ROWS.inputs, 'highs', {'solve_relaxation': True}, 'optimal', 20.0, id='relaxation'),
        ],
    )
    def test_a_solve_with_no_search_records_no_bound_and_no_gap(
        self, model: tuple, solver_name: str, options: dict | None, termination: str, objective: float | None
    ) -> None:
        """No branch-and-bound: read anyway, HiGHS reports 0.0 and Xpress -1e40, finite numbers that bound nothing."""
        pytest.importorskip(LIBRARY[solver_name])
        with sps.solve(*model, solver_name=solver_name, solver_options=options) as result:
            record = result.record
        assert (record.termination_condition, record.dual_bound, record.optimality_gap) == (termination, None, None), (
            'a run with no search proves no bound and no gap'
        )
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
