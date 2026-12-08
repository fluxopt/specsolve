"""The solve outcome and the record it leaves, with linopy as the oracle of its vocabulary."""

from __future__ import annotations

import ast
import inspect
import random
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, NamedTuple

import numpy as np
import polars as pl
import pytest

import specsolve as sps
from specsolve._answer.records import _column_types
from specsolve._answer.status import STATUS_TO_TERMINATION_CONDITIONS, SolveStatus
from specsolve._sinks.capabilities import Capabilities
from specsolve._sinks.gurobi import _CONDITION_OF_GUROBI_STATUS, _LINOPY_DIVERGENCES
from specsolve._sinks.highs import _CONDITION_OF_HIGHS_STATUS
from specsolve._sinks.solver import Basis, SolveAnswer, Solver
from specsolve._sinks.xpress import _CONDITION_OF_SOL_STATUS
from specsolve.errors import NoSolutionError
from specsolve.types import Metrics, Record
from tests.models import INFEASIBLE, LP, MIP

if TYPE_CHECKING:
    from specsolve._sinks.tables import SinkTables
    from tests.models import Model

LIBRARY = {'highs': 'highspy', 'gurobi': 'gurobipy', 'xpress': 'xpress'}

#: An integer column twice of which cannot be odd: a mixed-integer model with no optimum.
ODD = {
    'dimensions': {'i': {'dtype': 'int'}},
    'variables': {'x': {'dims': ['i'], 'domain': 'integer', 'bounds': {'lower': 0, 'upper': 10}}},
    'constraints': {'odd': {'dims': [], 'expression': '2 * sum(x) == 3'}},
    'objective': {'sense': 'minimize', 'expression': 'sum(x)'},
}

#: An integer column and nothing else, whose relaxation reaches the optimum.
RELAXED = {
    'dimensions': {'i': {'dtype': 'int'}},
    'variables': {'x': {'dims': ['i'], 'domain': 'integer', 'bounds': {'lower': 0, 'upper': 10}}},
    'objective': {'sense': 'maximize', 'expression': 'sum(x)'},
}


@pytest.fixture(scope='module')
def knapsack():
    """A MIP big enough that HiGHS does not finish it instantly."""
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


def _toll_market() -> tuple[dict[str, Any], dict[str, Any]]:
    """Forty labels, each a nonconvex quadratic where `toll < 0.25`, and one linear row: no column is an integer."""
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


def _linopy_condition_map(
    solver: str,
    node: type[ast.expr],
    attribute: str,
    value_node: type[ast.expr] | None = None,
    value_attribute: str | None = None,
) -> dict[Any, Any]:
    """linopy's ``CONDITION_MAP`` for *solver*, read out of its source: a local inside a method, so nothing to import.

    Each solver spells the map differently, so the node types and the attributes holding key and value are arguments.
    """
    solvers = pytest.importorskip('linopy.solvers')
    tree = ast.parse(inspect.getsource(solvers))
    cls = next((n for n in ast.walk(tree) if isinstance(n, ast.ClassDef) and n.name == solver), None)
    assert cls is not None, f'linopy no longer has a {solver} solver class — re-verify the copy by hand'
    literals = [
        n.value
        for n in ast.walk(cls)
        if isinstance(n, (ast.AnnAssign, ast.Assign)) and 'CONDITION_MAP' in ast.dump(n)
        if isinstance(n.value, ast.Dict)
    ]
    assert literals, f'linopy no longer defines {solver}.CONDITION_MAP as a dict literal — re-verify by hand'
    values, value_of = value_node or node, value_attribute or attribute
    return {
        getattr(key, attribute): getattr(value, value_of)
        for key, value in zip(literals[0].keys, literals[0].values, strict=True)
        if isinstance(key, node) and isinstance(value, values)
    }


class TestLinopyAsTheOracleForTheVocabulary:
    def test_every_word_a_sink_reports_is_linopys_and_rolls_up_as_linopy_does(self):
        """``ok`` means values worth reading, not optimality: a run stopped at a time limit still has an incumbent."""
        every = set().union(*STATUS_TO_TERMINATION_CONDITIONS.values())
        assert set(_CONDITION_OF_SOL_STATUS.values()) <= every, 'the xpress sink adds to linopy, never contradicts it'
        assert 'internal_solver_error' in every, 'the condition the second axis reports is linopy vocabulary'
        assert set(_CONDITION_OF_GUROBI_STATUS.values()) <= every, 'a gurobi divergence stays inside the vocabulary'
        assert [SolveStatus(c).is_ok for c in ('optimal', 'time_limit', 'suboptimal', 'infeasible', 'unbounded')] == [
            True,
            True,
            True,
            False,
            False,
        ], 'an incumbent is ok, an infeasible or unbounded stop is not'

        constants = pytest.importorskip('linopy.constants')
        theirs = {
            status.value: {condition.value for condition in conditions}
            for status, conditions in constants.STATUS_TO_TERMINATION_CONDITION_MAP.items()
        }
        assert {k: set(v) for k, v in STATUS_TO_TERMINATION_CONDITIONS.items()} == theirs

    @pytest.mark.parametrize(
        ('solver', 'node', 'attribute', 'ours', 'divergences'),
        [
            pytest.param('Highs', ast.Attribute, 'attr', _CONDITION_OF_HIGHS_STATUS, frozenset(), id='highs'),
            pytest.param(
                'Gurobi', ast.Constant, 'value', _CONDITION_OF_GUROBI_STATUS, _LINOPY_DIVERGENCES, id='gurobi'
            ),
        ],
    )
    def test_a_sinks_mapping_matches_linopy_where_it_claims_to(self, solver, node, attribute, ours, divergences):
        """The copy, minus the exceptions ``_LINOPY_DIVERGENCES`` declares, each of which still diverges."""
        theirs = _linopy_condition_map(solver, node, attribute)
        assert set(theirs) == set(ours), f'linopy and this package no longer cover the same {solver} status codes'
        for code, condition in theirs.items():
            if code in divergences:
                assert ours[code] != condition, f'linopy now agrees on status {code} — drop it from the divergences'
            else:
                assert ours[code] == condition

    def test_the_xpress_mapping_matches_linopy(self):
        """Copied key for key, with nothing claimed as an exception."""
        xpress = pytest.importorskip('xpress', reason='the xpress sink needs the [xpress] extra')
        theirs = _linopy_condition_map('Xpress', ast.Attribute, 'attr', ast.Constant, 'value')
        assert theirs, 'linopy no longer spells its Xpress map as SolStatus attributes against strings'
        assert {
            int(xpress.SolStatus[name]): condition for name, condition in theirs.items()
        } == _CONDITION_OF_SOL_STATUS


class TestTheRecordOfASolve:
    def test_a_result_hands_back_the_row_its_archive_writes_and_an_absent_objective_is_null(self, tmp_path):
        """`result.record` is the record as a value; a directory per case is a table, where an absent number is null."""
        for case in (LP, MIP, INFEASIBLE):
            with sps.solve(*case.inputs, archive=tmp_path / case.name) as result:
                record = result.record
            written = Record(**pl.read_parquet(tmp_path / case.name / 'answer' / 'record.parquet').row(0, named=True))
            assert record == written._replace(specsolve_run=None), f'{case}: the property and the file are one row'
            assert sps.read_archive(tmp_path / case.name).record == written, f'{case}: and a read reads it back'
            assert (record.objective is None) == (not record.has_primal), 'null where nothing was reached, never nan'

        out = tmp_path / INFEASIBLE.name / 'answer'
        assert sorted(path.name for path in out.iterdir()) == [
            'format.json',
            'metrics.parquet',
            'record.parquet',
            'spec.yaml',
        ], 'the record, its cost, the spec and the layout it is in; no values, so no primal/, dual/ or expression/'

        table = pl.read_parquet(tmp_path / '*' / 'answer' / 'record.parquet')
        assert table['objective'].null_count() == 1, 'one of the three cases reached no objective'
        assert table['objective'].is_nan().sum() == 0, 'and it is written as no value rather than as nan'
        assert table['objective'].mean() == table.filter('has_primal')['objective'].mean(), (
            'so the mean over the cases is the mean over the ones that solved'
        )

    def test_solver_options_reach_the_solver_and_a_limit_with_no_incumbent_is_ok_but_unreadable(self, knapsack):
        """Forwarded verbatim, the way linopy's are: without `time_limit=0` this model solves to optimality."""
        with sps.solve(*knapsack, solver_options={'time_limit': 0.0}) as result:
            assert result.termination_condition == 'time_limit'
            assert result.is_ok, "linopy's rollup says the run was not an error"
            assert not result.has_primal, 'but nothing was found'
            assert result.objective != result.objective, 'nan, not 0.0'
            with pytest.raises(NoSolutionError, match='time_limit'):
                result.primal('x')
        with sps.solve(*knapsack) as result:
            assert result.termination_condition == 'optimal'
            assert result.is_ok
            assert result.has_primal
            assert result.primal('x')['value'].sum() > 0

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

    def test_a_record_column_that_names_no_written_type_is_refused_at_import(self):
        """The schema is derived from `Record`, so a column added to it cannot skip declaring one."""

        class Unwritable(NamedTuple):
            when: bytes

        with pytest.raises(sps.errors.SpecsolveError, match='_WRITTEN_AS'):
            _column_types(Unwritable)

        for row_type in (Record, Metrics):
            assert tuple(_column_types(row_type)) == row_type._fields, (
                f'and {row_type.__name__} derives all of its own, so a field nothing writes fails at import'
            )


class TestWhatAnAnswerKeepsOfTheSearch:
    """The bound a search proved and its gap, kept only where the solve defines them."""

    @pytest.mark.parametrize('sense', ['maximize', 'minimize'])
    @pytest.mark.parametrize('solver_name', sorted(LIBRARY))
    def test_a_mixed_integer_solve_records_the_bound_it_proved_and_its_gap(
        self, knapsack, solver_name: str, sense: str
    ):
        """The bound is the solver's own, on the objective the record holds, its `+ 1e9` constant included."""
        pytest.importorskip(LIBRARY[solver_name])
        spec, sources = knapsack
        sign = '' if sense == 'maximize' else '-'
        objective = {'sense': sense, 'expression': f'{sign}sum(x * w, over=i) + 1000000000'}
        with sps.solve({**spec, 'objective': objective}, sources, solver_name) as result:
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

    @pytest.mark.parametrize(
        ('model', 'solver_name', 'options', 'termination', 'objective'),
        [
            *(pytest.param(LP.inputs, s, None, 'optimal', 140.0, id=f'a-linear-solve-on-{s}') for s in sorted(LIBRARY)),
            *(
                pytest.param((ODD, {'i': [0, 1]}), s, None, 'infeasible', None, id=f'an-infeasible-mip-on-{s}')
                for s in sorted(LIBRARY)
            ),
            pytest.param(
                (RELAXED, {'i': [0]}), 'highs', {'solve_relaxation': True}, 'optimal', 10.0, id='highs-relaxation-only'
            ),
        ],
    )
    def test_a_solve_with_no_search_records_no_bound_and_no_gap(
        self, model, solver_name, options, termination, objective
    ):
        """No branch-and-bound: read anyway, HiGHS reports 0.0 and Xpress -1e40, finite numbers that bound nothing."""
        pytest.importorskip(LIBRARY[solver_name])
        with sps.solve(*model, solver_name, solver_options=options) as result:
            record = result.record
        assert (record.termination_condition, record.dual_bound, record.optimality_gap) == (termination, None, None)
        assert record.objective == pytest.approx(objective), 'the objective reached, or none where there is none'

    @pytest.mark.parametrize(
        ('model', 'solver_name', 'options', 'termination', 'has_primal'),
        [
            pytest.param(
                _toll_market, 'gurobi', {'NodeLimit': 5}, 'terminated_by_limit', True, id='nonconvex-node-limit'
            ),
            pytest.param(
                _toll_market, 'gurobi', {'MIPGap': 0.05}, 'optimal', True, id='nonconvex-optimal-within-a-gap'
            ),
            pytest.param(
                _market_split, 'highs', {'mip_max_nodes': 1}, 'terminated_by_limit', False, id='highs-at-the-root'
            ),
            pytest.param(
                _market_split,
                'gurobi',
                {'NodeLimit': 0, 'Heuristics': 0},
                'terminated_by_limit',
                False,
                id='gurobi-at-the-root',
            ),
        ],
    )
    def test_a_search_keeps_the_bound_it_proved_and_a_gap_only_beside_a_solution(
        self, model, solver_name, options, termination: str, has_primal: bool
    ) -> None:
        """Gurobi searches a nonconvex model spatially, and a root relaxation bounds the optimum before any solution."""
        pytest.importorskip(LIBRARY[solver_name])
        with sps.solve(*model(), solver_name, solver_options=options) as result:
            record = result.record
        assert (record.termination_condition, record.has_primal) == (termination, has_primal)
        assert record.dual_bound is not None, 'the search proved a bound'
        if has_primal:
            assert record.dual_bound > record.objective, 'a maximum bounded from above, short of closing the gap'
            assert record.optimality_gap == pytest.approx(
                (record.dual_bound - record.objective) / abs(record.objective)
            ), 'the gap between the two numbers the record holds'
        else:
            assert record.optimality_gap is None, 'no objective to measure it against'


class _Answering(Solver):
    """A library that answers every question, whatever the solve concluded, so only `Solver.run` holds the rules."""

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

    def _load(self, tables: SinkTables) -> None:
        pass

    def _push(self, tables: SinkTables) -> None:
        pass

    def _change_coefficients(self, rows: np.ndarray, cols: np.ndarray, values: np.ndarray) -> None:
        pass

    def _basis(self) -> tuple[np.ndarray, np.ndarray]:
        self.asked.append('basis')
        return np.zeros(self._column_count, dtype=np.int8), np.zeros(self._row_count, dtype=np.int8)

    def _start_from_basis(self, basis: Basis) -> None:
        pass

    def _start_from_values(self, values: Any) -> None:
        pass

    def _solve(self, tables: SinkTables) -> SolveStatus:
        return self._status

    def _objective(self, tables: SinkTables) -> float:
        self.asked.append('objective')
        return 0.0

    def _primal(self) -> pl.Series:
        return self._zeros('primal', self._column_count)

    def _dual(self) -> pl.Series:
        return self._zeros('dual', self._row_count)

    def _activity(self) -> pl.Series:
        return self._zeros('activity', self._row_count)

    def _dual_bound(self, tables: SinkTables) -> float | None:
        self.asked.append('dual_bound')
        return self._bound

    def _dual_ray(self) -> pl.Series:
        return self._zeros('dual_ray', self._row_count)

    def infeasible_subsystem(self) -> None:
        return None

    def forget(self) -> None:
        pass

    @property
    def handle(self) -> None:
        return None

    def close(self) -> None:
        pass


def _answered(
    case: Model, status: SolveStatus, bound: float = 90.0, *, basis: bool = True
) -> tuple[_Answering, SolveAnswer]:
    """`_Answering` over *case*, and what its `Solver.run` hands back."""
    with sps.build(*case.inputs) as model:
        tables = model._built.tables
        solver = _Answering(tables, status, bound)
        return solver, solver.run(tables, basis=basis)


#: What every solve that left a primal is read for.
_SOLUTION = {'objective', 'primal', 'activity'}

_NO_PRIMAL = {'has_primal': False}


class TestWhatTheSolverIsAsked:
    @pytest.mark.parametrize(
        ('case', 'status', 'basis', 'asked'),
        [
            pytest.param(LP, SolveStatus('optimal'), True, _SOLUTION | {'dual', 'basis', 'dual_bound'}, id='an-lp'),
            pytest.param(
                LP, SolveStatus('optimal'), False, _SOLUTION | {'dual', 'dual_bound'}, id='no-basis-asked-for'
            ),
            pytest.param(MIP, SolveStatus('optimal'), True, _SOLUTION | {'dual_bound'}, id='a-discrete-model'),
            pytest.param(MIP, SolveStatus('time_limit'), True, _SOLUTION | {'dual_bound'}, id='a-limit-on-a-solution'),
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
        """Read anyway, Gurobi hands back an empty dual vector for a MIP with no rows and Xpress a trivial basis."""
        solver, answer = _answered(case, status, basis=basis)
        assert set(solver.asked) == asked, 'a reader the status and the model rule out is never called'
        fields = {'dual', 'basis', 'dual_ray', 'dual_bound'}
        carried = {field for field in fields if getattr(answer, field) is not None}
        assert carried == asked & fields, 'the answer carries what the solve defines, whatever the library answered'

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
        _, answer = _answered(MIP, status, reported)
        assert answer.dual_bound == kept, 'a number that bounds nothing reads as no bound, never as 0, inf or nan'
