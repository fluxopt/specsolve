"""The solve outcome, and linopy as its oracle.

`_answer/status.py` copies linopy's status vocabulary spelling for
spelling, and each solver sink copies linopy's own mapping for its solver.
These tests import linopy and compare, so a divergence on either side fails
here.
"""

from __future__ import annotations

import ast
import inspect
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, NamedTuple

import numpy as np
import polars as pl
import pytest

import specsolve as sps
from specsolve._answer.records import Metrics, Record, _column_types
from specsolve._answer.status import STATUS_TO_TERMINATION_CONDITIONS, SolveStatus
from specsolve._sinks import SOLVERS
from specsolve._sinks.capabilities import Capabilities
from specsolve._sinks.gurobi import _CONDITION_OF_GUROBI_STATUS, _LINOPY_DIVERGENCES
from specsolve._sinks.highs import _CONDITION_OF_HIGHS_STATUS
from specsolve._sinks.solver import Basis, SolveAnswer, Solver
from specsolve._sinks.xpress import _CONDITION_OF_SOL_STATUS
from specsolve.errors import NoSolutionError
from tests.models import INFEASIBLE, LP, MIP

if TYPE_CHECKING:
    from specsolve._sinks.tables import SinkTables
    from tests.models import Model


class TestLinopyAsTheOracleForTheVocabulary:
    def test_the_status_rollup_matches_linopy(self):
        constants = pytest.importorskip('linopy.constants')
        theirs = {
            status.value: {condition.value for condition in conditions}
            for status, conditions in constants.STATUS_TO_TERMINATION_CONDITION_MAP.items()
        }
        assert {k: set(v) for k, v in STATUS_TO_TERMINATION_CONDITIONS.items()} == theirs

    def test_the_highs_mapping_matches_linopy(self):
        assert _linopy_condition_map('Highs', ast.Attribute, 'attr') == _CONDITION_OF_HIGHS_STATUS

    def test_the_gurobi_mapping_matches_linopy_where_it_claims_to(self):
        """The copy, minus three declared exceptions.

        linopy's Gurobi map contradicts Gurobi's own documented status codes in
        three places, each listed in ``_LINOPY_DIVERGENCES`` with its reason.
        Everything else still matches, and every declared divergence still
        diverges.
        """
        theirs = _linopy_condition_map('Gurobi', ast.Constant, 'value')
        assert set(theirs) == set(_CONDITION_OF_GUROBI_STATUS), (
            'linopy and this package no longer cover the same Gurobi status codes'
        )
        for code, condition in theirs.items():
            if code in _LINOPY_DIVERGENCES:
                assert _CONDITION_OF_GUROBI_STATUS[code] != condition, (
                    f'linopy now agrees with us on status {code} — drop the key from _LINOPY_DIVERGENCES'
                )
            else:
                assert _CONDITION_OF_GUROBI_STATUS[code] == condition

    def test_the_xpress_mapping_matches_linopy(self):
        """Copied key for key, with nothing claimed as an exception.

        The map is keyed by ``SolStatus`` *value* here and by the enum member
        there, so a member renamed upstream fails here.
        """
        xpress = pytest.importorskip('xpress', reason='the xpress sink needs the [xpress] extra')
        theirs = _linopy_condition_map('Xpress', ast.Attribute, 'attr', ast.Constant, 'value')
        assert theirs, 'linopy no longer spells its Xpress map as SolStatus attributes against strings'
        assert {
            int(xpress.SolStatus[name]): condition for name, condition in theirs.items()
        } == _CONDITION_OF_SOL_STATUS

    def test_the_xpress_sink_adds_to_linopys_answer_rather_than_contradicting_it(self):
        """The xpress sink reads a second axis linopy never looks at, so there is
        nothing to disagree with — and the word it reports still has to be one
        linopy defines.
        """
        every = set().union(*STATUS_TO_TERMINATION_CONDITIONS.values())
        assert set(_CONDITION_OF_SOL_STATUS.values()) <= every
        assert 'internal_solver_error' in every, 'the condition the second axis reports is linopy vocabulary'

    def test_every_gurobi_divergence_stays_inside_linopys_vocabulary(self):
        """Every condition this package reports is one linopy also defines."""
        assert set(_CONDITION_OF_GUROBI_STATUS.values()) <= set().union(*STATUS_TO_TERMINATION_CONDITIONS.values())


def _linopy_condition_map(
    solver: str,
    node: type[ast.expr],
    attribute: str,
    value_node: type[ast.expr] | None = None,
    value_attribute: str | None = None,
) -> dict[Any, Any]:
    """linopy's ``CONDITION_MAP`` for *solver*, read out of its source.

    Each solver spells the map differently, so the node type and the attribute
    holding the value are arguments, and the two sides may differ. The map is
    a local inside a method, so there is nothing to import.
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


#: How each solver's own status names an infeasible stop, which the refusal quotes.
INFEASIBLE_AS_THE_SOLVER_SAYS_IT = {'highs': 'Infeasible', 'gurobi': 'INFEASIBLE', 'xpress': 'INFEASIBLE'}


class TestWhatTheTwoAxesMean:
    def test_ok_means_values_worth_reading_not_optimality(self):
        """A run stopped at a time limit still has an incumbent."""
        assert SolveStatus('optimal').is_ok
        assert SolveStatus('time_limit').is_ok
        assert SolveStatus('suboptimal').is_ok
        assert not SolveStatus('infeasible').is_ok
        assert not SolveStatus('unbounded').is_ok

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
        """The answer of a run that did not solve is the record alone."""
        sps.solve(*INFEASIBLE.inputs, archive=tmp_path / 'infeasible')
        out = tmp_path / 'infeasible' / 'answer'
        assert sorted(path.name for path in out.iterdir()) == [
            'format.json',
            'metrics.parquet',
            'record.parquet',
            'spec.yaml',
        ], 'the record, its cost, the spec and the layout it is in; no values, so no primal/, dual/ or expression/'
        record = pl.read_parquet(out / 'record.parquet')
        assert record.row(0, named=True)['termination_condition'] == 'infeasible'
        assert record['objective'].to_list() == [None], 'no objective was reached, so the column holds none'

    @pytest.mark.parametrize('case', [LP, MIP, INFEASIBLE], ids=str)
    def test_a_result_hands_back_the_row_its_archive_writes(self, case, tmp_path):
        """`result.record` is the record as a value, so reading it needs no archive and no parquet.

        The same row whichever side it is read from: the live result, the file
        the archive holds, and the result `read_archive` reads back off that file,
        the archive adding only its run.
        """
        with sps.solve(*case.inputs, archive=tmp_path / case.name) as result:
            record = result.record
        written = Record(**pl.read_parquet(tmp_path / case.name / 'answer' / 'record.parquet').row(0, named=True))
        assert record == written._replace(specsolve_run=None), 'the property and the file are one row'
        assert sps.read_archive(tmp_path / case.name).record == written, (
            'and a result read back hands back the row it was read from'
        )
        assert (record.objective is None) == (not record.has_primal), 'null where nothing was reached, never nan'

    def test_a_case_that_reached_no_objective_does_not_poison_the_others(self, tmp_path):
        """A directory per case is a table, and in a table an absent number is null.

        nan is a *number* to every aggregate that meets it: one infeasible case
        among a hundred turns the mean of the hundred into nan.
        """
        for name, case in (('solved', LP), ('unsolved', INFEASIBLE)):
            sps.solve(*case.inputs, archive=tmp_path / name)

        table = pl.read_parquet(tmp_path / '*' / 'answer' / 'record.parquet')
        assert table['objective'].null_count() == 1, 'one of the two cases reached no objective'
        assert table['objective'].is_nan().sum() == 0, 'and it is written as no value rather than as nan'
        assert table['objective'].mean() == table.filter('has_primal')['objective'].item(), (
            'so the mean over the cases is the mean over the ones that solved'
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
        """Forwarded verbatim, the way linopy's are. `time_limit=0` is the cheapest
        proof: without it this model solves to optimality."""
        spec, sources = knapsack
        with sps.solve(spec, sources, solver_options={'time_limit': 0.0}) as result:
            assert result.termination_condition == 'time_limit'
        with sps.solve(spec, sources) as result:
            assert result.termination_condition == 'optimal'

    def test_a_time_limit_with_no_incumbent_is_ok_but_unreadable(self, knapsack):
        """The gap `is_ok` alone cannot see.

        A MIP stopped before it found any feasible point rolls up to `ok`;
        `has_primal` carries the solver's own verdict.
        """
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

    def _load(self, tables: SinkTables) -> None:
        pass

    def push(self, tables: SinkTables) -> None:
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


def _answered(case: Model, status: SolveStatus, bound: float = 90.0) -> SolveAnswer:
    """What `Solver.run` hands back from `_Answering` over *case*, with a basis asked for."""
    with sps.build(*case.inputs) as model:
        tables = model._built.tables
        return _Answering(tables, status, bound).run(tables, basis=True)


#: What every solve that left a primal is read for.
_SOLUTION = {'objective', 'primal', 'activity'}

_NO_PRIMAL = {'has_primal': False}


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
        """The bound is the solver's own, on the objective the record holds, constant included.

        The gap is computed here, as `|objective - dual_bound| / |objective|`, so one
        formula holds for every solver, whichever side of the solver the constant was added.
        """
        pytest.importorskip({'highs': 'highspy', 'gurobi': 'gurobipy', 'xpress': 'xpress'}[solver_name])
        with sps.solve(*_knapsack_with_a_constant(knapsack, sense), solver_name) as result:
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
        with sps.solve(*LP.inputs, solver_name) as result:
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
        carried = {field for field in ('dual', 'basis', 'dual_ray', 'dual_bound') if getattr(answer, field) is not None}
        assert carried == kept, 'the answer carries what the solve defines, whatever the library answered'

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
        """A reader that is never called has nothing to get wrong.

        Asked for a basis after branching on a set, Xpress answers with a trivial one.
        """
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
        """Gurobi searches a nonconvex model spatially, though no column is an integer, and proves a bound.

        Gated on `IsMIP`, the bound was dropped on gurobipy 14.0.0, which leaves it at 0 on a continuous model.
        """
        pytest.importorskip('gurobipy')
        with sps.solve(*_toll_market(), 'gurobi', solver_options=options) as result:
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
        """The root relaxation bounds the optimum before any solution exists, so a limit there leaves a bound and no gap."""
        pytest.importorskip({'highs': 'highspy', 'gurobi': 'gurobipy'}[solver_name])
        with sps.solve(*_market_split(), solver_name, solver_options=options) as result:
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
        with sps.solve(spec, {'i': [0, 1]}, solver_name) as result:
            record = result.record
        assert (record.termination_condition, record.dual_bound) == ('infeasible', None), (
            'no bound on what has no optimum'
        )

    def test_highs_solving_only_the_relaxation_records_no_bound(self):
        """`solve_relaxation=True` skips the MIP search, and HiGHS leaves `mip_dual_bound` at 0 then.

        Recorded, that 0 claimed a bound of 0 on a maximum of 10: no bound at all. HiGHS says no search
        ran with `mip_node_count == -1`.
        """
        spec = {
            'dimensions': {'i': {'dtype': 'int'}},
            'variables': {'x': {'dims': ['i'], 'domain': 'integer', 'bounds': {'lower': 0, 'upper': 10}}},
            'objective': {'sense': 'maximize', 'expression': 'sum(x)'},
        }
        with sps.solve(spec, {'i': [0]}, 'highs', solver_options={'solve_relaxation': True}) as result:
            record = result.record
        assert (record.objective, record.dual_bound, record.optimality_gap) == (10.0, None, None), (
            'the relaxation reached the optimum, and proved no bound a search would have'
        )
