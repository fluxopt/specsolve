"""The solve outcome, and linopy as its oracle, from the inside: these tests patch a function or read a private name."""

from __future__ import annotations

import ast
import inspect
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, NamedTuple

import numpy as np
import polars as pl
import pytest

import specsolve as sps
from specsolve._answer import STATUS_TO_TERMINATION_CONDITIONS, SolveStatus
from specsolve._answer.records import _column_types
from specsolve._sinks.gurobi import _CONDITION_OF_GUROBI_STATUS
from specsolve._sinks.highs import _CONDITION_OF_HIGHS_STATUS
from specsolve._sinks.solver import Basis, SolveAnswer, Solver
from specsolve._sinks.tables import Capabilities
from specsolve._sinks.xpress import _CONDITION_OF_SOL_STATUS
from specsolve.types import Metrics, Record
from tests.models import LP, MIP

if TYPE_CHECKING:
    from specsolve._sinks.tables import SinkTables
    from tests.models import Model

#: Where the gurobi sink's status map departs from linopy's, and why.
_LINOPY_DIVERGENCES = {
    10: 'SOLUTION_LIMIT stopped early after n incumbents; linopy calls it optimal',
    16: 'WORK_LIMIT is a limit, not a solver failure; linopy calls it internal_solver_error',
    17: 'MEM_LIMIT is the resource_interrupt linopy itself maps kMemoryLimit to on HiGHS',
}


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
        """The copy, minus the exceptions ``_LINOPY_DIVERGENCES`` declares, each of which still diverges."""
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
        """Copied key for key, with nothing claimed as an exception."""
        xpress = pytest.importorskip('xpress', reason='the xpress sink needs the [xpress] extra')
        theirs = _linopy_condition_map('Xpress', ast.Attribute, 'attr', ast.Constant, 'value')
        assert theirs, 'linopy no longer spells its Xpress map as SolStatus attributes against strings'
        assert {
            int(xpress.SolStatus[name]): condition for name, condition in theirs.items()
        } == _CONDITION_OF_SOL_STATUS

    def test_the_xpress_sink_adds_to_linopys_answer_rather_than_contradicting_it(self):
        """The xpress sink reads a second axis linopy never looks at, so there is nothing to disagree with — and the
        word it reports still has to be one linopy defines.
        """
        every = set().union(*STATUS_TO_TERMINATION_CONDITIONS.values())
        assert set(_CONDITION_OF_SOL_STATUS.values()) <= every
        assert 'internal_solver_error' in every, 'the condition the second axis reports is linopy vocabulary'

    def test_every_gurobi_divergence_stays_inside_linopys_vocabulary(self):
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


class TestWhatTheTwoAxesMean:
    def test_ok_means_values_worth_reading_not_optimality(self):
        """A run stopped at a time limit still has an incumbent."""
        assert SolveStatus('optimal').is_ok
        assert SolveStatus('time_limit').is_ok
        assert SolveStatus('suboptimal').is_ok
        assert not SolveStatus('infeasible').is_ok
        assert not SolveStatus('unbounded').is_ok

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

    def _load(self, tables: SinkTables) -> tuple[None, Any]:
        return None, lambda: None

    def _push(self, tables: SinkTables, rows: np.ndarray, cols: np.ndarray, values: np.ndarray) -> None:
        pass

    def _start_from_basis(self, basis: Basis) -> None:
        pass

    def _start_from_values(self, values: Any) -> None:
        pass

    def _solve(self, tables: SinkTables) -> SolveStatus:
        return self._status

    def _solution(self, tables: SinkTables, *, dual: bool, basis: bool) -> tuple[float, Any, Any, Any, Any]:
        self.asked.append('solution')
        statuses = None
        if basis:
            self.asked.append('basis')
            statuses = np.zeros(self._column_count, dtype=np.int8), np.zeros(self._row_count, dtype=np.int8)
        return (
            0.0,
            self._zeros('primal', self._column_count),
            self._zeros('activity', self._row_count),
            self._zeros('dual', self._row_count) if dual else None,
            statuses,
        )

    def _dual_bound(self, tables: SinkTables) -> float | None:
        self.asked.append('dual_bound')
        return self._bound

    def _dual_ray(self) -> pl.Series:
        return self._zeros('dual_ray', self._row_count)

    def infeasible_subsystem(self) -> None:
        return None

    def forget(self) -> None:
        pass


def _answered(case: Model, status: SolveStatus, bound: float = 90.0) -> SolveAnswer:
    """What `Solver.run` hands back from `_Answering` over *case*, with a basis asked for."""
    with sps.build(*case.inputs) as model:
        tables = model._built.tables
        return _Answering(tables, status, bound).run(tables, basis=True)


#: What every solve that left a primal is read for.
_SOLUTION = {'solution', 'primal', 'activity'}

_NO_PRIMAL = {'has_primal': False}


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
