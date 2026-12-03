"""What ``Solver.run`` asks a solver for, by how the solve ended and whether the model branches.

No library runs here. A stand-in answers whatever it is asked and records each
ask, so a value ``run`` has no business reading shows up as an ask.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
import polars as pl
import pytest

import specsolve as sps
from specsolve._answer.status import SolveStatus
from specsolve._sinks.solver import Solver
from tests.conftest import CASES

if TYPE_CHECKING:
    from specsolve._sinks.tables import SinkTables

#: What every solve that left a primal is read for.
SOLUTION = {'objective', 'primal', 'activity'}

NO_PRIMAL = {'has_primal': False}


class Asked(Solver):
    """A member that ends every solve as it was told to, answers every reader, and records each ask."""

    name = 'asked'

    def __init__(self, tables: SinkTables, status: SolveStatus, bound: float = 90.0) -> None:
        self.asked: list[str] = []
        self._status, self._bound = status, bound
        super().__init__(tables)

    def _vector(self, what: str, length: int) -> pl.Series:
        self.asked.append(what)
        return pl.zeros(length, dtype=pl.Float64, eager=True)

    def _solve(self, tables: SinkTables) -> SolveStatus:
        return self._status

    def _objective(self, tables: SinkTables) -> float:
        self.asked.append('objective')
        return 1.0

    def _primal(self) -> pl.Series:
        return self._vector('primal', self._columns)

    def _duals(self) -> pl.Series:
        return self._vector('dual', self._rows)

    def _activity(self) -> pl.Series:
        return self._vector('activity', self._rows)

    def dual_ray(self) -> pl.Series:
        return self._vector('dual_ray', self._rows)

    def _basis(self) -> tuple[np.ndarray, np.ndarray]:
        self.asked.append('basis')
        return np.zeros(self._columns, dtype=np.int8), np.zeros(self._rows, dtype=np.int8)

    def dual_bound(self, tables: SinkTables) -> float:
        self.asked.append('dual_bound')
        return self._bound

    def _load(self, tables: SinkTables) -> None: ...
    def push(self, tables: SinkTables) -> None: ...
    def _start_from_basis(self, basis: Any) -> None: ...
    def _start_from_values(self, values: Any) -> None: ...
    def infeasible_subsystem(self) -> None: ...
    def forget(self) -> None: ...
    def close(self) -> None: ...

    @property
    def handle(self) -> None:
        return None


def _held(answer: Any) -> set[str]:
    """The names of the values *answer* holds: every field that is not ``None``, and an objective that is not ``nan``."""
    fields = ('primal', 'dual', 'activity', 'dual_ray', 'basis', 'dual_bound')
    reached = {'objective'} if answer.objective == answer.objective else set()
    return reached | {name for name in fields if getattr(answer, name) is not None}


@pytest.mark.parametrize(
    ('case', 'status', 'basis', 'asked'),
    [
        pytest.param('LP', SolveStatus('optimal'), True, SOLUTION | {'dual', 'basis'}, id='a-linear-optimum'),
        pytest.param('LP', SolveStatus('optimal'), False, SOLUTION | {'dual'}, id='a-basis-nobody-asked-for'),
        pytest.param('MIP', SolveStatus('optimal'), True, SOLUTION | {'dual_bound'}, id='a-mixed-integer-optimum'),
        pytest.param(
            'MIP', SolveStatus('time_limit'), True, SOLUTION | {'dual_bound'}, id='a-search-stopped-on-a-solution'
        ),
        pytest.param(
            'MIP', SolveStatus('time_limit', **NO_PRIMAL), True, {'dual_bound'}, id='a-search-stopped-before-a-solution'
        ),
        pytest.param(
            'LP', SolveStatus('time_limit', **NO_PRIMAL), True, set(), id='a-linear-solve-stopped-before-a-solution'
        ),
        pytest.param('LP', SolveStatus('infeasible', **NO_PRIMAL), True, {'dual_ray'}, id='an-infeasible-linear-model'),
        pytest.param(
            'MIP', SolveStatus('infeasible', **NO_PRIMAL), True, {'dual_ray'}, id='an-infeasible-mixed-integer-model'
        ),
        pytest.param('MIP', SolveStatus('unbounded', **NO_PRIMAL), True, set(), id='an-unbounded-mixed-integer-model'),
        pytest.param('MIP', SolveStatus('internal_solver_error', **NO_PRIMAL), True, set(), id='a-solve-that-errored'),
    ],
)
def test_run_asks_a_solver_only_for_what_the_answer_may_hold(
    case: str, status: SolveStatus, basis: bool, asked: set[str]
) -> None:
    with sps.build(*CASES[case]) as model:
        tables = model._built.tables
        solver = Asked(tables, status)
        answer = solver.run(tables, basis=basis)
    assert set(solver.asked) == asked, 'a reader the status and the model rule out is never called'
    assert _held(answer) == asked, 'the answer holds what was read and nothing else'


@pytest.mark.parametrize(
    ('reported', 'kept'),
    [
        pytest.param(90.0, 90.0, id='a-finite-bound'),
        pytest.param(float('inf'), None, id='no-bound-proved-yet'),
        pytest.param(float('-inf'), None, id='no-bound-proved-yet-on-a-minimisation'),
        pytest.param(float('nan'), None, id='a-nan-bound'),
    ],
)
def test_run_keeps_only_a_finite_bound(reported: float, kept: float | None) -> None:
    with sps.build(*CASES['MIP']) as model:
        tables = model._built.tables
        answer = Asked(tables, SolveStatus('optimal'), bound=reported).run(tables)
    assert answer.dual_bound == kept, 'a bound the solver has not proved reads as no bound, never as inf or nan'
