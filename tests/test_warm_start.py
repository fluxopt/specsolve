"""What a re-solve begins from, and the machinery under it.

**The public half** is `solve(start=...)`. A model keeps the solver loaded with
it between solves, and by default each solve carries on from the last one;
`start=None` begins from nothing, and an answer given is matched by coordinate.
`solver_instances` says whether the model was handed over again, and the iteration count
says whether the work survived.

**The sink half** is `Solver.start_from_basis(basis)` and `start_from_values(values)`. A carried basis
starts the simplex at the optimum, an incumbent bounds the search, and a start
that does not span the model is refused. `tests/test_start.py` holds the
public `start=` above them.

Iteration counts are deterministic, so none of this needs an idle box.
"""

from __future__ import annotations

from typing import Any

import polars as pl
import pytest

import specsolve as sps
from specsolve._sinks import SOLVERS
from specsolve._sinks.solver import Basis
from specsolve.errors import NoSolutionError
from tests.models import (
    BUSY_DISPATCH,
    BUSY_DISPATCH_CAPPED,
    BUSY_GENERATORS,
    BUSY_SNAPSHOTS,
    ITEMS,
    KNAPSACK,
    SIMPLEX_ITERATIONS,
    busy_sources,
    knapsack_sources,
)

# ---------------------------------------------------------------------------
# models: an LP big enough to make the simplex work, and a MIP
# ---------------------------------------------------------------------------


def _tables(spec: dict[str, Any], given: dict[str, Any]) -> Any:
    """*model*'s solver tables, read off it built on *given*."""
    with sps.build(spec, given) as built:
        return built._built.tables


class TestACarriedBasisIsWarm:
    """A carried basis is warm where a fresh session is cold."""

    def test_a_carried_basis_starts_at_the_optimum_not_from_scratch(self, solver_name):
        """The same tables in a fresh session: cold works, warm starts done.

        Sink-level on purpose — the iteration counters are the members' own, so
        this is where warmth is observable rather than inferred from timing.
        """
        tables = _tables(*BUSY_DISPATCH.inputs)
        member = SOLVERS[solver_name]
        first = member(tables)
        try:
            basis = first.run(tables, basis=True).basis
            cold = SIMPLEX_ITERATIONS[solver_name](first)
        finally:
            first.close()

        assert cold > 0, 'the model must make the simplex work, or warmth would be unobservable'
        assert basis is not None, 'an LP solve leaves a basis to carry'

        fresh = member(tables)
        try:
            fresh.start_from_basis(basis)
            fresh.run(tables)
            assert SIMPLEX_ITERATIONS[solver_name](fresh) == 0, (
                'a carried basis starts at the optimum, not from scratch'
            )
        finally:
            fresh.close()

    def test_a_carried_basis_answers_what_the_cold_session_answered(self, solver_name):
        """A carry moves the route, never the answer — the oracle for the carry."""
        tables = _tables(*BUSY_DISPATCH.inputs)
        member = SOLVERS[solver_name]
        first = member(tables)
        try:
            cold = first.run(tables, basis=True)
        finally:
            first.close()
        assert cold.basis is not None

        fresh = member(tables)
        try:
            fresh.start_from_basis(cold.basis)
            warm = fresh.run(tables)
            assert warm.objective == pytest.approx(cold.objective), 'the carried basis reached a different optimum'
            assert warm.primal.to_list() == pytest.approx(cold.primal.to_list()), 'and a different vertex'
        finally:
            fresh.close()


def _matched(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Every start the engine lays onto a build by coordinate, named by how."""
    from specsolve._engine import readback

    calls: list[str] = []
    for name in ('matched_basis', 'matched_values'):
        original = getattr(readback, name)

        def spied(*args: Any, _original: Any = original, _name: str = name, **kwargs: Any) -> Any:
            calls.append(_name)
            return _original(*args, **kwargs)

        monkeypatch.setattr(readback, name, spied)
    return calls


class TestWhatAReSolveBeginsFrom:
    """Nothing, or the answer before it."""

    def test_a_re_solve_with_no_start_begins_from_nothing_on_the_solver_still_loaded(self, solver_name):
        """The solver kept shows up as `solver_instances`, the work forgotten as the iteration count."""
        with sps.build(*BUSY_DISPATCH.inputs) as model:
            first = model.solve(solver_name=solver_name)
            scratch = SIMPLEX_ITERATIONS[solver_name](model._solver)
            assert scratch > 0, 'the model must make the simplex work, or none of this is observable'

            again = model.solve(solver_name=solver_name, start=None)
            assert model.metrics().solver_instances == 1, 'the loaded solver is kept'
            assert SIMPLEX_ITERATIONS[solver_name](model._solver) == scratch, (
                'it forgets the work it did, so it repeats the first solve iteration for iteration'
            )
            assert again.objective == pytest.approx(first.objective)

    def test_a_re_solve_carries_on_in_the_solver_by_default(self, solver_name, monkeypatch):
        """Nothing is read or matched: the solver still holds where the last solve ended."""
        with sps.build(*BUSY_DISPATCH.inputs) as model:
            first = model.solve(solver_name=solver_name)
            scratch = SIMPLEX_ITERATIONS[solver_name](model._solver)
            matched = _matched(monkeypatch)

            carried = model.solve(solver_name=solver_name)
            assert SIMPLEX_ITERATIONS[solver_name](model._solver) < scratch, (
                'carrying the last solve on must cost less work than starting over, or it buys nothing'
            )
            assert model.metrics().solver_instances == 1, 'carrying on keeps the solver too'
            assert not matched, 'the solver still holds the answer, so nothing is laid onto the build'
            assert carried.objective == pytest.approx(first.objective), 'a start moves the route, never the answer'

    @pytest.mark.parametrize(
        'last', [pytest.param(True, id='the-last-answer'), pytest.param(False, id='an-older-answer')]
    )
    def test_an_answer_given_is_matched(self, monkeypatch, last):
        """An answer given as `start=` is laid onto the build by coordinate, even the model's last."""
        with sps.build(*BUSY_DISPATCH.inputs) as model:
            given = model.solve(outputs={'basis'})
            if not last:
                model.solve()
            matched = _matched(monkeypatch)
            model.solve(start=given)
        assert matched == ['matched_basis'], 'the answer starts the solve from its basis'

    def test_the_default_begins_from_nothing_once_an_update_loads_the_solver_again(self, monkeypatch):
        """A snapshot fewer changes the structure, so the solver it would carry on in is gone, and nothing is matched."""
        with sps.build(*BUSY_DISPATCH.inputs) as model:
            model.solve()
            model.update(busy_sources(BUSY_SNAPSHOTS[:-1]))
            matched = _matched(monkeypatch)
            again = model.solve()
            assert model.metrics().solver_instances == 2, 'the update loaded the solver again'
        assert not matched, 'the default reads and matches nothing'
        assert again.has_primal

    @pytest.mark.parametrize(
        'last', [pytest.param(True, id='the-last-answer'), pytest.param(False, id='an-older-answer')]
    )
    def test_a_start_from_an_answer_with_no_values_is_refused(self, last):
        """An infeasible answer gives nothing to start from, whether or not it is the model's last."""
        with sps.build(*BUSY_DISPATCH.inputs) as model:
            sources = busy_sources()
            infeasible = model.update({'load': sources['load'].with_columns(pl.col('value') * 100)}).solve()
            assert not infeasible.has_primal, 'a load past every generator leaves no values'
            if not last:
                model.solve()
            with pytest.raises(NoSolutionError):
                model.solve(start=infeasible)


class TestTheMixedIntegerArm:
    """No valid basis survives one, and the incumbent crosses instead."""

    def test_a_mixed_integer_solve_carries_an_incumbent_not_a_basis(self, solver_name):
        tables = _tables(*KNAPSACK.inputs)
        member = SOLVERS[solver_name]
        first = member(tables)
        try:
            before = first.run(tables, basis=True)
        finally:
            first.close()

        assert before.basis is None, 'a solved MIP leaves no valid basis on any solver'
        assert before.primal is not None, 'what crosses a MIP rebuild is the incumbent'

        fresh = member(tables)
        try:
            fresh.start_from_values(before.primal.to_numpy())
            assert fresh.run(tables).objective == pytest.approx(before.objective), (
                'an incumbent bounds the search, never the answer'
            )
        finally:
            fresh.close()


SHAPES = [
    pytest.param(
        *BUSY_DISPATCH.inputs,
        (BUSY_DISPATCH.spec, busy_sources(BUSY_SNAPSHOTS, BUSY_GENERATORS[:5])),
        id='a column short',
    ),
    pytest.param(
        *BUSY_DISPATCH.inputs,
        BUSY_DISPATCH_CAPPED.inputs,
        id='rows extra under the same columns',
    ),
    pytest.param(
        *KNAPSACK.inputs,
        (KNAPSACK.spec, knapsack_sources(ITEMS[:8])),
        id='an incumbent for other items',
    ),
]


def _carried(solver_name: str, spec: dict[str, Any], given: dict[str, Any]) -> Any:
    """What one solve of *spec* leaves to start another, the session closed behind it: a basis, else the incumbent."""
    tables = _tables(spec, given)
    session = SOLVERS[solver_name](tables)
    try:
        answer = session.run(tables, basis=True)
        return answer.basis if answer.basis is not None else answer.primal.to_numpy()
    finally:
        session.close()


class _Refusing:
    """A HiGHS handle refusing the named hint call — the probe for the `_took` guard.

    Nothing reachable from the tables makes the real handle refuse a
    span-checked hint.
    """

    def __init__(self, handle: Any, call: str) -> None:
        self._handle = handle
        self._call = call

    def __getattr__(self, name: str) -> Any:
        if name == self._call:
            import highspy

            return lambda *hint: highspy.HighsStatus.kError
        return getattr(self._handle, name)


HINTS = [
    pytest.param(*BUSY_DISPATCH.inputs, 'setBasis', id='a basis'),
    pytest.param(*KNAPSACK.inputs, 'setSolution', id='an incumbent'),
]


class TestRefusals:
    """Everything checkable is checked, and everything else is the caller's."""

    @pytest.mark.parametrize(('spec', 'given', 'other'), SHAPES)
    def test_a_start_for_a_differently_shaped_model_is_refused(self, solver_name, spec, given, other):
        """A basis and an incumbent are positional, so a wrong span is a start about a different model.

        The engine lays a start out on the build it warms, so this guards the family
        against an engine that did not.
        """
        carried = _carried(solver_name, spec, given)
        other_spec, other_given = other
        tables = _tables(other_spec, other_given)
        session = SOLVERS[solver_name](tables)
        try:
            with pytest.raises(sps.errors.SpecsolveError, match='carries'):
                session.start_from_basis(carried) if isinstance(carried, Basis) else session.start_from_values(carried)
        finally:
            session.close()

    @pytest.mark.parametrize(('spec', 'given', 'call'), HINTS)
    def test_a_hint_the_solver_refuses_is_loud_not_a_silent_cold_start(self, spec, given, call):
        """The `_took` guard: a refused hint raises instead of solving cold."""
        tables = _tables(spec, given)
        member = SOLVERS['highs']
        session = member(tables)
        try:
            answer = session.run(tables, basis=True)
            session._handle = _Refusing(session._handle, call)
            with pytest.raises(sps.errors.SpecsolveError, match='refused'):
                session.start_from_basis(answer.basis) if answer.basis is not None else session.start_from_values(
                    answer.primal.to_numpy()
                )
        finally:
            session.close()
