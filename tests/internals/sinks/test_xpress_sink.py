"""What only the ``xpress`` sink does: a slack for an activity, a control to forget a solve, a second status axis, from the inside: these tests patch a function or read a private name."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest

import specsolve as sps
from specsolve._sinks.xpress import Xpress
from tests.models import BUSY_DISPATCH, LP, SOS_DATA, VERTEX, sos_best, sos_spec

xpress = pytest.importorskip('xpress', reason='the xpress sink needs the [xpress] extra')


def _tables(spec: Any, sources: Any) -> Any:
    """The tables a sink is handed, which outlive the build they came from."""
    with sps.build(spec, sources) as model:
        return model._built.tables


def _solved(**attributes: int) -> Any:
    """What `Xpress._solve` reads off a problem whose solve left *attributes*."""
    problem = SimpleNamespace(optimize=lambda: None, attributes=SimpleNamespace(**attributes))
    return Xpress._solve(SimpleNamespace(handle=problem), None, None)  # type: ignore[arg-type]


class TestWhatXpressTakesAndAnswers:
    def test_a_set_reaches_the_solver_natively(self) -> None:
        """``sos`` is listed, so the sets reach the solver as sets, by its own count and the enumerated optimum."""
        problem = Xpress(_tables(sos_spec(2), SOS_DATA)).handle
        assert int(problem.attributes.sets) == 2, 'both declared sets reached the solver as sets'
        problem.optimize()
        assert float(problem.attributes.objval) == pytest.approx(sos_best(2))

    def test_a_solve_that_errored_is_not_reported_as_unknown(self) -> None:
        """A failure and a model nobody solved differ on the second status axis; no solve fails reliably, so a probe."""
        failed = _solved(solvestatus=2, solstatus=0)
        assert failed.termination_condition == 'internal_solver_error'
        assert failed.status == 'error'
        assert not failed.has_primal

        unsolved = _solved(solvestatus=0, solstatus=0)
        assert unsolved.termination_condition == 'unknown', 'nothing solved yet is not a solver failure'


class TestStartingOptionsAndLoading:
    def test_forgetting_makes_the_next_solve_start_cold(self) -> None:
        """A re-solve that kept the basis does no simplex work, and one after ``start(None)`` does the first one's."""
        tables = _tables(*BUSY_DISPATCH.inputs)
        session = Xpress(tables)
        try:
            session.run(tables)
            cold = int(session.handle.attributes.simplexiter)
            assert cold > 0, 'the model must make the simplex work, or this is unobservable'

            session.run(tables)
            assert int(session.handle.attributes.simplexiter) == 0, 'a re-solve that kept the basis has nothing to do'

            session.start(None)
            session.run(tables)
            assert int(session.handle.attributes.simplexiter) == cold, (
                'start(None) must send the next solve back to scratch'
            )
        finally:
            session.close()

    def test_a_basis_is_loaded_in_the_row_statuses_xpress_itself_reports(self) -> None:
        """A basis read from Xpress and loaded back is the one Xpress holds, row by row and column by column."""
        tables = _tables(*VERTEX.inputs)
        first = Xpress(tables)
        try:
            basis = first.run(tables, basis=True).basis
            native_rows, native_columns = first.handle.getBasis()
        finally:
            first.close()
        assert basis is not None

        fresh = Xpress(tables)
        try:
            fresh.start(basis)
            loaded_rows, loaded_columns = fresh.handle.getBasis()
        finally:
            fresh.close()
        assert list(loaded_rows) == list(native_rows), 'the rows go back in the statuses they were read in'
        assert list(loaded_columns) == list(native_columns), 'and the columns'

    def test_solver_options_reach_xpress(self) -> None:
        """Forwarded verbatim, in the solver's own vocabulary — a control name here."""
        problem = Xpress(_tables(*LP.inputs), solver_options={'timelimit': 42}).handle
        assert int(problem.controls.timelimit) == 42, 'the option did not reach the problem'

    def test_constructing_xpress_loads_the_model_and_stops(self) -> None:
        """The handoff `bench/` measures: a loaded problem, unsolved."""
        tables = _tables(*LP.inputs)
        problem = Xpress(tables).handle
        assert (problem.attributes.rows, problem.attributes.cols) == (tables.row_count, tables.column_count)
        assert int(problem.attributes.solvestatus) == 0, 'constructing Xpress loads the model and does not solve it'
