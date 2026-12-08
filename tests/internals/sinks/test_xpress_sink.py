"""What only the ``xpress`` sink does: a slack for an activity, a control to forget a solve, a second status axis.

Every test skips without ``xpress``, whose Community licence refuses a model of more than 5000 rows plus columns.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import polars as pl
import pytest
import yaml

import specsolve as sps
from specsolve._sinks.xpress import Xpress, _status_of
from tests.models import BUSY_DISPATCH, LP, SOS_DATA, VERTEX, sos_best, sos_spec

xpress = pytest.importorskip('xpress', reason='the xpress sink needs the [xpress] extra')


def _tables(spec: Any, sources: Any) -> Any:
    """The tables a sink is handed, which outlive the build they came from."""
    with sps.build(spec, sources) as model:
        return model._built.tables


class TestWhatXpressTakesAndAnswers:
    def test_activity_is_the_row_value_and_not_its_constant(self) -> None:
        """Xpress reports a slack, which the sink takes off the constant; both rows here are slack by a cap."""
        spec = yaml.safe_load("""
        dimensions: {t: {dtype: int, ordered: true}}
        parameters: {cap: {dims: [t]}, price: {dims: [t]}}
        variables: {p: {dims: [t], bounds: {lower: 0, upper: 100}}}
        constraints: {lim: {dims: [t], expression: p <= cap}}
        objective: {sense: minimize, expression: 'sum(p * price, over=t) + 0'}
        """)
        data = {
            't': [0, 1],
            'cap': pl.DataFrame({'t': [0, 1], 'value': [10.0, 20.0]}),
            'price': pl.DataFrame({'t': [0, 1], 'value': [1.0, 2.0]}),
        }
        with sps.solve(spec, data, solver_name='xpress', outputs={'activity'}) as result:
            assert result.activity('lim')['value'].to_list() == pytest.approx([0.0, 0.0]), (
                'activity is the row value at the solution, not the bound it was compared against'
            )

    def test_a_set_reaches_the_solver_natively(self) -> None:
        """``sos`` is listed, so the sets reach the solver as sets, by its own count and the enumerated optimum."""
        problem = Xpress(_tables(sos_spec(2), SOS_DATA)).handle
        assert int(problem.attributes.sets) == 2, 'both declared sets reached the solver as sets'
        problem.optimize()
        assert float(problem.attributes.objval) == pytest.approx(sos_best(2)), 'the enumerated optimum'

    def test_a_solve_that_errored_is_not_reported_as_unknown(self) -> None:
        """A failure and a model nobody solved differ on the second status axis; no solve fails reliably, so a probe."""
        failed = _status_of(SimpleNamespace(attributes=SimpleNamespace(solvestatus=2, solstatus=0)))
        assert failed.termination_condition == 'internal_solver_error'
        assert failed.status == 'error'
        assert not failed.has_primal, 'a failed solve leaves no values'

        unsolved = _status_of(SimpleNamespace(attributes=SimpleNamespace(solvestatus=0, solstatus=0)))
        assert unsolved.termination_condition == 'unknown', 'nothing solved yet is not a solver failure'


class TestStartingOptionsAndLoading:
    def test_forgetting_makes_the_next_solve_start_cold(self) -> None:
        """A re-solve that kept the basis does no simplex work, and one after ``forget()`` does the first one's."""
        tables = _tables(*BUSY_DISPATCH.inputs)
        with Xpress(tables) as session:
            session.run(tables)
            cold = int(session._p.attributes.simplexiter)
            assert cold > 0, 'the model must make the simplex work, or this is unobservable'
            session.run(tables)
            assert int(session._p.attributes.simplexiter) == 0, 'a re-solve that kept the basis has nothing to do'
            session.forget()
            session.run(tables)
            assert int(session._p.attributes.simplexiter) == cold, 'forget() must send the next solve back to scratch'

    def test_a_basis_is_loaded_in_the_row_statuses_xpress_itself_reports(self) -> None:
        """A basis read from Xpress and loaded back is the one Xpress holds, row by row and column by column."""
        tables = _tables(*VERTEX.inputs)
        with Xpress(tables) as first:
            basis = first.run(tables, basis=True).basis
            native = first._p.getBasis()
        assert basis is not None
        with Xpress(tables) as fresh:
            fresh.start_from_basis(basis)
            loaded = fresh._p.getBasis()
        assert [list(statuses) for statuses in loaded] == [list(statuses) for statuses in native], (
            'the rows and the columns go back in the statuses they were read in'
        )

    def test_constructing_xpress_loads_the_model_with_its_options_and_stops(self) -> None:
        """The handoff `bench/` measures: a loaded problem, unsolved, with options forwarded verbatim as controls."""
        tables = _tables(*LP.inputs)
        problem = Xpress(tables, solver_options={'timelimit': 42}).handle
        assert (problem.attributes.rows, problem.attributes.cols) == (tables.row_count, tables.column_count), (
            'every row and column reached the solver'
        )
        assert int(problem.attributes.solvestatus) == 0, 'constructing Xpress loads the model and does not solve it'
        assert int(problem.controls.timelimit) == 42, 'the option did not reach the problem'
