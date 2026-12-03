"""What only the ``xpress`` sink does.

That it answers the shared cases as HiGHS does is `test_solver_conformance.py`'s
claim. Where a value *is* asserted here it comes from
``examples/ports/references.json``.

Every test skips without ``xpress``. Its wheel carries a Community licence,
active on import, that refuses a model whose rows *plus* columns exceed 5000;
the one port over it is named in ``OVER_THE_XPRESS_LIMIT``.

Where this sink differs from the other two: the objective's constant is a
*column*, discarding a solve is a control rather than a call, and an unsolved
problem hands back a trivial basis where Gurobi refuses one.
"""

from __future__ import annotations

from typing import Any

import polars as pl
import pytest

import specsolve as sps
from specsolve._sinks.xpress import Xpress
from specsolve.errors import NoSolutionError, SpecsolveError
from tests.conftest import expanded, port_sources
from tests.models import INFEASIBLE, LP, MAX, MIP, SOS_DATA, sos_best, sos_spec

xpress = pytest.importorskip('xpress', reason='the xpress sink needs the [xpress] extra')


#: `osemosys_utopia` builds 10,857 rows plus columns against the Community
#: licence's 5,000.
OVER_THE_XPRESS_LIMIT = {'osemosys_utopia'}


def test_every_port_reaches_its_reference_optimum_on_xpress(port: dict[str, Any]) -> None:
    """``test_ports.py``'s corpus, solved by the third solver.

    The one assertion here no part of this package produced. A sink that
    mis-loads the matrix — an entry's first row off by one, a sense inverted —
    still reaches *a* number; this is what that number is checked against.
    """
    if port['name'] in OVER_THE_XPRESS_LIMIT:
        pytest.skip(f'{port["name"]} exceeds the bundled xpress licence — see OVER_THE_XPRESS_LIMIT')
    with sps.solve(expanded(port['spec'], 'piecewise'), port_sources(port['name']), solver_name='xpress') as result:
        assert result.is_ok, f'{port["name"]} did not solve: {result.status}'
        assert result.objective == pytest.approx(port['objective'], rel=port['rtol'])


def test_an_infeasible_solve_is_refused_in_xpress_wording() -> None:
    with (
        sps.solve(*INFEASIBLE.inputs, solver_name='xpress') as result,
        pytest.raises(NoSolutionError, match='INFEASIBLE'),
    ):
        result.primal('p')


def test_a_mixed_integer_model_has_no_duals() -> None:
    """Xpress refuses the read rather than handing back zeros, and the refusal
    is the answer — a zero vector would be indistinguishable from real prices."""
    with (
        sps.solve(*MIP.inputs, solver_name='xpress') as result,
        pytest.raises(SpecsolveError, match='mixed-integer'),
    ):
        result.dual('budget')


def test_the_objective_constant_rides_on_the_model_not_the_answer() -> None:
    """The one quantity this sink spells as a *column*.

    Xpress carries it as the objective coefficient of column ``-1``, negated,
    where the other two sinks set an attribute — so a sign error here is a
    model that solves and answers wrong by a constant.
    """
    with sps.solve(*MAX.inputs, solver_name='xpress') as result:
        assert result.objective == pytest.approx(12.0), 'cap 3 + cap 4, plus the declared 5'


def test_forgetting_makes_the_next_solve_start_cold() -> None:
    """``keepbasis``, not ``problem.reset()``, which clears the problem itself.

    A re-solve that kept the basis does no simplex work, and one that forgot it
    does the same work as the first.
    """
    from tests.test_warm_start import DISPATCH, SNAPSHOTS, dispatch_sources

    with sps.build(DISPATCH, dispatch_sources() | {'snapshot': SNAPSHOTS}) as model:
        tables = model._built.tables
    session = Xpress(tables)
    try:
        session.run(tables)
        cold = int(session._p.attributes.simplexiter)
        assert cold > 0, 'the model must make the simplex work, or this is unobservable'

        session.run(tables)
        assert int(session._p.attributes.simplexiter) == 0, 'a re-solve that kept the basis has nothing to do'

        session.forget()
        session.run(tables)
        assert int(session._p.attributes.simplexiter) == cold, 'forget() must send the next solve back to scratch'
    finally:
        session.close()


def test_solver_options_reach_xpress() -> None:
    """Forwarded verbatim, in the solver's own vocabulary — a control name here."""
    spec, data = LP.inputs
    with sps.build(spec, data) as model:
        tables = model._built.tables
    problem = Xpress(tables, solver_options={'timelimit': 42}).handle
    assert int(problem.controls.timelimit) == 42, 'the option did not reach the problem'


def test_constructing_xpress_loads_the_model_and_stops() -> None:
    """The handoff `bench/` measures: a loaded problem, unsolved."""
    spec, data = LP.inputs
    with sps.build(spec, data) as model:
        tables = model._built.tables
    problem = Xpress(tables).handle
    assert (problem.attributes.rows, problem.attributes.cols) == (tables.row_count, tables.column_count)
    assert int(problem.attributes.solvestatus) == 0, 'constructing Xpress loads the model and does not solve it'


def test_a_set_reaches_the_solver_natively() -> None:
    """``sos`` is listed, so the family hands the sets over as sets — asserted
    on the enumerated optimum, plus the count the solver itself reports."""
    with sps.build(sos_spec(2), SOS_DATA) as model:
        tables = model._built.tables
    problem = Xpress(tables).handle
    assert int(problem.attributes.sets) == 2, 'both declared sets reached the solver as sets'
    problem.optimize()
    assert float(problem.attributes.objval) == pytest.approx(sos_best(2))


#: A model whose optimum leaves a row **slack**. Every model in ``tests.models``
#: binds every constraint, so ``rhs - slack`` and ``rhs`` agree there and the
#: subtraction is invisible — this is the model that separates them.
SLACK = {
    'dimensions': {'t': {'dtype': 'int', 'ordered': True}},
    'parameters': {'cap': {'dims': ['t']}, 'price': {'dims': ['t']}},
    'variables': {'p': {'dims': ['t'], 'bounds': {'lower': 0, 'upper': 100}}},
    'constraints': {'lim': {'dims': ['t'], 'expression': 'p <= cap'}},
    'objective': {'sense': 'minimize', 'expression': 'sum(p * price, over=t) + 0'},
}

SLACK_DATA = {
    't': [0, 1],
    'cap': pl.DataFrame({'t': [0, 1], 'value': [10.0, 20.0]}),
    'price': pl.DataFrame({'t': [0, 1], 'value': [1.0, 2.0]}),
}


def test_activity_is_the_row_value_and_not_its_right_hand_side() -> None:
    """A non-binding row, which no model in ``tests.models`` has.

    Xpress reports a *slack* and this sink subtracts it from the right-hand
    side to recover the row's own value. Here the minimum parks both variables
    at 0 against caps of 10 and 20, so activity and rhs differ by the whole of
    each bound.
    """
    with sps.solve(SLACK, SLACK_DATA, solver_name='xpress', outputs={'activity'}) as result:
        assert result.activity('lim')['value'].to_list() == pytest.approx([0.0, 0.0]), (
            'activity is the row value at the solution, not the bound it was compared against'
        )


def test_a_solve_that_errored_is_not_reported_as_unknown() -> None:
    """The second axis, which linopy's map does not read.

    A unit probe rather than a solve, since the suite cannot make the Optimizer
    *fail* reliably. A failure and a model nobody solved do not arrive as the
    same word.
    """
    from types import SimpleNamespace

    from specsolve._sinks.xpress import _status_of

    failed = _status_of(SimpleNamespace(attributes=SimpleNamespace(solvestatus=2, solstatus=0)))
    assert failed.termination_condition == 'internal_solver_error'
    assert failed.status == 'error'
    assert not failed.has_primal

    unsolved = _status_of(SimpleNamespace(attributes=SimpleNamespace(solvestatus=0, solstatus=0)))
    assert unsolved.termination_condition == 'unknown', 'nothing solved yet is not a solver failure'


def test_the_missing_extra_is_named(monkeypatch: pytest.MonkeyPatch) -> None:
    """A caller without the package is told which extra to install, once —
    the same sentence whether the refusal lands early or at the import."""
    monkeypatch.setattr(Xpress, 'requires', ('xpress_not_installed',))
    assert not Xpress.is_available()
    with pytest.raises(ModuleNotFoundError, match=r'\[xpress\] extra'):
        sps.solve(*LP.inputs, solver_name='xpress')


def test_a_basis_is_loaded_in_the_row_statuses_xpress_itself_reports() -> None:
    """A basis read from Xpress and loaded back is the one Xpress holds, row by row and column by column.

    Which side of its slack a nonbasic row names is not observable here: Xpress
    puts the slack at its one finite bound on load, whichever side it was given.
    """
    from tests.test_basis import SPEC

    with sps.build(SPEC, {}) as model:
        tables = model._built.tables
    first = Xpress(tables)
    try:
        basis = first.run(tables, basis=True).basis
        native_rows, native_columns = first._p.getBasis()
    finally:
        first.close()
    assert basis is not None

    fresh = Xpress(tables)
    try:
        fresh.start_from_basis(basis)
        loaded_rows, loaded_columns = fresh._p.getBasis()
    finally:
        fresh.close()
    assert list(loaded_rows) == list(native_rows), 'the rows go back in the statuses they were read in'
    assert list(loaded_columns) == list(native_columns), 'and the columns'
