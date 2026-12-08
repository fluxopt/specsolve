"""The irreducible infeasible subsystem of the last solve, read back by entry and coordinate."""

from __future__ import annotations

import polars as pl

import specsolve as sps
from specsolve.errors import SpecsolveError
from tests.models import INFEASIBLE_SUBSYSTEM_SHORT, INFEASIBLE_SUBSYSTEM_SOURCES, SHORT

#: ``2 * sum(u) == 3`` has a real solution and no integer one.
INTEGER = {
    'dimensions': {'tech': {'dtype': 'str'}},
    'variables': {'u': {'dims': ['tech'], 'domain': 'integer', 'bounds': {'lower': 0, 'upper': 10}}},
    'constraints': {
        'odd': {'dims': [], 'expression': 'sum(2 * u, over=tech) == 3'},
        'spare': {'dims': ['tech'], 'expression': 'u <= 9'},
    },
    'objective': {'sense': 'minimize', 'expression': 'sum(u)'},
}


class TestWhatTheSubsystemNames:
    def test_the_subsystem_is_the_row_and_the_bounds_that_conflict_in_the_last_solve(self, solver_name: str) -> None:
        """Snapshot 1 asks 200 of two technologies capped at 100 and 50; new numbers move the conflict with them."""
        with sps.build(INFEASIBLE_SUBSYSTEM_SHORT, INFEASIBLE_SUBSYSTEM_SOURCES) as model:
            assert model.solve(solver_name).termination_condition == 'infeasible'
            found = model.infeasible_subsystem()
            model.update({'demand': pl.DataFrame({'snapshot': [0, 1], 'value': [200.0, 60.0]})})
            model.solve(solver_name)
            assert model.metrics().solver_instances == 1, 'only numbers moved, so the solver kept the model'
            moved = model.infeasible_subsystem()

        assert list(found.constraints) == ['balance'], 'ramp and its 1000 are slack, so only the balance row conflicts'
        assert found.constraints['balance'].to_dicts() == [{'snapshot': 1, 'sense': '==', 'constant': 200.0}], (
            'snapshot 0 asks 60, which either technology delivers, so it is not in the subsystem'
        )
        assert list(found.bounds) == ['p'], 'p is the only variable'
        assert found.bounds['p'].to_dicts() == [
            {'snapshot': 1, 'tech': 'gas', 'bound': 'upper', 'value': 100.0},
            {'snapshot': 1, 'tech': 'wind', 'bound': 'upper', 'value': 50.0},
        ], 'both caps at snapshot 1, in label order, and no lower bound: the shortfall is on the upper side'
        assert str(found).splitlines() == [
            'balance[snapshot=1] == 200',
            'p[snapshot=1, tech=gas] <= 100 (upper bound)',
            'p[snapshot=1, tech=wind] <= 50 (upper bound)',
        ], 'one line per member, constraints first, then bounds, each at its coordinate'
        assert moved.constraints['balance'].to_dicts() == [{'snapshot': 0, 'sense': '==', 'constant': 200.0}], (
            'the shortfall is at snapshot 0 now'
        )

    def test_two_rows_that_conflict_with_no_bound_between_them(self, solver_name: str) -> None:
        """A conflict no bound takes part in, which HiGHS's default search, a check of bounds alone, misses."""
        with sps.build(*SHORT.inputs) as model:
            model.solve(solver_name)
            found = model.infeasible_subsystem()
        assert {name: table.to_dicts() for name, table in found.constraints.items()} == {
            'demand': [{'snapshot': 0, 'sense': '>=', 'constant': 3.0}],
            'limit': [{'snapshot': 0, 'sense': '<=', 'constant': 1.0}],
        }, 'snapshot 0 asks at least 3 and at most 1; snapshot 1 is slack'
        assert not found.bounds, "p's lower bound of zero is not needed for the conflict"

    def test_a_discrete_model_names_the_row_where_the_solver_finds_one(self, solver_name: str) -> None:
        """Integrality is what makes ``odd`` fail, and no sink reports it: the row is the whole report."""
        with sps.build(INTEGER, {'tech': pl.DataFrame({'tech': ['gas', 'wind']})}) as model:
            assert model.solve(solver_name).termination_condition == 'infeasible'
            try:
                found = model.infeasible_subsystem()
            except SpecsolveError as refused:
                assert solver_name == 'highs', f'{solver_name} searches with integrality, so it finds the row'
                assert 'gurobi' in str(refused), 'the refusal names a sink that does find one'
                return
        assert list(found.constraints) == ['odd'], 'spare is slack'
        assert found.constraints['odd'].to_dicts() == [{'sense': '==', 'constant': 3.0}], (
            'a scalar row has no dimensions'
        )
