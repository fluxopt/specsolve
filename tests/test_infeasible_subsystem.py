"""The irreducible infeasible subsystem of the last solve, read back by entry and coordinate.

``SHORT`` asks more of its second snapshot than both technologies deliver: that balance row against two upper bounds.
"""

from __future__ import annotations

import polars as pl
import pytest

import specsolve as sps
from specsolve.errors import SpecsolveError
from specsolve.types import InfeasibleSubsystem
from tests.models import INFEASIBLE_SUBSYSTEM_SHORT, INFEASIBLE_SUBSYSTEM_SOURCES

#: The columns a caller reads beside the dimensions.
SENSE, BOUND, VALUE = InfeasibleSubsystem.SENSE, InfeasibleSubsystem.BOUND, 'value'

#: *SHORT* with whole units: ``2 * sum(p) == 3`` has a real solution and no
#: integer one.
INTEGER = {
    'dimensions': {'tech': {'dtype': 'str'}},
    'variables': {'u': {'dims': ['tech'], 'domain': 'integer', 'bounds': {'lower': 0, 'upper': 10}}},
    'constraints': {
        'odd': {'dims': [], 'expression': 'sum(2 * u, over=tech) == 3'},
        'spare': {'dims': ['tech'], 'expression': 'u <= 9'},
    },
    'objective': {'sense': 'minimize', 'expression': 'sum(u)'},
}

INTEGER_SOURCES = {'tech': pl.DataFrame({'tech': ['gas', 'wind']})}


#: Two rows that cannot both hold at snapshot 0, with no bound in the argument.
TWO_ROWS = {
    'dimensions': {'snapshot': {'dtype': 'int', 'ordered': True}},
    'parameters': {'need': {'dims': ['snapshot']}, 'cap': {'dims': ['snapshot']}},
    'variables': {'p': {'dims': ['snapshot'], 'bounds': {'lower': 0}}},
    'constraints': {
        'demand': {'dims': ['snapshot'], 'expression': 'p >= need'},
        'limit': {'dims': ['snapshot'], 'expression': 'p <= cap'},
    },
    'objective': {'sense': 'minimize', 'expression': 'sum(p)'},
}

TWO_ROWS_SOURCES = {
    'snapshot': pl.DataFrame({'snapshot': [0, 1]}),
    'need': pl.DataFrame({'snapshot': [0, 1], 'value': [3.0, 0.0]}),
    'cap': pl.DataFrame({'snapshot': [0, 1], 'value': [1.0, 5.0]}),
}


class TestWhatTheSubsystemNames:
    def test_the_subsystem_is_the_row_and_the_bounds_that_conflict(self, solver_name: str) -> None:
        """Snapshot 1 asks 200 of two technologies capped at 100 and 50: that row, and those two caps."""
        with sps.build(INFEASIBLE_SUBSYSTEM_SHORT, INFEASIBLE_SUBSYSTEM_SOURCES) as model:
            assert model.solve(solver_name).termination_condition == 'infeasible'
            found = model.infeasible_subsystem()

        assert list(found.constraints) == ['balance'], 'ramp and its 1000 are slack, so only the balance row conflicts'
        assert found.constraints['balance'].to_dicts() == [{'snapshot': 1, SENSE: '==', VALUE: 200.0}], (
            'snapshot 0 asks 60, which either technology delivers, so it is not in the subsystem'
        )
        assert list(found.bounds) == ['p'], 'p is the only variable'
        assert found.bounds['p'].to_dicts() == [
            {'snapshot': 1, 'tech': 'gas', BOUND: 'upper', VALUE: 100.0},
            {'snapshot': 1, 'tech': 'wind', BOUND: 'upper', VALUE: 50.0},
        ], 'both caps at snapshot 1, in label order, and no lower bound: the shortfall is on the upper side'

    def test_two_rows_that_conflict_with_no_bound_between_them(self, solver_name: str) -> None:
        """A conflict no bound takes part in, which HiGHS's default search, a check of bounds alone, misses."""
        with sps.build(TWO_ROWS, TWO_ROWS_SOURCES) as model:
            model.solve(solver_name)
            found = model.infeasible_subsystem()
        assert {name: table.to_dicts() for name, table in found.constraints.items()} == {
            'demand': [{'snapshot': 0, SENSE: '>=', VALUE: 3.0}],
            'limit': [{'snapshot': 0, SENSE: '<=', VALUE: 1.0}],
        }, 'snapshot 0 asks at least 3 and at most 1; snapshot 1 is slack'
        assert not found.bounds, "p's lower bound of zero is not needed for the conflict"

    def test_the_subsystem_prints_one_line_per_member(self) -> None:
        """What a caller reads in a terminal: the row, then each bound, at its coordinate."""
        with sps.build(INFEASIBLE_SUBSYSTEM_SHORT, INFEASIBLE_SUBSYSTEM_SOURCES) as model:
            model.solve()
            printed = str(model.infeasible_subsystem())
        assert printed.splitlines() == [
            'balance[snapshot=1] == 200',
            'p[snapshot=1, tech=gas] <= 100 (upper bound)',
            'p[snapshot=1, tech=wind] <= 50 (upper bound)',
        ], 'constraints first, then bounds, each at its coordinate'

    def test_the_last_solve_is_the_one_explained(self, solver_name: str) -> None:
        """New numbers pushed onto the loaded solver move the conflict, and the subsystem moves with it."""
        with sps.build(INFEASIBLE_SUBSYSTEM_SHORT, INFEASIBLE_SUBSYSTEM_SOURCES) as model:
            model.solve(solver_name)
            model.update({'demand': pl.DataFrame({'snapshot': [0, 1], 'value': [200.0, 60.0]})})
            model.solve(solver_name)
            assert model.metrics().solver_instances == 1, 'only numbers moved, so the solver kept the model'
            found = model.infeasible_subsystem()
        assert found.constraints['balance'].to_dicts() == [{'snapshot': 0, SENSE: '==', VALUE: 200.0}], (
            'the shortfall is at snapshot 0 now'
        )

    def test_a_discrete_model_names_the_row_where_the_solver_finds_one(self, solver_name: str) -> None:
        """Integrality is what makes ``odd`` fail, and no sink reports it: the row is the whole report."""
        with sps.build(INTEGER, INTEGER_SOURCES) as model:
            assert model.solve(solver_name).termination_condition == 'infeasible'
            try:
                found = model.infeasible_subsystem()
            except SpecsolveError as refused:
                assert solver_name == 'highs', f'{solver_name} searches with integrality, so it finds the row'
                assert 'gurobi' in str(refused), 'the refusal names a sink that does find one'
                return
        assert list(found.constraints) == ['odd'], 'spare is slack'
        assert found.constraints['odd'].to_dicts() == [{SENSE: '==', VALUE: 3.0}], 'a scalar row has no dimensions'


def _two_rows_over(dim: str) -> tuple[dict, dict]:
    """A row that asks 3 of a variable capped at 1, over one dimension named *dim*."""
    spec = {
        'dimensions': {dim: {'dtype': 'int', 'ordered': True}},
        'parameters': {'need': {'dims': [dim]}},
        'variables': {'p': {'dims': [dim], 'bounds': {'lower': 0, 'upper': 1}}},
        'constraints': {'demand': {'dims': [dim], 'expression': 'p >= need'}},
        'objective': {'sense': 'minimize', 'expression': 'sum(p)'},
    }
    sources = {dim: pl.DataFrame({dim: [0, 1]}), 'need': pl.DataFrame({dim: [0, 1], 'value': [3.0, 0.0]})}
    return spec, sources


class TestTheColumnsBesideTheDimensions:
    def test_the_columns_of_its_own_are_under_the_reserved_prefix(self) -> None:
        """A name no spec may declare, so no dimension can take it (#2376)."""
        assert (SENSE, BOUND) == ('specsolve_sense', 'specsolve_bound'), 'a column of its own is reserved'

    @pytest.mark.parametrize('dim', ['sense', 'constant', 'bound'])
    def test_a_dimension_may_be_named_like_a_column_the_subsystem_once_wrote(self, dim: str) -> None:
        """Three words the tables once wrote beside the dimensions; a dimension of that name collided with them (#2376)."""
        with sps.build(*_two_rows_over(dim)) as model:
            model.solve()
            found = model.infeasible_subsystem()
        assert found.constraints['demand'].to_dicts() == [{dim: 0, SENSE: '>=', VALUE: 3.0}], (
            'the row at 0, beside its sense'
        )
        assert found.bounds['p'].to_dicts() == [{dim: 0, BOUND: 'upper', VALUE: 1.0}], 'the cap at 0, beside its side'
        assert str(found).splitlines() == [f'demand[{dim}=0] >= 3', f'p[{dim}=0] <= 1 (upper bound)'], (
            'the dimension prints as a coordinate'
        )
