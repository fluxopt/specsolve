"""The irreducible infeasible subsystem of the last solve, read back by entry and coordinate.

``SHORT`` asks more of its second snapshot than both technologies deliver: that balance row against two upper bounds.
"""

from __future__ import annotations

import polars as pl
import pytest

import specsolve as sps
from specsolve.errors import SpecsolveError
from tests.models import INFEASIBLE_SUBSYSTEM_SHORT, INFEASIBLE_SUBSYSTEM_SOURCES

#: The one column a caller reads beside the dimensions.
VALUE = 'value'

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


#: ``p``, at 5 or more, kept under ``q``, at 1 or less: a row and a bound on
#: each side.
BOTH_SIDES = {
    'variables': {
        'p': {'dims': [], 'bounds': {'lower': 5, 'upper': 10}},
        'q': {'dims': [], 'bounds': {'lower': 0, 'upper': 1}},
    },
    'constraints': {'under': {'dims': [], 'expression': 'p - q <= 0'}},
    'objective': {'sense': 'minimize', 'expression': 'p + q'},
}


class TestWhatTheSubsystemNames:
    def test_the_subsystem_is_the_row_and_the_bounds_that_conflict(self, solver_name: str) -> None:
        """Snapshot 1 asks 200 of two technologies capped at 100 and 50: that row, and those two caps."""
        with sps.build(INFEASIBLE_SUBSYSTEM_SHORT, INFEASIBLE_SUBSYSTEM_SOURCES) as model:
            assert model.solve(solver_name=solver_name).termination_condition == 'infeasible'
            found = model.infeasible_subsystem()

        assert list(found.constraints) == ['balance'], 'ramp and its 1000 are slack, so only the balance row conflicts'
        assert found.constraints['balance'].to_dicts() == [{'snapshot': 1, VALUE: 200.0}], (
            'snapshot 0 asks 60, which either technology delivers, so it is not in the subsystem'
        )
        assert found.senses == {'balance': '=='}, 'one sense per constraint'
        assert not found.lower, 'no lower bound: the shortfall is on the upper side'
        assert list(found.upper) == ['p'], 'p is the only variable'
        assert found.upper['p'].to_dicts() == [
            {'snapshot': 1, 'tech': 'gas', VALUE: 100.0},
            {'snapshot': 1, 'tech': 'wind', VALUE: 50.0},
        ], 'both caps at snapshot 1, in label order'

    def test_two_rows_that_conflict_with_no_bound_between_them(self, solver_name: str) -> None:
        """A conflict no bound takes part in, which HiGHS's default search, a check of bounds alone, misses."""
        with sps.build(TWO_ROWS, TWO_ROWS_SOURCES) as model:
            model.solve(solver_name=solver_name)
            found = model.infeasible_subsystem()
        assert {name: table.to_dicts() for name, table in found.constraints.items()} == {
            'demand': [{'snapshot': 0, VALUE: 3.0}],
            'limit': [{'snapshot': 0, VALUE: 1.0}],
        }, 'snapshot 0 asks at least 3 and at most 1; snapshot 1 is slack'
        assert found.senses == {'demand': '>=', 'limit': '<='}, 'each constraint compares its own way'
        assert not found.lower, "p's lower bound of zero is not needed for the conflict"
        assert not found.upper, 'p has no upper bound'

    def test_the_subsystem_prints_one_line_per_member(self) -> None:
        """What a caller reads in a terminal: the row, then each bound, at its coordinate."""
        with sps.build(INFEASIBLE_SUBSYSTEM_SHORT, INFEASIBLE_SUBSYSTEM_SOURCES) as model:
            model.solve()
            printed = str(model.infeasible_subsystem())
        assert printed.splitlines() == [
            'balance[snapshot=1] == 200',
            'p[snapshot=1, tech=gas] <= 100 (upper bound)',
            'p[snapshot=1, tech=wind] <= 50 (upper bound)',
        ], 'constraints first, then lower bounds, then upper bounds, each at its coordinate'

    def test_a_lower_and_an_upper_bound_come_back_in_their_own_tables(self, solver_name: str) -> None:
        """``p`` at least 5 cannot stay under ``q`` at most 1: the row, p's lower bound and q's upper bound (#2376)."""
        with sps.build(BOTH_SIDES, {}) as model:
            assert model.solve(solver_name=solver_name).termination_condition == 'infeasible'
            found = model.infeasible_subsystem()
        assert found.senses == {'under': '<='}, 'the one row, compared its declared way'
        assert {name: table.to_dicts() for name, table in found.lower.items()} == {'p': [{VALUE: 5.0}]}, (
            "p's floor, in the lower table"
        )
        assert {name: table.to_dicts() for name, table in found.upper.items()} == {'q': [{VALUE: 1.0}]}, (
            "q's cap, in the upper table"
        )
        assert str(found).splitlines() == ['under <= 0', 'p >= 5 (lower bound)', 'q <= 1 (upper bound)'], (
            'the row, then the lower bound, then the upper bound'
        )

    def test_the_last_solve_is_the_one_explained(self, solver_name: str) -> None:
        """New numbers pushed onto the loaded solver move the conflict, and the subsystem moves with it."""
        with sps.build(INFEASIBLE_SUBSYSTEM_SHORT, INFEASIBLE_SUBSYSTEM_SOURCES) as model:
            model.solve(solver_name=solver_name)
            model.update({'demand': pl.DataFrame({'snapshot': [0, 1], 'value': [200.0, 60.0]})})
            model.solve(solver_name=solver_name)
            assert model.metrics().solver_instances == 1, 'only numbers moved, so the solver kept the model'
            found = model.infeasible_subsystem()
        assert found.constraints['balance'].to_dicts() == [{'snapshot': 0, VALUE: 200.0}], (
            'the shortfall is at snapshot 0 now'
        )

    def test_a_discrete_model_names_the_row_where_the_solver_finds_one(self, solver_name: str) -> None:
        """Integrality is what makes ``odd`` fail, and no sink reports it: the row is the whole report."""
        with sps.build(INTEGER, INTEGER_SOURCES) as model:
            assert model.solve(solver_name=solver_name).termination_condition == 'infeasible'
            try:
                found = model.infeasible_subsystem()
            except SpecsolveError as refused:
                assert solver_name == 'highs', f'{solver_name} searches with integrality, so it finds the row'
                assert 'gurobi' in str(refused), 'the refusal names a sink that does find one'
                return
        assert list(found.constraints) == ['odd'], 'spare is slack'
        assert found.constraints['odd'].to_dicts() == [{VALUE: 3.0}], 'a scalar row has no dimensions'
        assert found.senses == {'odd': '=='}, 'its sense stands beside it, once'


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
    def test_every_table_is_its_dimensions_and_value(self) -> None:
        """A sense is one per constraint and a side is which table, so no column of its own stands beside a dimension (#2376)."""
        with sps.build(INFEASIBLE_SUBSYSTEM_SHORT, INFEASIBLE_SUBSYSTEM_SOURCES) as model:
            model.solve()
            found = model.infeasible_subsystem()
        tables = [*found.constraints.values(), *found.lower.values(), *found.upper.values()]
        assert tables, 'SHORT has a subsystem'
        assert all(table.columns[-1] == VALUE for table in tables), 'value is the last column of every table'
        assert all(not column.startswith('specsolve_') for table in tables for column in table.columns), (
            'no reserved column reaches a caller'
        )

    @pytest.mark.parametrize('dim', ['sense', 'constant', 'bound'])
    def test_a_dimension_may_be_named_like_a_column_the_subsystem_once_wrote(self, dim: str) -> None:
        """Three words the tables once wrote beside the dimensions; a dimension of that name collided with them (#2376)."""
        with sps.build(*_two_rows_over(dim)) as model:
            model.solve()
            found = model.infeasible_subsystem()
        assert found.constraints['demand'].to_dicts() == [{dim: 0, VALUE: 3.0}], 'the row at 0'
        assert found.upper['p'].to_dicts() == [{dim: 0, VALUE: 1.0}], 'the cap at 0'
        assert str(found).splitlines() == [f'demand[{dim}=0] >= 3', f'p[{dim}=0] <= 1 (upper bound)'], (
            'the dimension prints as a coordinate'
        )
