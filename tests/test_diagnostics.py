"""What the build reports about itself: omissions, clocks, magnitudes, sparsity."""

from __future__ import annotations

import polars as pl
import pytest

import specsolve as sps
from tests.conftest import SOLVER_VECTOR_LOAD, SOLVER_VECTOR_SPEC
from tests.differential import RTOL, differential

#: Three constraints that differ only in scale. `badly_scaled` spans nine orders of
#: magnitude, `signed` carries `ordinary`'s coefficients negated, and one cost is negative.
SCALING = {
    'dimensions': {'unit': {'dtype': 'str'}},
    'parameters': {'small': {'dims': ['unit']}, 'large': {'dims': ['unit']}, 'cost': {'dims': ['unit']}},
    'variables': {'p': {'dims': ['unit'], 'bounds': {'lower': 0, 'upper': 10}}},
    'constraints': {
        'ordinary': {'dims': ['unit'], 'expression': 'p * small >= 1'},
        'badly_scaled': {'dims': ['unit'], 'expression': 'p * large <= 10000000'},
        'signed': {'dims': ['unit'], 'expression': '0 - p * small >= -100'},
    },
    'objective': {'sense': 'minimize', 'expression': 'sum(p * cost, over=unit)'},
}

SCALING_SOURCES = {
    'unit': ['a', 'b'],
    'small': pl.DataFrame({'unit': ['a', 'b'], 'value': [1.0, 4.0]}),
    'large': pl.DataFrame({'unit': ['a', 'b'], 'value': [1e6, 1e-3]}),
    'cost': pl.DataFrame({'unit': ['a', 'b'], 'value': [2.0, -0.5]}),
}

#: One variable whose bounds are the outlier and one with no finite bound: `cap` carries a real
#: cap and a 1e9 standing for uncapped; ``large_rhs`` is one variable alone, reading no coefficient off the data.
BOUNDS = {
    'dimensions': {'unit': {'dtype': 'str'}},
    'parameters': {'cap': {'dims': ['unit']}, 'cost': {'dims': ['unit']}},
    'variables': {
        'capped': {'dims': ['unit'], 'bounds': {'lower': 0, 'upper': 'cap'}},
        'free': {'dims': ['unit'], 'bounds': {'lower': 0}},
    },
    'constraints': {
        'small_rhs': {'dims': ['unit'], 'expression': 'capped + free >= 1'},
        'large_rhs': {'dims': ['unit'], 'expression': 'capped <= 250000'},
    },
    'objective': {'sense': 'minimize', 'expression': 'sum(capped * cost + free * cost, over=unit)'},
}

BOUNDS_SOURCES = {
    'unit': ['a', 'b'],
    'cap': pl.DataFrame({'unit': ['a', 'b'], 'value': [50.0, 1e9]}),
    'cost': pl.DataFrame({'unit': ['a', 'b'], 'value': [1.0, 2.0]}),
}

#: A coefficient short of its dimensions, and a bound that is not.
SPARSE_SOURCE = {
    'dimensions': {'g': {'dtype': 'str'}, 't': {'dtype': 'int', 'ordered': True}},
    'parameters': {'p_max': {'dims': ['g']}, 'avail': {'dims': ['t', 'g'], 'missing': 0}},
    'variables': {'p': {'dims': ['t', 'g'], 'bounds': {'lower': 0, 'upper': 'p_max'}}},
    'constraints': {'capped': {'dims': ['t', 'g'], 'expression': 'p * avail <= 1'}},
    'objective': {'sense': 'minimize', 'expression': 'sum(p)'},
}

SPARSE_SOURCES = {
    't': [0, 1],
    'g': ['wind', 'solar', 'gas'],
    'p_max': pl.DataFrame({'g': ['wind', 'solar', 'gas'], 'value': [1.0, 2.0, 3.0]}),
    'avail': pl.DataFrame({'t': [0, 0, 1], 'g': ['wind', 'solar', 'wind'], 'value': [1.0, 1.0, 1.0]}),
}

#: One constraint dividing by a parameter: a zero in it is refused *after* the attach has succeeded.
UNDEFINED_DIVISOR = {
    'dimensions': {'f': {'dtype': 'str'}},
    'parameters': {'d': {'dims': ['f']}},
    'variables': {'x': {'dims': ['f'], 'bounds': {'lower': 0, 'upper': 100}}},
    'constraints': {'c': {'dims': ['f'], 'expression': 'x / d <= 10'}},
    'objective': {'sense': 'maximize', 'expression': 'sum(x)'},
}


def _ran(metrics) -> set[str]:
    return set(metrics.phases.filter(pl.col('seconds') > 0)['phase'])


def _ratio(table: pl.DataFrame) -> float:
    return table.select((pl.col('largest') / pl.col('smallest')).max()).item()


class TestOmissions:
    @pytest.mark.parametrize(
        ('spec', 'data', 'rows', 'objective'),
        [
            pytest.param(
                {
                    'dimensions': {'g': {'dtype': 'str'}},
                    'parameters': {'cap': {'dims': ['g']}, 'extra': {'dims': ['g'], 'missing': 'absent'}},
                    'variables': {
                        'x': {'dims': ['g'], 'bounds': {'lower': 0, 'upper': 'cap'}},
                        'y': {'dims': ['g'], 'where': 'extra', 'bounds': {'lower': 0, 'upper': 0}},
                    },
                    'constraints': {'both': {'dims': ['g'], 'expression': 'x + y >= 5'}},
                    'objective': {'sense': 'minimize', 'expression': 'sum(x, over=g)'},
                },
                {
                    'g': ['a', 'b'],
                    'cap': pl.DataFrame({'g': ['a', 'b'], 'value': [10.0, 10.0]}),
                    'extra': pl.DataFrame({'g': ['a'], 'value': [1.0]}),
                },
                1,
                5.0,
                id='a-propagated-absence-deleted-it-944',
            ),
            pytest.param(
                {
                    'dimensions': {'g': {'dtype': 'str'}},
                    'parameters': {'on': {'dims': ['g']}, 'k': {'dims': ['g'], 'missing': 0}},
                    'variables': {'p': {'dims': ['g'], 'where': 'on > 0', 'bounds': {'lower': 0, 'upper': 9}}},
                    'constraints': {'cap': {'dims': ['g'], 'expression': 'k * p <= 5'}},
                    'objective': {'sense': 'maximize', 'expression': 'sum(p, over=g)'},
                },
                {
                    'g': ['a', 'b', 'c'],
                    'on': pl.DataFrame({'g': ['a', 'b', 'c'], 'value': [0.0, 1.0, 1.0]}),
                    'k': pl.DataFrame({'g': ['a', 'c'], 'value': [1.0, 1.0]}),
                },
                2,
                14.0,
                id='a-presence-removed-it-and-a-row-with-no-term-is-built',
            ),
        ],
    )
    def test_a_declared_row_that_is_not_built_is_counted(self, spec, data, rows: int, objective: float):
        """Each row a presence removed or an absence travelling out of a variable deleted is counted, and is not enforced."""
        with sps.build(spec, data) as model:
            (constraint,) = spec['constraints']
            assert model.diagnostics().omissions.to_dicts() == [{'constraint': constraint, 'rows_not_built': 1}], (
                'one declared row is not built, and only that one is counted'
            )
            assert model.metrics().rows == rows, 'a row with no term left, 0 <= 5, is still built'
            assert model.solve().objective == pytest.approx(objective, rel=RTOL), 'only the built rows are enforced'


class TestTheClocks:
    def test_diagnostics_say_where_the_time_went(self, tmp_path):
        with sps.build(SOLVER_VECTOR_SPEC, SOLVER_VECTOR_LOAD) as model:
            assert model.diagnostics().omissions.is_empty(), 'every declared row is built, and that says nothing'
            built = model.metrics()
            assert _ran(built) == {'load', 'tidy', 'attach', 'build'}, (
                'a model only built has spent time loading the spec, reading and attaching sources and building '
                'tables, nowhere else'
            )
            assert built.phases['seconds'].min() >= 0, 'a wall clock cannot run backwards'

            model.solve()
            model.write(tmp_path / 'model.lp')
            ran = model.metrics()
            assert _ran(ran) == {'load', 'tidy', 'attach', 'build', 'handoff', 'solve', 'readback', 'write'}, (
                'a solve adds the handoff, the solver run and the readback, a write adds the file stream'
            )

            model.solve()
            assert model.metrics().solve_seconds >= ran.solve_seconds, (
                'the clocks accumulate across solves, the way `solves` counts'
            )

    def test_a_build_that_raises_reports_the_bind_it_got_through_and_no_size(self):
        with sps.build(
            UNDEFINED_DIVISOR, {'f': ['a', 'b'], 'd': pl.DataFrame({'f': ['a', 'b'], 'value': [2.0, 5.0]})}
        ) as model:
            built = model.metrics()
            assert (built.columns, built.rows) == (2, 2), 'the model under test builds before it is asked not to'
            with pytest.raises(sps.errors.DataError, match='not finite'):
                model.update({'f': ['a', 'b'], 'd': pl.DataFrame({'f': ['a', 'b'], 'value': [2.0, 0.0]})})
            after, size = model.diagnostics(), model.metrics()

        assert (size.columns, size.rows, size.nonzeros) == (0, 0, 0), (
            "a build that raised reported a size — a partial count, or the released build's"
        )
        assert after.sparse_parameters.is_empty(), (
            'the attach that succeeded is still the one reported: a divisor with a row at every coordinate'
        )


class TestTheMagnitudeRanges:
    """Four ranges, each naming the entry that holds its outlier, because they have four repairs."""

    def test_the_coefficient_and_objective_ranges_name_their_outliers_and_outlive_the_model(self):
        """In magnitudes, one row per constraint sorted by name, against linopy's own widest coefficient."""
        with differential(SCALING, SCALING_SOURCES) as run:
            held = run.relational.diagnostics()
            theirs = run.model.constraints.coefficientrange
        assert held.coefficient_range.to_dicts() == [
            {'constraint': 'badly_scaled', 'smallest': 1e-3, 'largest': 1e6},
            {'constraint': 'ordinary', 'smallest': 1.0, 'largest': 4.0},
            {'constraint': 'signed', 'smallest': 1.0, 'largest': 4.0},
        ], 'one row per constraint, sorted by name, and `signed` is scaled exactly as `ordinary` is'
        assert _ratio(held.coefficient_range) == pytest.approx(1e9), 'the conditioning number a solver reports'
        for row in held.coefficient_range.to_dicts():
            name = row['constraint']
            expected = max(abs(theirs.loc[name, 'min']), abs(theirs.loc[name, 'max']))
            assert row['largest'] == pytest.approx(expected), (
                f"the lanes disagree on the widest coefficient in '{name}'"
            )
        assert held.objective_range == (0.5, 2.0), 'the objective is read off `obj`, never off the matrix'

        released = run.relational.diagnostics()
        assert released.coefficient_range.equals(held.coefficient_range), 'a released model still says how it scaled'
        assert released.objective_range == held.objective_range

        feasibility = {k: v for k, v in SCALING.items() if k != 'objective'}
        with sps.build(feasibility, SCALING_SOURCES) as model:
            seen = model.diagnostics()
        assert seen.objective_range is None, 'no objective is not an objective whose coefficients span nothing'
        assert seen.coefficient_range.height == 3, 'the matrix is still reported — every constraint is there'

    def test_the_bound_and_constant_ranges_find_the_fault_the_matrix_does_not_show(self):
        """`lower: 0` and an unbounded side are no magnitude, so the pair reads as a solver's does."""
        with sps.build(BOUNDS, BOUNDS_SOURCES) as model:
            seen = model.diagnostics()
        assert seen.bound_range.to_dicts() == [{'variable': 'capped', 'smallest': 50.0, 'largest': 1e9}], (
            'one row per variable that declared a finite bound, and `free` declared none'
        )
        assert seen.coefficient_range.to_dicts() == [
            {'constraint': 'large_rhs', 'smallest': 1.0, 'largest': 1.0},
            {'constraint': 'small_rhs', 'smallest': 1.0, 'largest': 1.0},
        ], 'the matrix is clean, a constraint over one variable alone included'
        assert seen.constant_range.to_dicts() == [
            {'constraint': 'large_rhs', 'smallest': 250000.0, 'largest': 250000.0},
            {'constraint': 'small_rhs', 'smallest': 1.0, 'largest': 1.0},
        ], 'one row per constraint, sorted by name as the build takes them, magnitudes like every other range'
        assert _ratio(seen.bound_range) == pytest.approx(2e7), 'the bounds are the fault, and only this field says so'
        assert _ratio(seen.constant_range) == 1.0, 'each constraint has one constant, so none spreads'
        assert seen.objective_range == (1.0, 2.0), 'costs are a separate axis with a separate repair'


class TestTheSparsityReport:
    def test_a_parameter_short_of_its_dims_is_reported_rather_than_judged_and_outlives_the_model(self):
        """Which parameters arrived short, and by how much — not whether they should have; summarised at attach."""
        with sps.build(SPARSE_SOURCE, SPARSE_SOURCES) as model:
            held = model.diagnostics().sparse_parameters
        assert held.to_dicts() == [{'parameter': 'avail', 'coordinates': 6, 'rows': 3, 'missing': 3}], (
            'the complete parameter is not a row here'
        )
        assert model.diagnostics().sparse_parameters.equals(held), 'a released model still says what arrived short'

        dense = {
            **SPARSE_SOURCES,
            'avail': pl.DataFrame({'t': [0, 0, 0, 1, 1, 1], 'g': ['wind', 'solar', 'gas'] * 2, 'value': [1.0] * 6}),
        }
        with sps.build(SPARSE_SOURCE, dense) as model:
            assert model.diagnostics().sparse_parameters.is_empty(), 'empty is what a complete model reports'
