"""What the build reports about itself: omissions, clocks, magnitudes, sparsity."""

from __future__ import annotations

import polars as pl
import pytest

import specsolve as sps
from tests.conftest import SOLVER_VECTOR_LOAD, SOLVER_VECTOR_SPEC
from tests.models import DIAGNOSTICS_SCALING, DIAGNOSTICS_SCALING_SOURCES

#: Three constraints that differ only in scale: `badly_scaled` spans nine orders of magnitude, `signed` carries
#: `ordinary`'s coefficients negated, one cost is negative, `cap` is the outlier bound and `free` has no finite one.
SCALING = {
    'dimensions': {'unit': {'dtype': 'str'}},
    'parameters': {n: {'dims': ['unit']} for n in ('small', 'large', 'cost', 'cap')},
    'variables': {'p': {'dims': ['unit'], 'bounds': {'lower': 0, 'upper': 'cap'}}, 'free': {'dims': ['unit']}},
    'constraints': {
        'ordinary': {'dims': ['unit'], 'expression': 'p * small + free >= 1'},
        'badly_scaled': {'dims': ['unit'], 'expression': 'p * large <= 10000000'},
        'signed': {'dims': ['unit'], 'expression': '0 - p * small >= -100'},
    },
    'objective': {'sense': 'minimize', 'expression': 'sum(p * cost + free, over=unit)'},
}

SCALING_SOURCES = {
    'unit': ['a', 'b'],
    'small': pl.DataFrame({'unit': ['a', 'b'], 'value': [1.0, 4.0]}),
    'large': pl.DataFrame({'unit': ['a', 'b'], 'value': [1e6, 1e-3]}),
    'cost': pl.DataFrame({'unit': ['a', 'b'], 'value': [2.0, -0.5]}),
    'cap': pl.DataFrame({'unit': ['a', 'b'], 'value': [50.0, 1e9]}),
}

#: One variable whose bounds are the outlier and one with no finite bound.
#: `cap` carries a real cap and a 1e9 standing for uncapped.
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


def _ran(metrics: sps.types.Metrics) -> set[str]:
    return set(metrics.phases.filter(pl.col('seconds') > 0)['phase'])


#: ``y`` is absent at ``b``, and the absence travels out of it into the ``both`` row there.
ABSENCE_DELETES_A_ROW = {
    'dimensions': {'g': {'dtype': 'str'}},
    'parameters': {'cap': {'dims': ['g']}, 'extra': {'dims': ['g'], 'missing': 'absent'}},
    'variables': {
        'x': {'dims': ['g'], 'bounds': {'lower': 0, 'upper': 'cap'}},
        'y': {'dims': ['g'], 'where': 'extra', 'bounds': {'lower': 0, 'upper': 0}},
    },
    'constraints': {'both': {'dims': ['g'], 'expression': 'x + y >= 5'}},
    'objective': {'sense': 'minimize', 'expression': 'sum(x, over=g)'},
}


class TestContract:
    class TestOmissions:
        def test_a_declared_row_that_is_not_built_is_counted(self) -> None:
            """A row an absence travelling out of a variable deleted is counted, and is not enforced (#944)."""
            data = {
                'g': ['a', 'b'],
                'cap': pl.DataFrame({'g': ['a', 'b'], 'value': [10.0, 10.0]}),
                'extra': pl.DataFrame({'g': ['a'], 'value': [1.0]}),
            }
            with sps.build(ABSENCE_DELETES_A_ROW, data) as model:
                assert model.diagnostics().omissions.to_dicts() == [{'constraint': 'both', 'rows_not_built': 1}], (
                    'one declared row is not built, and only that one is counted'
                )
                assert model.metrics().rows == 1, 'the row at a is built'
                assert model.solve().objective == pytest.approx(5.0), 'only the built rows are enforced'

        def test_a_row_a_propagated_absence_deleted_is_reported_too(self):
            """A row deleted by absence travelling out of ``y`` is reported too (#944)."""
            from tests.differential import RTOL

            spec = {
                'dimensions': {'g': {'dtype': 'str'}},
                'parameters': {'cap': {'dims': ['g']}, 'extra': {'dims': ['g'], 'missing': 'absent'}},
                'variables': {
                    'x': {'dims': ['g'], 'bounds': {'lower': 0, 'upper': 'cap'}},
                    'y': {'dims': ['g'], 'where': 'extra', 'bounds': {'lower': 0, 'upper': 0}},
                },
                'constraints': {'both': {'dims': ['g'], 'expression': 'x + y >= 5'}},
                'objective': {'sense': 'minimize', 'expression': 'sum(x, over=g)'},
            }
            data = {
                'g': ['a', 'b'],
                'cap': pl.DataFrame({'g': ['a', 'b'], 'value': [10.0, 10.0]}),
                'extra': pl.DataFrame({'g': ['a'], 'value': [1.0]}),
            }
            with sps.build(spec, data) as model:
                assert model.diagnostics().omissions.to_dicts() == [{'constraint': 'both', 'rows_not_built': 1}], (
                    'the row absence travelled out of y and deleted is counted'
                )
                assert model.solve().objective == pytest.approx(5.0, rel=RTOL), (
                    'and it is worth 5: only one of the two declared rows is enforced'
                )

        def test_a_row_a_presence_removed_is_counted_and_a_row_with_no_term_is_built(self):
            spec = {
                'dimensions': {'g': {'dtype': 'str'}},
                'parameters': {'on': {'dims': ['g']}, 'k': {'dims': ['g'], 'missing': 0}},
                'variables': {'p': {'dims': ['g'], 'where': 'on > 0', 'bounds': {'lower': 0, 'upper': 9}}},
                'constraints': {'cap': {'dims': ['g'], 'expression': 'k * p <= 5'}},
                'objective': {'sense': 'maximize', 'expression': 'sum(p, over=g)'},
            }
            data = {
                'g': ['a', 'b', 'c'],
                'on': pl.DataFrame({'g': ['a', 'b', 'c'], 'value': [0.0, 1.0, 1.0]}),
                'k': pl.DataFrame({'g': ['a', 'c'], 'value': [1.0, 1.0]}),
            }
            with sps.build(spec, data) as model:
                assert model.metrics().rows == 2, 'b is built as 0 <= 5 beside c; only a, where p is absent, is not'
                assert model.diagnostics().omissions.to_dicts() == [{'constraint': 'cap', 'rows_not_built': 1}], (
                    'only the row the presence removed is counted'
                )

    class TestTheClocks:
        def test_a_model_only_built_has_spent_time_only_on_building(self) -> None:
            with sps.build(SOLVER_VECTOR_SPEC, SOLVER_VECTOR_LOAD) as model:
                assert model.diagnostics().omissions.is_empty(), 'every declared row is built, and that says nothing'
                built = model.metrics()
            assert _ran(built) == {'load', 'tidy', 'attach', 'build'}, 'load, tidy, attach and build, nowhere else'
            assert built.phases['seconds'].min() >= 0, 'a wall clock cannot run backwards'

        def test_a_build_that_raises_reports_the_bind_it_got_through_and_no_size(self) -> None:
            with sps.build(
                UNDEFINED_DIVISOR, {'f': ['a', 'b'], 'd': pl.DataFrame({'f': ['a', 'b'], 'value': [2.0, 5.0]})}
            ) as model:
                built = model.metrics()
                assert (built.columns, built.rows) == (2, 2), 'the model under test builds before it is asked not to'
                with pytest.raises(sps.errors.DataError, match='not finite'):
                    model.update({'f': ['a', 'b'], 'd': pl.DataFrame({'f': ['a', 'b'], 'value': [2.0, 0.0]})})
                after, size = model.diagnostics(), model.metrics()

            assert (size.columns, size.rows, size.nonzeros) == (0, 0, 0), 'a build that raised reports no size'
            assert after.sparse_parameters.is_empty(), 'the attach that succeeded is the one reported'

        def test_diagnostics_say_where_the_time_went(self, tmp_path):
            with sps.build(SOLVER_VECTOR_SPEC, SOLVER_VECTOR_LOAD) as model:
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

    class TestTheMagnitudeRanges:
        def test_each_range_names_the_entry_that_holds_its_outlier_and_outlives_the_model(self) -> None:
            """Four ranges in magnitudes, one row per entry sorted by name, because they have four repairs."""
            with sps.build(SCALING, SCALING_SOURCES) as model:
                held = model.diagnostics()
            assert held.coefficient_range.to_dicts() == [
                {'constraint': 'badly_scaled', 'smallest': 1e-3, 'largest': 1e6},
                {'constraint': 'ordinary', 'smallest': 1.0, 'largest': 4.0},
                {'constraint': 'signed', 'smallest': 1.0, 'largest': 4.0},
            ], '`signed` is scaled exactly as `ordinary` is'
            assert held.bound_range.to_dicts() == [{'variable': 'p', 'smallest': 50.0, 'largest': 1e9}], (
                '`lower: 0` is no magnitude, and `free` declared no finite bound'
            )
            assert held.constant_range.to_dicts() == [
                {'constraint': 'badly_scaled', 'smallest': 1e7, 'largest': 1e7},
                {'constraint': 'ordinary', 'smallest': 1.0, 'largest': 1.0},
                {'constraint': 'signed', 'smallest': 100.0, 'largest': 100.0},
            ], 'one row per constraint, magnitudes like every other range'
            assert held.objective_range == (0.5, 2.0), 'the objective is read off `obj`, never off the matrix'
            assert model.diagnostics().coefficient_range.equals(held.coefficient_range), 'a released model still says'

            feasibility = {k: v for k, v in SCALING.items() if k != 'objective'}
            with sps.build(feasibility, SCALING_SOURCES) as model:
                assert model.diagnostics().objective_range is None, 'no objective is not an empty span'

        def test_the_bound_range_names_the_variable_whose_bounds_are_the_outlier(self):
            """The bound range, per entry, on a model whose matrix is clean."""
            with sps.build(BOUNDS, BOUNDS_SOURCES) as model:
                seen = model.diagnostics()

            assert seen.bound_range.to_dicts() == [{'variable': 'capped', 'smallest': 50.0, 'largest': 1e9}], (
                'one row per variable that declared a finite bound, and `free` declared none'
            )
            assert seen.coefficient_range.get_column('largest').max() == 1.0, (
                'the matrix is clean, which is what makes the bound range the only place the fault shows'
            )

        def test_a_bound_of_zero_or_infinity_is_not_a_magnitude(self):
            """`lower: 0` and an unbounded side are excluded, so the pair reads as a solver's does."""
            with sps.build(BOUNDS, BOUNDS_SOURCES) as model:
                reported = model.diagnostics().bound_range.get_column('variable').to_list()

            assert reported == ['capped'], '`free` is lower: 0 with no upper, so it has no finite bound and no row'

        def test_the_four_ranges_are_four_fields_because_they_have_four_repairs(self):
            """A model can be clean on one axis and the offender on another."""
            with sps.build(BOUNDS, BOUNDS_SOURCES) as model:
                seen = model.diagnostics()

            def ratio(table):
                return table.select((pl.col('largest') / pl.col('smallest')).max()).item()

            assert ratio(seen.coefficient_range) == 1.0, 'every coefficient in this model is 1'
            assert ratio(seen.bound_range) == pytest.approx(2e7), (
                'the bounds are the fault, and only this field says so'
            )
            assert ratio(seen.constant_range) == 1.0, 'each constraint has one constant, so none spreads'
            assert seen.objective_range == (1.0, 2.0), 'costs are a separate axis with a separate repair'

        def test_a_model_with_no_objective_has_no_objective_range(self):
            """A feasibility model has no costs to be badly scaled, and says so rather than lying with zeros."""
            feasibility = {k: v for k, v in DIAGNOSTICS_SCALING.items() if k != 'objective'}
            with sps.build(feasibility, DIAGNOSTICS_SCALING_SOURCES) as model:
                seen = model.diagnostics()

            assert seen.objective_range is None, 'no objective is not an objective whose coefficients span nothing'
            assert seen.coefficient_range.height == 3, 'the matrix is still reported — every constraint is there'

        def test_the_coefficient_range_survives_the_model_being_released(self):
            """Read off each share as it is built, so it outlives the tables it came from."""
            with sps.build(DIAGNOSTICS_SCALING, DIAGNOSTICS_SCALING_SOURCES) as model:
                held = model.diagnostics()
            released = model.diagnostics()

            assert released.coefficient_range.equals(held.coefficient_range), (
                'a released model still says how it was scaled'
            )
            assert released.objective_range == held.objective_range

    class TestTheSparsityReport:
        def test_a_parameter_short_of_its_dims_is_reported_rather_than_judged_and_outlives_the_model(self) -> None:
            """Which parameters arrived short, and by how much — not whether they should have; summarised at attach."""
            with sps.build(SPARSE_SOURCE, SPARSE_SOURCES) as model:
                held = model.diagnostics().sparse_parameters
            assert held.to_dicts() == [{'parameter': 'avail', 'coordinates': 6, 'rows': 3, 'missing': 3}], (
                'a complete parameter is no row'
            )

            dense = {
                **SPARSE_SOURCES,
                'avail': pl.DataFrame({'t': [0, 0, 0, 1, 1, 1], 'g': ['wind', 'solar', 'gas'] * 2, 'value': [1.0] * 6}),
            }
            with sps.build(SPARSE_SOURCE, dense) as model:
                assert model.diagnostics().sparse_parameters.is_empty(), 'empty is what a complete model reports'

        def test_the_sparsity_report_survives_the_model_being_released(self):
            """Summarised at attach, so it outlives the tables."""
            with sps.build(SPARSE_SOURCE, SPARSE_SOURCES) as model:
                held = model.diagnostics()
            released = model.diagnostics()

            assert released.sparse_parameters.equals(held.sparse_parameters)


class TestEdgeCases:
    class TestTheMagnitudeRanges:
        def test_a_constraint_that_reads_no_coefficient_off_the_data_is_in_the_coefficient_range(self):
            """A constraint over one variable alone at every coordinate computes its coefficients, and still reports their range."""
            spec = {
                'dimensions': {'i': {'dtype': 'int'}},
                'variables': {'x': {'dims': ['i']}},
                'constraints': {'c': {'dims': ['i'], 'expression': 'x <= 10'}},
                'objective': {'sense': 'maximize', 'expression': 'sum(x)'},
            }
            with sps.build(spec, {'i': [0, 1]}) as model:
                spread = model.diagnostics().coefficient_range

            assert spread.to_dicts() == [{'constraint': 'c', 'smallest': 1.0, 'largest': 1.0}], (
                'every coefficient of `c` is 1, and the constraint has its row in the range'
            )
