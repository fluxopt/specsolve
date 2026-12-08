"""What the build reports about itself: omissions, clocks, magnitudes, sparsity."""

from __future__ import annotations

import polars as pl
import pytest

import specsolve as sps
from tests.conftest import SOLVER_VECTOR_LOAD, SOLVER_VECTOR_SPEC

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
