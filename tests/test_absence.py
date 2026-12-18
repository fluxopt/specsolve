"""What a missing value does to a coefficient, a row and a bound: absence is a state and not a zero."""

from __future__ import annotations

import re

import polars as pl
import pytest

import specsolve as sps
from tests.helpers import by_coordinate, in_coordinate_order, override, spec_mapping

#: ``x`` capped by a sparse ``c`` through a sparse coefficient ``w``, both of which read a missing row as 0.
SPARSE_COEFFICIENT = spec_mapping("""
dimensions:
  t: {dtype: int, ordered: true}
parameters:
  c: {dims: [t], missing: 0}
  w: {dims: [t], missing: 0}
variables:
  x: {dims: [t], bounds: {lower: 0, upper: 10}}
constraints:
  cap: {dims: [t], expression: w * x <= c}
objective: {sense: maximize, expression: 'sum(x, over=t)'}
""")

#: A bus imports up to the capacity of the generators a relation places at it.
GROUPED_CONSTANT = spec_mapping("""
dimensions:
  generator: {}
  bus: {dtype: str}
relations:
  gen_bus: {key: generator, values: bus}
parameters:
  capacity: {dims: [generator]}
variables:
  imports: {dims: [bus], bounds: {lower: 0, upper: 100}}
constraints:
  import_limit: {dims: [bus], expression: 'imports <= sum(capacity, over=generator, by=gen_bus[bus])'}
objective: {sense: maximize, expression: 'sum(imports, over=bus)'}
""")

#: ``x`` kept under a share of ``size``, which exists only where ``gate`` holds.
ABSENT_VARIABLE = spec_mapping("""
dimensions:
  f: {dtype: str}
parameters:
  gate: {dims: [f], dtype: bool, missing: false}
  relmax: {dims: [f]}
  cost: {dims: [f]}
variables:
  x: {dims: [f], bounds: {lower: 0, upper: 100}}
  size: {dims: [f], where: gate, bounds: {lower: 0, upper: 50}}
constraints:
  envelope: {dims: [f], expression: x - relmax * size <= 0}
objective: {sense: maximize, expression: 'sum(x * cost, over=f)'}
""")

#: A budget row read with a scalar ``slack`` that exists only past a budget of 1000.
ABSENT_SCALAR = spec_mapping("""
dimensions:
  f: {dtype: str}
parameters:
  cost: {dims: [f]}
  budget: {dims: []}
variables:
  x: {dims: [f], bounds: {lower: 0, upper: 100}}
  slack: {dims: [], where: budget > 1000, bounds: {lower: 0, upper: 10}}
constraints:
  cap: {dims: [], expression: 'sum(x, over=f) - slack <= budget'}
objective: {sense: maximize, expression: sum(x * cost)}
""")

#: A balance per node and carrier of what each installed technology produces.
BROADCAST_INTO_A_REDUCTION = spec_mapping("""
dimensions:
  node: {dtype: str}
  tech: {dtype: str}
  carrier: {dtype: str}
parameters:
  produces: {dims: [tech, carrier], missing: 0}
  demand: {dims: [node, carrier]}
  cost: {dims: [tech]}
  installed: {dims: [node, tech]}
variables:
  p: {dims: [node, tech], where: installed > 0, bounds: {lower: 0, upper: installed}}
constraints:
  balance: {dims: [node, carrier], expression: 'sum(p * produces, over=tech) == demand'}
objective: {sense: minimize, expression: sum(p * cost)}
""")

#: A row per ``f`` that sums ``size`` over ``t``, ``size`` existing where ``gate`` holds.
GATED_SUM = spec_mapping("""
dimensions:
  f: {dtype: str}
  t: {dtype: int}
parameters:
  gate: {dims: [f, t], dtype: bool, missing: false}
variables:
  size: {dims: [f, t], where: gate, bounds: {lower: 0, upper: 5}}
constraints:
  each: {dims: [f], expression: 'sum(size, over=t) >= 1'}
objective: {sense: minimize, expression: sum(size)}
""")


def _sparse_sources(**replaced) -> dict:
    """``w`` at every step and ``c`` short of t=0, with *replaced* in their place."""
    return {
        't': [0, 1, 2],
        'w': pl.DataFrame({'t': [0, 1, 2], 'value': [1.0, 1.0, 1.0]}),
        'c': pl.DataFrame({'t': [1, 2], 'value': [4.0, 5.0]}),
    } | replaced


def _grouped_sources(**replaced) -> dict:
    """Both generators at north and none at south, with *replaced* in their place."""
    return {
        'bus': ['north', 'south'],
        'generator': pl.DataFrame({'generator': ['g1', 'g2']}),
        'gen_bus': pl.DataFrame({'generator': ['g1', 'g2'], 'bus': ['north', 'north']}),
        'capacity': pl.DataFrame({'generator': ['g1', 'g2'], 'value': [3.0, 4.0]}),
    } | replaced


def _gated_sources() -> dict:
    """``size`` exists at a alone."""
    return {
        'f': ['a', 'b'],
        'gate': pl.DataFrame({'f': ['a'], 'value': [True]}),
        'relmax': pl.DataFrame({'f': ['a', 'b'], 'value': [0.5, 0.5]}),
        'cost': pl.DataFrame({'f': ['a', 'b'], 'value': [1.0, 1.0]}),
    }


def _scalar_sources() -> dict:
    """A budget of 120, so ``slack`` is absent."""
    return {'f': ['a', 'b'], 'cost': pl.DataFrame({'f': ['a', 'b'], 'value': [1.0, 2.0]}), 'budget': 120.0}


class TestContract:
    class TestAMissingValueOnTheConstantSide:
        @pytest.mark.parametrize(
            ('expression', 'objective'),
            [
                pytest.param('w * x <= c', 9.0, id='at-the-row-key'),
                pytest.param('w * x <= c + sum(c, over=t)', 29.0, id='beside-a-sum-of-itself'),
                pytest.param('w * x + c <= 8', 15.0, id='beside-a-variable-term'),
            ],
        )
        def test_a_missing_row_on_the_constant_side_reads_as_its_declared_zero(self, expression, objective):
            """A missing value of 0 makes c 0 at t=0 in a constant too; c holds 4 and 5, x stops at 10 (#1465, #1521)."""
            from tests.differential import differential

            spec = override(SPARSE_COEFFICIENT, **{'constraints.cap.expression': expression})
            with differential(spec, _sparse_sources()) as run:
                assert run.result.objective == pytest.approx(objective, rel=1e-9, abs=1e-9), (
                    'c reads as its declared 0 at t=0'
                )

        def test_a_constant_side_short_of_a_row_is_refused_where_missing_is_undeclared(self):
            """Without a missing value, the same data is refused at attach rather than read as anything."""
            from tests.differential import both_lanes_refuse

            spec = override(SPARSE_COEFFICIENT, **{'parameters.c': {'dims': ['t']}})
            both_lanes_refuse(spec, _sparse_sources(), re.escape("parameter 'c' has no row at t=0"))

        def test_a_where_on_the_constant_side_drops_the_row_its_missing_row_would_cap(self):
            """A where on c drops the row at t=0, so x runs to its bound there rather than to the 0 that c reads as."""
            from tests.differential import differential

            with differential(override(SPARSE_COEFFICIENT, **{'constraints.cap.where': 'c'}), _sparse_sources()) as run:
                assert run.result.objective == pytest.approx(19.0, rel=1e-9, abs=1e-9), (
                    'x runs to its bound of 10 at t=0, where the where drops the row'
                )

        def test_a_sparse_coefficient_is_still_a_zero_coefficient(self):
            """A coordinate a coefficient does not cover contributes no term, and the row at t=0 constrains nothing."""
            from tests.differential import differential

            sources = _sparse_sources(
                w=pl.DataFrame({'t': [1, 2], 'value': [1.0, 1.0]}),
                c=pl.DataFrame({'t': [0, 1, 2], 'value': [0.0, 4.0, 5.0]}),
            )
            with differential(SPARSE_COEFFICIENT, sources, lp=True) as run:
                assert run.result.objective == pytest.approx(19.0, rel=1e-9, abs=1e-9), (
                    'x runs to its bound at t=0, where w contributes no term'
                )

        @pytest.mark.parametrize(
            ('expression', 'objective'),
            [
                pytest.param('sum(w * x, over=t) <= sum(c, over=t)', 9.0, id='under-a-sum'),
                pytest.param('sum(w * x, over=t) + sum(c, over=t) <= 30', 21.0, id='beside-a-term'),
            ],
        )
        def test_a_missing_row_under_a_sum_adds_zero(self, expression, objective):
            """Inside a sum a missing row of a parameter whose missing value is 0 adds 0, so the sum of c is 9 on either side."""
            from tests.differential import differential

            spec = override(SPARSE_COEFFICIENT, **{'constraints.cap': {'dims': [], 'expression': expression}})
            with differential(spec, _sparse_sources()) as run:
                assert run.result.objective == pytest.approx(objective, rel=1e-9, abs=1e-9), (
                    'the sum of c is 9, its missing row adding 0'
                )

    class TestAnAbsentVariableTakesItsRow:
        def test_a_bare_variable_name_in_a_where_asks_whether_it_exists(self):
            """Two complementary clauses on the variable's existence keep a row where it is absent, which pins x there."""
            from tests.differential import differential

            constraints = {
                'envelope_sized': {'dims': ['f'], 'where': 'size', 'expression': 'x - relmax * size <= 0'},
                'envelope_unsized': {'dims': ['f'], 'where': 'NOT size', 'expression': 'x <= 0'},
            }
            spec = override(ABSENT_VARIABLE, constraints=constraints)
            with differential(spec, _gated_sources(), lp=True) as run:
                assert by_coordinate(run.result.primal('x')) == pytest.approx(
                    {('a',): 25.0, ('b',): 0.0}, rel=1e-9, abs=1e-9
                ), 'x at b is pinned to 0 by the row where size is absent'

        def test_a_term_whose_variable_is_absent_drops_the_row_on_both_lanes(self):
            """Absence propagates into the comparison and does not zero the term, so x at b is bounded only by its own entry."""
            from tests.differential import differential

            with differential(ABSENT_VARIABLE, _gated_sources(), lp=True) as run:
                assert by_coordinate(run.result.primal('x')) == pytest.approx(
                    {('a',): 25.0, ('b',): 100.0}, rel=1e-9, abs=1e-9
                ), 'x at b runs to its own bound of 100'

        def test_a_sparse_coefficient_on_the_bound_side_still_pins_the_variable(self):
            """What is missing at b is the parameter and not the variable, so nothing propagates and the row x <= 0 is built."""
            from tests.differential import differential

            spec = override(
                ABSENT_VARIABLE,
                **{
                    'parameters': {'relmax': {'dims': ['f'], 'missing': 0}, 'cost': {'dims': ['f']}},
                    'variables.size': {'dims': ['f'], 'bounds': {'lower': 0, 'upper': 50}},
                },
            )
            sources = {
                'f': ['a', 'b'],
                'relmax': pl.DataFrame({'f': ['a'], 'value': [0.5]}),
                'cost': pl.DataFrame({'f': ['a', 'b'], 'value': [1.0, 1.0]}),
            }
            with differential(spec, sources, lp=True) as run:
                assert by_coordinate(run.result.primal('x')) == pytest.approx(
                    {('a',): 25.0, ('b',): 0.0}, rel=1e-9, abs=1e-9
                ), 'x at b is pinned to 0 by the row its zero coefficient builds'


class TestEdgeCases:
    class TestAMissingValueOnTheConstantSide:
        def test_a_missing_row_on_the_constant_side_reads_as_its_declared_zero_times_a_given_scalar(self):
            """A missing row of c is 0 in a product with a scalar s that has its row, so x stops at 0, 8 and 10 (#2312)."""
            from tests.differential import differential

            spec = override(
                SPARSE_COEFFICIENT, **{'parameters.s': {'dims': []}, 'constraints.cap.expression': 'w * x <= s * c'}
            )
            with differential(spec, _sparse_sources(s=2.0)) as run:
                assert run.result.objective == pytest.approx(18.0, rel=1e-9, abs=1e-9), 'x stops at 0, 8 and 10'

        def test_a_sparse_coefficient_beside_a_constant_term_is_still_a_zero(self):
            """w stands with a variable, so its missing row is a zero and x runs to its bound; c alone is owed rows (#1521)."""
            from tests.differential import differential

            spec = override(SPARSE_COEFFICIENT, **{'constraints.cap.expression': 'w * x + c <= 100'})
            sources = _sparse_sources(
                w=pl.DataFrame({'t': [1, 2], 'value': [1.0, 1.0]}),
                c=pl.DataFrame({'t': [0, 1, 2], 'value': [5.0, 4.0, 5.0]}),
            )
            with differential(spec, sources, lp=True) as run:
                assert run.result.objective == pytest.approx(30.0, rel=1e-9, abs=1e-9), (
                    'x runs to its bound of 10 at every t'
                )

    class TestAnEmptyGroupIsAZero:
        def test_an_empty_group_on_the_constant_side_is_a_zero_and_not_a_gap(self):
            """A group with no labels holds the empty sum, which is a value, so south imports up to nothing."""
            from tests.differential import differential

            with differential(GROUPED_CONSTANT, _grouped_sources(), lp=True) as run:
                assert run.result.objective == pytest.approx(7.0, rel=1e-9, abs=1e-9), (
                    'north imports 7 and south nothing'
                )
                assert by_coordinate(run.result.primal('imports')) == pytest.approx(
                    {('north',): 7.0, ('south',): 0.0}, rel=1e-9, abs=1e-9
                ), 'north imports both capacities and south nothing'

        def test_an_empty_group_spanning_another_dim_is_zero_at_every_coordinate(self):
            """The empty label is a row per snapshot, not one row."""
            from tests.differential import differential

            spec = override(
                GROUPED_CONSTANT,
                **{
                    'dimensions.snapshot': {'dtype': 'int', 'ordered': True},
                    'parameters': {'capacity': {'dims': ['snapshot', 'generator']}},
                    'variables': {'imports': {'dims': ['snapshot', 'bus'], 'bounds': {'lower': 0, 'upper': 100}}},
                    'constraints.import_limit.dims': ['snapshot', 'bus'],
                    'objective.expression': 'sum(sum(imports, over=bus), over=snapshot)',
                },
            )
            capacity = pl.DataFrame(
                {'snapshot': [0, 0, 1, 1], 'generator': ['g1', 'g2', 'g1', 'g2'], 'value': [3.0, 4.0, 1.0, 1.0]}
            )
            with differential(spec, _grouped_sources(snapshot=[0, 1], capacity=capacity), lp=True) as run:
                assert run.result.objective == pytest.approx(9.0, rel=1e-9, abs=1e-9), (
                    'north imports 7 then 2, and south nothing at either snapshot'
                )
                assert by_coordinate(run.result.primal('imports')) == pytest.approx(
                    {('north', '0'): 7.0, ('north', '1'): 2.0, ('south', '0'): 0.0, ('south', '1'): 0.0},
                    rel=1e-9,
                    abs=1e-9,
                ), 'south imports nothing at either snapshot'

        def test_a_label_with_no_value_adds_zero_through_a_group(self):
            """A group short of a label's value sums the labels it has, so north holds g1's 3 and south the empty sum."""
            from tests.differential import differential

            spec = override(GROUPED_CONSTANT, **{'parameters.capacity.missing': 0})
            sources = _grouped_sources(capacity=pl.DataFrame({'generator': ['g1'], 'value': [3.0]}))
            with differential(spec, sources) as run:
                assert run.result.objective == pytest.approx(3.0, rel=1e-9, abs=1e-9), (
                    "north holds g1's 3 and south the empty sum"
                )

        def test_an_empty_combination_of_two_groups_is_a_zero_and_not_a_gap(self):
            """A combination of two groups that no label sits at holds the empty sum, where a relation maps to two columns."""
            from tests.differential import differential

            spec = override(
                GROUPED_CONSTANT,
                **{
                    'dimensions.technology': {'dtype': 'str'},
                    'relations': {'gen_placement': {'key': 'generator', 'values': ['bus', 'technology']}},
                    'variables': {'imports': {'dims': ['bus', 'technology'], 'bounds': {'lower': 0, 'upper': 100}}},
                    'constraints.import_limit': {
                        'dims': ['bus', 'technology'],
                        'expression': 'imports <= sum(capacity, over=generator, by=gen_placement[bus, technology])',
                    },
                    'objective.expression': 'sum(sum(imports, over=bus), over=technology)',
                },
            )
            sources = {
                'bus': ['north', 'south'],
                'technology': ['wind', 'solar'],
                'generator': pl.DataFrame({'generator': ['g1', 'g2']}),
                'gen_placement': pl.DataFrame(
                    {'generator': ['g1', 'g2'], 'bus': ['north', 'north'], 'technology': ['wind', 'solar']}
                ),
                'capacity': pl.DataFrame({'generator': ['g1', 'g2'], 'value': [3.0, 4.0]}),
            }
            with differential(spec, sources, lp=True) as run:
                assert run.result.objective == pytest.approx(7.0, rel=1e-9, abs=1e-9), (
                    'north imports 3 and 4, and south nothing'
                )
                assert by_coordinate(run.result.primal('imports')) == pytest.approx(
                    {
                        ('north', 'solar'): 4.0,
                        ('north', 'wind'): 3.0,
                        ('south', 'solar'): 0.0,
                        ('south', 'wind'): 0.0,
                    },
                    rel=1e-9,
                    abs=1e-9,
                ), 'south imports nothing of either technology'

    class TestAnAbsentVariableTakesItsRow:
        def test_an_absent_scalar_variable_drops_the_row_that_uses_it(self):
            """An absent variable takes its row with it at no dimension too, and a dropped row has no dual (#340)."""
            with sps.solve(ABSENT_SCALAR, _scalar_sources()) as result:
                assert result.objective == pytest.approx(300.0, rel=1e-9, abs=1e-9), (
                    'the cap row is dropped, so each x runs to its bound'
                )
                assert in_coordinate_order(result.dual('cap')) == [], 'the dropped row has no dual'

        def test_an_absent_scalar_variable_read_as_zero_keeps_the_row_that_reads_it_alone(self):
            """`missing: 0` reads the absent `slack` as zero, so `slack <= budget` stays a row with no variable on it."""
            from tests.differential import differential

            spec = override(
                ABSENT_SCALAR, **{'constraints.cap.expression': 'slack <= budget', 'variables.slack.missing': 0}
            )
            with differential(spec, _scalar_sources()) as run:
                metrics = run.relational.metrics()
                assert (metrics.columns, metrics.rows) == (2, 1), 'the two x and the one row slack <= budget'
                assert run.result.objective == pytest.approx(300.0, rel=1e-9, abs=1e-9), (
                    'the cap row binds nothing, so each x runs to its bound'
                )

        def test_an_absent_scalar_variable_leaves_no_row_of_the_constraint_over_a_dimension_that_reads_it_alone(self):
            """`slack` is absent and `each` holds no other variable, so `each` has no row at any `f`, although `slack` is keyed by no dimension of it."""
            from tests.differential import differential

            spec = override(ABSENT_SCALAR, constraints={'each': {'dims': ['f'], 'expression': 'slack <= cost'}})
            with differential(spec, _scalar_sources()) as run:
                metrics = run.relational.metrics()
                assert (metrics.columns, metrics.rows) == (2, 0), 'the two x and no row of each'
                assert run.result.objective == pytest.approx(300.0, rel=1e-9, abs=1e-9), (
                    'each has no row, so each x runs to its bound'
                )

        def test_a_condition_survives_a_broadcast_into_a_reduction(self):
            """A condition keeps its own dimensions through a product that widens them (#345)."""
            from tests.differential import differential

            sources = {
                'node': ['n1', 'n2'],
                'tech': ['t1', 't2'],
                'carrier': ['elec', 'heat'],
                'produces': pl.DataFrame(
                    {
                        'tech': ['t1', 't1', 't2', 't2'],
                        'carrier': ['elec', 'heat', 'elec', 'heat'],
                        'value': [1.0, 0.0, 0.0, 1.0],
                    }
                ),
                'demand': pl.DataFrame(
                    {
                        'node': ['n1', 'n1', 'n2', 'n2'],
                        'carrier': ['elec', 'heat', 'elec', 'heat'],
                        'value': [10.0, 20.0, 10.0, 20.0],
                    }
                ),
                'cost': pl.DataFrame({'tech': ['t1', 't2'], 'value': [1.0, 2.0]}),
                'installed': pl.DataFrame(
                    {'node': ['n1', 'n1', 'n2', 'n2'], 'tech': ['t1', 't2', 't1', 't2'], 'value': [100.0] * 4}
                ),
            }
            with differential(BROADCAST_INTO_A_REDUCTION, sources) as run:
                assert run.result.objective == pytest.approx(100.0, rel=1e-9, abs=1e-9), (
                    't1 meets the electricity and t2 the heat at both nodes'
                )

        def test_a_sum_whose_every_term_is_absent_keeps_its_row(self):
            """size is absent at every t of b, so the sum leaves every term out and the row at b is 0 >= 1, which makes the model infeasible rather than a row short (#2314)."""
            sources = {
                'f': ['a', 'b'],
                't': [0, 1],
                'gate': pl.DataFrame({'f': ['a', 'a'], 't': [0, 1], 'value': [True, True]}),
            }
            with sps.solve(GATED_SUM, sources) as result:
                assert result.metrics.rows == 2, 'a row of each at a and at b'
                assert result.termination_condition == 'infeasible'
