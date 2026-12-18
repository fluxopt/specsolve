"""A grouped sum over ``examples/monthly_budget.yaml``, on the table its page prints, and over the labels it declares.

A grouping onto a pair of dimensions is in ``test_group_onto_a_pair.py``.
"""

from __future__ import annotations

import datetime as dt
import re
from pathlib import Path

import numpy as np
import polars as pl
import pytest
from mathspec.program import (
    Add,
    ExpressionReference,
    Join,
    Negate,
    Sum,
    VariableReference,
)

import specsolve as sps
from specsolve.errors import DataError
from tests.differential import RTOL, differential
from tests.helpers import EXAMPLES_DIR, override, schema_of, spec_mapping
from tests.models import transport_data
from tests.oracle import pd, transport_linopy_objective

TRANSPORT_YAML = EXAMPLES_DIR / 'transport.yaml'
MONTHLY_YAML = EXAMPLES_DIR / 'monthly_budget.yaml'
PLACEMENT = Path(__file__).parent / 'specs' / 'group_onto_a_pair_placement.yaml'


def _inputs(gens, lines, load):
    data = {
        'p_max': gens.set_index('generator')['p_max'],
        'cost': gens.set_index('generator')['cost'],
        'cap': lines.set_index('line')['cap'],
        'neg_cap': -lines.set_index('line')['cap'],
        'load': load,
    }
    return data | {
        'snapshot': pd.Index(sorted(load['snapshot'].unique()), name='snapshot'),
        'generator': gens[['generator']],
        'bus': pd.Index(sorted(load['bus'].unique()), name='bus'),
        'line': lines[['line']],
        'gen_bus': gens[['generator', 'bus']],
        'line_from': lines[['line', 'from_bus']].rename(columns={'from_bus': 'bus'}),
        'line_to': lines[['line', 'to_bus']].rename(columns={'to_bus': 'bus'}),
    }


def _flatten(expr):
    if isinstance(expr, Add):
        return _flatten(expr.left) + _flatten(expr.right)
    if isinstance(expr, Negate):
        return _flatten(expr.operand)
    if isinstance(expr, ExpressionReference):
        return _flatten(expr.body)
    return [expr]


def _relationally(data):
    sps.build(schema_of(TRANSPORT_YAML), data).close()


def monthly():
    """The `month_of` table and the sources: six snapshots over three calendar months, wind capped in the first."""
    hours = [dt.datetime(2030, 1, 1) + dt.timedelta(days=15 * i) for i in range(6)]
    snapshots = pl.DataFrame({'snapshot': hours})
    month_of = snapshots.with_columns(pl.col('snapshot').dt.strftime('%Y-%m').alias('month'))
    months = sorted(set(month_of['month']))
    gens = ['wind', 'gas']
    return (
        month_of,
        {
            'snapshot': snapshots,
            'month_of': month_of,
            'month': pl.DataFrame({'month': months}),
            'generator': pl.DataFrame({'generator': gens}),
            'p_max': pl.DataFrame({'generator': gens, 'value': [10.0, 100.0]}),
            'cost': pl.DataFrame({'generator': gens, 'value': [1.0, 50.0]}),
            'load': pl.DataFrame({'snapshot': hours, 'value': [20.0] * 6}),
            'monthly_cap': pl.DataFrame(
                {
                    'month': [m for m in months for _ in gens],
                    'generator': gens * len(months),
                    'value': [5.0 if (m == months[0] and g == 'wind') else 1e4 for m in months for g in gens],
                }
            ),
        },
    )


#: `tap` has no labels, so the angle each bus reads is a sum over nothing that
#: still keeps the bus it is read at.
SUM_OVER_NOTHING = {
    'dimensions': {'bus': {'dtype': 'str'}, 'tap': {'dtype': 'str'}},
    'parameters': {'angle': {'dims': ['bus', 'tap']}},
    'variables': {'g': {'dims': ['bus'], 'bounds': {'lower': 0}}},
    'constraints': {'floor': {'dims': ['bus'], 'expression': 'g >= sum(angle, over=tap) + 1'}},
    'objective': {'sense': 'minimize', 'expression': 'sum(g)'},
}


#: A load counts toward its bus only where it is active, and stands at zero where not.
ACTIVE_LOADS = spec_mapping("""
dimensions:
  bus: {dtype: str}
  load: {dtype: str}
relations:
  load_bus: {key: load, values: bus}
parameters:
  p_set: {dims: [load]}
  active: {dims: [load], dtype: bool, missing: false}
variables:
  g: {dims: [bus], bounds: {lower: 0}}
expressions:
  demand: {dims: [load], cases: {'on': {when: active, expression: p_set}}, otherwise: 0}
constraints:
  balance: {dims: [bus], expression: 'g == sum(demand, over=load, by=load_bus[bus])'}
objective: {sense: minimize, expression: sum(g)}
""")

#: Items grouped onto a target each, through a relation that may leave an item out.
GROUPED_ITEMS = spec_mapping("""
dimensions:
  g: {dtype: str}
  item: {dtype: str}
relations:
  grp: {key: item, values: g, missing: absent}
parameters:
  cap: {dims: [item]}
  target: {dims: [g]}
variables:
  x: {dims: [item], bounds: {lower: 0, upper: cap}}
constraints:
  meet: {dims: [g], expression: 'sum(x, over=item, by=grp[g]) >= target'}
objective: {sense: minimize, expression: 'sum(x, over=item)'}
""")

#: Generators meeting the load at the bus each sits on.
AT_A_BUS = spec_mapping("""
dimensions:
  generator: {dtype: str}
  bus: {dtype: str}
relations:
  gen_bus: {key: generator, values: bus}
parameters:
  p_max: {dims: [generator]}
  load: {dims: [bus]}
variables:
  p: {dims: [generator], bounds: {lower: 0, upper: p_max}}
constraints:
  balance: {dims: [bus], expression: 'sum(p, over=generator, by=gen_bus[bus]) >= load'}
objective: {sense: minimize, expression: 'sum(p, over=generator)'}
""")

#: A floor per bus, priced by a weight per snapshot the objective sums away.
BROADCAST = spec_mapping("""
dimensions:
  snapshot: {dtype: int, ordered: true}
  bus: {dtype: str}
parameters:
  w: {dims: [snapshot]}
  floor: {dims: [bus]}
variables:
  y: {dims: [bus], bounds: {lower: 0, upper: 100}}
constraints:
  atleast: {dims: [bus], expression: y >= floor}
objective: {sense: minimize, expression: sum(y * w)}
""")


BUDGET_SNAPSHOTS = [0, 1]
BUDGET_GENERATORS = ['wind', 'gas']


#: Bare and nested say the same reduction: the nest names the two dimensions the
#: operand carries, in either order, and the bare form takes both unnamed.
BARE_AND_NESTED = {
    'bare': 'sum(p * cost)',
    'nested': 'sum(sum(p * cost, over=generator), over=snapshot)',
    'nested-the-other-way': 'sum(sum(p * cost, over=snapshot), over=generator)',
}


def _budget_spec(budget: str) -> dict:
    return {
        'dimensions': {'snapshot': {'dtype': 'int', 'ordered': True}, 'generator': {'dtype': 'str'}},
        'parameters': {
            'p_max': {'dims': ['generator']},
            'cost': {'dims': ['generator']},
            'cap': {'dims': []},
        },
        'variables': {'p': {'dims': ['snapshot', 'generator'], 'bounds': {'lower': 0, 'upper': 'p_max'}}},
        'constraints': {'budget': {'dims': [], 'expression': f'{budget} <= cap'}},
        'objective': {'sense': 'maximize', 'expression': 'sum(p)'},
    }


def _budget_sources(p_max: list[float]) -> dict[str, pl.DataFrame]:
    return {
        'snapshot': pl.DataFrame({'snapshot': BUDGET_SNAPSHOTS}),
        'generator': BUDGET_GENERATORS,
        'p_max': pl.DataFrame({'generator': BUDGET_GENERATORS, 'value': p_max}),
        'cost': pl.DataFrame({'generator': BUDGET_GENERATORS, 'value': [1.0, 4.0]}),
        'cap': pl.DataFrame({'value': [60.0]}),
    }


class TestContract:
    class TestGroupingTime:
        def test_a_monthly_budget_binds_and_prices_itself_as_the_page_prints(self):
            """January's cap of 5 binds and prices at gas's 50 against wind's 1, on the one table the page prints."""
            hours = [dt.datetime(2030, 1, 1) + dt.timedelta(days=15 * i) for i in range(6)]
            month_of = pl.DataFrame({'snapshot': hours}).with_columns(month=pl.col('snapshot').dt.strftime('%Y-%m'))
            months = sorted(set(month_of['month']))
            fences = re.findall(
                r'^```text\n(.*?)^```', Path('docs/examples/monthly_budget.md').read_text(), re.MULTILINE | re.DOTALL
            )
            printed = [block for block in fences if block.startswith('shape: (')]
            with pl.Config(restore_defaults=True):
                assert [block.rstrip('\n') for block in printed] == [str(month_of)], 'the page prints the table solved'

            gens = ['wind', 'gas']
            sources = {
                'snapshot': pl.DataFrame({'snapshot': hours}),
                'month_of': month_of,
                'month': pl.DataFrame({'month': months}),
                'generator': pl.DataFrame({'generator': gens}),
                'p_max': pl.DataFrame({'generator': gens, 'value': [10.0, 100.0]}),
                'cost': pl.DataFrame({'generator': gens, 'value': [1.0, 50.0]}),
                'load': pl.DataFrame({'snapshot': hours, 'value': [20.0] * 6}),
                'monthly_cap': pl.DataFrame(
                    {
                        'month': [m for m in months for _ in gens],
                        'generator': gens * len(months),
                        'value': [5.0 if (m == months[0] and g == 'wind') else 1e4 for m in months for g in gens],
                    }
                ),
            }
            with sps.solve(EXAMPLES_DIR / 'monthly_budget.yaml', sources) as result:
                duals = result.dual('monthly_budget').filter(pl.col('generator') == 'wind').sort('month')
                assert duals['value'].to_list() == pytest.approx([-49.0, 0.0, 0.0]), 'January binds, at 50 - 1'

        def test_a_monthly_budget_binds_and_prices_itself(self):
            """January's cap of 5 binds and prices at gas's 50 against wind's 1, the number the gallery page quotes."""
            month_of, sources = monthly()
            with sps.solve(MONTHLY_YAML, sources) as result:
                assert result.is_ok
                wind = (
                    result.primal('p')
                    .filter(pl.col('generator') == 'wind')
                    .join(month_of, on='snapshot')
                    .group_by('month')
                    .agg(pl.col('value').sum())
                    .sort('month')
                )
                assert wind['value'].to_list() == pytest.approx([5.0, 10.0, 20.0]), (
                    '3 snapshots in Jan (capped at 5), 1 in Feb, 2 in Mar — unequal groups'
                )

                duals = result.dual('monthly_budget').filter(pl.col('generator') == 'wind').sort('month')
                assert duals['value'].to_list() == pytest.approx([-49.0, 0.0, 0.0]), (
                    'January binds, at 50 - 1, and the other months do not'
                )

        def test_the_monthly_grouping_is_a_column_and_nothing_else(self):
            """Quarters instead of months is one different column in `month_of`, and the model is untouched."""
            month_of, sources = monthly()
            quarters = month_of.with_columns(pl.lit('2030-Q1').alias('month'))
            regrouped = {
                **sources,
                'month_of': quarters,
                'month': pl.DataFrame({'month': ['2030-Q1']}),
                'monthly_cap': pl.DataFrame(
                    {'month': ['2030-Q1'] * 2, 'generator': ['wind', 'gas'], 'value': [5.0, 1e4]}
                ),
            }
            with sps.solve(MONTHLY_YAML, regrouped) as result:
                assert result.is_ok
                assert result.dual('monthly_budget').height == 2, 'one row per group, and there is now one group'
                wind = result.primal('p').filter(pl.col('generator') == 'wind')['value'].sum()
                assert wind == pytest.approx(5.0), 'the cap now binds across the whole quarter'

        def test_a_mistyped_month_is_a_typo_and_not_a_new_group(self):
            """`2030-3` beside `2030-03` is checked against the declared months, not made a fourth group with a cap."""
            month_of, sources = monthly()
            typo = month_of.with_columns(
                pl.when(pl.col('month') == '2030-03').then(pl.lit('2030-3')).otherwise(pl.col('month')).alias('month')
            )
            with pytest.raises(
                DataError, match=r"relation 'month_of' has value\(s\) in 'month' that are not 'month' labels"
            ):
                sps.solve(MONTHLY_YAML, {**sources, 'month_of': typo})

    class TestTheTransportModel:
        def test_transport_yaml_agrees_with_an_independent_oracle(self):
            gens, lines, load = transport_data()
            data = _inputs(gens, lines, load)

            independent = transport_linopy_objective(gens, lines, load)
            assert np.isfinite(independent), 'indicator matrices, no sum involved — an oracle for the oracle'

            with differential(TRANSPORT_YAML, data, lp=True) as run:
                assert run.oracle == pytest.approx(independent, rel=RTOL), (
                    'both lanes and the LP file reach the independent oracle'
                )

    class TestTheHoleACoordinateCloses:
        """A label that is not a coordinate of its target is refused, and a label in no group is placed nowhere."""

        def test_a_parameter_carrying_a_coordinate_twice_is_refused(self):
            """A parameter is a function of its dimensions, so two rows for one coordinate have no answer."""
            gens, lines, load = transport_data()
            data = _inputs(gens, lines, load)
            data['p_max'] = pd.concat([data['p_max'], data['p_max'].head(1)])

            with pytest.raises(DataError, match="parameter 'p_max' has more than one row"):
                _relationally(data)

        def test_a_coordinate_bearing_dim_needs_a_labels_source(self):
            """Labels are inferred neither from the parameters over a dimension nor from a map over it."""
            gens, lines, load = transport_data()
            data = _inputs(gens, lines, load)
            del data['generator']

            with pytest.raises(DataError, match=re.escape("has its maps (sources['gen_bus'])")):
                _relationally(data)

        def test_a_partial_coordinate_places_its_orphans_nowhere(self):
            """`i2` is in no group, so `sum` places its terms nowhere and only `i0` and `i1` can meet the target of 3; `i2` stays 0."""
            sources = {
                'item': ['i0', 'i1', 'i2'],
                'grp': pl.DataFrame({'item': ['i0', 'i1'], 'g': ['g0', 'g0']}),
                'g': ['g0'],
                'cap': pl.DataFrame({'item': ['i0', 'i1', 'i2'], 'value': [5.0, 5.0, 5.0]}),
                'target': pl.DataFrame({'g': ['g0'], 'value': [3.0]}),
            }
            with differential(GROUPED_ITEMS, sources) as run:
                assert run.result.objective == pytest.approx(3.0, rel=1e-9, abs=1e-9), 'i0 and i1 meet the target of 3'

    class TestASumNamingNoDimension:
        """``sum()`` naming no dimension reduces every dimension its operand carries, in a scalar constraint (#1046)."""

        @pytest.mark.parametrize('spelling', sorted(BARE_AND_NESTED), ids=sorted(BARE_AND_NESTED))
        def test_a_bare_sum_builds_what_the_nest_builds(self, spelling, tmp_path):
            """The three spellings reach one optimum and write one LP file, where a budget row per coordinate reaches 70."""
            spec = _budget_spec(BARE_AND_NESTED[spelling])
            sources = _budget_sources([20.0, 20.0])

            with differential(spec, sources, lp=True) as run:
                assert run.result.objective == pytest.approx(45.0), (
                    'the budget binds once for the model, not once per row'
                )

            written = tmp_path / f'{spelling}.lp'
            sps.write(spec, sources, written)
            reference = tmp_path / 'reference.lp'
            sps.write(_budget_spec(BARE_AND_NESTED['nested']), sources, reference)
            assert written.read_text() == reference.read_text(), 'a bare sum wrote a different model than the nest'

        def test_a_bare_sum_skips_the_coordinates_its_operand_does_not_reach(self):
            """A reduction skips absent coordinates, so with gas absent the budget row is wind's two terms and does not bind."""
            spec = override(_budget_spec('sum(p * cost)'), **{'variables.p.where': 'p_max > 0'})
            with differential(spec, _budget_sources([20.0, 0.0])) as run:
                assert run.result.objective == pytest.approx(40.0, rel=1e-9, abs=1e-9), (
                    'wind at its 20 in both snapshots, under the budget of 60'
                )

    class TestABroadcastObjective:
        def test_the_broadcast_objective_agrees_with_the_linopy_lane(self):
            """An objective coefficient is the sum over the dimensions it projects away, 6666.0 where the last write gives 6000.0."""
            sources = {
                'snapshot': [0, 1, 2, 3],
                'bus': ['b0', 'b1', 'b2'],
                'w': pl.DataFrame({'snapshot': [0, 1, 2, 3], 'value': [1.0, 10.0, 100.0, 1000.0]}),
                'floor': pl.DataFrame({'bus': ['b0', 'b1', 'b2'], 'value': [1.0, 2.0, 3.0]}),
            }
            with differential(BROADCAST, sources, lp=True) as run:
                assert run.result.objective == pytest.approx(6666.0, rel=1e-9, abs=1e-9), (
                    'each floor times the sum of the four weights'
                )


class TestEdgeCases:
    class TestTheTransportModel:
        def test_sum_lowers_to_one_node_per_injection_term(self):
            program = schema_of(TRANSPORT_YAML).program

            (c,) = program.constraints.values()
            assert c.dims == ('bus', 'snapshot'), 'the dimensions sorted by name'
            terms = _flatten(c.lhs)
            grouped = {
                (
                    t.operand.operand.name,
                    t.operand.columns.dropped_dims,
                    t.operand.columns.name,
                    t.operand.columns.added_dims,
                )
                for t in terms
                if isinstance(t, Sum) and isinstance(t.operand, Join)
            }
            assert ('p', ('generator',), 'gen_bus', ('bus',)) in grouped, (
                'generation is grouped out of generator onto bus, through gen_bus and nothing else'
            )
            assert ('f', ('line',), 'line_to', ('bus',)) in grouped, (
                'inflow is grouped out of line onto bus, through line_to and nothing else'
            )

    class TestAGroupWithNoMember:
        def test_a_sum_over_a_dimension_with_no_labels_is_zero(self):
            """`sum(angle, over=tap)` with no tap is the empty sum, so each bus floors at one."""
            sources = {
                'bus': ['north', 'south'],
                'tap': pd.Index([], name='tap', dtype=str),
                'angle': pd.DataFrame({'bus': pd.Series([], dtype=str), 'tap': pd.Series([], dtype=str), 'value': []}),
            }
            with differential(SUM_OVER_NOTHING, sources) as run:
                assert float(run.result.objective) == pytest.approx(2.0, rel=RTOL), 'two buses at one each'

        def test_a_region_that_holds_no_member_of_a_group_adds_the_empty_sum(self):
            """Every load stands, so the otherwise region is empty at both buses, a sum of nothing and not a missing value."""
            sources = {
                'bus': ['north', 'south'],
                'load': ['a', 'b'],
                'load_bus': pl.DataFrame({'load': ['a', 'b'], 'bus': ['north', 'south']}),
                'p_set': pl.DataFrame({'load': ['a', 'b'], 'value': [3.0, 4.0]}),
                'active': pl.DataFrame({'load': ['a', 'b'], 'value': [True, True]}),
            }
            with differential(ACTIVE_LOADS, sources) as run:
                assert run.result.objective == pytest.approx(7.0, rel=1e-9, abs=1e-9), 'the two loads, 3 and 4'

    class TestWhereAGroupedSumLands:
        @pytest.mark.parametrize(
            ('bus', 'load'),
            [
                pytest.param(
                    ['north', 'south', 'east'],
                    pl.DataFrame({'bus': ['north', 'south', 'east'], 'value': [4.0, 6.0, 0.0]}),
                    id='a-label-no-generator-reaches',
                ),
                pytest.param(
                    ['south', 'north'],
                    pl.DataFrame({'bus': ['north', 'south'], 'value': [4.0, 6.0]}),
                    id='a-declared-order-that-is-not-sorted',
                ),
            ],
        )
        def test_a_grouped_sum_lands_on_the_dimension_it_declares(self, bus, load):
            """The result spans the labels bus is given, in their order, and not the sorted ones the relation reaches."""
            sources = {
                'generator': ['g1', 'g2'],
                'gen_bus': pl.DataFrame({'generator': ['g1', 'g2'], 'bus': ['north', 'south']}),
                'p_max': pl.DataFrame({'generator': ['g1', 'g2'], 'value': [10.0, 10.0]}),
                'bus': pl.DataFrame({'bus': bus}),
                'load': load,
            }
            with differential(AT_A_BUS, sources) as run:
                assert run.result.objective == pytest.approx(10.0, rel=1e-9, abs=1e-9), 'the loads of 4 and 6'

    class TestAGroupingOntoAPairIsOneProgramNode:
        def test_two_columns_lower_to_one_node_and_not_to_a_composition(self):
            """One grouping is one program node, where a composition would consume `generator` twice."""
            limit = schema_of(PLACEMENT).program.constraints['technology_at_bus']
            assert isinstance(limit.lhs, Sum)
            assert isinstance(limit.lhs.operand, Join)
            assert limit.lhs.operand.operand == VariableReference('p', dims=('generator',))
            columns = limit.lhs.operand.columns
            assert (columns.dropped_dims, columns.name, columns.added_dims) == (
                ('generator',),
                'gen_placement',
                ('bus', 'technology'),
            ), 'one join carrying one set of columns, each column read paired with the dimension it lands on'
