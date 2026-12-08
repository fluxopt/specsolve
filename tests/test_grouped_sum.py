"""A grouped sum over ``examples/transport.yaml`` and ``examples/monthly_budget.yaml``, and the program node it compiles to.

A grouped sum's own labels, an empty group, an orphan and a bare sum, as cases, are in ``frozen/grouped_sum.yaml`` and
``frozen/group_onto_a_pair.yaml``.
"""

from __future__ import annotations

import datetime as dt
import re
from pathlib import Path

import numpy as np
import polars as pl
import pytest
from mathspec.program import Add, ExpressionReference, Join, Negate, Sum, VariableReference

import specsolve as sps
from specsolve.errors import DataError
from tests.conftest import EXAMPLES_DIR, schema_of
from tests.differential import RTOL, differential
from tests.models import evaluate_on_the_spec
from tests.oracle import operators, pd, specsolve_linopy, transport_linopy_objective, xr

TRANSPORT_YAML = EXAMPLES_DIR / 'transport.yaml'
MONTHLY_YAML = EXAMPLES_DIR / 'monthly_budget.yaml'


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


def _terms(expr):
    if isinstance(expr, Add):
        return _terms(expr.left) + _terms(expr.right)
    if isinstance(expr, Negate):
        return _terms(expr.operand)
    if isinstance(expr, ExpressionReference):
        return _terms(expr.body)
    return [expr]


def _mistyped_bus(data):
    data['gen_bus'] = data['gen_bus'].assign(bus=['nowhere', *data['gen_bus']['bus'][1:]])


def _a_generator_on_two_buses(data):
    data['gen_bus'] = pd.concat([data['gen_bus'], data['gen_bus'].head(1).assign(bus='b3')])


def _a_capacity_given_twice(data):
    data['p_max'] = pd.concat([data['p_max'], data['p_max'].head(1)])


def _no_generator_labels(data):
    del data['generator']


class TestTheTransportModel:
    def test_transport_agrees_with_an_independent_oracle(self, transport_data):
        """Indicator matrices and no sum: an oracle for the oracle, and both lanes and the LP file reach it."""
        gens, lines, load = transport_data
        independent = transport_linopy_objective(gens, lines, load)
        assert np.isfinite(independent)
        with differential(TRANSPORT_YAML, _inputs(gens, lines, load), lp=True) as run:
            assert run.oracle == pytest.approx(independent, rel=RTOL), 'the lanes reach the oracle of the oracle'

    @pytest.mark.parametrize(
        ('mutate', 'refusal'),
        [
            pytest.param(_mistyped_bus, "not 'bus' labels", id='a-mistyped-coordinate-would-drop-its-generator'),
            pytest.param(_a_generator_on_two_buses, 'more than once', id='a-coordinate-must-be-single-valued'),
            pytest.param(
                _a_capacity_given_twice, "parameter 'p_max' has more than one row", id='a-parameter-row-twice'
            ),
            pytest.param(
                _no_generator_labels,
                re.escape("has its maps (sources['gen_bus'])"),
                id='labels-are-inferred-from-no-map',
            ),
        ],
    )
    def test_a_hole_in_a_coordinate_is_refused_on_both_lanes(self, transport_data, mutate, refusal):
        """A label outside its target, two buses for one generator, two rows for one value, or no labels at all."""
        data = _inputs(*transport_data)
        mutate(data)
        with pytest.raises(DataError, match=refusal):
            sps.build(schema_of(TRANSPORT_YAML), data).close()
        with pytest.raises(DataError, match=refusal):
            specsolve_linopy.build(TRANSPORT_YAML, data)


class TestAGroupedSumIsOneProgramNode:
    @pytest.mark.parametrize(
        ('path', 'constraint', 'dims', 'grouped'),
        [
            pytest.param(
                TRANSPORT_YAML,
                'balance',
                ('bus', 'snapshot'),
                {
                    (VariableReference('p', dims=('generator', 'snapshot')), ('generator',), 'gen_bus', ('bus',)),
                    (VariableReference('f', dims=('line', 'snapshot')), ('line',), 'line_to', ('bus',)),
                    (VariableReference('f', dims=('line', 'snapshot')), ('line',), 'line_from', ('bus',)),
                },
                id='one-node-per-injection-term',
            ),
            pytest.param(
                Path(__file__).parent / 'frozen' / 'models' / 'group_onto_a_pair_placement.yaml',
                'technology_at_bus',
                ('bus', 'technology'),
                {(VariableReference('p', dims=('generator',)), ('generator',), 'gen_placement', ('bus', 'technology'))},
                id='two-columns-are-one-node-not-a-composition',
            ),
        ],
    )
    def test_each_grouped_term_is_one_join_through_its_relation(self, path, constraint, dims, grouped):
        """Each term leaves its dimension through one relation; a composition would consume `generator` twice."""
        row = schema_of(path).program.constraints[constraint]
        assert row.dims == dims, 'the dimensions sorted by name'
        terms = {
            (t.operand.operand, t.operand.columns.dropped_dims, t.operand.columns.name, t.operand.columns.added_dims)
            for t in _terms(row.lhs)
            if isinstance(t, Sum) and isinstance(t.operand, Join)
        }
        assert terms == grouped, 'each term read through one relation, landed on the dimensions it names'

    def test_the_linopy_grouper_reads_zero_where_no_member_lands(self):
        """The combination the unstack invents is an empty sum and not a NaN, checked here since no model reaches it."""
        generator = pd.Index(['g1', 'g2'], name='generator')
        grouped = operators.operator_grouped_sum(
            xr.DataArray([1.0, 2.0], coords=[generator]),
            (xr.DataArray(['a', 'b'], coords=[generator]), xr.DataArray(['wind', 'sun'], coords=[generator])),
            into=('bus', 'technology'),
            labels={
                'bus': pd.Index(['a', 'b'], name='bus'),
                'technology': pd.Index(['wind', 'sun'], name='technology'),
            },
        )
        assert grouped.to_series().to_dict() == {
            ('a', 'wind'): 1.0,
            ('a', 'sun'): 0.0,
            ('b', 'wind'): 0.0,
            ('b', 'sun'): 2.0,
        }, 'the two combinations nobody sits at are zero-length sums, and a zero-length sum is 0'

    def test_a_calculation_grouped_through_a_relation_is_relabelled_onto_its_target(self):
        """`sum(over=generator, by=bus[node])` replaces generator with its node, and the dimensions sort by name."""
        table = evaluate_on_the_spec('by_node').sort('snapshot', 'node')
        assert table.columns == ['node', 'snapshot', 'value'], 'the node it maps to, dimensions in name order'
        assert {(s, n): v for n, s, v in table.iter_rows()} == pytest.approx(
            {(0, 'n1'): 10.0, (0, 'n2'): 2.0, (1, 'n1'): 20.0, (1, 'n2'): 3.0, (2, 'n1'): 5.0, (2, 'n2'): 7.0}
        ), 'each generator sits alone on its node, so the grouped value is its own dispatch'


@pytest.fixture
def monthly():
    """The `month_of` table and the sources: six snapshots over three calendar months, wind capped in the first."""
    hours = [dt.datetime(2030, 1, 1) + dt.timedelta(days=15 * i) for i in range(6)]
    month_of = pl.DataFrame({'snapshot': hours}).with_columns(month=pl.col('snapshot').dt.strftime('%Y-%m'))
    months = sorted(set(month_of['month']))
    gens = ['wind', 'gas']
    return month_of, {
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


class TestGroupingTime:
    def test_a_monthly_budget_binds_and_prices_itself_as_the_page_prints(self, monthly):
        """January's cap of 5 binds and prices at gas's 50 against wind's 1, on the one table the page prints."""
        month_of, sources = monthly
        fences = re.findall(
            r'^```text\n(.*?)^```', Path('docs/examples/monthly_budget.md').read_text(), re.MULTILINE | re.DOTALL
        )
        printed = [block for block in fences if block.startswith('shape: (')]
        assert len(printed) == 1, 'the page prints exactly one table'
        with pl.Config(restore_defaults=True):
            assert printed[0].rstrip('\n') == str(month_of), 'the table the page prints is the one solved'

        with sps.solve(MONTHLY_YAML, sources) as result:
            wind = result.primal('p').filter(pl.col('generator') == 'wind').join(month_of, on='snapshot')
            assert wind.group_by('month').agg(pl.col('value').sum()).sort('month')['value'].to_list() == pytest.approx(
                [5.0, 10.0, 20.0]
            ), '3 snapshots in Jan (capped at 5), 1 in Feb, 2 in Mar — unequal groups'
            duals = result.dual('monthly_budget').filter(pl.col('generator') == 'wind').sort('month')
            assert duals['value'].to_list() == pytest.approx([-49.0, 0.0, 0.0]), 'January binds, at 50 - 1'

    def test_the_monthly_grouping_is_a_column_and_a_mistyped_month_is_a_typo(self, monthly):
        """Quarters instead of months is one different column in `month_of`; `2030-3` is no fourth group but a typo."""
        month_of, sources = monthly
        regrouped = {
            **sources,
            'month_of': month_of.with_columns(month=pl.lit('2030-Q1')),
            'month': pl.DataFrame({'month': ['2030-Q1']}),
            'monthly_cap': pl.DataFrame({'month': ['2030-Q1'] * 2, 'generator': ['wind', 'gas'], 'value': [5.0, 1e4]}),
        }
        with sps.solve(MONTHLY_YAML, regrouped) as result:
            assert result.dual('monthly_budget').height == 2, 'one row per group, and there is now one group'
            wind = result.primal('p').filter(pl.col('generator') == 'wind')['value'].sum()
            assert wind == pytest.approx(5.0), 'the cap now binds across the whole quarter'
        typo = month_of.with_columns(month=pl.col('month').replace('2030-03', '2030-3'))
        with pytest.raises(
            DataError, match=r"relation 'month_of' has value\(s\) in 'month' that are not 'month' labels"
        ):
            sps.solve(MONTHLY_YAML, {**sources, 'month_of': typo})


class TestASumNamingNoDimension:
    def test_a_sum_over_a_dimension_with_no_labels_is_zero(self):
        """`sum(angle, over=tap)` with no tap is the empty sum that still keeps its bus, so each bus floors at one."""
        spec = {
            'dimensions': {'bus': {'dtype': 'str'}, 'tap': {'dtype': 'str'}},
            'parameters': {'angle': {'dims': ['bus', 'tap']}},
            'variables': {'g': {'dims': ['bus'], 'bounds': {'lower': 0}}},
            'constraints': {'floor': {'dims': ['bus'], 'expression': 'g >= sum(angle, over=tap) + 1'}},
            'objective': {'sense': 'minimize', 'expression': 'sum(g)'},
        }
        sources = {
            'bus': ['north', 'south'],
            'tap': pd.Index([], name='tap', dtype=str),
            'angle': pd.DataFrame({'bus': pd.Series([], dtype=str), 'tap': pd.Series([], dtype=str), 'value': []}),
        }
        with differential(spec, sources) as run:
            assert float(run.result.objective) == pytest.approx(2.0, rel=RTOL), 'two buses at one each'

    @pytest.mark.parametrize(
        'budget',
        [
            pytest.param('sum(p * cost)', id='bare'),
            pytest.param('sum(sum(p * cost, over=generator), over=snapshot)', id='nested'),
            pytest.param('sum(sum(p * cost, over=snapshot), over=generator)', id='nested-the-other-way'),
        ],
    )
    def test_a_bare_sum_builds_what_the_nest_builds(self, budget, tmp_path):
        """A bare `sum()` reduces every dimension its operand carries: one budget row, where one per row reaches 70 (#1046)."""

        def spec(budget: str) -> dict:
            return {
                'dimensions': {'snapshot': {'dtype': 'int', 'ordered': True}, 'generator': {'dtype': 'str'}},
                'parameters': {'p_max': {'dims': ['generator']}, 'cost': {'dims': ['generator']}, 'cap': {'dims': []}},
                'variables': {'p': {'dims': ['snapshot', 'generator'], 'bounds': {'lower': 0, 'upper': 'p_max'}}},
                'constraints': {'budget': {'dims': [], 'expression': f'{budget} <= cap'}},
                'objective': {'sense': 'maximize', 'expression': 'sum(p)'},
            }

        sources = {
            'snapshot': pl.DataFrame({'snapshot': [0, 1]}),
            'generator': ['wind', 'gas'],
            'p_max': pl.DataFrame({'generator': ['wind', 'gas'], 'value': [20.0, 20.0]}),
            'cost': pl.DataFrame({'generator': ['wind', 'gas'], 'value': [1.0, 4.0]}),
            'cap': pl.DataFrame({'value': [60.0]}),
        }
        with differential(spec(budget), sources, lp=True) as run:
            assert run.result.objective == pytest.approx(45.0), 'the budget binds once for the model, not once per row'
        written = sps.write(spec(budget), sources, tmp_path / 'written.lp')
        nested = sps.write(spec('sum(sum(p * cost, over=generator), over=snapshot)'), sources, tmp_path / 'nested.lp')
        assert written.read_text() == nested.read_text(), 'a bare sum wrote a different model than the nest'
