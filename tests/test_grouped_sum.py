"""sum over ``examples/transport.yaml`` and ``examples/monthly_budget.yaml``, and the tables a grouped sum builds.

A grouped sum's own labels, an empty group and a bare sum, as cases, are in ``frozen/grouped_sum.yaml``.
"""

from __future__ import annotations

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
)

import specsolve as sps
from specsolve.errors import DataError
from tests.conftest import EXAMPLES_DIR, schema_of
from tests.differential import RTOL, differential
from tests.oracle import pd, specsolve_linopy, transport_linopy_objective

TRANSPORT_YAML = EXAMPLES_DIR / 'transport.yaml'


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
        'generator.bus': gens[['generator', 'bus']],
        'line.line_from': lines[['line', 'from_bus']].rename(columns={'from_bus': 'line_from'}),
        'line.line_to': lines[['line', 'to_bus']].rename(columns={'to_bus': 'line_to'}),
    }


# ---------------------------------------------------------------------------
# compiling
# ---------------------------------------------------------------------------


def _flatten(expr):
    if isinstance(expr, Add):
        return _flatten(expr.left) + _flatten(expr.right)
    if isinstance(expr, Negate):
        return _flatten(expr.operand)
    if isinstance(expr, ExpressionReference):
        return _flatten(expr.body)
    return [expr]


class TestTheTransportModel:
    def test_transport_yaml_agrees_with_an_independent_oracle(self, transport_data):
        gens, lines, load = transport_data
        data = _inputs(gens, lines, load)

        independent = transport_linopy_objective(gens, lines, load)
        assert np.isfinite(independent), 'indicator matrices, no sum involved — an oracle for the oracle'

        with differential(TRANSPORT_YAML, data, lp=True) as run:
            assert run.oracle == pytest.approx(independent, rel=RTOL)

    def test_sum_lowers_to_one_node_per_injection_term(self):
        program = schema_of(TRANSPORT_YAML).program

        (c,) = program.constraints.values()
        assert c.dims == ('bus', 'snapshot'), 'the dimensions sorted by name'
        terms = _flatten(c.lhs)
        grouped = {
            (
                t.operand.operand.name,
                t.operand.columns.name,
                t.operand.columns.joined,
                t.operand.columns.grouped,
            )
            for t in terms
            if isinstance(t, Sum) and isinstance(t.operand, Join)
        }
        assert ('p', 'generator', ('generator',), ('bus',)) in grouped, (
            'generation is grouped out of generator onto bus, through generator[bus] and nothing else'
        )
        assert ('f', 'line', ('line',), ('line_to',)) in grouped, (
            'inflow is grouped out of line onto bus, through line[line_to] and nothing else'
        )


def _relationally(data):
    sps.build(schema_of(TRANSPORT_YAML), data).close()


PARTIAL_YAML = """
dimensions:
  g: {dtype: str}
  item: {dtype: str}
mappings:
  item:
    g: {dim: g, missing: absent}
parameters:
  cap: {dims: [item]}
  target: {dims: [g]}
variables:
  x:
    dims: [item]
    bounds: {lower: 0, upper: cap}
constraints:
  meet:
    dims: [g]
    expression: sum(x, over=item, by=item[g]) >= target
objective:
  sense: minimize
  expression: sum(x, over=item)
"""


def _partial_inputs():
    """`item` carries mapping `g`: i0 and i1 in group g0, i2 in none."""
    items = ['i0', 'i1', 'i2']
    labels = pd.DataFrame({'item': items})
    grp = pd.DataFrame({'item': ['i0', 'i1'], 'g': ['g0', 'g0']})
    return (
        {  # relational sources
            'item': labels,
            'item.g': grp,
            'g': pd.DataFrame({'g': ['g0']}),
            'cap': pd.DataFrame({'item': items, 'value': [5.0, 5.0, 5.0]}),
            'target': pd.DataFrame({'g': ['g0'], 'value': [3.0]}),
        },
        {  # the same, in the shapes the linopy lane is usually fed
            'cap': pd.Series([5.0, 5.0, 5.0], index=pd.Index(items, name='item')),
            'target': pd.Series([3.0], index=pd.Index(['g0'], name='g')),
            'item': labels,
            'item.g': grp,
            'g': pd.Index(['g0'], name='g'),
        },
    )


class TestTheHoleACoordinateCloses:
    """A label that is not a coordinate of its target is refused, and a label in no group is placed nowhere."""

    def test_a_mistyped_coordinate_is_refused_on_both_lanes(self, transport_data):
        """A mapping value that is not a declared label would drop its generator out of the balance silently."""
        gens, lines, load = transport_data
        bad = gens.copy()
        bad.loc[bad.index[0], 'bus'] = 'nowhere'  # a bus that does not exist
        data = _inputs(bad, lines, load)

        with pytest.raises(DataError, match="not 'bus' labels"):
            _relationally(data)
        with pytest.raises(DataError, match="not 'bus' labels"):
            specsolve_linopy.build(TRANSPORT_YAML, data)

    def test_a_coordinate_must_be_single_valued(self, transport_data):
        """Two rows that disagree about a generator's bus are refused, with the mapping alone doubled."""
        gens, lines, load = transport_data
        other = 's' if gens['bus'].iloc[0] != 's' else 'n'
        data = _inputs(gens, lines, load)
        data['generator.bus'] = pd.concat([data['generator.bus'], data['generator.bus'].head(1).assign(bus=other)])

        with pytest.raises(DataError, match='more than once'):
            _relationally(data)

    def test_a_parameter_carrying_a_coordinate_twice_is_refused(self, transport_data):
        """A parameter is a function of its dimensions, so two rows for one coordinate have no answer."""
        gens, lines, load = transport_data
        data = _inputs(gens, lines, load)
        data['p_max'] = pd.concat([data['p_max'], data['p_max'].head(1)])

        with pytest.raises(DataError, match="parameter 'p_max' has more than one row"):
            _relationally(data)

    def test_a_coordinate_bearing_dim_needs_a_labels_source(self, transport_data):
        """Labels are inferred neither from the parameters over a dimension nor from a mapping of it."""
        gens, lines, load = transport_data
        data = _inputs(gens, lines, load)
        del data['generator']

        with pytest.raises(DataError, match="dimension 'generator' has no labels"):
            _relationally(data)

    def test_a_partial_coordinate_places_its_orphans_nowhere(self, tmp_path):
        """`i2` is in no group, so `sum` places its terms nowhere and only `i0` and `i1` can meet the target of 3."""
        path = tmp_path / 'partial.yaml'
        path.write_text(PARTIAL_YAML)
        sources, data = _partial_inputs()

        with sps.solve(path, sources) as result:
            assert result.is_ok
            assert result.objective == pytest.approx(3.0)
            assert result.to_pandas('x').set_index('item')['value']['i2'] == pytest.approx(0.0), (
                'the orphan is still a variable; it just carries no group obligation'
            )

        model = specsolve_linopy.build(path, data)
        model.solve(solver_name='highs', output_flag=False)
        assert float(model.objective.value) == pytest.approx(3.0)


MONTHLY_YAML = EXAMPLES_DIR / 'monthly_budget.yaml'
MONTHLY_PAGE = Path('docs/examples/monthly_budget.md')


@pytest.fixture
def monthly():
    """The `snapshot.month` table and the sources: six snapshots over three calendar months, wind capped in the first."""
    import datetime as dt

    hours = [dt.datetime(2030, 1, 1) + dt.timedelta(days=15 * i) for i in range(6)]
    snapshots = pl.DataFrame({'snapshot': hours})
    month_of = snapshots.with_columns(pl.col('snapshot').dt.strftime('%Y-%m').alias('month'))
    months = sorted(set(month_of['month']))
    gens = ['wind', 'gas']
    return (
        month_of,
        {
            'snapshot': snapshots,
            'snapshot.month': month_of,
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


class TestGroupingTime:
    def test_a_monthly_budget_binds_and_prices_itself(self, monthly):
        """January's cap of 5 binds and prices at gas's 50 against wind's 1, the number the gallery page quotes."""
        month_of, sources = monthly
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
            assert duals['value'].to_list() == pytest.approx([-49.0, 0.0, 0.0])

    def test_the_monthly_grouping_is_a_column_and_nothing_else(self, monthly):
        """Quarters instead of months is one different column in `snapshot.month`, and the model is untouched."""
        month_of, sources = monthly
        quarters = month_of.with_columns(pl.lit('2030-Q1').alias('month'))
        regrouped = {
            **sources,
            'snapshot.month': quarters,
            'month': pl.DataFrame({'month': ['2030-Q1']}),
            'monthly_cap': pl.DataFrame({'month': ['2030-Q1'] * 2, 'generator': ['wind', 'gas'], 'value': [5.0, 1e4]}),
        }
        with sps.solve(MONTHLY_YAML, regrouped) as result:
            assert result.is_ok
            assert result.dual('monthly_budget').height == 2, 'one row per group, and there is now one group'
            wind = result.primal('p').filter(pl.col('generator') == 'wind')['value'].sum()
            assert wind == pytest.approx(5.0), 'the cap now binds across the whole quarter'

    def test_a_mistyped_month_is_a_typo_and_not_a_new_group(self, monthly):
        """`2030-3` beside `2030-03` is checked against the declared months, not made a fourth group with a cap."""
        month_of, sources = monthly
        typo = month_of.with_columns(
            pl.when(pl.col('month') == '2030-03').then(pl.lit('2030-3')).otherwise(pl.col('month')).alias('month')
        )
        with pytest.raises(
            DataError, match=r"mapping 'snapshot.month' has value\(s\) in 'month' that are not 'month' labels"
        ):
            sps.solve(MONTHLY_YAML, {**sources, 'snapshot.month': typo})

    def test_the_table_the_page_prints_is_the_table_it_solves(self, monthly):
        """The one table the page prints is the table these tests build, formatted with polars' defaults restored."""
        month_of, _sources = monthly
        fences = re.findall(r'^```text\n(.*?)^```', MONTHLY_PAGE.read_text(), re.MULTILINE | re.DOTALL)
        printed = [block for block in fences if block.startswith('shape: (')]
        assert len(printed) == 1, 'the page prints exactly one table'
        with pl.Config(restore_defaults=True):
            assert printed[0].rstrip('\n') == str(month_of)


#: `tap` has no labels, so the angle each bus reads is a sum over nothing that
#: still keeps the bus it is read at.
SUM_OVER_NOTHING = {
    'dimensions': {'bus': {'dtype': 'str'}, 'tap': {'dtype': 'str'}},
    'parameters': {'angle': {'dims': ['bus', 'tap']}},
    'variables': {'g': {'dims': ['bus'], 'bounds': {'lower': 0}}},
    'constraints': {'floor': {'dims': ['bus'], 'expression': 'g >= sum(angle, over=tap) + 1'}},
    'objective': {'sense': 'minimize', 'expression': 'sum(g)'},
}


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


class TestASumNamingNoDimension:
    """``sum()`` naming no dimension reduces every dimension its operand carries, in a scalar constraint (#1046)."""

    @pytest.mark.parametrize('spelling', sorted(BARE_AND_NESTED), ids=sorted(BARE_AND_NESTED))
    def test_a_bare_sum_builds_what_the_nest_builds(self, spelling, tmp_path):
        """The three spellings reach one optimum and write one LP file, where a budget row per coordinate reaches 70."""
        spec = _budget_spec(BARE_AND_NESTED[spelling])
        sources = _budget_sources([20.0, 20.0])

        with differential(spec, sources, lp=True) as run:
            assert run.result.objective == pytest.approx(45.0), 'the budget binds once for the model, not once per row'

        written = tmp_path / f'{spelling}.lp'
        sps.write(spec, sources, written)
        reference = tmp_path / 'reference.lp'
        sps.write(_budget_spec(BARE_AND_NESTED['nested']), sources, reference)
        assert written.read_text() == reference.read_text(), 'a bare sum wrote a different model than the nest'
