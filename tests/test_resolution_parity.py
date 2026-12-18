"""The linopy lane refuses what the relational lane refuses, in the same words, and builds the same model.

Degree 1 lives in ``mathspec.degree`` and both lanes ask it. A relation shape both lanes build is in
``test_conditioned_relations.py``.
"""

from __future__ import annotations

import datetime

import numpy as np
import polars as pl
import pytest
import yaml as pyyaml

import specsolve as sps
from specsolve.errors import LanguageError
from tests.differential import differential
from tests.helpers import in_coordinate_order, override, spec_mapping
from tests.models import (
    DISPATCH_COST,
    DISPATCH_GENERATORS,
    DISPATCH_P_MAX,
    DISPATCH_SPEC,
    RESOLUTION_PARITY_ACCEPTED,
    dispatch_spec_inputs,
    dispatch_spec_path,
)
from tests.oracle import loader, pd, specsolve_linopy

#: Conditions this sweep cannot host, with the test that checks each instead. A
#: bare variable name is a self-reference in ``p``'s own where and spans a dimension
#: ``balance`` does not (#469); dispatch declares no relation.
COVERED_ELSEWHERE = {
    'VariableDefined': 'tests/test_absence.py::test_a_bare_variable_name_in_a_where_asks_whether_it_exists',
    'RelationComparison': 'tests/test_label_coords.py::test_a_where_reads_a_relation',
    'RelationPairComparison': 'tests/test_label_coords.py::test_a_relation_where_agrees_with_the_oracle',
    'RelationDefined': 'tests/test_label_coords.py::test_a_where_reads_a_relation',
    'JoinedCondition': 'tests/test_label_coords.py::test_a_relation_where_agrees_with_the_oracle',
    'ConditionReference': 'tests/internals/engine/test_engine.py::TestEdgeCases::TestBothLanesResolveAConditionAlike',
}


def _shaped(relations: dict, expression: str, dims: list[str]) -> dict:
    """A model whose one constraint joins through *relations*, both ends named where the entry leaves a choice."""
    declared = {'generator': {'dtype': 'str'}, 'bus': {'dtype': 'str'}, 'period': {'dtype': 'int', 'ordered': True}}
    sides = [side for r in relations.values() for side in (r['key'], r.get('values', []))]
    over = [d for s in sides for d in (s.values() if isinstance(s, dict) else [s] if isinstance(s, str) else s)]
    used = {'generator', 'period', *dims, *over}
    return {
        'dimensions': {name: dtype for name, dtype in declared.items() if name in used},
        'relations': relations,
        'parameters': {'load': {'dims': dims}},
        'variables': {'p': {'dims': ['generator', 'period'], 'bounds': {'lower': 0, 'upper': 10}}},
        'constraints': {'bal': {'dims': dims, 'expression': expression}},
        'objective': {'sense': 'minimize', 'expression': 'sum(p)'},
    }


def _both_lanes(spec, data) -> tuple[tuple[str, str], tuple[int, int]]:
    """Each lane's termination condition and rows, ``(linopy, relational)``; the linopy lane keeps a zero's row."""
    m = specsolve_linopy.build(spec, data)
    linopy_status = m.solve(solver_name='highs', io_api='direct', sanitize_zeros=False)[1]
    with sps.build(spec, data) as model:
        return (linopy_status, model.solve().termination_condition), (m.ncons, model.metrics().rows)


def _empty(**columns: str) -> pd.DataFrame:
    return pd.DataFrame({name: pd.Series([], dtype=dtype) for name, dtype in columns.items()})


#: A floor on `x` where the bool parameter `active` holds.
FLOORED_WHERE_ACTIVE = spec_mapping("""
dimensions:
  t: {dtype: int, ordered: true}
parameters:
  active: {dims: [t], dtype: bool, missing: false}
  cap: {dims: [t]}
variables:
  x: {dims: [t], bounds: {lower: 0, upper: cap}}
constraints:
  floor: {dims: [t], expression: x >= cap, where: active}
objective: {sense: minimize, expression: 'sum(x, over=t)'}
""")

#: A scalar row, a scalar column and a scalar parameter beside a column per `f`.
SCALAR_ROW = spec_mapping("""
dimensions:
  f: {dtype: str}
parameters:
  cost: {dims: [f]}
  budget: {dims: []}
variables:
  x: {dims: [f], bounds: {lower: 0, upper: 100}}
  slack: {dims: [], bounds: {lower: 0, upper: 10}}
constraints:
  budget_row: {dims: [], expression: 'sum(x, over=f) - slack <= budget'}
objective: {sense: maximize, expression: sum(x * cost)}
""")


def _scalar_row_sources() -> dict:
    """Three columns of cost 1, 2 and 3 under a budget of 120."""
    return {
        'f': ['a', 'b', 'c'],
        'cost': pl.DataFrame({'f': ['a', 'b', 'c'], 'value': [1.0, 2.0, 3.0]}),
        'budget': 120.0,
    }


#: A voltage law per cycle and snapshot, whose rows a network with no cycles leaves with no coordinate.
OVER_NO_CYCLES = spec_mapping("""
dimensions:
  t: {dtype: int, ordered: true}
  cycle: {dtype: str}
  line: {dtype: str}
parameters:
  cost: {dims: [line]}
variables:
  s: {dims: [t, line], bounds: {lower: 0, upper: 10}}
  f: {dims: [t, cycle], bounds: {lower: 0, upper: 1}}
constraints:
  kvl: {dims: [t, cycle], expression: 'f + sum(s, over=line) == 1'}
objective: {sense: minimize, expression: sum(cost * s)}
""")

#: The same model the language's own expansion suite expands, copied rather
#: than imported: that suite travels with the language and this one does not.
EXPANSION_YAML = """
dimensions:
  snapshot: {dtype: int, ordered: true}
  generator: {dtype: str}
parameters:
  p_max: {dims: [generator]}
  cost: {dims: [generator]}
  load: {dims: [snapshot]}
expressions:
  total_generation: sum(p, over=generator)
macros:
  weighted_sum:
    args: [array, weights]
    kwargs: [over]
    template: sum(array * weights, over=over)
variables:
  p:
    dims: [snapshot, generator]
    where: "p_max > 0"
    bounds: {lower: 0, upper: p_max}
constraints:
  balance:
    dims: [snapshot]
    expression: total_generation == load
objective:
  sense: minimize
  expression: sum(weighted_sum(p, cost, over=generator))
"""


class TestContract:
    class TestBothLanesResolveAConditionAlike:
        def test_a_bool_parameter_is_a_condition_on_both_lanes(self):
            """A bool parameter reads as its own value, so true keeps the floor at t=0 and false or no row leaves it absent."""
            sources = {
                't': [0, 1, 2],
                'active': pl.DataFrame({'t': [0, 1], 'value': [True, False]}),
                'cap': pl.DataFrame({'t': [0, 1, 2], 'value': [1.0, 1.0, 1.0]}),
            }
            with differential(FLOORED_WHERE_ACTIVE, sources) as run:
                assert run.result.objective == 1.0, 'the floor of 1 at t=0 alone'

    class TestTheEmptyCoordinate:
        def test_the_empty_coordinate_builds_on_both_lanes(self):
            """A scalar row, a scalar column and a scalar value in one model, each one coordinate and not one per f (#320)."""
            with differential(SCALAR_ROW, _scalar_row_sources()) as run:
                assert run.result.objective == 360.0
                assert in_coordinate_order(run.result.dual('budget_row')) == [2.0], 'one price for the one row'
                assert in_coordinate_order(run.result.primal('slack')) == [10.0], 'one slack, at its bound'
                assert in_coordinate_order(run.result.primal('x')) == [0.0, 30.0, 100.0], (
                    'the budget fills the dearest column first'
                )

    class TestARowLeftWithNothing:
        """A row the data leaves with no variable is built on both lanes, and binds on its constants alone."""

        def test_a_constraint_row_left_with_no_variables(self, tmp_path):
            """A variable left absent at the first snapshot leaves ``0 == demand`` in a sum there, which neither lane drops."""
            statuses, rows = _both_lanes(
                dispatch_spec_path(tmp_path, **{'variables.p.where': 'snapshot > 0'}), dispatch_spec_inputs()
            )
            assert rows[0] == rows[1], f'the lanes build {rows} rows'
            assert statuses == ('infeasible', 'infeasible'), 'demand at the first snapshot has no generator to meet it'

    class TestExpansionOnBothLanes:
        """`macros:` and `expressions:` expand before dispatch, so the harness agreeing on the objective is the claim (#1150)."""

        def test_a_macro_and_a_named_expression_mean_the_same_on_both_lanes(self):
            rng = np.random.default_rng(5)
            n_s = 24
            data = {
                'p_max': pd.Series(dict(zip(DISPATCH_GENERATORS, DISPATCH_P_MAX, strict=True))),
                'cost': pd.Series(dict(zip(DISPATCH_GENERATORS, DISPATCH_COST, strict=True))),
                'load': pd.Series(
                    (rng.uniform(0.2, 0.8, n_s) * sum(DISPATCH_P_MAX)).round(3),
                    index=pd.RangeIndex(n_s, name='snapshot'),
                ),
            }
            labels = {'snapshot': pd.RangeIndex(n_s, name='snapshot'), 'generator': list(DISPATCH_GENERATORS)}

            with differential(EXPANSION_YAML, data | labels):
                pass


class TestRefusals:
    class TestBothLanesResolveAConditionAlike:
        @pytest.mark.parametrize(
            ('patch', 'match'),
            [
                pytest.param(
                    {'variables.p.where': 'typo_name > 0'}, "'typo_name' not found", id='a-name-nothing-declares'
                ),
                pytest.param(
                    {'variables.p.where': 'generator == snapshot'},
                    'compares against dimension',
                    id='a-dimension-on-the-right',
                ),
                pytest.param(
                    {'variables.p.where': 'nonexistent'}, "'nonexistent' not found", id='a-bare-name-nothing-declares'
                ),
                pytest.param(
                    {'variables.p.where': 'snapshot'},
                    'bare dimension name is true at every coordinate',
                    id='a-bare-dimension-name',
                ),
                pytest.param(
                    {'constraints.balance.expression': 'p_max <= 1'},
                    'decides nothing',
                    id='a-comparison-that-carries-no-variable-1171',
                ),
                pytest.param(
                    {'objective.expression': 'sum(p) * sum(p)'},
                    'sums of more than one term',
                    id='two-reductions-multiplied-even-in-the-objective',
                ),
                pytest.param(
                    {'objective.expression': 'sum(cost / p)'}, 'divisor contains variables', id='a-variable-divisor'
                ),
                pytest.param(
                    {'objective.expression': 'sum(p ** 2)'},
                    'has a variable in its base or exponent',
                    id='a-power-over-a-variable',
                ),
            ],
        )
        def test_both_lanes_refuse_the_same_spec_in_the_same_words(self, tmp_path, patch, match):
            """A where, a row deciding nothing (#1171) or degree 2: each refused at load on both lanes, in one sentence."""
            path = dispatch_spec_path(tmp_path, **patch)
            with pytest.raises(LanguageError, match=match) as linopy_lane:
                specsolve_linopy.build(path, dispatch_spec_inputs())
            with pytest.raises(LanguageError, match=match) as relational:
                sps.check(path)
            assert str(relational.value).endswith(str(linopy_lane.value)), 'one refusal, in the same words'

    class TestWhatTheLinopyLaneRefuses:
        @pytest.mark.parametrize(
            ('relations', 'expression', 'dims', 'match'),
            [
                pytest.param(
                    {'season_of': {'key': ['generator', 'period'], 'values': 'bus'}},
                    'shift(p, along=period, offset=1, edge=0, within=season_of[bus]) >= load',
                    ['generator', 'period'],
                    r"a partition by 'season_of' groups by a map keyed by \['generator', 'period'\]",
                    id='a-partition-by-a-conditioned-map',
                ),
            ],
        )
        def test_the_linopy_lane_refuses_a_shape_it_does_not_build_and_names_the_lane_that_does(
            self, relations: dict, expression: str, dims: list[str], match: str
        ) -> None:
            """An `OracleCannotBuildError` as the linopy lane starts, before any data is read, names the relational lane."""
            spec = _shaped(relations, expression, dims)
            sps.check(spec)
            with pytest.raises(loader.OracleCannotBuildError, match=match) as caught:
                specsolve_linopy.build(spec, {})
            assert 'sps.build()/sps.solve()' in str(caught.value), 'the refusal names the route around it'


class TestEdgeCases:
    class TestTheEmptyCoordinate:
        @pytest.mark.parametrize(
            ('where', 'objective', 'dual'),
            [
                pytest.param('budget > 999.0', 600.0, [], id='left-absent'),
                pytest.param('budget > 10.0', 360.0, [2.0], id='kept'),
            ],
        )
        def test_a_narrowed_scalar_variable_takes_its_row_with_it(self, where, objective, dual):
            """Absence spreads through arithmetic at no dimension too, so the budget decides whether the row exists (#340)."""
            spec = override(SCALAR_ROW, **{'variables.slack.where': where})
            with differential(spec, _scalar_row_sources()) as run:
                assert run.result.objective == objective
                assert in_coordinate_order(run.result.dual('budget_row')) == dual, 'the row has a price where it exists'

    class TestBothLanesResolveAConditionAlike:
        def test_every_resolved_condition_is_parity_tested(self):
            """Every resolved condition is in ACCEPTED or COVERED_ELSEWHERE, so a new node cannot arrive untested."""
            import dataclasses
            from typing import get_args

            from mathspec import program, to_spec

            expected = set(get_args(program.Condition))
            covered: set[type] = set()

            def walk(node):
                if node is None:
                    return
                covered.add(type(node))
                for field in dataclasses.fields(node):
                    child = getattr(node, field.name)
                    if dataclasses.is_dataclass(child):
                        walk(child)

            for where in RESOLUTION_PARITY_ACCEPTED:
                mask = to_spec(override(DISPATCH_SPEC, **{'variables.p.where': where})).program.variables['p'].where
                walk(None if mask is None else mask.root)
            covered |= {t for t in expected if t.__name__ in COVERED_ELSEWHERE}

            missing = expected - covered
            assert not missing, (
                f'resolved conditions with no both-lanes test: {sorted(t.__name__ for t in missing)}. '
                f'Add it to ACCEPTED, or to COVERED_ELSEWHERE naming the test that does cover it.'
            )

        def test_a_datetime_boundary_is_sayable_on_both_lanes(self, tmp_path):
            """A quoted ISO date in a `where` names a boundary on a datetime dimension (#460)."""
            after = "snapshot > '2030-01-02'"
            path = tmp_path / 'm.yaml'
            path.write_text(
                pyyaml.safe_dump(
                    {
                        'dimensions': {
                            'snapshot': {'dtype': 'datetime', 'ordered': True},
                            'generator': {'dtype': 'str'},
                        },
                        'parameters': {'cost': {'dims': ['generator']}, 'load': {'dims': ['snapshot']}},
                        'variables': {'p': {'dims': ['snapshot', 'generator'], 'where': after, 'bounds': {'lower': 0}}},
                        'constraints': {
                            'bal': {
                                'dims': ['snapshot'],
                                'where': after,
                                'expression': 'sum(p, over=generator) == load',
                            }
                        },
                        'objective': {'sense': 'minimize', 'expression': 'sum(p * cost)'},
                    }
                )
            )
            days = [datetime.date(2030, 1, d) for d in (1, 2, 3)]
            linopy_lane = specsolve_linopy.build(
                path,
                {
                    'cost': pd.Series({'wind': 1.0, 'gas': 5.0}),
                    'load': pd.Series([10.0, 20.0, 30.0], index=pd.Index(days, name='snapshot')),
                    'snapshot': pd.Index(days, name='snapshot'),
                    'generator': pd.Index(['wind', 'gas'], name='generator'),
                },
            )
            linopy_lane.solve(solver_name='highs')
            tables = {
                'cost': pl.DataFrame({'generator': ['wind', 'gas'], 'value': [1.0, 5.0]}),
                'load': pl.DataFrame({'snapshot': days, 'value': [10.0, 20.0, 30.0]}),
                'snapshot': pl.DataFrame({'snapshot': days}),
                'generator': pl.DataFrame({'generator': ['wind', 'gas']}),
            }
            with sps.solve(path, tables) as result:
                assert result.primal('p')['snapshot'].dtype in (pl.Date, pl.Datetime('us')), (
                    'the coordinate keeps its dtype'
                )
                assert result.primal('p').height == 2, 'only the third day survives the boundary'
                assert float(linopy_lane.objective.value) == result.objective == 30.0

    class TestARowLeftWithNothing:
        """A row the data leaves with no variable is built on both lanes, and binds on its constants alone."""

        def test_a_constraint_over_a_dimension_with_no_labels_is_not_built(self):
            """PyPSA's voltage law on a network with no cycles ranges over none, so no row is built and nothing pins `s` off zero."""
            sources = {
                't': [0, 1],
                'cycle': [],
                'line': ['l1', 'l2'],
                'cost': pl.DataFrame({'line': ['l1', 'l2'], 'value': [1.0, 2.0]}),
            }
            with differential(OVER_NO_CYCLES, sources) as run:
                assert run.result.objective == pytest.approx(0.0, rel=1e-9, abs=1e-9), 'nothing pins s off zero'
                assert run.relational.metrics().rows == 0, 'the relational lane builds no row'
                assert int((run.model.constraints['kvl'].labels != -1).sum()) == 0, 'nor does the linopy lane'

        @pytest.mark.parametrize(
            ('sense', 'status'),
            [('==', 'infeasible'), ('<=', 'optimal'), ('>=', 'infeasible')],
            ids=['equality', 'upper-bound', 'lower-bound'],
        )
        def test_a_row_over_a_dimension_with_no_members_compares_its_constants(self, sense: str, status: str):
            """A sum over a dimension with no labels is 0, so each row is ``0 {sense} 1``, built on both lanes (#1108)."""
            spec = {
                'dimensions': {'g': {'dtype': 'str'}, 'k': {'dtype': 'int'}},
                'parameters': {'exists': {'dims': ['g', 'k'], 'dtype': 'bool', 'missing': False}},
                'variables': {
                    'w': {'dims': ['g', 'k'], 'where': 'exists', 'bounds': {'lower': 0, 'upper': 1}},
                    'p': {'dims': ['g'], 'bounds': {'lower': 0, 'upper': 10}},
                },
                'constraints': {'convex': {'dims': ['g'], 'expression': f'sum(w, over=k) {sense} 1'}},
                'objective': {'sense': 'maximize', 'expression': 'sum(p, over=g)'},
            }
            data = {
                'g': pd.Index(['a', 'b'], name='g'),
                'k': pd.Index([], name='k', dtype='int64'),
                'exists': _empty(g='object', k='int64', value='bool'),
            }
            statuses, rows = _both_lanes(spec, data)
            assert rows == (2, 2), 'one row per g on each lane'
            assert statuses == (status, status), '0 == 1 and 0 >= 1 cannot hold, 0 <= 1 does'

        def test_a_constraint_ranging_over_a_dimension_with_no_members_is_not_built_on_either_lane(self):
            """PyPSA's voltage law on a network with no cycles: the rows range over the empty dimension, so none is built."""
            spec = {
                'dimensions': {
                    't': {'dtype': 'int', 'ordered': True},
                    'cycle': {'dtype': 'str'},
                    'line': {'dtype': 'str'},
                },
                'parameters': {'w': {'dims': ['cycle', 'line'], 'missing': 0}, 'cost': {'dims': ['line']}},
                'variables': {'s': {'dims': ['t', 'line'], 'bounds': {'lower': 0, 'upper': 10}}},
                'constraints': {'kvl': {'dims': ['t', 'cycle'], 'expression': 'sum(w * s, over=line) == 0'}},
                'objective': {'sense': 'minimize', 'expression': 'sum(cost * s)'},
            }
            data = {
                't': pd.Index([0, 1], name='t', dtype='int64'),
                'cycle': pd.Index([], name='cycle', dtype='object'),
                'line': pd.Index(['l1', 'l2'], name='line'),
                'w': _empty(cycle='object', line='object', value='float64'),
                'cost': pd.DataFrame({'line': ['l1', 'l2'], 'value': [1.0, 2.0]}),
            }
            with differential(spec, data) as run:
                assert run.model.ncons == 0, 'the linopy lane built a row over an empty dimension'
                assert run.relational.metrics().rows == 0, 'the relational lane built a row over an empty dimension'
                assert run.oracle == 0.0, (
                    'nothing pins `s` above its lower bound — an absent constraint constrains nothing'
                )
