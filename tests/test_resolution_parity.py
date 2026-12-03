"""The linopy lane refuses what the relational lane refuses, in the same place, and builds the same model.

A bool condition and the empty coordinate are in ``frozen/resolution_parity.yaml``.
"""

from __future__ import annotations

import datetime

import polars as pl
import pytest
import yaml as pyyaml

import specsolve as sps
from tests.conftest import DISPATCH_SPEC, dispatch_spec_path, override
from tests.differential import differential
from tests.oracle import pd, specsolve_linopy  # skips the module without the oracle

#: Where-strings that must build *identically* on both lanes, covering every
#: resolved condition type (see the exhaustiveness test below). The dimension
#: comparisons are always-true: a condition that removes every variable from a
#: constraint row is pinned separately below.
ACCEPTED = [
    'True',
    'p_max',
    'p_max > 0',
    'snapshot >= 0',
    'position(snapshot) >= 0',
    'NOT p_max > 150',
    'p_max > 0 AND snapshot >= 0',
    'p_max > 0 OR snapshot >= 0',
    #: Folded to `p_max > 0` at load; the claim is that a file may say it.
    'p_max > 0 AND True',
    #: The one position a literal survives to: alone, and false.
    'False',
    #: Two parameters compared, with arithmetic on a side, a count reducing a
    #: dimension away, and a condition read at the neighbouring coordinate.
    'p_max > cost',
    'p_max >= 0.5 * p_max',
    'count(load, over=snapshot) >= 1',
    'p_max > 0 OR shift(load > 100, along=snapshot, offset=1)',
]

#: Conditions this sweep cannot host, with the test or frozen case that checks each instead. A
#: bare variable name is a self-reference in ``p``'s own where and spans a dimension
#: ``balance`` does not (#469); dispatch declares no relation.
COVERED_ELSEWHERE = {
    'VariableDefined': 'tests/frozen/absence.yaml::a-bare-variable-name-in-a-where-asks-whether-it-exists',
    'RelationComparison': 'tests/frozen/label_coords.yaml::a-where-reads-a-relation',
    'RelationPairComparison': 'tests/frozen/label_coords.yaml::a-relation-where-agrees-with-the-oracle',
    'RelationDefined': 'tests/frozen/label_coords.yaml::a-where-reads-a-relation',
    'JoinedCondition': 'tests/frozen/label_coords.yaml::a-relation-where-agrees-with-the-oracle',
    'ConditionReference': 'tests/test_resolution_parity.py::test_a_named_condition_builds_the_model_its_condition_builds',
}


def _both_lanes_agree(path, data, where):
    """Both lanes build the same number of `p` variables from *path*, and end in the same status."""
    m = specsolve_linopy.build(path, data)
    linopy_rows = int((m.variables['p'].labels != -1).sum())
    linopy_status = m.solve(solver_name='highs')[1]

    with sps.build(path, data) as model:
        relational_rows = model._built.variables['p'].table.select(pl.len()).collect().item()
        relational_status = model.solve().termination_condition

    assert linopy_rows == relational_rows, f'{where}: {linopy_rows} vs {relational_rows} variables'
    assert linopy_status == relational_status, f'{where}: {linopy_status} vs {relational_status}'


#: A dimension the data leaves with **no labels**, and a variable reduced over
#: it. The empty sum is a number, so the row it lands in asserts something about
#: constants alone.
EMPTY_AXIS_SPEC = {
    'dimensions': {'g': {'dtype': 'str'}, 'k': {'dtype': 'int'}},
    'parameters': {'exists': {'dims': ['g', 'k'], 'dtype': 'bool', 'missing': False}},
    'variables': {
        'w': {'dims': ['g', 'k'], 'where': 'exists', 'bounds': {'lower': 0, 'upper': 1}},
        'p': {'dims': ['g'], 'bounds': {'lower': 0, 'upper': 10}},
    },
    'constraints': {'convex': {'dims': ['g'], 'expression': 'sum(w, over=k) == 1'}},
    'objective': {'sense': 'maximize', 'expression': 'sum(p, over=g)'},
}


#: The KVL shape: a constraint ranging over a dimension the data left with no
#: labels, its expression summing over one that has some — PyPSA's
#: Kirchhoff voltage law on a network with no cycles.
EMPTY_FOREACH_SPEC = {
    'dimensions': {'t': {'dtype': 'int', 'ordered': True}, 'cycle': {'dtype': 'str'}, 'line': {'dtype': 'str'}},
    'parameters': {'w': {'dims': ['cycle', 'line'], 'missing': 0}, 'cost': {'dims': ['line']}},
    'variables': {'s': {'dims': ['t', 'line'], 'bounds': {'lower': 0, 'upper': 10}}},
    'constraints': {'kvl': {'dims': ['t', 'cycle'], 'expression': 'sum(w * s, over=line) == 0'}},
    'objective': {'sense': 'minimize', 'expression': 'sum(cost * s)'},
}


class TestBothLanesResolveAConditionAlike:
    @pytest.mark.parametrize(
        ('where', 'match'),
        [
            pytest.param('typo_name > 0', "'typo_name' not found", id='a-name-nothing-declares'),
            pytest.param('generator == snapshot', 'compares against dimension', id='a-dimension-on-the-right'),
            pytest.param('nonexistent', "'nonexistent' not found", id='a-bare-name-nothing-declares'),
            pytest.param('snapshot', 'bare dimension name is true at every coordinate', id='a-bare-dimension-name'),
        ],
    )
    def test_both_lanes_refuse_the_same_where(self, tmp_path, dispatch_spec_inputs, where, match):
        data = dispatch_spec_inputs
        path = dispatch_spec_path(tmp_path, **{'variables.p.where': where})

        with pytest.raises(ValueError, match=match):
            specsolve_linopy.build(path, data)

        with pytest.raises(ValueError, match=match):
            sps.check(path)

    def test_both_lanes_refuse_a_comparison_that_carries_no_variable(self, tmp_path, dispatch_spec_inputs):
        """A constraint whose two sides are both constants decides nothing, so both lanes refuse it at load (#1171)."""
        data = dispatch_spec_inputs
        path = dispatch_spec_path(tmp_path, **{'constraints.balance.expression': 'p_max <= 1'})

        with pytest.raises(ValueError, match='decides nothing'):
            specsolve_linopy.build(path, data)

        with pytest.raises(ValueError, match='decides nothing'):
            sps.check(path)

    @pytest.mark.parametrize('where', ACCEPTED)
    def test_both_lanes_build_the_same_model(self, tmp_path, dispatch_spec_inputs, where):
        """Both lanes agree on *which* model they built, feasible or not."""
        _both_lanes_agree(dispatch_spec_path(tmp_path, **{'variables.p.where': where}), dispatch_spec_inputs, where)

    def test_a_named_condition_builds_the_model_its_condition_builds(self, tmp_path, dispatch_spec_inputs):
        """A `conditions:` entry read by name leaves absent what its condition leaves absent, on both lanes."""
        named = dispatch_spec_path(
            tmp_path, **{'conditions.generates': {'condition': 'p_max > 150'}, 'variables.p.where': 'NOT generates'}
        )
        _both_lanes_agree(named, dispatch_spec_inputs, 'NOT generates')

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

        for where in ACCEPTED:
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
        path = tmp_path / 'm.yaml'
        path.write_text(pyyaml.safe_dump(DATETIME_SPEC))
        days = [datetime.date(2030, 1, d) for d in (1, 2, 3)]
        tables = {
            'cost': pl.DataFrame({'generator': ['wind', 'gas'], 'value': [1.0, 5.0]}),
            'load': pl.DataFrame({'snapshot': days, 'value': [10.0, 20.0, 30.0]}),
            'snapshot': pl.DataFrame({'snapshot': days}),
            'generator': pl.DataFrame({'generator': ['wind', 'gas']}),
        }
        linopy_data = {
            'cost': pd.Series({'wind': 1.0, 'gas': 5.0}),
            'load': pd.Series([10.0, 20.0, 30.0], index=pd.Index(days, name='snapshot')),
        }
        linopy_data |= {
            'snapshot': pd.Index(days, name='snapshot'),
            'generator': pd.Index(['wind', 'gas'], name='generator'),
        }

        m = specsolve_linopy.build(path, linopy_data)
        m.solve(solver_name='highs')
        linopy_lane = float(m.objective.value)

        with sps.solve(path, tables) as result:
            relational = result.objective
            assert result.primal('p')['snapshot'].dtype in (pl.Date, pl.Datetime('us')), (
                'the coordinate keeps its dtype'
            )
            assert result.primal('p').height == 2, 'only the third day survives the boundary'

        assert linopy_lane == relational == 30.0


DATETIME_SPEC = {
    'dimensions': {'snapshot': {'dtype': 'datetime', 'ordered': True}, 'generator': {'dtype': 'str'}},
    'parameters': {'cost': {'dims': ['generator']}, 'load': {'dims': ['snapshot']}},
    'variables': {'p': {'dims': ['snapshot', 'generator'], 'where': "snapshot > '2030-01-02'", 'bounds': {'lower': 0}}},
    'constraints': {
        'bal': {
            'dims': ['snapshot'],
            'where': "snapshot > '2030-01-02'",
            'expression': 'sum(p, over=generator) == load',
        }
    },
    'objective': {'sense': 'minimize', 'expression': 'sum(p * cost)'},
}


class TestARowLeftWithNothing:
    """A row with no variable, or over no member, is built on neither lane."""

    def test_a_constraint_row_left_with_no_variables(self, tmp_path, dispatch_spec_inputs):
        """A variable left absent orphans a row no `where` touches; neither lane builds it, and the build says so."""
        data = dispatch_spec_inputs
        path = dispatch_spec_path(tmp_path, **{'variables.p.where': 'snapshot > 0'})

        m = specsolve_linopy.build(path, data)
        linopy_status = m.solve(solver_name='highs')[1]

        with sps.build(path, data) as model:
            relational_status = model.solve().termination_condition
            assert model.diagnostics().omissions.to_dicts() == [{'constraint': 'balance', 'rows_not_built': 1}], (
                'a dropped row has to be reported, or a declared constraint goes quietly unenforced'
            )

        assert linopy_status == relational_status

    @pytest.mark.parametrize('sense', ['==', '<=', '>='], ids=['equality', 'upper-bound', 'lower-bound'])
    def test_a_row_over_a_dimension_with_no_members_is_not_built_on_either_lane(self, sense: str):
        """A sum over a dimension with no labels is 0, so the row is about constants alone in any sense (#1108)."""
        spec = override(EMPTY_AXIS_SPEC, **{'constraints.convex.expression': f'sum(w, over=k) {sense} 1'})
        data = {
            'g': pd.Index(['a', 'b'], name='g'),
            'k': pd.Index([], name='k', dtype='int64'),
            'exists': pd.DataFrame(
                {
                    'g': pd.Series([], dtype='object'),
                    'k': pd.Series([], dtype='int64'),
                    'value': pd.Series([], dtype='bool'),
                }
            ),
        }

        with differential(spec, data) as run:
            assert 'convex' not in run.model.constraints, 'a row asserting something about constants only was built'
            assert run.relational.metrics().rows == 0, 'the relational lane built one anyway'
            assert run.relational.diagnostics().omissions.to_dicts() == [
                {'constraint': 'convex', 'rows_not_built': 2}
            ], 'a declared row dropped for want of a term is only defensible because the build says it happened'
            assert run.oracle == 20.0, 'both `p` reach their bound — an absent row pins nothing'

    def test_a_constraint_ranging_over_a_dimension_with_no_members_is_not_built_on_either_lane(self):
        """The sum reduces a full dimension while its term carries the empty one, so every row it leaves is empty."""
        data = {
            't': pd.Index([0, 1], name='t', dtype='int64'),
            'cycle': pd.Index([], name='cycle', dtype='object'),
            'line': pd.Index(['l1', 'l2'], name='line'),
            'w': pd.DataFrame(
                {
                    'cycle': pd.Series([], dtype='object'),
                    'line': pd.Series([], dtype='object'),
                    'value': pd.Series([], dtype='float64'),
                }
            ),
            'cost': pd.DataFrame({'line': ['l1', 'l2'], 'value': [1.0, 2.0]}),
        }

        with differential(EMPTY_FOREACH_SPEC, data) as run:
            assert 'kvl' not in run.model.constraints, 'a constraint with no rows was built anyway'
            assert run.relational.metrics().rows == 0, 'the relational lane built a row over an empty dimension'
            assert run.oracle == 0.0, 'nothing pins `s` above its lower bound — an absent constraint constrains nothing'
