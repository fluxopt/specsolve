"""The linopy lane refuses what the relational lane refuses, in the same place, and builds the same model.

A bool condition and the empty coordinate are in ``frozen/resolution_parity.yaml``.
"""

from __future__ import annotations

import datetime

import polars as pl
import pytest
import yaml as pyyaml

import specsolve as sps
from tests.conftest import DISPATCH_SPEC, condition_nodes, dispatch_spec_path, override
from tests.differential import differential
from tests.models import RESOLUTION_PARITY_ACCEPTED
from tests.oracle import pd, specsolve_linopy  # skips the module without the oracle

#: Conditions this sweep cannot host, with the test or frozen case that checks each instead. A
#: bare variable name is a self-reference in ``p``'s own where and spans a dimension
#: ``balance`` does not (#469); dispatch declares no mapping.
COVERED_ELSEWHERE = {
    'Defined(VariableReference)': 'tests/frozen/absence.yaml::a-bare-variable-name-in-a-where-asks-whether-it-exists',
    'Label of a column': 'tests/frozen/label_coords.yaml::a-where-reads-a-mapping',
    'Defined(Label)': 'tests/frozen/label_coords.yaml::a-where-reads-a-mapping',
    'ParameterReference of a bool': (
        'tests/frozen/data_parity.yaml::a-flag-narrows-by-its-declared-dtype-rather-than-by-its-storage'
    ),
    'Join of a condition': 'tests/frozen/label_coords.yaml::a-mapping-where-agrees-with-the-oracle',
    'ExpressionReference of a condition': (
        'tests/internals/engine/test_engine.py::test_a_named_condition_builds_the_model_its_condition_builds'
    ),
}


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

    def test_every_resolved_condition_is_parity_tested(self):
        """Every kind of condition node is in ACCEPTED or COVERED_ELSEWHERE, so a new one cannot arrive untested.

        A kind is a node only a condition holds, a `Defined` by what it reads, and a label, a lookup, a
        shift or a name by whether it is a coordinate's or a condition's.
        """
        import dataclasses
        from typing import get_args, get_type_hints

        from mathspec import program, to_spec

        read = get_args(get_type_hints(program.Defined)['operand'])
        expected = condition_nodes() - {'Defined'} | {f'Defined({node.__name__})' for node in read}
        expected |= {'Label of a column', 'ParameterReference of a bool'}
        expected |= {f'{name} of a condition' for name in ('ExpressionReference', 'Join', 'Translate')}
        covered: set[str] = set(COVERED_ELSEWHERE)

        def kind(node) -> str:
            match node:
                case program.Defined(operand=operand):
                    return f'Defined({type(operand).__name__})'
                case program.Label(column=None):
                    return 'Label'
                case program.Label():
                    return 'Label of a column'
                case program.ParameterReference(dtype='bool'):
                    return 'ParameterReference of a bool'
                case program.ExpressionReference() | program.Join() | program.Translate() if node.dtype == 'bool':
                    return f'{type(node).__name__} of a condition'
            return type(node).__name__

        def walk(node):
            if node is None:
                return
            covered.add(kind(node))
            for field in dataclasses.fields(node):
                child = getattr(node, field.name)
                if dataclasses.is_dataclass(child):
                    walk(child)

        for where in RESOLUTION_PARITY_ACCEPTED:
            mask = to_spec(override(DISPATCH_SPEC, **{'variables.p.where': where})).program.variables['p'].where
            walk(None if mask is None else mask.root)

        missing = expected - covered
        assert not missing, (
            f'condition nodes with no both-lanes test: {sorted(missing)}. '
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
    """A row the data leaves with no variable is built on both lanes, and binds on its constants alone."""

    def test_a_constraint_row_left_with_no_variables(self, tmp_path, dispatch_spec_inputs):
        """A variable left absent at the first snapshot leaves ``0 == demand`` in a sum there, which neither lane drops."""
        path = dispatch_spec_path(tmp_path, **{'variables.p.where': 'snapshot > 0'})
        linopy_status, relational_status, rows = _both_lanes(path, dispatch_spec_inputs)
        assert rows[0] == rows[1], f'the lanes build {rows} rows'
        assert (linopy_status, relational_status) == ('infeasible', 'infeasible'), (
            'demand at the first snapshot has no generator to meet it'
        )

    @pytest.mark.parametrize(
        ('sense', 'status'),
        [('==', 'infeasible'), ('<=', 'optimal'), ('>=', 'infeasible')],
        ids=['equality', 'upper-bound', 'lower-bound'],
    )
    def test_a_row_over_a_dimension_with_no_members_compares_its_constants(self, sense: str, status: str):
        """A sum over a dimension with no labels is 0, so each row is ``0 {sense} 1``, built on both lanes (#1108)."""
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
        linopy_status, relational_status, rows = _both_lanes(spec, data)
        assert rows == (2, 2), 'one row per g on each lane'
        assert (linopy_status, relational_status) == (status, status), '0 == 1 and 0 >= 1 cannot hold, 0 <= 1 does'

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
            assert run.model.ncons == 0, 'the linopy lane built a row over an empty dimension'
            assert run.relational.metrics().rows == 0, 'the relational lane built a row over an empty dimension'
            assert run.oracle == 0.0, 'nothing pins `s` above its lower bound — an absent constraint constrains nothing'


def _both_lanes(spec, data) -> tuple[str, str, tuple[int, int]]:
    """Each lane's termination condition, and the rows each built as ``(linopy, relational)``.

    The linopy lane solves with its zeros kept, so a row with a zero coefficient stays a row.
    """
    m = specsolve_linopy.build(spec, data)
    linopy_status = m.solve(solver_name='highs', io_api='direct', sanitize_zeros=False)[1]
    with sps.build(spec, data) as model:
        relational_status = model.solve().termination_condition
        relational_rows = model.metrics().rows
    return linopy_status, relational_status, (m.ncons, relational_rows)
