"""``sum(x, over=c, by=r[l, m])`` as one program node, and the linopy lane's grouper at the empty combination.

Both lanes on the pair, the empty combination and the refusal are in ``frozen/group_onto_a_pair.yaml``.
"""

from __future__ import annotations

from pathlib import Path

from mathspec.program import Join, Sum, VariableReference

from tests.conftest import schema_of
from tests.oracle import operators, pd, xr

SPEC = Path(__file__).parent / 'frozen' / 'models' / 'group_onto_a_pair_placement.yaml'


class TestTheLinopyGrouper:
    def test_a_grouped_parameter_reads_zero_where_no_member_lands(self):
        """The combination the unstack invents is an empty sum and not a NaN, checked here since no model reaches it."""
        generator = pd.Index(['g1', 'g2'], name='generator')
        cost = xr.DataArray([1.0, 2.0], coords=[generator])
        of_bus = xr.DataArray(['a', 'b'], coords=[generator])
        of_tech = xr.DataArray(['wind', 'sun'], coords=[generator])
        labels = {'bus': pd.Index(['a', 'b'], name='bus'), 'technology': pd.Index(['wind', 'sun'], name='technology')}

        grouped = operators.operator_grouped_sum(cost, (of_bus, of_tech), into=('bus', 'technology'), labels=labels)

        assert grouped.to_series().to_dict() == {
            ('a', 'wind'): 1.0,
            ('a', 'sun'): 0.0,
            ('b', 'wind'): 0.0,
            ('b', 'sun'): 2.0,
        }, 'the two combinations nobody sits at are zero-length sums, and a zero-length sum is 0'


class TestCompiling:
    def test_two_columns_lower_to_one_node_and_not_to_a_composition(self):
        """One grouping is one program node, where a composition would consume `generator` twice."""
        limit = schema_of(SPEC).program.constraints['technology_at_bus']
        assert isinstance(limit.lhs, Sum)
        assert isinstance(limit.lhs.operand, Join)
        assert limit.lhs.operand.operand == VariableReference('p', dims=('generator',))
        columns = limit.lhs.operand.columns
        assert (columns.dropped_dims, columns.name, columns.added_dims) == (
            ('generator',),
            'gen_placement',
            ('bus', 'technology'),
        ), 'one join carrying one set of columns, each column read paired with the dimension it lands on'
