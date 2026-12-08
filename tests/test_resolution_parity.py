"""Every condition the language resolves is checked on both lanes somewhere, and a row the data leaves with no variable.

A datetime boundary, a bool condition, the empty coordinate and a dimension with no labels are in
``frozen/resolution_parity.yaml``, and a relation shape both lanes build in ``frozen/conditioned_relations.yaml``.
"""

from __future__ import annotations

import dataclasses
from typing import get_args

from mathspec import program, to_spec

import specsolve as sps
from tests.conftest import DISPATCH_SPEC, dispatch_spec_path, override
from tests.models import RESOLUTION_PARITY_ACCEPTED
from tests.oracle import specsolve_linopy

#: Conditions the accepted sweep cannot host, with the test or frozen case that checks each instead. A bare variable
#: name is a self-reference in ``p``'s own where and spans a dimension ``balance`` does not (#469); dispatch declares no
#: relation.
COVERED_ELSEWHERE = {
    'VariableDefined': 'tests/frozen/absence.yaml::a-bare-variable-name-in-a-where-asks-whether-it-exists',
    'RelationComparison': 'tests/frozen/label_coords.yaml::a-where-reads-a-relation',
    'RelationPairComparison': 'tests/frozen/label_coords.yaml::a-relation-where-agrees-with-the-oracle',
    'RelationDefined': 'tests/frozen/label_coords.yaml::a-where-reads-a-relation',
    'JoinedCondition': 'tests/frozen/label_coords.yaml::a-relation-where-agrees-with-the-oracle',
    'ConditionReference': 'tests/internals/engine/test_engine.py::test_a_named_condition_builds_the_model_its_condition_builds',
}


def _walk(node, seen: set[type]) -> None:
    if node is None:
        return
    seen.add(type(node))
    for field in dataclasses.fields(node):
        if dataclasses.is_dataclass(child := getattr(node, field.name)):
            _walk(child, seen)


class TestBothLanesResolveAConditionAlike:
    def test_every_resolved_condition_is_parity_tested(self):
        """Every resolved condition is in ACCEPTED or COVERED_ELSEWHERE, so a new node cannot arrive untested."""
        covered: set[type] = set()
        for where in RESOLUTION_PARITY_ACCEPTED:
            mask = to_spec(override(DISPATCH_SPEC, **{'variables.p.where': where})).program.variables['p'].where
            _walk(None if mask is None else mask.root, covered)
        expected = set(get_args(program.Condition))
        covered |= {t for t in expected if t.__name__ in COVERED_ELSEWHERE}
        assert not expected - covered, (
            f'resolved conditions with no both-lanes test: {sorted(t.__name__ for t in expected - covered)}; '
            'add each to ACCEPTED, or to COVERED_ELSEWHERE naming the test that does cover it'
        )


class TestARowLeftWithNothing:
    def test_a_constraint_row_left_with_no_variables(self, tmp_path, dispatch_spec_inputs):
        """A variable left absent at the first snapshot leaves ``0 == demand`` in a sum there, which neither lane drops."""
        path = dispatch_spec_path(tmp_path, **{'variables.p.where': 'snapshot > 0'})
        linopy_lane = specsolve_linopy.build(path, dispatch_spec_inputs)
        linopy_status = linopy_lane.solve(solver_name='highs', io_api='direct', sanitize_zeros=False)[1]
        with sps.build(path, dispatch_spec_inputs) as model:
            relational_status = model.solve().termination_condition
            assert model.metrics().rows == linopy_lane.ncons, 'the lanes build the same rows'
        assert (linopy_status, relational_status) == ('infeasible', 'infeasible'), (
            'demand at the first snapshot has no generator to meet it'
        )
