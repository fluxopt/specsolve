"""What `check` notes for a model no data can make bounded, and the verbs it leaves silent (#229)."""

from __future__ import annotations

import warnings

import pytest
import yaml
from mathspec import advice, to_spec

import specsolve as sps
from specsolve.errors import SpecsolveWarning
from tests.helpers import EXAMPLES_DIR, spec_mapping

#: A cost that sums a variable with no bound and no constraint, so no data bounds the minimum.
FREE_SLACK = spec_mapping("""
dimensions:
  t: {dtype: int, ordered: true}
parameters:
  cap: {dims: [t]}
  cost: {dims: [t]}
variables:
  x: {dims: [t], bounds: {lower: 0, upper: cap}}
  slack: {dims: [t]}
constraints:
  limit: {dims: [t], expression: x <= cap}
objective: {sense: minimize, expression: 'sum(x + slack, over=t)'}
""")


class TestContract:
    class TestAModelNoDataCanBound:
        def test_the_note_reaches_the_caller_as_a_warning_off_check(self):
            """`check` hands the note to the caller whole: the variable, its open side, the missing constraint, and the word of a solve."""
            with pytest.warns(SpecsolveWarning) as warned:
                sps.check(FREE_SLACK)
            note = ' '.join(str(warning.message) for warning in warned)
            for words in ("Variable 'slack'", 'bounds.lower', 'no constraint names it', 'unbounded'):
                assert words in note, f'the note does not say {words!r}: {note}'

        def test_the_note_closes_no_door(self):
            """Every verb but `check` is silent, which the suite holds by raising on a warning, and the solve still answers unbounded."""
            sources = {'t': [0, 1, 2], 'cap': [1.0, 1.0, 1.0], 'cost': [1.0, 1.0, 1.0]}
            with sps.solve(FREE_SLACK, sources) as result:
                assert result.termination_condition == 'unbounded'


class TestEdgeCases:
    class TestAModelNoDataCanBound:
        def test_check_reads_the_notes_off_the_expanded_curve(self):
            """`piecewise:` bounds its variables through the constraints it expands into."""
            raw = yaml.safe_load((EXAMPLES_DIR / 'piecewise.yaml').read_text())
            del raw['variables']['op_cost']['bounds']
            written_out = to_spec(raw).expand('piecewise')

            assert not advice(written_out), 'the curve bounds op_cost, so there is nothing to advise about'
            with warnings.catch_warnings():
                warnings.simplefilter('error', SpecsolveWarning)
                sps.check(written_out)
