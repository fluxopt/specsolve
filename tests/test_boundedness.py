"""What `check` reads its notes off, for a model no data can make bounded (#229).

The note itself, and the verbs it leaves silent, are in ``frozen/boundedness.yaml``.
"""

from __future__ import annotations

import warnings

import yaml
from mathspec import advice, to_spec

import specsolve as sps
from specsolve.errors import SpecsolveWarning
from tests.conftest import EXAMPLES_DIR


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
