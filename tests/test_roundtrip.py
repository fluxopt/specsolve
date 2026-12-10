"""Every model of the corpus is inside the language and ``Spec.to_yaml`` gives it back unchanged, bytes included."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
import yaml as pyyaml
from mathspec import to_spec

from tests.conftest import SPEC_PATHS, expanded

if TYPE_CHECKING:
    from pathlib import Path


class TestEveryModelOfTheCorpusSurvivesADump:
    @pytest.mark.parametrize('path', SPEC_PATHS, ids=lambda p: p.stem)
    def test_a_model_expands_and_its_three_out_forms_reload_as_itself(self, path: Path):
        """`to_yaml`, `to_dict` and `model_dump` agree, reload field for field, and dump stably."""
        assert len(SPEC_PATHS) >= 10, f'the model corpus looks wrong, and every case below passes on it: {SPEC_PATHS}'
        expanded(path, 'piecewise')
        spec = to_spec(path)
        dumped = spec.to_yaml()
        assert to_spec(pyyaml.safe_load(dumped)).model_dump() == spec.model_dump(), f'{path} changes on a round trip'
        assert pyyaml.safe_load(dumped) == spec.to_dict() == spec.model_dump(), 'one model, one out form'
        assert to_spec(pyyaml.safe_load(dumped)).to_yaml() == dumped, f'{path} dumps differently the second time'
