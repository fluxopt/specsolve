"""Every model of the corpus is inside the language and ``Spec.to_yaml`` gives it back unchanged, bytes included."""

from __future__ import annotations

import json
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
        """`to_yaml`, `to_dict` and `model_dump` agree, reload field for field, dump stably and state the sense."""
        assert len(SPEC_PATHS) >= 10, f'the model corpus looks wrong, and every case below passes on it: {SPEC_PATHS}'
        expanded(path, 'piecewise')
        spec = to_spec(path)
        dumped = spec.to_yaml()

        assert to_spec(pyyaml.safe_load(dumped)).model_dump() == spec.model_dump(), f'{path} changes on a round trip'
        assert pyyaml.safe_load(dumped) == spec.to_dict() == spec.model_dump(), 'one model, one out form'
        assert to_spec(spec.to_dict()).model_dump() == spec.model_dump()
        assert to_spec(pyyaml.safe_load(dumped)).to_yaml() == dumped, f'{path} dumps differently the second time'
        if spec.objective is not None:
            assert f'sense: {spec.objective.sense}' in dumped, f'{path}: the objective lost its direction'


class TestWhatADumpKeeps:
    def test_a_dump_writes_what_the_file_said_and_drops_absence(self):
        """A dict-built model gets a file of its version; an open bound is `null` in JSON, not an infinity (#67)."""
        built = {
            'dimensions': {'t': {'dtype': 'int', 'ordered': True}},
            'parameters': {'cost': {'dims': ['t']}},
            'variables': {'x': {'dims': ['t'], 'bounds': {'lower': 0}}, 'y': {'dims': ['t']}},
            'constraints': {'cap': {'dims': ['t'], 'expression': 'x <= 4'}},
            'objective': {'sense': 'minimize', 'expression': 'sum(x * cost) + sum(y)'},
        }
        spec = to_spec(built)
        text = spec.to_yaml()

        assert to_spec(pyyaml.safe_load(text)).model_dump() == spec.model_dump()
        assert text.startswith('version: 0\n'), 'a generated file says which version of the format it targets'
        for absent in ('where: null', 'coords: {}', 'macros:', 'piecewise', 'domain:'):
            assert absent not in text, f'{absent!r} is absence, or a default the file left out, and is not written'
        for stated in ('dimensions:', 'dtype: int', 'sense: minimize'):
            assert stated in text, f'{stated!r} is a value and is written'
        assert 'version: 0' in to_spec({'version': 0, 'dimensions': built['dimensions']}).to_yaml(), 'a stated version'

        assert json.loads(spec.model_dump_json()) == spec.to_dict()
        assert to_spec(json.loads(spec.model_dump_json())).to_dict() == spec.to_dict()
        out = spec.to_dict()['variables']
        assert out['x']['bounds'] == {'lower': 0.0}, 'a stated bound stays, its open partner does not'
        assert 'bounds' not in out['y'], 'unbounded on both sides is no bounds block at all'
        assert to_spec(spec.to_dict()).variables['y'].bounds.lower is None
