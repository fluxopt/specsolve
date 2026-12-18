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


class TestEdgeCases:
    class TestEveryModelOfTheCorpusSurvivesADump:
        @pytest.mark.parametrize('path', SPEC_PATHS, ids=lambda p: p.stem)
        def test_a_model_expands_and_its_three_out_forms_reload_as_itself(self, path: Path):
            """`to_yaml`, `to_dict` and `model_dump` agree, reload field for field, and dump stably."""
            assert len(SPEC_PATHS) >= 10, (
                f'the model corpus looks wrong, and every case below passes on it: {SPEC_PATHS}'
            )
            expanded(path, 'piecewise')
            spec = to_spec(path)
            dumped = spec.to_yaml()
            assert to_spec(pyyaml.safe_load(dumped)).model_dump() == spec.model_dump(), (
                f'{path} changes on a round trip'
            )
            assert pyyaml.safe_load(dumped) == spec.to_dict() == spec.model_dump(), 'one model, one out form'
            assert to_spec(pyyaml.safe_load(dumped)).to_yaml() == dumped, f'{path} dumps differently the second time'

        @pytest.mark.parametrize('path', SPEC_PATHS, ids=lambda p: p.stem)
        def test_the_review_copy_states_the_objective_sense(self, path: Path):
            """`sense` is emitted even at its default — the one word a reviewer must not have to infer."""
            spec = to_spec(path)
            if spec.objective is None:
                pytest.skip('no objective to state')
            text = spec.to_yaml()
            assert f'sense: {spec.objective.sense}' in text, f'{path}: the objective lost its direction'

    class TestWhatADumpKeeps:
        def test_a_dict_built_model_gets_a_file(self):
            """A model built as a dict gets a reviewable file, and it is the same spec."""
            built = {
                'dimensions': {'t': {'dtype': 'int', 'ordered': True}},
                'parameters': {'cost': {'dims': ['t']}},
                'variables': {'x': {'dims': ['t'], 'bounds': {'lower': 0, 'upper': 10}}},
                'constraints': {'cap': {'dims': ['t'], 'expression': 'x <= 4'}},
                'objective': {'sense': 'maximize', 'expression': 'sum(x * cost)'},
            }
            text = to_spec(built).to_yaml()

            assert to_spec(pyyaml.safe_load(text)).model_dump() == to_spec(built).model_dump()
            assert text.startswith('version: 0\n'), 'a generated file should say which version of the format it targets'
            assert 'dimensions:' in text
            assert 'piecewise' not in text, 'an absent section is absence, not a value'

        def test_a_declared_version_survives(self):
            """`version:` is not a default when the file states it — a dumped model has
            to keep saying which version of the format it targets (#67)."""
            text = to_spec({'version': 0, 'dimensions': {'t': {'dtype': 'int', 'ordered': True}}}).to_yaml()
            assert 'version: 0' in text

        def test_absence_is_dropped_and_values_are_kept(self):
            """Absence is dropped, a value the file wrote is kept, and a default it left out is not written."""
            text = to_spec(
                {
                    'dimensions': {'t': {'dtype': 'int', 'ordered': True}},
                    'variables': {'x': {'dims': ['t']}},
                    'objective': {'sense': 'minimize', 'expression': 'sum(x)'},
                }
            ).to_yaml()

            for absent in ('where: null', 'coords: {}', 'macros:', 'piecewise:'):
                assert absent not in text, f'{absent!r} is absence and should not be written'
            for stated in ('dtype: int', 'sense: minimize', 'version: 0'):
                assert stated in text, f'{stated!r} is a value and should be written'
            assert 'domain:' not in text, 'the file wrote no domain, so its default is not written either'

        def test_json_carries_a_model_too(self):
            """`model_dump_json` round-trips, because an open bound is `null` and not an infinity."""
            spec = to_spec(
                {
                    'dimensions': {'t': {'dtype': 'int', 'ordered': True}},
                    'variables': {'x': {'dims': ['t'], 'bounds': {'lower': 0}}, 'y': {'dims': ['t']}},
                    'objective': {'sense': 'minimize', 'expression': 'sum(x) + sum(y)'},
                }
            )
            assert json.loads(spec.model_dump_json()) == spec.to_dict()
            assert to_spec(json.loads(spec.model_dump_json())).to_dict() == spec.to_dict()

            out = spec.to_dict()['variables']
            assert out['x']['bounds'] == {'lower': 0.0}, 'a stated bound stays, its open partner does not'
            assert 'bounds' not in out['y'], 'unbounded on both sides is no bounds block at all'
            assert to_spec(spec.to_dict()).variables['y'].bounds.lower is None
