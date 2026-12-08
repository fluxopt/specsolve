"""The fuzzer in ``tests/fuzz/`` draws models the language accepts, and every reduced finding in ``reduced.yaml`` still fails.

An open finding is a strict ``xfail``: the day its fix lands it XPASSes, the marker comes off, and the case stays.
"""

from __future__ import annotations

import logging
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import polars as pl
import pytest
import yaml
from mathspec import to_spec
from mathspec.errors import MathSpecError

from tests.fuzz.check import check
from tests.fuzz.generate import Case, generate


@pytest.fixture(autouse=True)
def _quiet_linopy() -> None:
    logging.getLogger('linopy').setLevel(logging.ERROR)


def _source(stated: Any) -> Any:
    """A source as ``reduced.yaml`` writes it: a table is its columns, or ``{empty: {column: dtype}}`` with no rows."""
    if not isinstance(stated, dict):
        return stated
    if set(stated) == {'empty'}:
        return pl.DataFrame(schema={name: getattr(pl, dtype) for name, dtype in stated['empty'].items()})
    return pl.DataFrame(stated)


def _reduced() -> list[Any]:
    found = []
    for entry in yaml.safe_load((Path(__file__).parent / 'fuzz' / 'reduced.yaml').read_text()):
        sources = {name: _source(value) for name, value in entry['sources'].items()}
        case = Case(0, entry['spec'], sources, entry.get('reads', []), linear=entry.get('linear', True))
        marks = [pytest.mark.xfail(strict=True, reason=entry['xfail'])] if 'xfail' in entry else []
        found.append(pytest.param(case, id=entry['id'], marks=marks))
    return found


class TestTheFuzzer:
    def test_the_generator_stays_inside_the_language_and_every_oracle_reaches_a_verdict(self) -> None:
        """Below 95% of 200 seeds loading, a campaign checks the refusal path rather than the engine."""
        accepted = 0
        for seed in range(200):
            try:
                to_spec(generate(seed).spec)
                accepted += 1
            except MathSpecError:
                pass
        assert accepted >= 0.95 * 200, f'only {accepted} of 200 generated models load'
        for seed in range(4):
            outcome = check(generate(seed))
            assert outcome.status in {'rejected', 'refused', 'checked'}, f'seed {seed} ended as {outcome.status!r}'

    @pytest.mark.parametrize('seed', [11, 135, 349])
    def test_a_seed_is_the_whole_reproduction(self, seed: int) -> None:
        """A campaign's baseline names seeds, so a seed must draw one case in every process, whatever the hash seed."""
        script = (
            'import json, sys; from tests.fuzz.generate import generate; c = generate(int(sys.argv[1])); '
            'print(json.dumps([c.spec, {k: v.to_dicts() if hasattr(v, "to_dicts") else v for k, v in c.sources.items()}, c.reads], default=str))'
        )
        drawn = [
            subprocess.run(
                [sys.executable, '-c', script, str(seed)],
                env={**os.environ, 'PYTHONHASHSEED': hash_seed},
                capture_output=True,
                text=True,
                check=True,
            ).stdout
            for hash_seed in ('1', '2')
        ]
        assert drawn[0] == drawn[1], f'seed {seed} draws a different case under another hash seed'

    @pytest.mark.parametrize('case', _reduced())
    def test_a_reduced_case_passes_every_oracle(self, case: Case) -> None:
        findings = check(case).findings
        assert not findings, '\n'.join(f'[{f.oracle}] {f.summary}\n{f.detail[-800:]}' for f in findings)
