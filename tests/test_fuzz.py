"""The fuzzer in ``tests/fuzz/`` still draws models the language accepts, and every case it found still fails.

The campaign itself is ``pixi run python -m tests.fuzz``; this module keeps the
generator honest and runs each finding, reduced, from ``tests/fuzz/reduced.yaml``.
An open one is a strict ``xfail``: the day its fix lands it XPASSes, the marker
comes off, and the case stays as the regression.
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

#: Of this many seeds, at least ``ACCEPTED`` must load: below it the campaign checks the refusal path, not the engine.
SEEDS = 200
ACCEPTED = 0.95


@pytest.fixture(autouse=True)
def _quiet_linopy() -> None:
    logging.getLogger('linopy').setLevel(logging.ERROR)


def _drawn(seed: int, hash_seed: str) -> str:
    """Seed *seed*'s spec and data, drawn in a fresh interpreter under *hash_seed*."""
    script = (
        'import json, sys; from tests.fuzz.generate import generate; c = generate(int(sys.argv[1])); '
        'print(json.dumps([c.spec, {k: v.to_dicts() if hasattr(v, "to_dicts") else v for k, v in c.sources.items()}, c.reads], default=str))'
    )
    env = {**os.environ, 'PYTHONHASHSEED': hash_seed}
    return subprocess.run(
        [sys.executable, '-c', script, str(seed)], env=env, capture_output=True, text=True, check=True
    ).stdout


def _table(stated: dict[str, Any]) -> pl.DataFrame:
    """A table as ``reduced.yaml`` writes it: its columns, or ``{empty: {column: dtype}}`` where it has no rows."""
    if set(stated) == {'empty'}:
        return pl.DataFrame(schema={name: getattr(pl, dtype) for name, dtype in stated['empty'].items()})
    return pl.DataFrame(stated)


def _reduced() -> list[Any]:
    """Every finding in ``tests/fuzz/reduced.yaml`` as a case, an open one as a strict ``xfail``."""
    found = []
    for entry in yaml.safe_load((Path(__file__).parent / 'fuzz' / 'reduced.yaml').read_text()):
        sources = {
            name: _table(value) if isinstance(value, dict) else value for name, value in entry['sources'].items()
        }
        case = Case(0, entry['spec'], sources, entry.get('reads', []), linear=entry.get('linear', True))
        marks = [pytest.mark.xfail(strict=True, reason=entry['xfail'])] if 'xfail' in entry else []
        found.append(pytest.param(case, id=entry['id'], marks=marks))
    return found


class TestTheFuzzer:
    def test_the_generator_stays_inside_the_language(self) -> None:
        accepted = 0
        for seed in range(SEEDS):
            try:
                to_spec(generate(seed).spec)
                accepted += 1
            except MathSpecError:
                pass
        assert accepted >= ACCEPTED * SEEDS, f'only {accepted} of {SEEDS} generated models load'

    @pytest.mark.parametrize('seed', [11, 135, 349])
    def test_a_seed_is_the_whole_reproduction(self, seed: int) -> None:
        """A campaign's baseline names seeds, so a seed must draw one case in every process, whatever the hash seed."""
        assert _drawn(seed, '1') == _drawn(seed, '2'), f'seed {seed} draws a different case under another hash seed'

    @pytest.mark.parametrize('seed', range(4))
    def test_every_oracle_runs_to_a_verdict(self, seed: int) -> None:
        """The oracles return findings rather than raising, whatever the seed draws."""
        outcome = check(generate(seed))
        assert outcome.status in {'rejected', 'refused', 'checked'}, f'an oracle ended the case as {outcome.status!r}'

    @pytest.mark.parametrize('case', _reduced())
    def test_a_reduced_case_passes_every_oracle(self, case: Case) -> None:
        findings = check(case).findings
        assert not findings, '\n'.join(f'[{f.oracle}] {f.summary}\n{f.detail[-800:]}' for f in findings)
