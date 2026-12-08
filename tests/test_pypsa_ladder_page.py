"""Every rung page shows the files that ran, byte for byte, and is current.

The projection, the script and the tables under `differential/pypsa/` are what the parity runner wrote; with no
pypsa on the install, what is checked here is the page and the differences each rung declares.
"""

from __future__ import annotations

import json
import re

import pytest
import yaml

from tests.conftest import fenced
from tools import ladder

STEMS = ladder.stems()
STAMPED = json.loads((ladder.LADDER / 'references.json').read_text())
REASONS = yaml.safe_load((ladder.LADDER / 'deviations.yaml').read_text()) or {}


class TestARungsPage:
    def test_the_pages_are_current_and_every_certified_rung_has_a_projection(self):
        assert ladder.main(['--check']) == 0, 'stale ladder pages — pixi run python -m tools.ladder'
        attached = {s for s, r in STAMPED.items() if 'unattached' not in r['parity']}
        assert attached == set(STEMS), 'a certified rung without a projection, or a projection no run certifies'

    @pytest.mark.parametrize('stem', STEMS, ids=STEMS)
    def test_the_page_shows_the_projection_the_script_and_the_tables_that_ran(self, stem: str):
        page = (ladder.PAGES / f'{stem}.md').read_text()
        projection = (ladder.RUNGS / f'{stem}.yaml').read_text().rstrip() + '\n'
        assert projection in fenced(page, 'yaml'), 'the projected model has drifted'
        assert (ladder.RUNGS / f'{stem}.py').read_text().rstrip() + '\n' in fenced(page, 'python'), 'the script drifted'
        for path in sorted((ladder.LADDER / 'tables' / stem).glob('*.csv')):
            assert path.read_text().rstrip() + '\n' in fenced(page, 'csv'), f'{path.name} is not embedded byte for byte'


class TestTheDifferencesARungDeclares:
    def test_every_difference_has_a_reason_on_the_index_and_the_reasons_file_names_each_once(self):
        """A YAML loader keeps the last of two mappings for one key, so a doubled key drops the first's reasons."""
        keys = re.findall(r'^([^\s#][^:\n]*):$', (ladder.LADDER / 'deviations.yaml').read_text(), flags=re.MULTILINE)
        doubled = sorted({k for k in keys if keys.count(k) > 1})
        assert not doubled, f'deviations.yaml names these more than once: {doubled}'
        index = ladder.INDEX.read_text()
        known = yaml.safe_load((ladder.LADDER / 'known_failing.yaml').read_text()) or {}
        for stem in STEMS:
            differences = [
                (kind, name, d['reason'])
                for kind in ('structure', 'duals')
                for name, d in STAMPED[stem]['parity'][kind]['differences'].items()
            ]
            if stem in known:
                assert [n for _, n, reason in differences if not reason], (
                    f'{stem} matches now, so its line in known_failing.yaml goes — {known[stem]}'
                )
                continue
            recorded = [('blocks', n, r) for n, r in STAMPED[stem]['structural'].get('recorded', {}).items()]
            for kind, name, reason in differences + recorded:
                assert reason and REASONS.get(name, {}).get(kind) == reason, f'{stem}: {kind} of {name} has no reason'
                assert f'`{name}' in index and reason in index, f'{name} and its reason are not on the index'

    def test_every_negated_dual_is_checked_rather_than_excused(self):
        """A ``negated:`` reason is a claim under test, not an exemption."""
        index = ladder.INDEX.read_text()
        recorded = {name for name, noted in REASONS.items() if 'negated' in noted}
        assert not [n for n in recorded if 'duals' in REASONS[n]], 'a name both negated and excused by `duals:`'
        checked = set()
        for stem in STEMS:
            duals = STAMPED[stem]['parity']['duals']
            for name, reason in duals['negated'].items():
                assert REASONS.get(name, {}).get('negated') == reason, (
                    f'{stem}: {name} negated for an unrecorded reason'
                )
                compared = duals['per_name'][name]
                assert compared['matches'] and not compared.get('outside'), (
                    f"{stem}: {name} is recorded negated but its dual is neither the negative of PyPSA's nor inside "
                    f"the range of duals PyPSA's model admits, off by {compared['max_abs_diff']}"
                )
                assert f'`{name}' in index and reason in index, f'{name} and why it is negated are not on the index'
                checked.add(name)
            assert not recorded & set(duals['differences']), f'{stem}: names differ after being negated'
        assert checked == recorded, f'`negated:` reasons no rung checks: {sorted(recorded - checked)}'
