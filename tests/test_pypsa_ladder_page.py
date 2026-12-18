"""Every rung page shows the files that ran, byte for byte, and is current.

The projection, the script and the tables under `differential/pypsa/` are what the parity runner wrote; with no
pypsa on the install, what is checked here is the page and the differences each rung declares.
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
from types import SimpleNamespace

import pytest
import yaml

from tests.conftest import fenced
from tools import ladder

STEMS = ladder.stems()
STAMPED = json.loads((ladder.LADDER / 'references.json').read_text())
REASONS = yaml.safe_load((ladder.LADDER / 'deviations.yaml').read_text()) or {}

#: A file whose named expressions read one another, so the projection has to follow them and
#: could reach for a set while doing it. `eta` reads `zeta`, so one pass is not enough.
_ORDERING_FIXTURE = {
    'dimensions': {'t': {'dtype': 'int', 'ordered': True}, 'g': {}},
    'parameters': {n: {'dims': ['g']} for n in ('alpha', 'beta', 'gamma', 'delta', 'epsilon')},
    'variables': {'x': {'dims': ['t', 'g'], 'bounds': {'lower': 0}}},
    'expressions': {
        'zeta': {'dims': ['t', 'g'], 'cases': {'a': {'when': 'alpha', 'expression': 'beta'}}, 'otherwise': 1},
        'eta': {'dims': ['t', 'g'], 'cases': {'a': {'when': 'gamma', 'expression': 'delta'}}, 'otherwise': 'zeta'},
        'theta': {'dims': ['t', 'g'], 'expression': 'epsilon'},
    },
    'constraints': {'c': {'dims': ['t', 'g'], 'expression': 'x >= zeta + eta + theta'}},
    'objective': {'sense': 'minimize', 'expression': 'sum(x)'},
}

_EMIT = """
import json, sys
from differential.pypsa import projection
raw = json.load(open(sys.argv[1]))
record = {'built_columns': {'x': 4}, 'built_rows': {'c': 4}, 'attached_nonempty': sorted(raw['parameters'])}
out = projection.project(raw, record)
print(json.dumps([list(out['expressions']), list(out['parameters']), list(out['dimensions'])]))
"""


def _conjunct_stamps(marks: str) -> list[dict]:
    """One stamp per rung, each recording what an entry's single conjunct did there."""
    return [{'conjuncts': {'block': mark}} for mark in marks]


class TestContract:
    class TestARungsPage:
        def test_the_pages_are_current_and_every_certified_rung_has_a_projection(self):
            assert ladder.main(['--check']) == 0, 'stale ladder pages — pixi run python -m tools.ladder'
            attached = {s for s, r in STAMPED.items() if 'unattached' not in r['parity']}
            assert attached == set(STEMS), 'a certified rung without a projection, or a projection no run certifies'

        def test_every_stamped_rung_has_a_page_and_a_projection(self):
            stamped = json.loads((ladder.LADDER / 'references.json').read_text())
            attached = {s for s, r in stamped.items() if 'unattached' not in r['parity']}
            assert attached == set(STEMS), 'a certified rung without a projection, or a projection no run certifies'
            missing = [s for s in STEMS if not (ladder.PAGES / f'{s}.md').exists()]
            assert not missing, f'rungs without a page: {missing}'
            index = ladder.INDEX.read_text()
            unlisted = [s for s in stamped if s not in attached and 'prep cannot prepare' not in index]
            assert not unlisted, f'unattached rungs the index does not list: {unlisted}'

        def test_the_index_lists_every_rung(self):
            text = ladder.INDEX.read_text()
            missing = [s for s in STEMS if f'pypsa_ladder/{s}.md' not in text]
            assert not missing, f'rungs the index does not list: {missing}'

        @pytest.mark.parametrize('stem', STEMS, ids=STEMS)
        def test_the_page_shows_the_projection_the_script_and_the_tables_that_ran(self, stem: str):
            page = (ladder.PAGES / f'{stem}.md').read_text()
            projection = (ladder.RUNGS / f'{stem}.yaml').read_text().rstrip() + '\n'
            assert projection in fenced(page, 'yaml'), 'the projected model has drifted'
            assert (ladder.RUNGS / f'{stem}.py').read_text().rstrip() + '\n' in fenced(page, 'python'), (
                'the script drifted'
            )
            for path in sorted((ladder.LADDER / 'tables' / stem).glob('*.csv')):
                assert path.read_text().rstrip() + '\n' in fenced(page, 'csv'), (
                    f'{path.name} is not embedded byte for byte'
                )

    class TestTheDifferencesARungDeclares:
        def test_every_difference_has_a_reason_on_the_index_and_the_reasons_file_names_each_once(self):
            """A YAML loader keeps the last of two mappings for one key, so a doubled key drops the first's reasons."""
            keys = re.findall(
                r'^([^\s#][^:\n]*):$', (ladder.LADDER / 'deviations.yaml').read_text(), flags=re.MULTILINE
            )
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
                    assert reason and REASONS.get(name, {}).get(kind) == reason, (
                        f'{stem}: {kind} of {name} has no reason'
                    )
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


class TestEdgeCases:
    class TestARungsPage:
        def test_a_projection_orders_its_names_the_same_whatever_the_hash_seed(self, tmp_path):
            """The projection is diff-gated, so nothing in it may be *ordered* by a set (#1466)."""
            (tmp_path / 'raw.json').write_text(json.dumps(_ORDERING_FIXTURE))
            (tmp_path / 'emit.py').write_text(_EMIT)
            orders = {
                subprocess.run(
                    [sys.executable, str(tmp_path / 'emit.py'), str(tmp_path / 'raw.json')],
                    capture_output=True,
                    text=True,
                    check=True,
                    env={'PYTHONHASHSEED': seed, 'PYTHONPATH': str(ladder.ROOT)},
                ).stdout
                for seed in ('1', '2', '3', '4')
            }
            assert len(orders) == 1, (
                f'the projection emitted {len(orders)} different name orders across four hash seeds'
            )
            expressions, parameters, _ = json.loads(orders.pop())
            assert expressions == ['zeta', 'eta', 'theta'], "and the order is the file's own, not any set's"
            assert parameters == ['alpha', 'beta', 'gamma', 'delta', 'epsilon'], 'parameters likewise'

    class TestTheDifferencesARungDeclares:
        @pytest.mark.parametrize(
            ('marks', 'expected'),
            [
                pytest.param('bt', None, id='a rung has it true of some coordinates and not others'),
                pytest.param('ff', 'never true', id='no rung makes it true'),
                pytest.param('tt', 'never false', id='no rung makes it false'),
                pytest.param('tf', None, id='true on one rung and false on another'),
                pytest.param('-t', 'never false', id='a rung that builds no row of the entry says nothing'),
            ],
        )
        def test_a_conjunct_no_rung_varies_is_reported(self, marks, expected):
            """The half the entry-level sweep cannot reach — mathspec#312."""
            if str(ladder.LADDER) not in sys.path:
                sys.path.insert(0, str(ladder.LADDER))
            import sweep

            mask = SimpleNamespace(conjuncts=('the conjunct',))
            program = SimpleNamespace(constraints={'block': SimpleNamespace(where=mask, dims=('t',))}, variables={})

            gaps = sweep.untested_conjuncts('pypsa.yaml', program, _conjunct_stamps(marks))

            if expected is None:
                assert gaps == [], 'a conjunct the ladder varies is not a gap'
            else:
                assert len(gaps) == 1 and expected in gaps[0], f'expected a {expected!r} gap, got {gaps}'
