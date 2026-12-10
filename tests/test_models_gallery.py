"""The gallery says what the repo actually contains, and every model in the corpus renders.

A docs page that shows a model is a copy of that model, and a copy rots unless a test asserts it. The renderer's
own tests are mathspec's; this module renders this repository's corpus in every format.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import get_args

import pytest
from mathspec import FormatName, SymbolTable, to_spec, typeset

from tests.conftest import SPEC_PATHS, fenced
from tools import constructs, gallery_math

GALLERY = constructs.ROOT / 'docs' / 'examples'
PORTS = constructs.ROOT / 'examples' / 'ports' / 'references'

#: The models the gallery shows: a model with a page. One without is still solved, typeset and verified.
SHOWN = [(name, path) for name, path in constructs.models() if (GALLERY / f'{name}.md').exists()]

#: Directory name under ``references/`` -> the tab title the gallery shows.
ARMS = {'linopy': 'linopy', 'pypsa': 'PyPSA'}

#: A snippet marker, which another page includes the function by and the site never renders.
_SNIPPET_MARKER = re.compile(r'^[ \t]*# --8<-- \[(?:start|end):\w+\]\n', re.MULTILINE)

#: Committed symbol tables, each matched to its model by filename (#740).
SYMBOL_TABLES = sorted(Path('examples/symbols').glob('*.yaml'))


def _build_slice(reference: Path) -> str:
    """The reference's ``build`` function as the file holds it, snippet markers aside, up to the next top-level."""
    body = reference.read_text()
    body = body[body.index('def build') :]
    end = min(i for i in (body.find('\n\n\ndef '), body.find('\n\n\nif ')) if i != -1)
    return _SNIPPET_MARKER.sub('', body[:end]).rstrip() + '\n'


def _call_snippet(name: str) -> str:
    """The specsolve tab's call block — the solve, its objective, the dual the corpus checks — off `references.json`."""
    recorded = constructs.REFERENCES[name]
    ports_yaml = constructs.ROOT / 'examples' / 'ports' / f'{name}.yaml'
    path = f'examples/ports/{name}.yaml' if ports_yaml.exists() else f'examples/{name}.yaml'
    written = to_spec(constructs.ROOT / path)
    handed = f"to_spec('{path}').expand()" if written.piecewise or written.sos else f"'{path}'"
    lines = [
        '# sources: parameter name -> table or parquet path',
        f'with sps.solve({handed}, sources) as result:',
        f'    result.objective  # {recorded["objective"]!r}',
    ]
    if recorded.get('duals'):
        lines.append(f"    result.dual('{next(iter(recorded['duals']))}')")
    return '\n'.join(lines) + '\n'


def _spec_of(table: Path) -> Path:
    """The model a committed symbol table belongs to: its name up to the first dot, in examples/ or the ports."""
    stem = table.name.split('.')[0]
    candidates = [Path('examples') / f'{stem}.yaml', Path('examples/ports') / f'{stem}.yaml']
    spec = next((c for c in candidates if c.exists()), None)
    assert spec is not None, f'{table} names no model: looked in {[str(c) for c in candidates]}'
    return spec


class TestAModelsPage:
    @pytest.mark.parametrize(('name', 'path'), SHOWN, ids=[name for name, _ in SHOWN])
    def test_the_page_shows_the_model_that_runs_and_the_catalogue_lists_it(self, name: str, path: Path) -> None:
        """The YAML fence equals the model file, which carries a description, under a math block the site renders."""
        page = (GALLERY / f'{name}.md').read_text()
        assert path.read_text().rstrip() + '\n' in fenced(page, 'yaml'), f'docs/examples/{name}.md has drifted'
        assert to_spec(path).description, f'{path} has no `description:` — the generated legend opens with it'
        assert gallery_math.BEGIN in page, f'{name}.md has no math block, so it opts out of the check on it'
        assert '<details markdown="1">' in page, f'{name}.md: a <details> without markdown="1" renders literally'
        listed = {name for _, pages in constructs.nav_groups() for _, name in pages}
        assert name in listed, f'{name} is in no group under `Models:` in mkdocs.yml, so the catalogue omits it'

    def test_every_page_and_tab_has_a_model_behind_it_and_the_math_is_current(self) -> None:
        named = {name for name, _ in constructs.models()} | {'index', 'data', 'pypsa_ladder'}
        orphans = sorted(p.stem for p in GALLERY.glob('*.md') if p.stem not in named)
        assert not orphans, f'gallery pages with no model behind them: {orphans}'
        assert gallery_math.main(['--check']) == 0, 'stale gallery math'
        arm_of = {display: arm for arm, display in ARMS.items()}
        for page in sorted(GALLERY.glob('*.md')):
            for title in re.findall(r'^=== "(.+)"$', page.read_text(), re.MULTILINE):
                if title != 'specsolve':
                    assert title in arm_of, f'{page} has a tab `{title}` that is neither specsolve nor a named arm'
                    assert (PORTS / arm_of[title] / f'{page.stem}.py').exists(), f'{page}: `{title}` has no script'

    @pytest.mark.parametrize(
        'reference',
        sorted(p for p in PORTS.glob('*/*.py') if (GALLERY / f'{p.stem}.md').exists()),
        ids=lambda p: f'{p.parent.name}-{p.stem}',
    )
    def test_the_reference_tab_shows_the_script_that_runs_beside_the_call(self, reference: Path) -> None:
        page = GALLERY / f'{reference.stem}.md'
        text = page.read_text()
        assert reference.parent.name in ARMS, f'{reference} sits in an arm directory ARMS does not name'
        assert f'=== "{ARMS[reference.parent.name]}"' in text, f'{page} shows no tab for its reference'
        assert '=== "specsolve"' in text, f'{page} has an arm tab but no `=== "specsolve"` tab beside it'
        python = fenced(text, 'python')
        assert _build_slice(reference) in python, f'{page} has drifted from the build function of {reference}'
        assert _call_snippet(reference.stem) in python, f'{page} does not show the call, derived from references.json'

    def test_the_generated_blocks_are_current_and_every_construct_is_exercised(self) -> None:
        for path in constructs.PAGES:
            page = path.read_text()
            assert constructs.rendered(page, path) == page, f'{path.name} is stale — run `python -m tools.constructs`'
        exercised = set().union(*(constructs.constructs(path) for _, path in constructs.models()))
        unexercised = [column for column in constructs.COLUMNS if column not in exercised]
        assert not unexercised, f'{unexercised} ship, but no model exercises them, so the matrix shows empty columns'

    def test_the_prose_counts_the_ports_there_are(self) -> None:
        expected = f'| `ports/` | {len(constructs.ports())} models somebody else already solved'
        assert expected in (constructs.ROOT / 'examples/README.md').read_text(), 'the port count in prose has drifted'


class TestEveryModelRendered:
    @pytest.mark.parametrize('fmt', get_args(FormatName))
    def test_every_model_renders(self, fmt: str) -> None:
        empty = [str(path) for path in SPEC_PATHS if not typeset(path, fmt).strip()]
        assert not empty, f'these models render empty in {fmt}'

    def test_every_committed_symbol_table_still_fits_its_model(self) -> None:
        """A sidecar is matched to its model by filename alone, so `checked_against` runs for every committed pair."""
        for table in SYMBOL_TABLES:
            assert typeset(_spec_of(table), SymbolTable.load(table).notation, symbols=table).strip()
