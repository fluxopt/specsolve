"""The gallery says what the repo actually contains, and every model in the corpus renders.

A docs page that shows a model is a copy of that model, and a copy rots unless a test asserts it. The renderer's
own tests are mathspec's; this module renders this repository's corpus in every format.
"""

from __future__ import annotations

import re
import textwrap
from pathlib import Path
from typing import TYPE_CHECKING, get_args

import pytest
import yaml
from mathspec import FormatName, SymbolTable, to_latex, to_markdown, to_spec, to_typst, typeset

from tests.conftest import SPEC_PATHS, fenced
from tools import constructs, gallery_math

if TYPE_CHECKING:
    from collections.abc import Iterator

GALLERY = constructs.ROOT / 'docs' / 'examples'
PORTS = constructs.ROOT / 'examples' / 'ports' / 'references'

#: The models the gallery shows: a model with a page. One without is still solved, typeset and verified.
SHOWN = [(name, path) for name, path in constructs.models() if (GALLERY / f'{name}.md').exists()]

#: Directory name under ``references/`` -> the tab title the gallery shows.
ARMS = {'linopy': 'linopy', 'pypsa': 'PyPSA'}

#: A snippet marker, which another page includes the function by and the site never renders.
_SNIPPET_MARKER = re.compile(r'^[ \t]*# --8<-- \[(?:start|end):\w+\]\n', re.MULTILINE)

#: Both spellings of a taught entry: a list item under `constraints:` and a mapping key under a named one.
_TAUGHT_START = re.compile(r'^([ \t]*)(?:-\s*)?(?:expression|where):\s*\S')

#: Syntax that could only have come from one family of formats; Markdown is LaTeX math in a Markdown wrapper.
_FINGERPRINTS = {
    'latex': (r'\mathcal{', r'\mathit{', r'\sum_{', r'\begin{align'),
    'typst': ('cal(', 'italic("', 'sum_(', '#set '),
}
_OWN = {'latex': 'latex', 'markdown': 'latex', 'typst': 'typst'}
_FOREIGN = {'latex': 'typst', 'markdown': 'typst', 'typst': 'latex'}

_OPERATORS = frozenset({r'\sum', r'\min', r'\max', r'\prod', r'\int'})
_SUBSCRIPTED = re.compile(r'(\\[a-zA-Z]+|[A-Za-z])\s*_\s*(?:\{([^{}]*)\}|(\S))')

#: Pages whose hand-written summary states the spec's math, so the generator has to reach every symbol it uses.
REPRODUCIBLE = ('dispatch', 'monthly_budget', 'transport')
#: Pages whose summary deliberately says something else, each with its reason.
DIVERGENT = {
    'piecewise_conversion': (
        'names the weights at the converter a flow belongs to — the c(f) the tie reads through '
        'at(). The generator writes each row against the dimensions it carries, so the pullback is a '
        'coordinate there and a subscript here.'
    ),
    'piecewise_ragged': (
        "names each curve's own breakpoint set as K_g, which is what the page is about and "
        'what the generator has no notation for: the weights it writes run over the whole '
        'axis, and points: is a condition on their entry rather than a smaller index set.'
    ),
    'seasons': (
        'states one boundary row rather than the model: the page is about where a '
        'clause points, so its summary shows the opening equation alone and names '
        "the translation with the generator's own grouped-wrap notation."
    ),
    'reserves': (
        'compresses two constraints into reader notation: phi, sigma and the barred '
        'p_max stand in for the spelled-out parameter names the generator '
        'writes, and the zone contraction names the grouped reserve as one '
        'inner sum where the model reaches it through a named expression.'
    ),
    'multi_period': (
        'writes the pullback in reader notation: a hatted p for the capacity variable '
        'and period() for the relation, where the generator spells the entries — '
        'p^nom and period_of(). Matching would take a symbol table, not a renderer '
        'change.'
    ),
    'storage': (
        'writes soc_{s-1}, ordinary index arithmetic. The model rolls, and a roll '
        'wraps — which the generator writes as the cyclic ⊖. Matching would mean '
        'either dropping the wrap or opening with a symbol nobody has met yet.'
    ),
    'piecewise': (
        "shows one generator's curve. The model carries the snapshot dimension through λ "
        'as well, so the generated subscripts are (t, g, k) where the summary has (g, k).'
    ),
    'transport_dantzig': (
        'is the textbook statement of the transportation problem, with an abstract '
        'c_{ij}. The model is the GAMS instance, whose cost is distance times freight over 1000.'
    ),
    'tsp_mtz': (
        'is DFJ subtour elimination — the formulation the language refuses, which is '
        'the point of the section it sits in. The model is MTZ.'
    ),
}

#: Committed tables written in typst, by the notation they declare (#740).
SYMBOL_TABLES = sorted(Path('examples/symbols').glob('*.yaml'))
TYPST_TABLES = [p for p in SYMBOL_TABLES if SymbolTable.load(p).notation == 'typst']


@pytest.fixture
def typst():
    """The `typst` binary, or a skip — the only check the Typst output is real."""
    from shutil import which

    if which('typst') is None:
        pytest.skip('needs the typst binary')
    return which('typst')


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


def _taught(markdown: str) -> list[str]:
    """Every expression and ``where`` a page shows, whitespace-flattened, a folded scalar collected whole."""
    lines = markdown.split('\n')
    snippets: list[str] = []
    i = 0
    while i < len(lines):
        start = _TAUGHT_START.match(lines[i])
        if start is None:
            i += 1
            continue
        indent, block = len(start.group(1)), [lines[i]]
        i += 1
        while i < len(lines) and lines[i].strip() and len(lines[i]) - len(lines[i].lstrip()) > indent:
            block.append(lines[i])
            i += 1
        parsed = yaml.safe_load(textwrap.dedent('\n'.join(block)))
        entry = parsed[0] if isinstance(parsed, list) else parsed
        snippets.extend(' '.join(v.split()) for k, v in entry.items() if k in ('expression', 'where'))
    return snippets


def _declared(node: object) -> Iterator[str]:
    """Every ``expression`` and ``where`` string anywhere in a model file, whitespace-flattened."""
    if isinstance(node, dict):
        for key, value in node.items():
            if key in ('expression', 'where') and isinstance(value, str):
                yield ' '.join(value.split())
            yield from _declared(value)
    elif isinstance(node, list):
        for item in node:
            yield from _declared(item)


def _generated(stem: str, legend: bool = False) -> str:
    """A shipped example rendered to Markdown with its committed symbol table."""
    return to_markdown(f'examples/{stem}.yaml', symbols=f'examples/symbols/{stem}.yaml', legend=legend)


def _summary(stem: str) -> str:
    """The ``$$`` blocks of a gallery page, minus the generated block, which is found by its markers."""
    path = GALLERY / f'{stem}.md'
    page = path.read_text()
    if gallery_math.BEGIN in page:
        begin = page.index(gallery_math.BEGIN)
        end = page.find(gallery_math.END, begin)
        assert end != -1, f'{path}: has {gallery_math.BEGIN} with no {gallery_math.END} after it'
        page = page[:begin] + page[end:]
    return '\n'.join(page.split('$$')[1::2])


def _symbols(latex: str) -> set[str]:
    """Every subscripted quantity as `head_subscript`, braces dropped: `c_g` and `c_{g}` are one spelling."""
    return {
        f'{head}_{f"{braced}{bare}".strip()}'
        for head, braced, bare in _SUBSCRIPTED.findall(latex)
        if head not in _OPERATORS
    }


def _structural_errors(tex: str) -> list[str]:
    """Brace balance, environment nesting and ``\\left``/``\\right`` pairing: what a generator gets wrong."""
    errors = []
    depth = 0
    for i, c in enumerate(tex):
        escaped = i > 0 and tex[i - 1] == '\\'
        if c == '{' and not escaped:
            depth += 1
        elif c == '}' and not escaped:
            depth -= 1
            if depth < 0:
                errors.append(f'unbalanced closing brace at offset {i}')
                break
    if depth > 0:
        errors.append(f'{depth} unclosed brace(s)')
    stack: list[str] = []
    for verb, environment in re.findall(r'\\(begin|end)\{(\w+\*?)\}', tex):
        if verb == 'begin':
            stack.append(environment)
        elif not stack:
            errors.append(rf'\end{{{environment}}} with nothing open')
        elif stack.pop() != environment:
            errors.append(rf'\end{{{environment}}} does not close the open environment')
    if stack:
        errors.append(f'environments left open: {stack}')
    left, right = tex.count(r'\left'), tex.count(r'\right')
    if left != right:
        errors.append(rf'\left/\right mismatch: {left} vs {right}')
    return errors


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
        for markers in [
            (constructs.CAT_BEGIN, constructs.CAT_END),
            (constructs.BEGIN, constructs.END),
            (constructs.REF_BEGIN, constructs.REF_END),
        ]:
            carriers = [path.name for path in constructs.PAGES if all(m in path.read_text() for m in markers)]
            assert len(carriers) == 1, f'{markers[0]} must be on exactly one of constructs.PAGES, found on {carriers}'
        exercised = set().union(*(constructs.constructs(path) for _, path in constructs.models()))
        unexercised = [column for column in constructs.COLUMNS if column not in exercised]
        assert not unexercised, f'{unexercised} ship, but no model exercises them, so the matrix shows empty columns'

    def test_the_prose_teaches_lines_that_exist_and_counts_the_ports_there_are(self) -> None:
        declared = {text for _, path in constructs.models() for text in _declared(yaml.safe_load(path.read_text()))}
        taught = _taught((constructs.ROOT / 'README.md').read_text())
        assert taught, 'no expressions found in README.md — the extractor is broken'
        assert set(taught) <= declared, f'README.md teaches expressions no model contains: {set(taught) - declared}'
        expected = f'| `ports/` | {len(constructs.ports())} models somebody else already solved'
        assert expected in (constructs.ROOT / 'examples/README.md').read_text(), 'the port count in prose has drifted'


class TestEveryModelRendered:
    @pytest.mark.parametrize('fmt', get_args(FormatName))
    def test_every_model_renders_in_its_own_syntax(self, fmt: str) -> None:
        """Anything ``check`` accepts prints, in this format's syntax and no other's, and LaTeX is well formed."""
        standalone = []
        for path in SPEC_PATHS:
            assert typeset(path, fmt).strip(), f'{path} renders empty in {fmt}'
            standalone.append(typeset(path, fmt, standalone=True))
            if fmt == 'latex':
                assert _structural_errors(standalone[-1]) == [], f'{path} renders ill-formed LaTeX'
        text = '\n'.join(standalone)
        assert any(mark in text for mark in _FINGERPRINTS[_OWN[fmt]]), f'{fmt} output contains none of its own syntax'
        leaked = [mark for mark in _FINGERPRINTS[_FOREIGN[fmt]] if mark in text]
        assert not leaked, f'{_FOREIGN[fmt]} syntax {leaked} leaked into the {fmt} output'

    def test_the_hand_written_summaries_agree_with_the_generator(self) -> None:
        """The hand-written notation is the expectation, and the renderer is what has to meet it."""
        with_math = {p.stem for p in GALLERY.glob('*.md') if p.stem != 'index' and _summary(p.stem).strip()}
        undeclared = with_math - set(REPRODUCIBLE) - set(DIVERGENT)
        assert not undeclared, f'summaries in neither REPRODUCIBLE nor DIVERGENT: {sorted(undeclared)}'
        stale = (set(REPRODUCIBLE) | set(DIVERGENT)) - with_math
        assert not stale, f'declared pages that no longer carry hand-written math: {sorted(stale)}'
        for stem in REPRODUCIBLE:
            missing = sorted(_symbols(_summary(stem)) - _symbols(_generated(stem)))
            assert not missing, f'docs/examples/{stem}.md writes {missing}, which the generated math does not'
        assert r'\bar p_g > 0' in _summary('dispatch'), 'a condition is no subscripted quantity, so it is pinned'
        assert r'\bar p_{g} > 0' in _generated('dispatch')

    def test_the_generator_writes_what_the_gallery_needs(self) -> None:
        r"""GitHub eats `\,` inside `$$`, and the λ weights `piecewise:` invents carry the expander's description."""
        for block in _generated('dispatch', legend=True).split('$$')[1::2]:
            for eaten in (r'\,', r'\;', r'\!', r'\:'):
                assert eaten not in block, f'{eaten!r} does not survive GitHub inside math: {block!r}'
        expanded = to_spec('examples/piecewise.yaml').expand('piecewise')
        assert 'convex-combination weight on a breakpoint' in to_latex(expanded)
        tex = to_latex(expanded, symbols='examples/symbols/piecewise.yaml')
        assert r'\lambda_{' in tex
        assert r'k \in \mathcal{K}' in tex
        assert 'breakpoints of the cost curve' in tex

    def test_every_committed_symbol_table_still_fits_its_model(self) -> None:
        """A sidecar is matched to its model by filename alone, so `checked_against` runs for every committed pair."""
        assert TYPST_TABLES, 'no committed typst symbol table, so a typst table is reached only inline'
        for table in SYMBOL_TABLES:
            assert typeset(_spec_of(table), SymbolTable.load(table).notation, symbols=table).strip()

    def test_typst_output_compiles(self, typst, tmp_path: Path) -> None:
        """The corpus, and each committed typst table beside its model, through the compiler."""
        rendered = [(path.stem, to_typst(path, standalone=True)) for path in SPEC_PATHS]
        rendered += [(table.name, to_typst(_spec_of(table), symbols=table, standalone=True)) for table in TYPST_TABLES]
        for name, text in rendered:
            (tmp_path / f'{name}.typ').write_text(text)
            typst.compile(str(tmp_path / f'{name}.typ'), output=str(tmp_path / f'{name}.pdf'))
