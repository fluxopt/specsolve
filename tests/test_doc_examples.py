"""The examples in the docs, checked against the code.

Every ``python`` and ``yaml`` fence of a tracked page is matched, indented, with an info string or tilde fences
alike. An HTML comment on the line before the fence annotates it, invisibly:

    <!-- doctest: wrap=constraints -->   nest the block under that schema key
    <!-- doctest: skip -->               excluded, and the reason belongs in a comment

A YAML block with no annotation is validated whole, so it must resolve its own cross-references. In a module
docstring, an example is an indented run introduced by ``::``.
"""

from __future__ import annotations

import ast
import functools
import json
import re
import textwrap
from dataclasses import fields, is_dataclass
from pathlib import Path
from typing import Any, NamedTuple, get_args

import polars as pl
import pytest
import yaml
from mathspec import to_spec
from mathspec.spec import Spec

import specsolve as sps
from specsolve.types import Model, Result

try:
    from tests import linopy_lane
except ModuleNotFoundError:
    linopy_lane = None  # bare install, no linopy lane

REPO = Path(__file__).resolve().parent.parent
TRACKED = [
    'README.md',
    'docs/run.md',
    'docs/howto/faster.md',
    'docs/howto/warm-start.md',
    'docs/howto/fix-relax-remove.md',
    'docs/howto/solvers.md',
    'docs/howto/parallel.md',
    'docs/howto/debug.md',
    'docs/howto/archiving.md',
    'docs/howto/pandas-xarray.md',
    'docs/howto/data.md',
    'docs/reference/api.md',
    'docs/reference/sweeps.md',
    'docs/about/linopy.md',
    'docs/development/verification.md',
    'docs/development/architecture.md',
    'examples/benders/README.md',
    'examples/stochastic_expansion/README.md',
]
DOCSTRING_MODULES = ['src/specsolve/__init__.py', 'src/specsolve/_api.py', 'tests/linopy_lane/__init__.py']
DATA_PAGE = REPO / 'docs' / 'howto' / 'data.md'
DATA = REPO / 'examples' / 'ports' / 'data'

#: Names an example may dot into, and the object that decides what is valid; anything else is not our contract.
ROOTS: dict[str, Any] = {'sps': sps, 'specsolve_linopy': linopy_lane, 'result': Result, 'model': Model}

#: A fence may be ``` or ~~~, three or more, indented, and carry an info string after the language.
_FENCE = re.compile(
    r'(?:^[ \t]*<!--\s*doctest:\s*(?P<note>[^>]*?)\s*-->[ \t]*\n)?'
    r'^[ \t]*(?P<fence>`{3,}|~{3,})[ \t]*(?P<lang>python|yaml)\b[^\n]*\n'
    r'(?P<code>.*?)'
    r'^[ \t]*(?P=fence)[ \t]*$',
    re.DOTALL | re.MULTILINE,
)


#: Any fenced block, whatever its language.
_ANY_FENCE = re.compile(r'^[ \t]*(?P<fence>`{3,}|~{3,})[ \t]*(?P<info>[^\n]*)$', re.MULTILINE)


def _fence_openings(text: str) -> list[tuple[int, str]]:
    """(line, language) for every opening fence, by walking open/close pairs."""
    out: list[tuple[int, str]] = []
    open_delim: str | None = None
    for m in _ANY_FENCE.finditer(text):
        delim, info = m.group('fence'), m.group('info').strip()
        line = text.count('\n', 0, m.start()) + 1
        if open_delim is None:
            open_delim = delim
            out.append((line, info.split()[0] if info else ''))
        elif delim == open_delim:
            open_delim = None
    return out


class Block(NamedTuple):
    doc: str
    lang: str
    code: str
    note: str
    line: int

    @property
    def where(self) -> str:
        return f'{self.doc}:{self.line} ({self.lang})'


@functools.cache
def _blocks(lang: str | None = None) -> list[Block]:
    """Every tracked fenced block, dedented, at the line of the fence itself rather than its doctest comment."""
    out: list[Block] = []
    for doc in TRACKED:
        text = (REPO / doc).read_text()
        for m in _FENCE.finditer(text):
            line = text.count('\n', 0, m.start('fence')) + 1
            note = (m.group('note') or '').strip()
            out.append(Block(doc, m.group('lang'), textwrap.dedent(m.group('code')), note, line))
    return [b for b in out if lang is None or b.lang == lang]


def _docstring_examples(path: Path) -> list[str]:
    """Indented runs of the module docstring introduced by ``::`` — reST literal blocks."""
    doc = ast.get_docstring(ast.parse(path.read_text())) or ''
    runs: list[tuple[str, list[str]]] = []
    current: list[str] = []
    lead = prev = ''
    for line in doc.splitlines():
        if not line.strip() or line.startswith('    '):
            if not current:
                lead = prev
            current.append(line)
            continue
        if current:
            runs.append((lead, current))
            current = []
        prev = line
    if current:
        runs.append((lead, current))
    texts = [(lead, '\n'.join(run).strip('\n')) for lead, run in runs]
    return [textwrap.dedent(text) for lead, text in texts if text.strip() and lead.rstrip().endswith('::')]


def _python_examples() -> list[Block]:
    """Every tracked python fence, and every module docstring example as a block of its module."""
    docstrings = [
        Block(f'{module} docstring', 'python', code, '', i)
        for module in DOCSTRING_MODULES
        for i, code in enumerate(_docstring_examples(REPO / module))
    ]
    return _blocks('python') + docstrings


def _public(obj: Any) -> set[str]:
    """Attribute names an example may use — dataclass fields included, which ``dir`` misses without a default."""
    names = {n for n in dir(obj) if not n.startswith('_')}
    if is_dataclass(obj):
        names |= {f.name for f in fields(obj) if not f.name.startswith('_')}
    return names


class TestContract:
    class TestEveryDocExample:
        @pytest.mark.parametrize('block', _python_examples(), ids=lambda b: b.where)
        def test_a_python_example_parses_and_uses_the_real_api(self, block: Block) -> None:
            """Every ``sps.x`` / ``result.x`` an example shows must exist; the name check needs the linopy extra."""
            if block.note == 'skip':
                pytest.skip('explicitly skipped')
            try:
                tree = ast.parse(block.code)
            except SyntaxError as exc:  # pragma: no cover - only on a broken doc
                pytest.fail(f'{block.where} is not valid Python: {exc}\n{block.code}')
            if missing := {root for root, held in ROOTS.items() if held is None and f'{root}.' in block.code}:
                pytest.skip(f'needs the linopy lane to check {sorted(missing)}')
            bad = sorted(
                {
                    f'{n.value.id}.{n.attr}'
                    for n in ast.walk(tree)
                    if isinstance(n, ast.Attribute)
                    and isinstance(n.value, ast.Name)
                    and ROOTS.get(n.value.id) is not None
                    and n.attr not in _public(ROOTS[n.value.id])
                }
            )
            assert not bad, (
                f'{block.where} uses names that do not exist: {bad}. Fix the example, or the API it documents.'
            )

        @pytest.mark.parametrize('block', _blocks('yaml'), ids=lambda b: b.where)
        def test_a_yaml_example_validates(self, block: Block) -> None:
            """A YAML example is a model the schema accepts, or an entry of the section its fence names."""
            if block.note == 'skip':
                pytest.skip('explicitly skipped')
            doc = yaml.safe_load(block.code)
            assert isinstance(doc, dict), f'{block.where} is not a YAML mapping'
            if block.note.startswith('wrap='):
                section = block.note.removeprefix('wrap=')
                assert section in Spec.model_fields, f'{block.where}: wrap={section!r} is not a schema section'
                args = get_args(Spec.model_fields[section].annotation)
                for name, entry in doc.items():
                    try:
                        (args[1] if len(args) == 2 else None).model_validate(entry)
                    except Exception as exc:
                        pytest.fail(f'{block.where}: entry {name!r} does not validate:\n{exc}')
                return
            try:
                to_spec(doc)
            except Exception as exc:
                pytest.fail(
                    f'{block.where} does not validate:\n{exc}\n\n'
                    'A section shown on its own still has to resolve its cross-references; if the block is not a whole '
                    'model, annotate the fence:\n'
                    '  <!-- doctest: wrap=<section> -->  a single entry of that section\n'
                    '  <!-- doctest: skip -->            not a model, or wrong on purpose'
                )

        def test_the_readme_example_runs(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
            """The README example solves to the objective its trailing comment states."""
            model = next(b for b in _blocks('yaml') if b.doc == 'README.md' and '# dispatch.yaml' in b.code)
            script = next(b for b in _blocks('python') if b.doc == 'README.md' and 'sps.solve' in b.code)
            (tmp_path / 'dispatch.yaml').write_text(model.code)
            monkeypatch.chdir(tmp_path)

            ns: dict[str, Any] = {}
            exec(compile(script.code, 'README.md', 'exec'), ns)

            assert ns['result'].is_ok
            claimed = re.search(r'#\s*([0-9]+\.?[0-9]*)\s*$', script.code, re.MULTILINE)
            assert claimed, 'README example no longer states its objective in a comment'
            assert ns['result'].objective == pytest.approx(float(claimed.group(1))), 'README claims another objective'

    class TestTheDataPreparationPage:
        def test_the_page_shows_the_files_that_are_committed(self) -> None:
            csv = re.findall(r'^```csv\n(.*?)^```', DATA_PAGE.read_text(), re.MULTILINE | re.DOTALL)
            for name in ('generators', 'load'):
                assert (DATA / 'dispatch' / f'{name}.csv').read_text() in csv, f'docs/howto/data.md has drifted: {name}'

        @pytest.mark.parametrize(
            ('marker', 'needs'),
            [
                pytest.param('read_csv', None, id='the-preparation-code'),
                pytest.param('pd.Series', 'pandas', id='indexed-series-pass-unconverted'),
            ],
        )
        def test_a_block_prepares_sources_that_reach_the_recorded_optimum(self, marker, needs, monkeypatch) -> None:
            """The page's code, executed verbatim, reaches the optimum references.json records for dispatch."""
            if needs:
                pytest.importorskip(needs)
            monkeypatch.chdir(REPO)
            scope: dict = {}
            (block,) = [b.code for b in _blocks('python') if b.doc == 'docs/howto/data.md' and marker in b.code]
            exec(block, scope)
            with sps.solve(str(REPO / 'examples' / 'dispatch.yaml'), scope['sources']) as result:
                assert result.objective == pytest.approx(10500.0, rel=1e-9), (
                    'the dispatch optimum references.json records'
                )

        def test_the_pypsa_shapes_block_produces_tidy_sources(self) -> None:
            """The PyPSA conversion, run against a stub carrying PyPSA's real shapes."""
            from types import SimpleNamespace

            pd = pytest.importorskip('pandas')

            generators = pd.DataFrame(
                {'bus': ['north', 'south'], 'p_nom': [60.0, 150.0], 'marginal_cost': [10.0, 40.0]},
                index=pd.Index(['wind_n', 'gas_s'], name='name'),
            )
            loads = pd.DataFrame({'bus': ['north', 'south']}, index=pd.Index(['ln', 'ls'], name='name'))
            p_set = pd.DataFrame(
                {'ln': [20.0, 30.0], 'ls': [70.0, 80.0]}, index=pd.Index([0, 1], name='snapshot')
            ).rename_axis(columns='name')
            n = SimpleNamespace(generators=generators, loads=loads, loads_t=SimpleNamespace(p_set=p_set))

            scope: dict = {'n': n}
            (block,) = [b.code for b in _blocks('python') if b.doc == 'docs/howto/data.md' and 'n.generators' in b.code]
            exec(block, scope)
            instance = json.loads((DATA / 'transport.json').read_text())
            sources = scope['sources'] | {
                key: pl.DataFrame(instance[key])
                for key in ('line', 'cap', 'neg_cap', 'generator', 'line.line_from', 'line.line_to')
            }
            with sps.solve(str(REPO / 'examples' / 'transport.yaml'), sources) as result:
                assert result.objective == pytest.approx(4400.0, rel=1e-9), (
                    'pypsa-shaped sources do not reach the recorded transport optimum'
                )


class TestEdgeCases:
    class TestEveryBlockIsChecked:
        """The guard against an example nothing above sees."""

        def test_every_fence_is_seen(self) -> None:
            """`_FENCE` must match every python/yaml block a language-agnostic scan finds."""
            missed = []
            for doc in TRACKED:
                text = (REPO / doc).read_text()
                seen = {b.line for b in _blocks() if b.doc == doc}
                for line, lang in _fence_openings(text):
                    if lang in ('python', 'yaml') and line not in seen:
                        missed.append(f'{doc}:{line} (```{lang})')
            assert not missed, (
                'these blocks exist but _FENCE did not match them, so nothing checks '
                'them and no other test would notice:\n  ' + '\n  '.join(missed)
            )

        def test_tracked_docs_exist(self) -> None:
            """Renaming a doc must not silently drop its examples from the sweep."""
            missing = [d for d in TRACKED if not (REPO / d).is_file()]
            assert not missing, f'tracked docs missing (update TRACKED): {missing}'
            assert _blocks('python'), 'no python examples found — the regex has drifted'
            assert _blocks('yaml'), 'no yaml examples found — the regex has drifted'

    class TestModuleDocstrings:
        @pytest.mark.parametrize('module', DOCSTRING_MODULES)
        def test_module_documents_its_api(self, module: str) -> None:
            """A module docstring with no example would leave the per-example tests collecting nothing."""
            assert _docstring_examples(REPO / module), f'{module}: no API example found in the module docstring'

    class TestTheDataPreparationPage:
        def test_the_folder_and_the_instance_agree(self) -> None:
            """The CSV folder and dispatch.json carry the same instance."""
            instance = json.loads((DATA / 'dispatch.json').read_text())
            generators = pl.read_csv(DATA / 'dispatch' / 'generators.csv')
            for parameter in ('p_max', 'cost'):
                from_csv = generators.select('generator', pl.col(parameter).alias('value'))
                assert from_csv.equals(pl.DataFrame(instance[parameter])), f'{parameter} differs between CSV and JSON'
            assert pl.read_csv(DATA / 'dispatch' / 'load.csv').equals(pl.DataFrame(instance['load'])), (
                'load differs between CSV and JSON'
            )
