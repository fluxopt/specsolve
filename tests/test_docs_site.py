"""The docs are read on GitHub and on the site; these checks keep them right in both, where a strict build does not.

A link inside ``docs/`` is relative, and one outside is a full GitHub URL, since the site has nothing above
``docs/``; the builder checks neither a relative link that escapes ``docs/`` nor a blob URL. The math a page prints
for GitHub has to reach MathJax on the site, and every link a docstring writes has to land on a specsolve object;
those two need the docs toolchain, which `pixi run docs-test` has and the default environment skips.
"""

from __future__ import annotations

import functools
import re
from pathlib import Path
from typing import Any, get_args

import pytest
import yaml

from tools.mathspec_links import dead

REPO = Path(__file__).resolve().parent.parent
DOCS = REPO / 'docs'
REPO_URL = 'https://github.com/fluxopt/specsolve'
BLOB = f'{REPO_URL}/blob/main'
MATHSPEC = 'https://mathspec.readthedocs.io/en/latest'

#: `](target)` and `[label]: target`, the two ways markdown names a destination.
_TARGETS = re.compile(r'\]\(\s*([^)\s]+)|^\[[^\]]+\]:\s+(\S+)', re.MULTILINE)

#: A math span as mathspec prints it for GitHub: a fence, which may be indented inside a tab or a list.
_FENCED_MATH = re.compile(r'^[ \t]*```math$', re.MULTILINE)

#: Already absolute, a bare fragment, or a protocol that names no path.
_ABSOLUTE = re.compile(r'^([a-z][a-z0-9+.-]*:|//|#|/)', re.IGNORECASE)


@functools.cache
def _pages() -> tuple[Path, ...]:
    """Every Markdown file under `docs/`, `README.md` included."""
    return tuple(sorted(DOCS.rglob('*.md')))


def _targets(page: Path) -> list[str]:
    return [inline or reference for inline, reference in _TARGETS.findall(page.read_text())]


def _nav_pages(items: list[Any]) -> list[str]:
    """Every page the nav points at, depth first, as `mkdocs.yml` spells it.

    An item is a bare path or a one-key mapping whose value is a path or a
    deeper list. A value that does not end in `.md`, or is a URL, is not a page of this tree.
    """
    found: list[str] = []
    for item in items:
        target = item if isinstance(item, str) else next(iter(item.values()))
        if isinstance(target, list):
            found.extend(_nav_pages(target))
        elif isinstance(target, str) and target.endswith('.md') and '://' not in target:
            found.append(target)
    return found


class TestLinksAndTheNav:
    def test_every_link_to_our_files_is_a_blob_url_that_exists(self):
        """`[x](../CONTRIBUTING.md)` works in the repo and 404s on the site, and nothing else follows a blob URL."""
        escaping, broken, stray, urls = [], [], [], []
        for page in _pages():
            for target in _targets(page):
                where = f'{page.relative_to(REPO)} -> {target}'
                path = target.partition('#')[0]
                if not _ABSOLUTE.match(target) and path:
                    resolved = (page.parent / path).resolve()
                    escaping += [where] if resolved != DOCS and DOCS not in resolved.parents else []
                if target.startswith(f'{BLOB}/'):
                    urls.append(target)
                    broken += [where] if not (REPO / path.removeprefix(f'{BLOB}/')).exists() else []
                elif re.match(rf'^{re.escape(REPO_URL)}/(blob|tree|raw|blame)/', target):
                    stray.append(where)
        assert not escaping, f'relative links pointing outside docs/, which 404 on the site: {escaping}'
        assert not broken, f'links to repo files that no longer exist: {broken}'
        assert not stray, f'links at repo files not written as {BLOB}/<path>, which dodge the check: {stray}'
        assert len(urls) >= 15, f'the checks above pass vacuously on a tree with no outbound links; found {len(urls)}'

    def test_every_page_under_docs_has_a_nav_item(self):
        """Every page has a nav item and every nav item has a page; the build checks neither."""
        config = yaml.safe_load((REPO / 'mkdocs.yml').read_text())
        nav = set(_nav_pages(config['nav']))
        pages = {page.relative_to(DOCS).as_posix() for page in _pages()} - {'README.md'}
        assert pages == nav, (
            f'pages with no nav item in mkdocs.yml: {sorted(pages - nav)}; nav items with no page: {sorted(nav - pages)}'
        )


class TestLinksIntoMathspec:
    @pytest.mark.parametrize(
        ('path', 'lands'),
        [
            pytest.param('', True, id='the-home-page'),
            pytest.param('reference/language/', True, id='a-folder'),
            pytest.param('reference/glossary/#where', True, id='a-heading-in-code'),
            pytest.param('reference/glossary/#a-linked-heading', True, id='a-heading-that-is-a-link'),
            pytest.param('reference/glossary/#gone', False, id='a-heading-renamed'),
            pytest.param('reference/glossary/#a-comment', False, id='a-comment-in-a-code-block'),
            pytest.param('reference/gone/', False, id='a-page-moved'),
        ],
    )
    def test_a_link_whose_page_or_heading_is_gone_is_dead(self, tmp_path, path, lands):
        """The nightly canary runs this over mathspec's docs, whose headings change with no change here."""
        (tmp_path / 'reference' / 'language').mkdir(parents=True)
        (tmp_path / 'index.md').write_text('# mathspec\n')
        (tmp_path / 'reference' / 'language' / 'index.md').write_text('# The language\n')
        (tmp_path / 'reference' / 'glossary.md').write_text(
            '# Glossary\n\n## `where:`\n\n## [A linked heading](x.md)\n\n```yaml\n# a comment\n```\n'
        )
        url = f'{MATHSPEC}/{path}'
        assert dead(f'one\n([two]({url})).\n', tmp_path) == ([] if lands else [f'2: {url}']), 'the line and the link'


class TestTheTablesThePagesPrint:
    def test_the_translation_and_plan_tables_name_every_operator_and_node(self):
        """The two tables copy the builders, and the fan-in column is what the absence pass asks (#1142)."""
        from mathspec import program
        from mathspec.spec import BUILTIN_NAMES

        from specsolve._engine.terms import fan_in

        page = (DOCS / 'development' / 'verification.md').read_text()
        section = page.split('### What a construct becomes')[1].split('### The same language')[0]
        expressions = section.split('| In an expression |')[1].split('| A `where:` |')[0]
        shown = set(re.findall(r'^\| `(\w+)\(', expressions, re.MULTILINE))
        assert shown == set(BUILTIN_NAMES), (
            f"the translation table shows {sorted(shown)} against the language's "
            f'{sorted(BUILTIN_NAMES)} — every built-in needs the linopy call it becomes'
        )

        page = (DOCS / 'development' / 'architecture.md').read_text()
        section = page.split('## The program, node for node')[1].split('## The relational lane')[0]
        rows = dict(re.findall(r'^\| `(\w+)` \|[^|]*\| ([^|]*) \|', section, re.MULTILINE))
        x = program.VariableReference('x', dims=('g', 't'))
        p = program.ParameterReference('p', dims=())
        two = program.Constant(2.0, dims=())
        g = program.DimensionTable((('g', 'g'), ('bus', 'bus')), ('g',))
        lookup = program.JoinColumns('g', g, joined=('bus',), grouped=('g',))
        nodes = {
            type(node).__name__: node
            for node in (
                two,
                p,
                x,
                program.Dual('c', dims=()),
                program.Negate(x, dims=x.dims),
                program.Add(x, x, dims=x.dims),
                program.Multiply(x, x, dims=x.dims),
                program.Divide(x, p, dims=x.dims),
                program.Power(p, two, dims=()),
                program.Sum(x, (program.Axis('t'),), dims=('g',)),
                program.Join(program.VariableReference('x', dims=('bus', 't')), lookup, dims=x.dims),
                program.Translate(x, 't', 1, wrap=False, dims=x.dims),
                program.WindowSum(x, 't', 3, wrap=False, dims=x.dims),
                program.Cases((program.Region(program.Mask(program.BooleanLiteral(True)), x),), dims=x.dims),
                program.ExpressionReference('e', x, dims=x.dims),
            )
        }
        assert set(nodes) == {c.__name__ for c in get_args(program.Expression)}, (
            'the instances stand for every expression node, so a node added to the language is one here too'
        )
        assert set(rows) == set(nodes), f"the table shows {sorted(rows)} against the program's {sorted(nodes)}"
        shown = {name: cell.strip() for name, cell in rows.items()}
        declared = {name: fan_in(node) for name, node in nodes.items()}
        assert shown == declared, f'the table calls these {shown}, the query builder answers {declared}'


class TestTheApiPage:
    def test_the_api_page_renders_exactly_the_exports_and_no_docstring_uses_a_sphinx_role(self):
        """The reference is the docstrings: a name without a directive has none, and a Sphinx role prints literally."""
        import specsolve

        exported = {f'specsolve.{name}' for name in specsolve.__all__} | {
            f'specsolve.{module}.{name}'
            for module in ('types', 'errors')
            for name in getattr(specsolve, module).__all__
        }
        rendered = set(re.findall(r'^::: (\S+)$', (DOCS / 'reference' / 'api.md').read_text(), re.MULTILINE))
        assert not exported - rendered, f'exported names with no ::: directive on api.md: {sorted(exported - rendered)}'
        assert not rendered - exported, f'::: directives on api.md at names not exported: {sorted(rendered - exported)}'
        found = [
            f'{path.relative_to(REPO)}:{number}'
            for path in sorted((REPO / 'src').rglob('*.py'))
            for number, line in enumerate(path.read_text().splitlines(), start=1)
            if re.search(r':(?:func|class|meth|attr|mod|data|exc|obj):`', line)
        ]
        assert not found, f'Sphinx roles, which the site prints literally: {found}'


def _site_markdown():
    """A renderer configured exactly as the site's, from `mkdocs.yml` itself."""
    markdown = pytest.importorskip('markdown', reason='the docs group; the default environment skips it')
    config = pytest.importorskip('zensical.config', reason='the docs group; the default environment skips it')
    site = config.parse_config(str(REPO / 'mkdocs.yml'))
    return markdown.Markdown(extensions=site['markdown_extensions'], extension_configs=site['mdx_configs'])


class TestTheMathAPagePrints:
    """``to_markdown`` writes inline math as ``$`…`$``, which Arithmatex reads only through ``tools.mdx_github_math``."""

    @pytest.mark.parametrize(
        'page', sorted(p for p in _pages() if _FENCED_MATH.search(p.read_text())), ids=lambda p: p.stem
    )
    def test_the_site_renders_the_math_the_page_prints_for_github(self, page: Path) -> None:
        source = page.read_text()
        printed = len(_FENCED_MATH.findall(source)) + len(re.findall(r'\$`[^`\n]+`\$', source))
        html = _site_markdown().convert(source)
        rendered = html.count('class="arithmatex"')
        assert rendered >= printed, (
            f'{page.relative_to(REPO)} prints {printed} math spans and the site renders {rendered}'
        )
        assert '$`' not in html and 'language-math' not in html, 'no delimiter is left for the reader to see'

    @pytest.mark.parametrize(
        ('source', 'expected'),
        [
            pytest.param('| $`\\mathcal{T}`$ | index $`t`$ |', '| $\\mathcal{T}$ | index $t$ |', id='inline-math'),
            pytest.param('the pair ``$`x`$`` inline', 'the pair ``$`x`$`` inline', id='the-syntax-quoted-in-prose'),
            pytest.param('```math\n\\mathrm{a\\_b}\n```', '```math\n\\mathrm{a\\_b}\n```', id='a-math-fence'),
            pytest.param(
                '    ```math\n    \\mathrm{a\\_b}\n    ```',
                '    ```math\n    \\mathrm{a\\_b}\n    ```',
                id='a-math-fence-indented-in-a-tab',
            ),
            pytest.param('```yaml\nname: $`x`$\n```', '```yaml\nname: $`x`$\n```', id='a-model-that-shows-the-syntax'),
            pytest.param(
                '````text\n$`x`$\n````\n\nand $`y`$ after',
                '````text\n$`x`$\n````\n\nand $y$ after',
                id='a-fence-opened-with-more-than-three-backticks',
            ),
        ],
    )
    def test_the_extension_rewrites_math_and_nothing_that_only_quotes_it(self, source: str, expected: str) -> None:
        """Inline math becomes `$…$`; a fence and a code span are left exactly as they are."""
        pytest.importorskip('markdown', reason='the docs group; the default environment skips it')
        from tools.mdx_github_math import rewrite

        assert rewrite(source) == expected


class TestEveryDocstringLink:
    def test_every_docstring_link_lands_on_a_specsolve_object(self):
        """The strict build checks only the docstrings it renders, so this resolves every link the way the site does."""
        griffe = pytest.importorskip('griffe', reason='the docs toolchain reads the docstrings; `pixi run docs-test`')

        def target(scope: Any, name: str) -> str | None:
            if name.startswith('specsolve.'):
                return name
            first, _, rest = name.partition('.')
            while scope is not None:
                try:
                    found = scope.resolve(first)
                except griffe.NameResolutionError:
                    scope = scope.parent
                    continue
                return f'{found}.{rest}' if rest else found
            return None

        package = griffe.load(
            'specsolve',
            search_paths=[REPO / 'src'],
            extensions=griffe.load_extensions('griffe_sphinx'),
            resolve_aliases=False,
        )
        broken, read, stack = [], 0, [package]
        while stack:
            obj = stack.pop()
            if obj.is_alias:
                continue
            stack.extend(obj.members.values())
            for display, written in re.findall(
                r'\[`([^`]+)`\]\[([^\]]*)\]', obj.docstring.value if obj.docstring else ''
            ):
                read += 1
                path = target(obj, written or display)
                try:
                    if path is None or not path.startswith('specsolve.'):
                        raise KeyError(path)
                    package[path.removeprefix('specsolve.')]
                except (KeyError, griffe.AliasResolutionError):
                    broken.append(f'{obj.path}: [`{display}`][{written}] -> {path}')
        assert read > 260, f'the crawl read {read} links, so it no longer reaches the docstrings it is for'
        assert not broken, (
            f'docstring links that land nowhere, or outside specsolve: {sorted(broken)} — link a name as [`name`][] '
            f'where the module imports it, [`name`][dotted.path] where it does not, and write a name from '
            f'another package as plain code'
        )
