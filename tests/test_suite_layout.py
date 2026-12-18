"""Where each test stands in the suite, checked rather than reviewed.

What two test modules share lives in ``tests/models.py`` or ``tests/conftest.py``, never in a test module another
imports. Every test stands in a class named for its claim, under the category of how much it matters. A test that patches a function or reads a private name
of specsolve stands under ``tests/internals/<component>/``; a module outside it calls specsolve as a user does.
"""

from __future__ import annotations

import ast
from pathlib import Path

TESTS = Path(__file__).resolve().parent

#: The registries a test reads off a private module to run on every solver, writer or output.
REGISTRIES = frozenset({'SOLVERS', 'WRITERS', 'OUTPUTS', 'CAPABILITIES'})
#: Modules that hold the repository to account, not a behaviour: the package's structure, the docs, the
#: reference lane, the mutation tool, the words, the assertions and this layout. Reading what they check is their
#: subject, and they take no category.
OF_THE_REPOSITORY = frozenset(
    {
        'test_architecture.py',
        'test_docs_site.py',
        'test_linopy_lane.py',
        'test_mutate.py',
        'test_words.py',
        'test_assertions.py',
        'test_suite_layout.py',
        'test_repository.py',
    }
)
#: The categories a test is filed under, by how much it matters: a promise a user can read, a refusal beyond that,
#: and a corner or a regression. ``pytest -k Contract`` selects the first, and so on.
CATEGORIES = frozenset({'TestContract', 'TestRefusals', 'TestEdgeCases'})
#: The fuzzer's findings, each a strict ``xfail`` of a seed, which keep a home of their own.
UNFILED = OF_THE_REPOSITORY | {'test_fuzz.py'}
PATCHES = frozenset({'setattr', 'setitem', 'delattr', 'delitem'})
OF_A_NAMEDTUPLE = frozenset({'_asdict', '_replace', '_fields', '_make'})


def _imports_of_test_modules(path: Path) -> list[str]:
    """``path:line — module`` for every import of a test module in *path*, lazy ones included."""
    found = []
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.ImportFrom):
            modules = [node.module or '', *(f'{node.module}.{alias.name}' for alias in node.names)]
        elif isinstance(node, ast.Import):
            modules = [alias.name for alias in node.names]
        else:
            continue
        found += [
            f'{path.relative_to(TESTS.parent)}:{node.lineno} — {module}'
            for module in modules
            if module.startswith('tests.') and any(part.startswith('test_') for part in module.split('.'))
        ]
    return found


def _outside_a_class(path: Path) -> list[str]:
    """``path — name`` for every test at the top level of *path*."""
    body = ast.parse(path.read_text()).body
    return [
        f'{path.relative_to(TESTS.parent)} — {node.name}'
        for node in body
        if isinstance(node, ast.FunctionDef) and node.name.startswith('test_')
    ]


def _uncategorised(path: Path) -> list[str]:
    """The name of every test of *path* that stands outside the three categories."""
    body = ast.parse(path.read_text()).body
    return [
        node.name
        for top in body
        if isinstance(top, ast.ClassDef) and top.name not in CATEGORIES
        for node in ast.walk(top)
        if isinstance(node, ast.FunctionDef) and node.name.startswith('test_')
    ]


def _patching_fixtures() -> set[str]:
    """The fixtures of ``conftest.py`` that patch, which a test takes in place of patching itself."""
    tree = ast.parse((TESTS / 'conftest.py').read_text())
    return {
        node.name
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and 'monkeypatch' in {argument.arg for argument in node.args.args}
    }


def _reaches_inside(path: Path, patching: set[str]) -> list[str]:
    """``path:line — what`` for every private name *path* imports or reads, and every function it patches.

    An import under ``TYPE_CHECKING`` annotates and runs nothing, so it is not one.
    """
    tree = ast.parse(path.read_text())
    typed = {id(node) for block in tree.body if isinstance(block, ast.If) for node in ast.walk(block)}
    found = []
    for node in ast.walk(tree):
        what = None
        if isinstance(node, ast.ImportFrom | ast.Import) and id(node) not in typed:
            what = _private_import(node)
        elif isinstance(node, ast.Attribute):
            what = _private_reach(node)
        elif isinstance(node, ast.FunctionDef) and (taken := patching & {argument.arg for argument in node.args.args}):
            what = f'takes {sorted(taken)}, which patches'
        if what:
            found.append(f'{path.relative_to(TESTS.parent)}:{node.lineno} — {what}')
    return found


def _private_import(node: ast.ImportFrom | ast.Import) -> str | None:
    if isinstance(node, ast.Import):
        names = [alias.name for alias in node.names if alias.name.startswith('specsolve._')]
        return f'imports {names}' if names else None
    module = node.module or ''
    if module.split('.')[0] != 'specsolve':
        return None
    hidden = any(part.startswith('_') for part in module.split('.')[1:])
    names = [a.name for a in node.names if (hidden or a.name.startswith('_')) and a.name not in REGISTRIES]
    return f'imports {names} from {module}' if names else None


def _private_reach(node: ast.Attribute) -> str | None:
    held = ast.unparse(node.value)
    if (held == 'monkeypatch' and node.attr in PATCHES) or (held, node.attr) == ('mock.patch', 'object'):
        return f'patches with {held}.{node.attr}'
    private = node.attr.startswith('_') and not node.attr.startswith('__') and node.attr not in OF_A_NAMEDTUPLE
    return f'reads {held}.{node.attr}' if private and held not in ('self', 'cls') else None


class TestTheSuiteLayout:
    def test_each_test_stands_in_a_class_where_its_reach_says_and_imports_no_test_module(self) -> None:
        borrowed = [found for path in sorted(TESTS.rglob('*.py')) for found in _imports_of_test_modules(path)]
        assert not borrowed, (
            'a test module is imported by another, so what they share has no home of its own — move a model to '
            'tests/models.py and a helper or a fixture to tests/conftest.py:\n  ' + '\n  '.join(borrowed)
        )
        loose = [found for path in sorted(TESTS.rglob('test_*.py')) for found in _outside_a_class(path)]
        assert not loose, (
            'a test stands outside every class of its module — move it into the class whose claim it is part of, '
            'or give it one:\n  ' + '\n  '.join(loose)
        )
        unfiled = [
            f'{path.relative_to(TESTS.parent)} — {name}'
            for path in sorted(TESTS.rglob('test_*.py'))
            if path.name not in UNFILED
            for name in _uncategorised(path)
        ]
        assert not unfiled, (
            'a test stands outside TestContract, TestRefusals and TestEdgeCases — nest its class under the one '
            'that says how much it matters:\n  ' + '\n  '.join(unfiled)
        )
        patching = _patching_fixtures()
        outside = [path for path in sorted(TESTS.glob('test_*.py')) if path.name not in OF_THE_REPOSITORY]
        reaching = [found for path in outside for found in _reaches_inside(path, patching)]
        assert not reaching, (
            'a test outside tests/internals/ patches a function or reads a private name of specsolve — move it to '
            'tests/internals/<component>/, or call what a user calls:\n  ' + '\n  '.join(reaching)
        )

    def test_a_test_outside_the_three_categories_is_found(self, tmp_path: Path) -> None:
        """The category check is a probe of its own: it finds a test filed under no category, and only that one."""
        module = tmp_path / 'test_probe.py'
        module.write_text(
            'class TestContract:\n'
            '    class TestAClaim:\n'
            '        def test_filed(self): ...\n'
            'class TestAClaim:\n'
            '    def test_unfiled(self): ...\n'
        )
        assert _uncategorised(module) == ['test_unfiled'], 'only the test outside the three categories is found'
