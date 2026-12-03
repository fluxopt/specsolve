"""How the suite is laid out, checked rather than reviewed.

A model, a helper or a fixture two test modules share lives in
``tests/models.py`` or ``tests/conftest.py``. Importing it from the test module
that happened to define it first makes that module a library: its tests are
collected again under the importer's name wherever a fixture comes along, and
moving a test means finding who else reads its file.

Every test stands in a class named for the claim it is part of. A test at the
top of its module belongs to none of the groups a reader was given, so the
module's outline no longer says what the module tests.
"""

from __future__ import annotations

import ast
from pathlib import Path

TESTS = Path(__file__).resolve().parent


def _imports_of_test_modules(path: Path) -> list[str]:
    """``path:line — module`` for every import of a ``tests.test_*`` module in *path*, lazy ones included."""
    found = []
    for node in ast.walk(ast.parse(path.read_text())):
        modules = (
            [node.module or '']
            if isinstance(node, ast.ImportFrom)
            else [alias.name for alias in node.names]
            if isinstance(node, ast.Import)
            else []
        )
        found += [
            f'{path.relative_to(TESTS.parent)}:{node.lineno} — {module}'
            for module in modules
            if module.startswith('tests.test_')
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


class TestTheSuiteLayout:
    def test_no_test_module_imports_from_another(self) -> None:
        borrowed = [found for path in sorted(TESTS.rglob('*.py')) for found in _imports_of_test_modules(path)]
        assert not borrowed, (
            'a test module is imported by another, so what they share has no home of its own — move a model to '
            'tests/models.py and a helper or a fixture to tests/conftest.py:\n  ' + '\n  '.join(borrowed)
        )

    def test_every_test_stands_in_a_class(self) -> None:
        loose = [found for path in sorted(TESTS.rglob('test_*.py')) for found in _outside_a_class(path)]
        assert not loose, (
            'a test stands outside every class of its module — move it into the class whose claim it is part of, '
            'or give it one:\n  ' + '\n  '.join(loose)
        )
