"""How the suite is laid out, checked rather than reviewed.

A model, a helper or a fixture two test modules share lives in
``tests/models.py`` or ``tests/conftest.py``. Importing it from the test module
that happened to define it first makes that module a library: its tests are
collected again under the importer's name wherever a fixture comes along, and
moving a test means finding who else reads its file.

A module holds one group of tests, or it holds classes. A test left beside the
classes of its module belongs to none of the groups a reader was given, so the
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


def test_no_test_module_imports_from_another() -> None:
    borrowed = [found for path in sorted(TESTS.rglob('*.py')) for found in _imports_of_test_modules(path)]
    assert not borrowed, (
        'a test module is imported by another, so what they share has no home of its own — move a model to '
        'tests/models.py and a helper or a fixture to tests/conftest.py:\n  ' + '\n  '.join(borrowed)
    )


def _loose_beside_classes(path: Path) -> list[str]:
    """The top-level tests of *path*, where it also groups tests in classes."""
    body = ast.parse(path.read_text()).body
    grouped = any(isinstance(node, ast.ClassDef) and node.name.startswith('Test') for node in body)
    loose = [node.name for node in body if isinstance(node, ast.FunctionDef) and node.name.startswith('test_')]
    return [f'{path.relative_to(TESTS.parent)} — {name}' for name in loose] if grouped else []


def test_a_module_that_groups_its_tests_leaves_none_loose() -> None:
    loose = [found for path in sorted(TESTS.rglob('test_*.py')) for found in _loose_beside_classes(path)]
    assert not loose, (
        'a test stands outside the classes of its module — move it into the class whose claim it is part of, '
        'or give it one:\n  ' + '\n  '.join(loose)
    )
