"""Where each test stands in the suite, checked rather than reviewed.

What two test modules share lives in ``tests/models.py``, a model and its data, or ``tests/helpers.py``, anything
else; never in a test module another imports. A spec is a file of its own under ``tests/specs/``, never text in a
module, and no two files hold one model. A fixture lives in ``tests/conftest.py`` or its module and is taken by
name, never imported, and it sets something up: a fixture that only hands out data is a function. Every test stands in a class named for its claim, under the category of how much it matters. A test that patches a function or reads a private name
of specsolve stands under ``tests/internals/<component>/``; a module outside it calls specsolve as a user does.
"""

from __future__ import annotations

import ast
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import TYPE_CHECKING

import yaml
from mathspec import to_spec
from mathspec.errors import MathSpecError

if TYPE_CHECKING:
    import pytest

TESTS = Path(__file__).resolve().parent
SPECS = TESTS / 'specs'
EXAMPLES = TESTS.parent / 'examples'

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
#: The modules that write a spec in their own text: the fuzzer draws one from a seed.
DRAWS_SPECS = frozenset({'fuzz/generate.py'})
#: The keys that mark a dictionary literal as one that may be a spec; it is one if it loads as a whole model.
SPEC_KEYS = (frozenset({'variables', 'objective'}), frozenset({'dimensions', 'variables'}))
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
            if module == 'tests.conftest'
            or (module.startswith('tests.') and any(part.startswith('test_') for part in module.split('.')))
        ]
    return found


def _fixtures_that_only_hand_out_data(path: Path) -> list[str]:
    """The fixtures of *path* that take no fixture, run once per test, yield nothing and never skip.

    Such a fixture does what a function does, behind a lookup by name a reader has to follow into ``conftest.py``.
    """
    found = []
    for node in ast.walk(ast.parse(path.read_text())):
        if not isinstance(node, ast.FunctionDef):
            continue
        fixture = next((d for d in node.decorator_list if 'fixture' in ast.unparse(d)), None)
        if fixture is None:
            continue
        keywords = {k.arg for k in fixture.keywords} if isinstance(fixture, ast.Call) else set()
        takes = [a.arg for a in node.args.args if a.arg != 'self']
        yields = any(isinstance(n, (ast.Yield, ast.YieldFrom)) for n in ast.walk(node))
        skips = any(isinstance(n, ast.Attribute) and n.attr in {'skip', 'importorskip'} for n in ast.walk(node))
        if not (takes or yields or skips or keywords & {'params', 'scope', 'autouse'}):
            found.append(node.name)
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


def _spec_text(node: ast.AST) -> dict | None:
    """The spec *node* writes, as YAML text or as a dictionary literal, or ``None`` if it writes none."""
    if isinstance(node, ast.Constant) and isinstance(node.value, str) and 'variables' in node.value:
        try:
            held = yaml.safe_load(node.value)
        except yaml.YAMLError:
            return None
        return held if isinstance(held, dict) and isinstance(held.get('variables'), dict) else None
    if isinstance(node, ast.Dict):
        keys = {key.value for key in node.keys if isinstance(key, ast.Constant)}
        return _loaded(node) if any(marks <= keys for marks in SPEC_KEYS) else None
    return None


def _loaded(node: ast.Dict) -> dict | None:
    """The dictionary *node* writes if it loads as a whole model, and ``None`` for a patch, which does not."""
    try:
        held = ast.literal_eval(node)
        to_spec(held)
    except (ValueError, MathSpecError):
        return None
    return held


def _inline_specs() -> list[str]:
    """``path:line`` of each spec a module under ``tests/`` writes in its own text rather than reading a file."""
    return [
        f'{path.relative_to(TESTS.parent)}:{line}'
        for path in sorted(TESTS.rglob('*.py'))
        if path.relative_to(TESTS).as_posix() not in DRAWS_SPECS
        for line in sorted(
            node.lineno for node in ast.walk(ast.parse(path.read_text())) if _spec_text(node) is not None
        )
    ]


def _spec_files_alike() -> list[str]:
    """Each group of spec files under ``tests/specs/`` and ``examples/`` that read to one mapping, one line a group."""
    places = defaultdict(list)
    for path in sorted([*SPECS.glob('*.yaml'), *EXAMPLES.glob('*.yaml')]):
        places[json.dumps(yaml.load(path.read_text(), Loader=yaml.BaseLoader), sort_keys=True)].append(
            path.relative_to(TESTS.parent)
        )
    return [' = '.join(map(str, found)) for found in places.values() if len(found) > 1]


def _spec_files_unread() -> list[str]:
    """Each spec file under ``tests/specs/`` whose name no module under ``tests/`` spells."""
    text = '\n'.join(path.read_text() for path in TESTS.rglob('*.py'))
    return [str(path.relative_to(TESTS.parent)) for path in sorted(SPECS.glob('*.yaml')) if path.stem not in text]


class TestTheSuiteLayout:
    def test_each_test_stands_in_a_class_where_its_reach_says_and_imports_no_test_module(self) -> None:
        borrowed = [found for path in sorted(TESTS.rglob('*.py')) for found in _imports_of_test_modules(path)]
        assert not borrowed, (
            'a test module or conftest.py is imported, so what they share has no home of its own — move a model to '
            'tests/models.py and anything else to tests/helpers.py; a fixture is taken by name:\n  '
            + '\n  '.join(borrowed)
        )
        handing_out = [
            f'{path.relative_to(TESTS.parent)} — {name}'
            for path in sorted(TESTS.rglob('*.py'))
            for name in _fixtures_that_only_hand_out_data(path)
        ]
        assert not handing_out, (
            'a fixture only hands out data — make it a function or a constant in tests/models.py, or in its module '
            'if no other module reads it, and call it where the test read the fixture:\n  ' + '\n  '.join(handing_out)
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

    def test_every_spec_is_a_file_written_once_and_read(self) -> None:
        inline = _inline_specs()
        assert not inline, (
            'a spec is written in a module rather than read from tests/specs/ — move it to a file there, or vary a '
            'file that is already there with named_spec(name, patch):\n  ' + '\n  '.join(inline)
        )
        alike = _spec_files_alike()
        assert not alike, (
            'two spec files hold one model, so one copy can drift from the other — keep one and read it from both '
            'places:\n  ' + '\n  '.join(alike)
        )
        unread = _spec_files_unread()
        assert not unread, 'a spec file no test reads — delete it:\n  ' + '\n  '.join(unread)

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

    def test_a_fixture_that_only_hands_out_data_and_an_import_of_conftest_are_found(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The fixture check finds the one fixture that sets nothing up, and the import check finds ``conftest``."""
        monkeypatch.setattr(sys.modules[__name__], 'TESTS', tmp_path / 'tests')
        module = tmp_path / 'tests' / 'test_probe.py'
        module.parent.mkdir()
        module.write_text(
            'import pytest\n'
            'from tests.conftest import solver_name\n'
            'from tests.models import LP\n'
            '@pytest.fixture\n'
            'def data(): return {}\n'
            '@pytest.fixture\n'
            'def written(tmp_path): return tmp_path\n'
            '@pytest.fixture\n'
            'def opened():\n'
            '    yield 1\n'
            '@pytest.fixture(scope="module")\n'
            'def solved(): return 1\n'
            '@pytest.fixture(params=[1, 2])\n'
            'def each(request): return request.param\n'
            '@pytest.fixture\n'
            'def binary():\n'
            '    pytest.skip("absent")\n'
        )
        assert _fixtures_that_only_hand_out_data(module) == ['data'], 'only the fixture that sets nothing up is found'
        imported = [found.rsplit(' — ', 1)[1] for found in _imports_of_test_modules(module)]
        assert imported == ['tests.conftest'], 'conftest is found, tests.models is not'

    def test_a_spec_written_in_a_module_is_found_and_a_patch_is_not(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The spec check finds a spec as YAML text and as a dictionary, and leaves a patch to a file alone."""
        monkeypatch.setattr(sys.modules[__name__], 'TESTS', tmp_path / 'tests')
        (tmp_path / 'tests').mkdir()
        (tmp_path / 'tests' / 'test_a.py').write_text(
            'from mathspec import to_spec\nfrom tests.helpers import named_spec\n'
            'SPEC = to_spec("""\n'
            'variables:\n'
            '  x: {dims: []}\n'
            'objective: {sense: minimize, expression: x}\n'
            '""")\n'
            "AS_A_DICT = {'variables': {'y': {'dims': []}}, 'objective': {'sense': 'minimize', 'expression': 'y'}}\n"
            "PATCHED = named_spec('over_t', {'variables': {'x': {'bounds': {'upper': 5}}}, 'objective': {'sense': 'maximize'}})\n"
        )
        assert _inline_specs() == ['tests/test_a.py:3', 'tests/test_a.py:8'], (
            'the YAML text and the dictionary are found, the patch is not'
        )
