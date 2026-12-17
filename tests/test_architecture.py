"""docs/development/architecture.md, enforced.

Each test encodes a hard rule from the architecture document. Static checks
parse source with ``ast``, so they run on a bare install.
"""

from __future__ import annotations

import ast
import functools
import inspect
import re
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, get_args, get_origin

import pytest

from tests.conftest import sources_annotations

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

REPO = Path(__file__).parent.parent
PKG = REPO / 'src' / 'specsolve'
SINKS = PKG / '_sinks'

#: The linopy lane: the same YAML built as a ``linopy.Model``.
ORACLE = REPO / 'tests' / 'linopy_lane'

#: What no module of the package may import, eagerly or lazily.
FORBIDDEN_RUNTIME = {'linopy', 'xarray'}

#: The relational lane, fenced as one by hard rule 2: the engine, the sinks, and the modules both read.
LANE = frozenset({'_answer', '_clock', '_collect', '_attached', '_engine', '_names', '_parquet', '_sinks'})

#: Package modules the engine may import: dependency-free leaves that carry no YAML, schema or AST knowledge.
ENGINE_MAY_IMPORT = {'specsolve.errors', 'specsolve._messages', 'mathspec.program'}

#: Every polars call that reads or writes a parquet file.
_PARQUET = {'read_parquet', 'scan_parquet', 'read_parquet_schema', 'write_parquet', 'sink_parquet'}

#: The one module each sink family shares: the solver lifecycle, the text renderings.
FAMILY_SHARED = {'solvers': 'solver', 'writers': 'text'}

#: Every in-function ``specsolve`` import in the package, with the cycle it breaks.
DELIBERATE_LAZY_IMPORTS: dict[tuple[str, str], str] = {
    ('_engine/conditions.py', 'specsolve._engine.queries'): (
        'the same comparison on the relational lane, and the query builder reads this module for the condition '
        'traversal and the carrier both of its traversals join on'
    ),
}


@functools.cache
def _tree(path: Path) -> ast.Module:
    return ast.parse(path.read_text())


@functools.cache
def _all_modules() -> tuple[Path, ...]:
    return tuple(p for p in PKG.rglob('*.py') if '__pycache__' not in p.parts)


@functools.cache
def _lane_modules() -> tuple[Path, ...]:
    return tuple(p for p in _all_modules() if p.relative_to(PKG).parts[0].removesuffix('.py') in LANE)


def _runtime_nodes(tree: ast.AST) -> Iterator[ast.AST]:
    """Every node the interpreter can reach — ``if TYPE_CHECKING:`` bodies pruned, their ``else`` kept."""
    stack: list[ast.AST] = [tree]
    while stack:
        node = stack.pop()
        yield node
        test = node.test if isinstance(node, ast.If) else None
        if (isinstance(test, ast.Name) and test.id == 'TYPE_CHECKING') or (
            isinstance(test, ast.Attribute) and test.attr == 'TYPE_CHECKING'
        ):
            stack.extend(node.orelse)
            continue
        stack.extend(ast.iter_child_nodes(node))


def _imported(
    tree: ast.AST, *, nodes: Callable[[ast.AST], Iterator[ast.AST]] = ast.walk, relative: bool = False
) -> list[str]:
    """Every imported name in *tree*, as written.

    ``from specsolve import _x`` yields ``specsolve._x``, the module it binds. With ``relative=True`` a relative
    import keeps its dots; otherwise a module-less relative import is dropped.
    """
    names: list[str] = []
    for node in nodes(tree):
        if isinstance(node, ast.Import):
            names += [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom):
            if relative:
                names.append('.' * node.level + (node.module or ''))
            elif node.module == 'specsolve':
                names += [f'specsolve.{a.name}' for a in node.names]
            elif node.module:
                names.append(node.module)
    return names


def _families() -> dict[str, set[str]]:
    """Each sink family's members by module name, read off its registry."""
    from specsolve._sinks import SOLVERS, WRITERS

    return {
        'solvers': {held.__module__.rsplit('.', 1)[-1] for held in SOLVERS.values()},
        'writers': {found.write.__module__.rsplit('.', 1)[-1] for found in WRITERS.values()},
    }


def _reaching_the_linopy_lane(path: Path) -> list[str]:
    """Hard rule 3: linopy and xarray belong to the linopy lane, imported at module level or lazily."""
    if path not in _all_modules():
        return []
    return [n for n in _imported(_tree(path), nodes=_runtime_nodes) if n.split('.')[0] in FORBIDDEN_RUNTIME]


def _leaving_the_lane(path: Path) -> list[str]:
    """Hard rule 2: the engine knows nothing about YAML or the package outside the lane."""
    if path not in _lane_modules():
        return []
    found = []
    for name in _imported(_tree(path), nodes=_runtime_nodes):
        root, _, rest = name.partition('.')
        if root == 'yaml' or (root == 'specsolve' and name not in ENGINE_MAY_IMPORT and rest.split('.')[0] not in LANE):
            found.append(name)
    return found


def _naming_an_engine(path: Path) -> list[str]:
    """The sinks and the modules both read are the contract, and ``_engine/`` implements it."""
    if path not in _lane_modules() or path.relative_to(PKG).as_posix().startswith('_engine/'):
        return []
    return [m for m in _imported(_tree(path), relative=True) if '_engine' in m.split('.')]


def _reaching_a_sibling_sink(path: Path) -> list[str]:
    """The fence that keeps an optional dependency optional."""
    for family, members in _families().items():
        if path.parent == SINKS and path.stem in members | {FAMILY_SHARED[family]}:
            shareable = {f'specsolve._sinks.{name}' for name in ('tables', 'capabilities', FAMILY_SHARED[family])}
            return [n for n in _imported(_tree(path)) if n.startswith('specsolve._sinks') and n not in shareable]
    return []


def _past_the_language_api(path: Path) -> list[str]:
    """Hard rule 1: this repository depends on the ``__all__`` mathspec pins."""
    import mathspec

    reached = []
    for node in ast.walk(_tree(path)):
        if isinstance(node, ast.ImportFrom) and (node.module or '').startswith('mathspec.'):
            reached += [f'{node.module}.{alias.name}' for alias in node.names]
        elif isinstance(node, ast.Import):
            reached += [alias.name for alias in node.names if alias.name.startswith('mathspec.')]
    return [name for name in reached if name.split('.')[1] not in mathspec.__all__]


def _lazy_imports_undeclared_or_stale() -> list[str]:
    """Hard rule 0: an undeclared in-function import is an unnoticed cycle or a leftover."""
    found = set()
    for path in _all_modules():
        tree = _tree(path)
        module_level, stack = set(), list(tree.body)
        while stack:
            node = stack.pop()
            module_level.add(id(node))
            if isinstance(node, ast.Try):
                stack += [*node.body, *node.orelse, *node.finalbody, *(b for h in node.handlers for b in h.body)]
            elif isinstance(node, ast.If):
                stack += [*node.body, *node.orelse]
        found |= {
            (str(path.relative_to(PKG)), node.module)
            for node in ast.walk(tree)
            if isinstance(node, ast.ImportFrom)
            and (node.module or '').startswith('specsolve')
            and id(node) not in module_level
        }
    undeclared = [f'{p} imports {m}, undeclared' for p, m in found - set(DELIBERATE_LAZY_IMPORTS)]
    return undeclared + [f'{p}: {m} is listed and imported nowhere' for p, m in set(DELIBERATE_LAZY_IMPORTS) - found]


class TestWhatMayImportWhat:
    """The fences between the lanes, the engine, the sinks and the language."""

    @pytest.mark.parametrize(
        ('reached', 'fix'),
        [
            pytest.param(
                _reaching_the_linopy_lane, 'move the code to tests/linopy_lane', id='no-module-reaches-linopy'
            ),
            pytest.param(_leaving_the_lane, 'the lane reaches outside LANE', id='the-engine-is-isolated'),
            pytest.param(
                _naming_an_engine,
                'a contract module names an implementation: the fact belongs under _engine/, or what crosses '
                'should be a type the contract already owns',
                id='no-contract-module-names-an-engine',
            ),
            pytest.param(
                _reaching_a_sibling_sink,
                "a sink reads tables.py, its family's shared module and its own dependency; anything else shared "
                'belongs on one of those two',
                id='no-sink-reaches-a-sibling',
            ),
            pytest.param(
                _past_the_language_api,
                'import the name from `mathspec` itself, or from a submodule its `__all__` exports',
                id='the-language-is-imported-as-one-package',
            ),
        ],
    )
    def test_no_module_imports_across_a_fence(self, reached: Callable[[Path], list[str]], fix: str):
        modules = [p for d in ('src', 'tests', 'tools', 'bench', 'examples') for p in (REPO / d).rglob('*.py')]
        found = {str(p.relative_to(REPO)): bad for p in modules if '__pycache__' not in p.parts and (bad := reached(p))}
        assert not found, f'{found} — {fix}'

    def test_every_lazy_import_inside_the_package_is_declared(self):
        """Hard rule 0: an undeclared in-function import is an unnoticed cycle or a leftover."""
        found = _lazy_imports_undeclared_or_stale()
        assert not found, f'{found} — hoist it to module level, or list it in DELIBERATE_LAZY_IMPORTS with its cycle'


class TestThePublicApi:
    """What the package exports, and the one type each argument has wherever it is taken."""

    def test_the_public_api_is_three_modules_that_bind_only_what_they_export(self):
        """Hard rule 5: `specsolve` holds calls, `types` results and vocabularies, `errors` errors; api.md pins each `__all__`."""
        import pkgutil

        import specsolve

        named = {info.name for info in pkgutil.iter_modules(specsolve.__path__) if not info.name.startswith('_')}
        assert named == {'types', 'errors'}, 'a module named without an underscore reads as public'
        for module in (specsolve, specsolve.types, specsolve.errors):
            leaked = sorted(
                n
                for n in dir(module)
                if not n.startswith('_') and n not in module.__all__ and not inspect.ismodule(getattr(module, n))
            )
            assert not leaked, f'{module.__name__} binds public names outside __all__: {leaked}'
        classes = sorted(n for n in specsolve.__all__ if isinstance(getattr(specsolve, n), type))
        assert classes == ['EachLabel', 'EachWindow'], f'classes at the top level: {classes}, not only the two axes'

        def kind(held: Any) -> str:
            if isinstance(held, type) and issubclass(held, Exception | Warning):
                return 'errors'
            return 'types' if get_origin(held) is Literal or isinstance(held, type) else 'neither'

        wrong = [
            n
            for m in ('types', 'errors')
            for n in getattr(specsolve, m).__all__
            if kind(getattr(specsolve, m).__dict__[n]) != m
        ]
        assert not wrong, f'{wrong} are in the wrong module: types holds results and vocabularies, errors errors'

    def test_the_spec_and_sources_arguments_are_one_type_at_every_door(self):
        """A spec is what ``to_spec`` takes minus a compiled ``Program``, and sources are ``Mapping[str, Source]``."""
        from mathspec import to_spec

        import specsolve
        from specsolve._sweep.solve_over import build_slice, solve_over

        alias = next(
            node.value
            for node in _tree(PKG / '_inputs.py').body
            if isinstance(node, ast.TypeAlias) and node.name.id == 'SpecLike'
        )
        ours = {part.strip() for part in ast.unparse(alias).split('|')}
        upstream = {part.strip() for part in str(inspect.signature(to_spec).parameters['spec'].annotation).split('|')}
        assert upstream == ours and 'Program' not in ours, (
            f'the language takes {sorted(upstream)} and specsolve._inputs.SpecLike takes {sorted(ours)}'
        )
        functions = {
            'build': specsolve.build,
            'solve': specsolve.solve,
            'write': specsolve.write,
            'ArchivedInputs': specsolve.types.ArchivedInputs.__init__,
            'Model': specsolve.types.Model.__init__,
            'Model.update': specsolve.types.Model.update,
            'solve_over': solve_over,
            'build_slice': build_slice,
        }
        assert sources_annotations(functions) == {'Mapping[str, Source]'}, (
            f'every function that takes sources takes them as Mapping[str, Source]: {sources_annotations(functions)}'
        )


class TestTheSinksAndTheSharedFunctions:
    """Each sink declares itself in one vocabulary, and each kind of work goes through one function."""

    def test_each_sink_is_its_module_and_its_registry_key_and_declares_what_it_needs(self):
        from specsolve._sinks import SOLVERS, WRITERS, Solver
        from specsolve._sinks.capabilities import CAPABILITIES, Capabilities

        families = _families()
        on_disk = {path.stem for path in SINKS.glob('*.py')} - {'__init__', 'tables', 'capabilities'}
        assert families['solvers'] | families['writers'] == on_disk - set(FAMILY_SHARED.values()), (
            'sink modules and registry keys disagree'
        )
        assert set(SOLVERS) == families['solvers'], 'a solver is keyed by the name of its module'
        assert all(s.startswith('.') for s in WRITERS), 'writers are keyed by file suffix'
        assert all(issubclass(found, Solver) for found in SOLVERS.values()), 'a solver that is not a Solver'
        described = {f'solver {name}': held.capabilities for name, held in SOLVERS.items()}
        described |= {f'writer {suffix}': found.capabilities for suffix, found in WRITERS.items()}
        for sink, capabilities in described.items():
            assert isinstance(capabilities, Capabilities), f'{sink} declares no capabilities'
            strangers = sorted(set(capabilities.supports) - set(CAPABILITIES))
            assert not strangers, f'{sink} names capabilities the vocabulary has not got: {strangers}'

    def test_the_door_takes_the_dtype_vocabulary_the_language_declares(self):
        """Every declared dtype has a column, and ``int`` for ``float`` is the only widening."""
        from mathspec.program import DimensionDtype, ParameterDtype

        from specsolve._sources import _COLUMNS, _DECLARED, ACCEPTED_VALUE_TYPES

        assert set(_DECLARED) == set(get_args(DimensionDtype)), 'the dimension dtype vocabularies disagree'
        declared = set(get_args(ParameterDtype))
        assert set(_COLUMNS) == declared, 'the column table and the language disagree'
        assert set(ACCEPTED_VALUE_TYPES) == declared, 'the accepted table and the language disagree'
        widened = {name: set(types) - set(_COLUMNS[name]) for name, types in ACCEPTED_VALUE_TYPES.items()}
        assert widened == {'float': set(_COLUMNS['int']), 'int': set(), 'bool': set(), 'str': set()}, (
            'int-for-float is the only widening'
        )

    def test_each_kind_of_work_goes_through_one_function(self):
        """A program is read through ``as_program``, parquet through ``_parquet.py``, a collect through ``_collect.py``."""
        program, parquet, collect = set(), set(), set()
        for path in _all_modules():
            rel = path.relative_to(PKG).as_posix()
            for node in ast.walk(_tree(path)):
                if isinstance(node, ast.Attribute) and node.attr == 'program' and isinstance(node.value, ast.Call):
                    program.add(rel)
                if isinstance(node, ast.Attribute) and rel != '_parquet.py' and node.attr in _PARQUET:
                    parquet.add(f'{rel}:{node.lineno}')
                if (
                    isinstance(node, ast.Call)
                    and isinstance(node.func, ast.Attribute)
                    and node.func.attr in {'collect', 'collect_all'}
                    and rel != '_collect.py'
                ):
                    collect.add(f'{rel}:{node.lineno}')
        assert program == {'_inputs.py'}, (
            f'a program is read off a freshly opened model in {sorted(program)}; every lane compiles through '
            f'inputs.as_program, so neither lane accepts a file the other refuses'
        )
        assert not parquet, f'{sorted(parquet)} read or write parquet directly; the browser has no polars parquet'
        assert not collect, f'{sorted(collect)} collect directly; pipe through _collect.collected, or joins reorder'


class TestEveryPlanNode:
    """A node of the program is handled wherever a program is read."""

    def test_both_lanes_dispatch_on_every_plan_node(self):
        """Hard rule 3: the same program, dispatched on by both lanes."""
        from mathspec import program

        for union, modules in [
            (program.Expression, (PKG / '_engine' / 'queries.py', ORACLE / 'builder.py')),
            (program.Condition, (PKG / '_engine' / 'conditions.py', ORACLE / 'where.py')),
        ]:
            for module in modules:
                handled = {
                    option.attr
                    for node in ast.walk(_tree(module))
                    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == 'isinstance'
                    for second in node.args[1:2]
                    for option in (second.elts if isinstance(second, ast.Tuple) else [second])
                    if isinstance(option, ast.Attribute) and getattr(option.value, 'id', None) == 'program'
                }
                missing = sorted({c.__name__ for c in get_args(union)} - handled)
                assert not missing, f'{module.name} dispatches on {missing} nowhere'

    def test_every_column_specsolve_names_is_named_in_one_module(self):
        """A name spelled outside ``_names.InternalColumn`` is one no declared name is refused for, and one two meanings can share (#2374)."""
        spelled = {
            f'{path.relative_to(PKG).as_posix()}:{node.lineno}'
            for path in _all_modules()
            if path != PKG / '_names.py'
            for node in ast.walk(ast.parse(path.read_text()))
            if isinstance(node, ast.Constant)
            and isinstance(node.value, str)
            and node.value.startswith(('__', '#', 'specsolve_'))
        }
        assert not spelled, (
            f'{sorted(spelled)} spell a column name of their own; add a member to _names.InternalColumn, '
            f'under the prefix every declared name is refused'
        )

    def test_no_module_builds_a_name_from_the_reserved_prefix(self):
        """An f-string or a sum on ``RESERVED_PREFIX`` is a column named outside ``_names.InternalColumn``, which the literal check misses (#2376)."""

        def reads_prefix(node: ast.AST) -> bool:
            return any(
                (isinstance(n, ast.Name) and n.id == 'RESERVED_PREFIX')
                or (isinstance(n, ast.Attribute) and n.attr == 'RESERVED_PREFIX')
                for n in ast.walk(node)
            )

        built = {
            f'{path.relative_to(PKG).as_posix()}:{node.lineno}'
            for path in _all_modules()
            if path != PKG / '_names.py'
            for node in ast.walk(ast.parse(path.read_text()))
            if isinstance(node, (ast.JoinedStr, ast.BinOp)) and reads_prefix(node)
        }
        assert not built, f'{sorted(built)} build a name from RESERVED_PREFIX; add a member to _names.InternalColumn'

    def test_every_column_specsolve_names_is_reserved_and_one_per_member_and_parts(self):
        """``InternalColumn.of`` joins its parts with a space, so a member with none keeps a space out of its own name (#2374)."""
        import specsolve._names as names

        spelled = [str(member) for member in names.InternalColumn]
        assert [name for name in spelled if not re.fullmatch(f'{names.RESERVED_PREFIX}[a-z][a-z0-9_]*', name)] == [], (
            'every member is the reserved prefix and lower-case words or numbers joined by underscores'
        )
        answered = {str(member) for member in names.PublicColumn}
        assert answered.isdisjoint(spelled), 'no internal column spells a column a caller sees'
        assert names.InternalColumn.ADDED.of('a', 'b') != names.InternalColumn.ADDED.of('a_b'), 'parts stay apart'


def _phase_diagram() -> str:
    """The diagram of one build and solve, under "The phases" in docs/development/architecture.md."""
    fences = re.findall(r'```mermaid\n(.*?)```', (REPO / 'docs/development/architecture.md').read_text(), re.DOTALL)
    return next(fence for fence in fences if 'subgraph LOAD[' in fence)


class TestTheArchitecturePage:
    def test_the_page_documents_every_module_and_draws_every_step(self):
        """The diagram is drawn by hand, so a step or a module added, renamed or moved has to be redrawn."""
        from specsolve._clock import Step

        architecture = (REPO / 'docs/development/architecture.md').read_text()
        missing = [
            str(path.relative_to(PKG))
            for path in _all_modules()
            if path.name != '__init__.py'
            and path.name not in architecture
            and not any(
                (d / 'README.md').exists() and path.name in (d / 'README.md').read_text()
                for d in path.parents
                if PKG in d.parents or d == PKG
            )
        ]
        assert not missing, f'undocumented modules: {missing} — add each to the page, or to a README.md beside it'

        drawn = set(re.findall(r'<b>(\w+)</b>', _phase_diagram()))
        assert drawn == set(get_args(Step)), 'the diagram names in bold exactly the steps `Step` names'
        named = set(re.findall(r'\b(\w+\.py)\b', _phase_diagram()))
        existing = {path.name for path in _all_modules()}
        assert named <= existing, f'the diagram names {sorted(named - existing)}, which no module is called'
        assert len(named) > 10, f'the diagram names {len(named)} modules, where it should place most of the lane'
