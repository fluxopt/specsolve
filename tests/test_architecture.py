"""docs/development/architecture.md, enforced.

Each test encodes one hard rule from the architecture document. Static checks
parse source with ``ast``, so they run on a bare install.
"""

from __future__ import annotations

import ast
import re
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, get_args, get_origin

import pytest

from tests.conftest import condition_nodes, sources_annotations

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator, Mapping

REPO = Path(__file__).parent.parent
PKG = REPO / 'src' / 'specsolve'

#: What no module of the package may import at module level. pandas is absent:
#: the bridges out of a result import it lazily, and the bare-install job fences it.
FORBIDDEN_RUNTIME = {'linopy', 'xarray'}

#: The linopy lane: the same YAML built as a ``linopy.Model``.
ORACLE = REPO / 'tests' / 'linopy_lane'


def _module_level_imports(path: Path) -> set[str]:
    """Top-level (non-lazy, non-TYPE_CHECKING) imported root packages, ``try:`` blocks included."""
    tree = ast.parse(path.read_text())
    found: set[str] = set()
    stmts = list(tree.body)
    while stmts:
        node = stmts.pop()
        if isinstance(node, ast.Import):
            found.update(alias.name.split('.')[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            found.add(node.module.split('.')[0])
        elif isinstance(node, ast.Try):
            stmts.extend([*node.body, *node.orelse, *node.finalbody])
            for handler in node.handlers:
                stmts.extend(handler.body)
    return found


def _all_modules() -> list[Path]:
    return [p for p in PKG.rglob('*.py') if '__pycache__' not in p.parts]


def _imported(
    tree: ast.AST,
    *,
    nodes: Callable[[ast.AST], Iterator[ast.AST]] = ast.walk,
    relative: bool = False,
) -> list[str]:
    """Every imported name in *tree*, as written.

    ``import a.b`` yields ``a.b``; ``from a.b import c`` yields ``a.b``, and
    ``from specsolve import _x`` yields ``specsolve._x``, the module it binds. With
    ``relative=True`` a relative import keeps its dots (``from ..x import y``
    yields ``..x``); otherwise a module-less relative import is dropped.
    *nodes* picks the walk — ``ast.walk`` sees everything,
    :func:`_runtime_nodes` prunes ``TYPE_CHECKING`` bodies.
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


#: The relational lane, fenced as one by hard rule 2: the engine, the sinks, and the modules both read.
LANE = frozenset({'_answer', '_clock', '_collect', '_attached', '_engine', '_names', '_parquet', '_sinks'})


def _lane_modules() -> list[Path]:
    return [p for p in _all_modules() if p.relative_to(PKG).parts[0].removesuffix('.py') in LANE]


def _runtime_nodes(tree: ast.AST) -> Iterator[ast.AST]:
    """Every node the interpreter can reach — ``if TYPE_CHECKING:`` bodies pruned, their ``else`` kept."""
    stack: list[ast.AST] = [tree]
    while stack:
        node = stack.pop()
        yield node
        if isinstance(node, ast.If) and _is_type_checking(node.test):
            stack.extend(node.orelse)
            continue
        stack.extend(ast.iter_child_nodes(node))


def _is_type_checking(test: ast.expr) -> bool:
    """``TYPE_CHECKING`` or ``typing.TYPE_CHECKING``, however it was spelled."""
    if isinstance(test, ast.Name):
        return test.id == 'TYPE_CHECKING'
    return isinstance(test, ast.Attribute) and test.attr == 'TYPE_CHECKING'


#: Modules that may reach linopy or xarray *lazily*, with the reason.
LAZY_ORACLE_ALLOWED: dict[str, str] = {}


#: Package modules the engine may import: dependency-free leaves that carry no
#: YAML, schema or AST knowledge.
ENGINE_MAY_IMPORT = {'specsolve.errors', 'specsolve._messages', 'mathspec.program'}


#: Where python this repository owns lives.
SOURCE_DIRS = ('src', 'tests', 'tools', 'bench', 'examples')


def _repository_modules() -> list[Path]:
    return [p for d in SOURCE_DIRS for p in (REPO / d).rglob('*.py') if '__pycache__' not in p.parts]


#: Directory prefixes a workflow can name that are files in this repository.
REPO_PREFIXES = ('examples/', 'tests/', 'src/', 'docs/', 'tools/', 'bench/')


#: A trigger a fork can fire, choosing the code the steps check out and run.
FORK_REACHABLE = ('pull_request', 'pull_request_target')

#: How a job asks for a machine somebody owns: the label itself, or the
#: variable that resolves to one.
OWN_MACHINE = ('self-hosted', 'BENCH_RUNNER')


class TestWhatMayImportWhat:
    """The fences between the lanes, the engine, the sinks and the language."""

    def test_the_lane_fences_see_running_code_and_only_running_code(self):
        """The pruner keeps what the interpreter reaches and drops only what it never runs."""
        erased, executed, otherwise = (
            'if TYPE_CHECKING:\n    import xarray\n',
            'def f():\n    import xarray\n',
            'if TYPE_CHECKING:\n    import xarray\nelse:\n    import linopy\n',
        )

        def imported(source: str) -> set[str]:
            return {
                alias.name
                for node in _runtime_nodes(ast.parse(source))
                if isinstance(node, ast.Import)
                for alias in node.names
            }

        assert imported(erased) == set(), 'an annotation-only import is not a dependency'
        assert imported(executed) == {'xarray'}, 'a lazy import inside a function still runs'
        assert imported(otherwise) == {'linopy'}, 'the else branch of a TYPE_CHECKING guard does run'

    def test_runtime_lane_never_imports_linopy_or_xarray(self):
        """Hard rule 3: linopy belongs to the linopy lane only — never a runtime import."""
        offenders = {}
        for path in _all_modules():
            bad = _module_level_imports(path) & FORBIDDEN_RUNTIME
            if bad:
                offenders[str(path.relative_to(PKG))] = sorted(bad)
        assert not offenders, (
            f'runtime modules import linopy-lane packages at module level: {offenders} '
            f'— linopy belongs to the linopy lane, and xarray is reached lazily'
        )

    def test_lazy_oracle_imports_stay_on_the_allowlist(self):
        """Hard rule 3, the half a module-level check cannot see: a lazy import is declared."""
        offenders = {}
        for path in _all_modules():
            if path.name in LAZY_ORACLE_ALLOWED:
                continue
            tree = ast.parse(path.read_text())
            bad = set()
            for node in _runtime_nodes(tree):
                if isinstance(node, ast.Import):
                    bad |= {a.name for a in node.names if a.name.split('.')[0] in FORBIDDEN_RUNTIME}
                elif (
                    isinstance(node, ast.ImportFrom) and node.module and node.module.split('.')[0] in FORBIDDEN_RUNTIME
                ):
                    bad.add(node.module)
            if bad:
                offenders[str(path.relative_to(PKG))] = sorted(bad)
        assert not offenders, (
            f'modules of the package reach the linopy lane lazily: {offenders} — '
            f'move the code to tests/linopy_lane, or add it to LAZY_ORACLE_ALLOWED with a reason'
        )

    def test_engine_is_isolated(self):
        """Hard rule 2: the engine knows nothing about linopy, xarray or YAML."""
        offenders = {}
        for path in _lane_modules():
            bad = [
                n
                for n in _imported(ast.parse(path.read_text()), nodes=_runtime_nodes)
                if n.split('.')[0] in FORBIDDEN_RUNTIME | {'yaml'}
                or (
                    n.split('.')[0] == 'specsolve'
                    and n not in ENGINE_MAY_IMPORT
                    and n.partition('.')[2].split('.')[0] not in LANE
                )
            ]
            if bad:
                offenders[str(path.relative_to(PKG))] = sorted(set(bad))
        assert not offenders, f'the lane reaches outside LANE: {offenders}'

    def test_no_contract_module_names_an_engine(self):
        """The lane's own split: the sinks and the modules both read are the contract, ``_engine/`` implements it."""
        offenders = {}
        for path in _lane_modules():
            rel = path.relative_to(PKG).as_posix()
            if rel.startswith('_engine/'):
                continue
            named = _imported(ast.parse(path.read_text()), relative=True)
            engine = sorted({m for m in named if '_engine' in m.split('.')})
            if engine:
                offenders[rel] = engine
        assert not offenders, (
            f'a contract module names an implementation: {offenders}. Either the fact belongs '
            f'under _engine/, or what crosses from the contract to the engine should be a type the contract already owns'
        )

    def test_the_language_is_imported_as_one_package(self):
        """Hard rule 1: this repository depends on the ``__all__`` mathspec pins."""
        import mathspec

        exported = set(mathspec.__all__)

        offenders = {}
        for path in _repository_modules():
            inside = []
            for node in ast.walk(ast.parse(path.read_text())):
                if isinstance(node, ast.ImportFrom) and (node.module or '').startswith('mathspec.'):
                    reached = [f'{node.module}.{alias.name}' for alias in node.names]
                elif isinstance(node, ast.Import):
                    reached = [alias.name for alias in node.names if alias.name.startswith('mathspec.')]
                else:
                    continue
                inside += [name for name in reached if name.split('.')[1] not in exported]
            if inside:
                offenders[str(path.relative_to(REPO))] = sorted(inside)
        assert not offenders, (
            f'modules reach past the public API of the language package: {offenders} — import the name from '
            f'`mathspec` itself, or from a submodule its `__all__` exports'
        )

    def test_no_sink_reaches_a_sibling(self):
        """The fence that keeps an optional dependency optional."""
        offenders = {}
        for family, members in _families().items():
            shareable = {
                f'specsolve._sinks.{name}' for name in ('tables', 'capabilities', *FAMILY_SHARED.get(family, ()))
            }
            for member in sorted(members | set(FAMILY_SHARED.get(family, ()))):
                reached = {
                    name
                    for name in _imported(ast.parse((SINKS / f'{member}.py').read_text()))
                    if name.startswith('specsolve._sinks') and name not in shareable
                }
                if reached:
                    offenders[member] = sorted(reached)
        assert not offenders, (
            f"sink modules reaching a sibling: {offenders} — a sink reads tables.py, capabilities.py, its family's shared "
            f'module and its own dependency; anything else shared belongs on one of those two'
        )

    def test_lazy_intra_package_imports_are_all_declared(self):
        """Hard rule 0: an undeclared in-function import is an unnoticed cycle or a leftover."""
        found = {}
        for path in _all_modules():
            tree = ast.parse(path.read_text())
            module_level = set()
            stack = list(tree.body)
            while stack:
                node = stack.pop()
                module_level.add(id(node))
                if isinstance(node, ast.Try):
                    stack += [*node.body, *node.orelse, *node.finalbody]
                    stack += [b for h in node.handlers for b in h.body]
                elif isinstance(node, ast.If):
                    stack += [*node.body, *node.orelse]
            for node in ast.walk(tree):
                if (
                    isinstance(node, ast.ImportFrom)
                    and node.module
                    and node.module.startswith('specsolve')
                    and id(node) not in module_level
                ):
                    found[(str(path.relative_to(PKG)), node.module)] = node.lineno

        undeclared = {k: v for k, v in found.items() if k not in DELIBERATE_LAZY_IMPORTS}
        assert not undeclared, (
            f'undeclared in-function imports {undeclared} — hoist them to module level, '
            f'or add them to DELIBERATE_LAZY_IMPORTS with the cycle they break'
        )
        stale = set(DELIBERATE_LAZY_IMPORTS) - set(found)
        assert not stale, f'DELIBERATE_LAZY_IMPORTS lists imports that no longer exist: {stale}'


#: What a caller calls, by role (hard rule 5). Everything ``specsolve`` binds.
PUBLIC_API = {
    'run it': {'build', 'check', 'evaluate', 'solve', 'write'},
    'run it many times': {'solve_over', 'build_slice', 'EachLabel', 'EachWindow'},
    'see what it reads': {'tidy'},
    'read it back': {'read_archive', 'read_inputs', 'scan_archive'},
}

#: The two public submodules, and every name each one binds.
PUBLIC_MODULES = {
    'types': {
        'ArchivedInputs',
        'ConstraintRow',
        'Diagnostics',
        'InfeasibleSubsystem',
        'Metrics',
        'Model',
        'Output',
        'Provenance',
        'Record',
        'Result',
        'SolverSettings',
        'Start',
        'Sweep',
    },
    'errors': {
        'SpecsolveError',
        'LanguageError',
        'DataError',
        'DimensionError',
        'LayoutError',
        'SchemaError',
        'NoSolutionError',
        'SpecsolveWarning',
    },
}


def _api_problems(module: Any, declared: set[str]) -> list[str]:
    """How *module*'s ``__all__`` and its public attributes depart from *declared*."""
    import inspect

    name = module.__name__
    problems = []
    unresolved = sorted(n for n in module.__all__ if not hasattr(module, n))
    if unresolved:
        problems.append(f'{name}.__all__ names what the module does not bind: {unresolved}')
    if set(module.__all__) != declared:
        problems.append(
            f'{name}.__all__ and the declared table disagree: only in __all__ '
            f'{sorted(set(module.__all__) - declared)}, only in the table {sorted(declared - set(module.__all__))}'
        )
    leaked = sorted(
        n
        for n in dir(module)
        if not n.startswith('_') and n not in declared and not inspect.ismodule(getattr(module, n))
    )
    if leaked:
        problems.append(f'{name} binds public names outside __all__: {leaked}')
    return problems


SINKS = PKG / '_sinks'

#: The module a sink family shares beside its members: the solver lifecycle. Both writers are one module.
FAMILY_SHARED = {'solvers': ('solver',)}


def _families() -> dict[str, set[str]]:
    """Each family's members by module name, read off its registry."""
    from specsolve._sinks import SOLVERS, WRITERS

    return {
        'solvers': {held.__module__.rsplit('.', 1)[-1] for held in SOLVERS.values()},
        'writers': {found.write.__module__.rsplit('.', 1)[-1] for found in WRITERS.values()},
    }


def type_alias_value(path: Path, name: str) -> str:
    """What follows the ``=`` of ``type <name> = ...`` in *path*, as source text."""
    module = ast.parse(path.read_text())
    for node in module.body:
        if isinstance(node, ast.TypeAlias) and node.name.id == name:
            return ast.unparse(node.value)
    raise AssertionError(f'{path} declares no `type {name} = ...`')


class TestTheWorkflows:
    def test_no_fork_can_reach_a_runner_we_own(self):
        """A public repository plus a self-hosted runner is arbitrary code execution."""
        guilty = []
        for workflow in sorted((REPO / '.github' / 'workflows').glob('*.y*ml')):
            text = workflow.read_text()
            if not any(marker in text for marker in OWN_MACHINE):
                continue
            triggers = re.search(r'^on:(.*?)^[a-z]', text, re.DOTALL | re.MULTILINE)
            fired_by = [
                trigger
                for trigger in FORK_REACHABLE
                if triggers and re.search(rf'^\s+{trigger}\s*:', triggers.group(1), re.MULTILINE)
            ]
            if fired_by:
                guilty.append(f'{workflow.name}: {fired_by}')
        assert not guilty, (
            f'{guilty} run on a machine we own and can be fired from a fork — a contributor '
            f'chooses the code, so this is a shell on that machine. Keep these workflows to '
            f'workflow_dispatch and schedule.'
        )

    @pytest.mark.parametrize('workflow', sorted((REPO / '.github' / 'workflows').glob('*.y*ml')), ids=lambda w: w.name)
    def test_every_workflow_parses(self, workflow: Path) -> None:
        """GitHub reads a workflow it cannot parse as one with no triggers."""
        import yaml

        try:
            yaml.safe_load(workflow.read_text())
        except yaml.YAMLError as error:
            pytest.fail(f'GitHub cannot read {workflow.name}, so none of its triggers fire:\n{error}')

    def test_every_repository_path_a_workflow_names_exists(self):
        """A workflow step reads files by path, and a move makes it read nothing."""
        missing = []
        for workflow in sorted((REPO / '.github' / 'workflows').glob('*.y*ml')):
            for token in workflow.read_text().split():
                token = token.strip('\'"`,')
                if not token.startswith(REPO_PREFIXES):
                    continue
                hits = list(REPO.glob(token)) if any(c in token for c in '*?[') else [REPO / token]
                if not any(path.exists() for path in hits):
                    missing.append(f'{workflow.name}: {token}')
        assert not missing, (
            f'a workflow names paths that do not exist: {missing} — a step reading them '
            f'reads nothing, and no test outside CI would notice'
        )


class TestThePublicApi:
    """What the package exports, and the one type each argument has wherever it is taken."""

    def test_the_public_api_is_exactly_what_is_declared(self):
        """Hard rule 5, in names: the public API is narrow, and stays narrow."""
        import specsolve

        problems = _api_problems(specsolve, {name for names in PUBLIC_API.values() for name in names})
        for module, names in PUBLIC_MODULES.items():
            problems += _api_problems(getattr(specsolve, module), names)
        assert not problems, (
            f'{problems} — declare a name in PUBLIC_API or PUBLIC_MODULES, with the role it plays, and in '
            f'docs/development/architecture.md; or import it privately. A public API that grows by accident is not narrow.'
        )

    @pytest.mark.parametrize(
        ('module', 'belongs'),
        [
            pytest.param(
                'types',
                lambda held: (
                    get_origin(held) is Literal
                    or (isinstance(held, type) and not issubclass(held, BaseException | Warning))
                ),
                id='types-holds-only-classes-that-are-not-errors-and-vocabularies',
            ),
            pytest.param(
                'errors',
                lambda held: isinstance(held, type) and issubclass(held, Exception | Warning),
                id='errors-holds-only-errors-and-warnings',
            ),
        ],
    )
    def test_each_public_module_holds_one_kind_of_name(self, module, belongs):
        """``specsolve.types`` holds what a call returns and the vocabulary it takes, and ``specsolve.errors`` what it raises."""
        import specsolve

        held = getattr(specsolve, module)
        wrong = sorted(name for name in held.__all__ if not belongs(getattr(held, name)))
        assert not wrong, f'specsolve.{module} exports {wrong}, which do not belong to it'

    def test_only_the_public_modules_have_names_without_a_leading_underscore(self):
        """A module named without an underscore reads as public, so a new one is the same decision as a name in `__all__`."""
        import pkgutil

        import specsolve

        named = {info.name for info in pkgutil.iter_modules(specsolve.__path__) if not info.name.startswith('_')}
        assert named == set(PUBLIC_MODULES), (
            f'only in the package: {sorted(named - set(PUBLIC_MODULES))}; '
            f'only in PUBLIC_MODULES: {sorted(set(PUBLIC_MODULES) - named)}'
        )

    def test_only_the_axes_are_classes_at_the_top_level(self):
        """A caller builds an axis and passes it in. Every other class is a type, and lives in ``specsolve.types``."""
        import specsolve

        classes = sorted(n for n in specsolve.__all__ if isinstance(getattr(specsolve, n), type))
        assert classes == ['EachLabel', 'EachWindow'], f'classes at the top level: {classes}, not only the two axes'

    def test_the_spec_argument_is_what_the_language_takes_minus_the_compiled_form(self):
        """Every verb here opens a spec the way ``to_spec`` does, and a compiled ``Program`` is not one of them."""
        import inspect

        from mathspec import to_spec

        def members(annotation: str) -> set[str]:
            return {part.strip() for part in annotation.split('|')}

        upstream = members(str(inspect.signature(to_spec).parameters['spec'].annotation))
        ours = members(type_alias_value(PKG / '_inputs.py', 'SpecLike'))
        assert upstream == ours and 'Program' not in ours, (
            f'the language takes {sorted(upstream)} and specsolve._inputs.SpecLike takes {sorted(ours)} — '
            f'every shape the language reads a spec from, and not the compiled Program'
        )

    def test_the_sources_argument_is_one_type_at_every_door(self):
        """Every verb that takes data annotates it ``Mapping[str, Source]``."""
        import specsolve
        from specsolve._sweep.solve_over import build_slice, solve_over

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
            f'every function that takes sources takes them as Mapping[str, Source], and these do not: {sources_annotations(functions)}'
        )


def _gen_bus_joins(program: Any) -> tuple[Any, Any]:
    """One mapping joined both ways: a sum by ``g[bus]``, and a lookup ``at(x, by=g[bus])``."""
    g = program.DimensionTable((('g', 'g'), ('bus', 'bus')), ('g',))
    return (
        program.JoinColumns('g', g, joined=('g',), grouped=('bus',)),
        program.JoinColumns('g', g, joined=('bus',), grouped=('g',)),
    )


def _keywords_read(fn: ast.FunctionDef, helpers: Mapping[str, ast.FunctionDef]) -> set[str]:
    """Every literal key *fn* takes off a ``.kwargs`` mapping, one level of helpers included."""
    found: set[str] = set()
    called: set[str] = set()
    for node in ast.walk(fn):
        if isinstance(node, ast.Subscript) and _is_kwargs(node.value) and isinstance(node.slice, ast.Constant):
            found.add(node.slice.value)
        elif isinstance(node, ast.Compare) and isinstance(node.left, ast.Constant):
            found |= {node.left.value for c in node.comparators if _is_kwargs(c)}
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Attribute) and node.func.attr == 'get' and _is_kwargs(node.func.value):
                found |= {a.value for a in node.args[:1] if isinstance(a, ast.Constant)}
            elif isinstance(node.func, ast.Name) and node.func.id in helpers:
                called.add(node.func.id)
    for name in called:
        found |= _keywords_read(helpers[name], {})
    return found


def _is_kwargs(node: ast.expr) -> bool:
    return isinstance(node, ast.Attribute) and node.attr == 'kwargs'


class TestTheSinksAndTheSharedFunctions:
    """Each sink declares itself in one vocabulary, and each kind of work goes through one function."""

    def test_each_sink_is_its_module_and_its_registry_key(self):
        """One shape per family, checked off the registry."""

        from specsolve._sinks import SOLVERS, WRITERS, Solver

        families = _families()
        shared = {'__init__', 'tables', 'capabilities', *(name for names in FAMILY_SHARED.values() for name in names)}
        held = families['solvers'] | families['writers']
        on_disk = {path.stem for path in SINKS.glob('*.py')} - shared
        assert held == on_disk, f'sink modules and registry keys disagree: {sorted(held ^ on_disk)}'
        assert not families['solvers'] & families['writers'], 'a module serves both families'

        assert set(SOLVERS) == families['solvers'], 'a solver is keyed by the name of its module'
        for name in sorted(SOLVERS):
            found = SOLVERS[name]
            assert issubclass(found, Solver), f'SOLVERS[{name!r}] is not a Solver'
            assert found.requires and all(isinstance(package, str) for package in found.requires), (
                f'{name} does not name the packages it needs, so is_available() cannot answer for it'
            )
            assert isinstance(found.is_available(), bool), (
                f'{name}.is_available() must answer without importing the solver or raising'
            )
            assert found.unavailable_message, f'{name} does not say what to do when is_available() is False'

        assert all(s.startswith('.') for s in WRITERS), 'writers are keyed by file suffix'

    def test_every_sink_declares_what_it_can_ingest(self):
        """Both families answer the capability axis, in one vocabulary."""

        from specsolve._sinks import SOLVERS, WRITERS
        from specsolve._sinks.capabilities import CAPABILITIES, Capabilities

        described = {f'solver {name}': held.capabilities for name, held in SOLVERS.items()}
        described |= {f'writer {suffix}': found.capabilities for suffix, found in WRITERS.items()}
        for sink, capabilities in described.items():
            assert isinstance(capabilities, Capabilities), f'{sink} declares no capabilities'
            strangers = sorted(set(capabilities.supports) - set(CAPABILITIES))
            assert not strangers, f'{sink} names capabilities the vocabulary has not got: {strangers}'
            for combination in capabilities.excludes:
                unsupported = sorted(combination - capabilities.supports)
                assert not unsupported, (
                    f'{sink} excludes the combination {sorted(combination)} while lacking {unsupported} '
                    f'outright — an exclusion is about a *pair* it has both halves of, and a capability '
                    f'it simply does not have is already refused on its own'
                )

    def test_the_door_gives_every_declared_dimension_dtype_a_column(self):
        """``_sources._DECLARED`` spells the dtype set the language validates."""
        from mathspec.program import DimensionDtype

        from specsolve._sources import _DECLARED

        assert set(_DECLARED) == set(get_args(DimensionDtype)), (
            'the two homes of the dimension dtype vocabulary disagree'
        )

    def test_the_door_holds_labels_of_every_declared_dimension_dtype(self):
        """``_sources._HOLDS`` has a test for each dtype a dimension declares, and none for another."""
        from mathspec.program import DimensionDtype

        from specsolve._sources import _HOLDS

        assert set(_HOLDS) == set(get_args(DimensionDtype)), 'the label table and the language disagree'

    def test_the_door_accepts_the_declared_parameter_dtype_vocabulary(self):
        """Every declared dtype has a key in the column table, and ``int`` for ``float`` is the only widening."""
        from mathspec.program import ParameterDtype

        from specsolve._sources import _COLUMNS, ACCEPTED_VALUE_TYPES

        declared = set(get_args(ParameterDtype))
        assert set(_COLUMNS) == declared, 'the column table and the language disagree'
        assert set(ACCEPTED_VALUE_TYPES) == declared, 'the accepted table and the language disagree'

        widened = {name: set(types) - set(_COLUMNS[name]) for name, types in ACCEPTED_VALUE_TYPES.items()}
        assert widened == {'float': set(_COLUMNS['int']), 'int': set(), 'bool': set(), 'str': set()}, (
            'int-for-float is the only widening'
        )

    def test_both_lanes_lower_a_spec_through_one_function(self):
        """Neither lane accepts a file the other refuses, which is what ``as_program`` is for."""
        import ast

        reading = {
            path.relative_to(PKG).as_posix()
            for path in PKG.rglob('*.py')
            for node in ast.walk(ast.parse(path.read_text()))
            if isinstance(node, ast.Attribute) and node.attr == 'program' and isinstance(node.value, ast.Call)
        }
        assert reading == {'_inputs.py'}, (
            f'a program is read off a freshly opened model in {sorted(reading)}; every lane compiles through '
            f'_inputs.as_program, which is what refuses a spec this package cannot build or write down'
        )

    def test_every_parquet_file_goes_through_one_module(self):
        """``_parquet.py`` reads and writes through pyarrow where polars has no parquet, as in the browser."""
        calls = {
            f'{path.relative_to(PKG).as_posix()}:{node.lineno}'
            for path in _all_modules()
            if path != PKG / '_parquet.py'
            for node in ast.walk(ast.parse(path.read_text()))
            if isinstance(node, ast.Attribute)
            and node.attr in {'read_parquet', 'scan_parquet', 'read_parquet_schema', 'write_parquet', 'sink_parquet'}
        }
        assert not calls, (
            f'{sorted(calls)} read or write parquet directly; go through _parquet, or the browser, '
            f'whose polars has no parquet, fails there'
        )

    def test_every_table_is_collected_through_one_function(self):
        """``_collect.py`` picks the engine and keeps every join in the order it was written."""
        calls = {
            f'{path.relative_to(PKG).as_posix()}:{node.lineno}'
            for path in _all_modules()
            if path != PKG / '_collect.py'
            for node in ast.walk(ast.parse(path.read_text()))
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr in {'collect', 'collect_all'}
        }
        assert not calls, (
            f'{sorted(calls)} collect a table directly; pipe it through _collect.collected, '
            f'or polars picks the engine and reorders the joins'
        )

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


def _drawn_steps(diagram: str) -> dict[str, set[str]]:
    """Each band of *diagram* by the phase its title begins with, and the steps its boxes name in bold.

    A band inside a band is part of the outer one.
    """
    bands: dict[str, set[str]] = {}
    open_bands: list[str] = []
    for line in map(str.strip, diagram.splitlines()):
        if line.startswith('subgraph '):
            title = re.search(r'\["([^"]*)"\]', line)
            assert title, f'a band without a quoted title: {line}'
            open_bands.append(title.group(1).split(' · ')[0])
            bands.setdefault(open_bands[0], set())
        elif line == 'end':
            open_bands.pop()
        elif open_bands:
            bands[open_bands[0]].update(re.findall(r'<b>(\w+)</b>', line))
    return bands


def _lapped_steps() -> dict[str, set[str]]:
    """Each phase's steps, read off every ``lap(phase, step, …)`` in the package and every entry a build times."""
    from specsolve._answer.records import PHASES

    steps: dict[str, set[str]] = {phase: set() for phase in PHASES}
    for path in _all_modules():
        for node in ast.walk(ast.parse(path.read_text())):
            if not isinstance(node, ast.Call):
                continue
            called = getattr(node.func, 'attr', getattr(node.func, 'id', None))
            words = [
                leaf.value
                for arg in node.args[:2]
                for leaf in ast.walk(arg)
                if isinstance(leaf, ast.Constant) and isinstance(leaf.value, str)
            ]
            if called == 'lap' and words and words[0] in steps:
                steps[words[0]].update(words[1:])
            elif called == '_timed' and words:
                steps['build'].add(words[0])
    return steps


class TestEveryPlanNode:
    """A node of the program is handled wherever a program is read."""

    def test_every_plan_node_is_handled_by_the_query_builder(self):
        """An operator is not done until every module that walks its union names it."""
        from typing import get_args

        from mathspec import program

        engine_dir = PKG / '_engine'
        every = {node.__name__ for node in get_args(program.Expression)}
        conditions = condition_nodes()
        walkers = [
            (every - conditions, engine_dir / 'queries.py'),
            (every - conditions, ORACLE / 'builder.py'),
            (conditions, engine_dir / 'conditions.py'),
            (conditions, ORACLE / 'where.py'),
        ]
        for nodes, module in walkers:
            source = module.read_text()
            unhandled = sorted(name for name in nodes if f'program.{name}' not in source)
            assert not unhandled, f'program nodes unknown to {module.name}: {unhandled}'

    def test_every_shape_operator_declares_its_fan_in(self):
        """The absence pass asks :func:`fan_in`, so it has to answer for each shape operator (#1142)."""
        from mathspec import program

        from specsolve._engine.terms import fan_in

        x = program.VariableReference('x', dims=('g', 't'))
        on_bus = program.VariableReference('x', dims=('bus', 't'))
        grouping, lookup = _gen_bus_joins(program)
        grouped = program.Join(x, grouping, dims=on_bus.dims)
        declared = {
            label: fan_in(node)
            for label, node in (
                ('Sum', program.Sum(x, (program.Axis('t'),), dims=('g',))),
                ('Sum through a mapping', program.Sum(grouped, grouping.axes, dims=grouped.dims)),
                ('Join as a lookup', program.Join(on_bus, lookup, dims=x.dims)),
                ('Translate', program.Translate(x, 't', 1, wrap=False, dims=x.dims)),
                ('WindowSum', program.WindowSum(x, 't', 3, wrap=False, dims=x.dims)),
            )
        }
        assert declared == {
            'Sum': 'many-to-one',
            'Sum through a mapping': 'many-to-one',
            'Join as a lookup': 'one-to-one',
            'Translate': 'one-to-one',
            'WindowSum': 'one-to-many',
        }, 'a fan-in moved — the absence pass now treats that operator differently, which is a semantic change'

    def test_both_lanes_dispatch_on_every_plan_node(self):
        """Hard rule 3: the same program, dispatched on by both lanes."""
        from typing import get_args

        from mathspec import program

        declared = {node.__name__ for node in get_args(program.Expression)}
        assert declared, 'no program node classes found — the census has nothing to run over'

        def dispatched_on(*paths: Path) -> set[str]:
            """Every ``program.X`` named in an isinstance test, however the tuple is written, or in a case pattern."""
            found: set[str] = set()
            for path in paths:
                for node in ast.walk(ast.parse(path.read_text())):
                    if isinstance(node, ast.MatchClass) and isinstance(node.cls, ast.Attribute):
                        if getattr(node.cls.value, 'id', None) == 'program':
                            found.add(node.cls.attr)
                        continue
                    if not (
                        isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == 'isinstance'
                    ):
                        continue
                    second = node.args[1] if len(node.args) > 1 else None
                    options = second.elts if isinstance(second, ast.Tuple) else [second]
                    found |= {
                        o.attr
                        for o in options
                        if isinstance(o, ast.Attribute) and getattr(o.value, 'id', None) == 'program'
                    }
            return found

        lanes = {
            'relational': dispatched_on(*(PKG / '_engine').glob('*.py')),
            'linopy': dispatched_on(*ORACLE.glob('*.py')),
        }
        for lane, handled in lanes.items():
            assert not declared - handled, (
                f'the {lane} lane dispatches on {sorted(declared - handled)} nowhere — a node kind one '
                f'lane builds and the other falls through on is the dialect split hard rule 3 refuses'
            )


#: Every in-function ``specsolve`` import in the package, with the cycle it breaks.
DELIBERATE_LAZY_IMPORTS: dict[tuple[str, str], str] = {
    ('_engine/conditions.py', 'specsolve._engine.queries'): (
        'the same comparison on the relational lane, and the query builder reads this module for the condition '
        'query and the carrier both of its relation joins join on'
    ),
}


class TestTheArchitecturePage:
    def test_every_module_is_documented_somewhere(self):
        """No module is undocumented, in docs/development/architecture.md or a ``README.md`` in a directory above it."""
        architecture = (REPO / 'docs/development/architecture.md').read_text()
        missing = []
        for path in _all_modules():
            name = path.name
            if name == '__init__.py':
                continue
            readmes = [d / 'README.md' for d in path.parents if PKG in d.parents or d == PKG]
            documented = name in architecture or any(r.exists() and name in r.read_text() for r in readmes)
            if not documented:
                missing.append(str(path.relative_to(PKG)))
        assert not missing, (
            f'undocumented modules: {missing} — add each to docs/development/architecture.md, or to a '
            f'README.md in its own directory if it is one member of a family'
        )

    def test_the_phase_diagram_draws_every_phase_and_the_steps_each_one_laps(self):
        """The diagram is drawn by hand, so a phase or a step added, renamed or moved has to be redrawn."""
        from specsolve._answer.records import PHASES
        from specsolve._clock import Step

        drawn, lapped = _drawn_steps(_phase_diagram()), _lapped_steps()
        assert list(drawn) == list(PHASES), 'one band per phase, in the order `Metrics` holds them'
        assert drawn == lapped, 'each band names in bold exactly the steps the package laps under its phase'
        assert set().union(*lapped.values()) == set(get_args(Step)), 'and every step `Step` names is lapped somewhere'

    def test_the_phase_diagram_names_only_modules_that_exist(self):
        """A module renamed or removed leaves its old name in the diagram, where nothing else would find it."""
        named = set(re.findall(r'\b(\w+\.py)\b', _phase_diagram()))
        existing = {path.name for path in _all_modules()}
        assert named <= existing, f'the diagram names {sorted(named - existing)}, which no module is called'
        assert len(named) > 10, f'the diagram names {len(named)} modules, where it should place most of the lane'
