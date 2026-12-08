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
    from collections.abc import Callable, Iterator, Mapping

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
        'walk and the carrier both of its walks join on'
    ),
}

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
    """Hard rule 2: the engine knows nothing about linopy, xarray or YAML."""
    if path not in _lane_modules():
        return []
    found = []
    for name in _imported(_tree(path), nodes=_runtime_nodes):
        root, _, rest = name.partition('.')
        if root in FORBIDDEN_RUNTIME | {'yaml'} or (
            root == 'specsolve' and name not in ENGINE_MAY_IMPORT and rest.split('.')[0] not in LANE
        ):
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

    def test_the_lane_fences_see_running_code_and_only_running_code(self):
        """The pruner keeps what the interpreter reaches and drops only what it never runs."""

        def imported(source: str) -> list[str]:
            return _imported(ast.parse(source), nodes=_runtime_nodes)

        assert imported('if TYPE_CHECKING:\n    import xarray\n') == [], 'an annotation-only import is not a dependency'
        assert imported('def f():\n    import xarray\n') == ['xarray'], 'a lazy import inside a function still runs'
        assert imported('if TYPE_CHECKING:\n    import xarray\nelse:\n    import linopy\n') == ['linopy'], (
            'the else branch of a TYPE_CHECKING guard does run'
        )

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

    def test_the_public_api_is_exactly_what_is_declared_each_name_in_its_place(self):
        """Hard rule 5, in names: the public API is narrow, and stays narrow."""
        import pkgutil

        import specsolve

        for module, declared in [
            (specsolve, {name for names in PUBLIC_API.values() for name in names}),
            *((getattr(specsolve, name), names) for name, names in PUBLIC_MODULES.items()),
        ]:
            fix = 'declare it in PUBLIC_API or PUBLIC_MODULES and on the architecture page, or import it privately'
            assert set(module.__all__) == declared, f'{module.__name__}.__all__ and the declared table disagree; {fix}'
            assert all(hasattr(module, n) for n in declared), f'{module.__name__}.__all__ names what it does not bind'
            leaked = sorted(
                n
                for n in dir(module)
                if not n.startswith('_') and n not in declared and not inspect.ismodule(getattr(module, n))
            )
            assert not leaked, f'{module.__name__} binds public names outside __all__: {leaked}; {fix}'

        def belongs(module: str, held: Any) -> bool:
            if module == 'errors':
                return isinstance(held, type) and issubclass(held, Exception | Warning)
            return get_origin(held) is Literal or (
                isinstance(held, type) and not issubclass(held, BaseException | Warning)
            )

        for module in PUBLIC_MODULES:
            held = getattr(specsolve, module)
            wrong = sorted(name for name in held.__all__ if not belongs(module, getattr(held, name)))
            assert not wrong, f'specsolve.{module} exports {wrong}: types holds results and vocabularies, errors errors'

        named = {info.name for info in pkgutil.iter_modules(specsolve.__path__) if not info.name.startswith('_')}
        assert named == set(PUBLIC_MODULES), 'a module named without an underscore reads as public'
        classes = sorted(n for n in specsolve.__all__ if isinstance(getattr(specsolve, n), type))
        assert classes == ['EachLabel', 'EachWindow'], f'classes at the top level: {classes}, not only the two axes'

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
        from specsolve._sinks.capabilities import ALL_CAPABILITIES, Capabilities

        families = _families()
        on_disk = {path.stem for path in SINKS.glob('*.py')} - {'__init__', 'tables', 'capabilities'}
        assert families['solvers'] | families['writers'] == on_disk - set(FAMILY_SHARED.values()), (
            'sink modules and registry keys disagree'
        )
        assert not families['solvers'] & families['writers'], 'a module serves both families'
        assert set(SOLVERS) == families['solvers'], 'a solver is keyed by the name of its module'
        assert all(s.startswith('.') for s in WRITERS), 'writers are keyed by file suffix'
        for name, found in SOLVERS.items():
            assert issubclass(found, Solver), f'SOLVERS[{name!r}] is not a Solver'
            assert found.requires and all(isinstance(p, str) for p in found.requires), f'{name} names no packages'
            assert isinstance(found.is_available(), bool), f'{name}.is_available() must answer without raising'
            assert found.unavailable_message, f'{name} does not say what to do when is_available() is False'

        described = {f'solver {name}': held.capabilities for name, held in SOLVERS.items()}
        described |= {f'writer {suffix}': found.capabilities for suffix, found in WRITERS.items()}
        for sink, capabilities in described.items():
            assert isinstance(capabilities, Capabilities), f'{sink} declares no capabilities'
            strangers = sorted(set(capabilities.supports) - set(ALL_CAPABILITIES))
            assert not strangers, f'{sink} names capabilities the vocabulary has not got: {strangers}'
            for combination in capabilities.excludes:
                unsupported = sorted(combination - capabilities.supports)
                assert not unsupported, f'{sink} excludes {sorted(combination)} while lacking {unsupported} outright'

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

    def test_both_lanes_name_and_dispatch_on_every_plan_node(self):
        """Hard rule 3: the same program, dispatched on by both lanes."""
        from mathspec import program

        for union, modules in [
            (program.Expression, (PKG / '_engine' / 'queries.py', ORACLE / 'builder.py')),
            (program.Condition, (PKG / '_engine' / 'conditions.py', ORACLE / 'where.py')),
        ]:
            for module in modules:
                unhandled = [c.__name__ for c in get_args(union) if f'program.{c.__name__}' not in module.read_text()]
                assert not unhandled, f'program nodes unknown to {module.name}: {unhandled}'

        declared = {node.__name__ for union in (program.Expression, program.Condition) for node in get_args(union)}
        for lane, paths in [('relational', (PKG / '_engine').glob('*.py')), ('linopy', ORACLE.glob('*.py'))]:
            handled = {
                option.attr
                for path in paths
                for node in ast.walk(_tree(path))
                if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == 'isinstance'
                for second in node.args[1:2]
                for option in (second.elts if isinstance(second, ast.Tuple) else [second])
                if isinstance(option, ast.Attribute) and getattr(option.value, 'id', None) == 'program'
            }
            assert not declared - handled, f'the {lane} lane dispatches on {sorted(declared - handled)} nowhere'

    def test_every_shape_operator_declares_its_fan_in(self):
        """The absence pass asks ``fan_in``, so it has to answer for each shape operator (#1142)."""
        from mathspec import program

        from specsolve._engine.terms import fan_in

        x = program.VariableReference('x', dims=('g', 't'))
        on_bus = program.VariableReference('x', dims=('bus', 't'))
        gen_bus = program.Relation((('g', 'g'), ('bus', 'bus')), ('g',))
        grouping = program.JoinColumns('gen_bus', gen_bus, joined=('g',), grouped=('bus',))
        lookup = program.JoinColumns('gen_bus', gen_bus, joined=('bus',), grouped=('g',))
        grouped = program.Join(x, grouping, dims=on_bus.dims)
        declared = {
            'Sum': fan_in(program.Sum(x, (program.Axis('t'),), dims=('g',))),
            'Sum through a relation': fan_in(program.Sum(grouped, grouping.axes, dims=grouped.dims)),
            'Join as a lookup': fan_in(program.Join(on_bus, lookup, dims=x.dims)),
            'Translate': fan_in(program.Translate(x, 't', 1, wrap=False, dims=x.dims)),
            'WindowSum': fan_in(program.WindowSum(x, 't', 3, wrap=False, dims=x.dims)),
        }
        assert declared == {
            'Sum': 'many-to-one',
            'Sum through a relation': 'many-to-one',
            'Join as a lookup': 'one-to-one',
            'Translate': 'one-to-one',
            'WindowSum': 'one-to-many',
        }, 'a fan-in moved — the absence pass now treats that operator differently, which is a semantic change'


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


def _lapped_steps(phases: Mapping[str, Any]) -> dict[str, set[str]]:
    """Each phase's steps, read off every ``lap(phase, step, …)`` in the package and every entry a build times."""
    steps: dict[str, set[str]] = {phase: set() for phase in phases}
    for path in _all_modules():
        for node in ast.walk(_tree(path)):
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


class TestTheArchitecturePage:
    def test_the_page_documents_every_module_and_draws_every_phase(self):
        """The diagram is drawn by hand, so a phase, a step or a module added, renamed or moved has to be redrawn."""
        from specsolve._answer.records import PHASES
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

        drawn, lapped = _drawn_steps(_phase_diagram()), _lapped_steps(PHASES)
        assert list(drawn) == list(PHASES), 'one band per phase, in the order `Metrics` holds them'
        assert drawn == lapped, 'each band names in bold exactly the steps the package laps under its phase'
        assert set().union(*lapped.values()) == set(get_args(Step)), 'and every step `Step` names is lapped somewhere'

        named = set(re.findall(r'\b(\w+\.py)\b', _phase_diagram()))
        existing = {path.name for path in _all_modules()}
        assert named <= existing, f'the diagram names {sorted(named - existing)}, which no module is called'
        assert len(named) > 10, f'the diagram names {len(named)} modules, where it should place most of the lane'
