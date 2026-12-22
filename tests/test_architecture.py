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

from tests.helpers import sources_annotations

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
                id='no-module-outside-the-engines-names-one',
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

    def test_every_lazy_import_inside_the_package_is_declared(self):
        """Hard rule 0: an undeclared in-function import is an unnoticed cycle or a leftover."""
        found = _lazy_imports_undeclared_or_stale()
        assert not found, f'{found} — hoist it to module level, or list it in DELIBERATE_LAZY_IMPORTS with its cycle'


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

    def test_each_sink_is_its_module_and_its_registry_key(self):
        """One shape per family, checked off the registry."""

        from specsolve._sinks import SOLVERS, WRITERS, Solver

        families = _families()
        shared = {'__init__', 'tables', 'capabilities', *FAMILY_SHARED.values()}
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

    def test_the_door_holds_labels_of_every_declared_dimension_dtype(self):
        """``_sources._HOLDS`` has a test for each dtype a dimension declares, and none for another."""
        from mathspec.program import DimensionDtype

        from specsolve._sources import _HOLDS

        assert set(_HOLDS) == set(get_args(DimensionDtype)), 'the label table and the language disagree'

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


def _gen_bus_joins(program: Any) -> tuple[Any, Any]:
    """One mapping joined both ways: a sum by ``g[bus]``, and a lookup ``at(x, by=g[bus])``."""
    g = program.DimensionTable((('g', 'g'), ('bus', 'bus')), ('g',))
    return (
        program.JoinColumns('g', g, joined=('g',), grouped=('bus',)),
        program.JoinColumns('g', g, joined=('bus',), grouped=('g',)),
    )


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

    def test_a_census_of_plan_nodes_that_is_not_empty_is_dispatched_on_somewhere_in_each_lane(self):
        """Hard rule 3: the same program, dispatched on by both lanes."""
        from mathspec import program

        declared = {node.__name__ for union in (program.Expression, program.Condition) for node in get_args(union)}
        assert declared, 'no program node classes found — the census has nothing to run over'

        def dispatched_on(*paths: Path) -> set[str]:
            """Every ``program.X`` named in an isinstance test, however the tuple is written."""
            found: set[str] = set()
            for path in paths:
                for node in ast.walk(ast.parse(path.read_text())):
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
    """Each phase's steps, read off every ``lap(phase, step, …)`` in the package and every entry a build times.

    ``solver`` is no lap's literal: the clock splits it off any lap that called
    a solver's library, which the handoff's and the solve's laps do.
    """
    from specsolve._answer.records import PHASES

    steps: dict[str, set[str]] = {phase: set() for phase in PHASES}
    steps['handoff'].add('solver')
    steps['solve'].add('solver')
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

    def test_the_phase_diagram_draws_every_phase_and_the_steps_each_one_laps(self):
        """The diagram is drawn by hand, so a phase or a step added, renamed or moved has to be redrawn."""
        from specsolve._answer.records import PHASES
        from specsolve._clock import Step

        drawn, lapped = _drawn_steps(_phase_diagram()), _lapped_steps()
        assert list(drawn) == list(PHASES), 'one band per phase, in the order `Metrics` holds them'
        assert drawn == lapped, 'each band names in bold exactly the steps the package laps under its phase'
        assert set().union(*lapped.values()) == set(get_args(Step)), 'and every step `Step` names is lapped somewhere'
