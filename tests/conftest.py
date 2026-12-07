"""Shared fixtures and schema helpers for specsolve tests.

Everything here is linopy-free and pandas-free at import, so it loads on a bare
install. A module that needs the linopy lane imports ``tests.oracle`` or
``tests.differential``, whose ``importorskip`` skips it. A fixture that hands
out pandas objects imports pandas in its own body. A helper that drives the
build below ``specsolve.build`` imports what it drives in its own body too:
`bench.ab` loads this module against an older checkout's ``src`` for a port's
spec and sources, and that checkout may not have those names.
"""

from __future__ import annotations

import contextlib
import difflib
import importlib.util
import io
import json
import multiprocessing
import re
import sys
from concurrent.futures import Future, ProcessPoolExecutor, ThreadPoolExecutor
from functools import cache
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import polars as pl
import pytest
import yaml as pyyaml

import specsolve as sps
from specsolve._names import COEFF, COL, COL_L, COL_R, ROW
from specsolve._sinks import SOLVERS
from specsolve._sinks.highs import Highs
from specsolve._sources import attachable
from tests.fixtures import (  # noqa: F401
    DISPATCH_SPEC,
    expanded,
    override,
    raw_of,
    schema_of,
)
from tools import constructs

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence

    from specsolve._engine.assembly import BuiltModel
    from specsolve.types import Result, Sweep

EXAMPLES_DIR = Path(__file__).parent.parent / 'examples'

#: The referenced models, with their data and the optimum each should reach.
PORTS_DIR = EXAMPLES_DIR / 'ports'
PORT_REFERENCES: dict[str, dict[str, Any]] = constructs.REFERENCES


def relation(over: str, into: str, labels: Sequence[Any], values: Sequence[Any]) -> pl.DataFrame:
    """A relation's map from one value per label, `None` where the label maps nowhere."""
    rows = [(a, b) for a, b in zip(labels, values, strict=True) if b is not None]
    return pl.DataFrame({over: [a for a, _ in rows], into: [b for _, b in rows]})


def port_sources(name: str) -> dict[str, Any]:
    """One JSON per port, filtered to what its model declares.

    The file keeps the upstream dump whole as provenance, and attaching refuses a
    name the model does not declare. JSON holds no datetime, so a column over a
    `dtype: datetime` dimension is read from its ISO strings.
    """
    data = json.loads((PORTS_DIR / 'data' / f'{name}.json').read_text())
    spec = PORTS_DIR / f'{name}.yaml'
    program = expanded(spec if spec.exists() else EXAMPLES_DIR / f'{name}.yaml', 'piecewise').program
    timed = {d for d, dim in program.dimensions.items() if dim.dtype == 'datetime'}
    timed_roles = {name: {r for r, d in rel.columns if d in timed} for name, rel in program.relations.items()}
    tables = {}
    for key, value in data.items():
        if key not in attachable(program):
            continue
        if isinstance(value, dict):
            value = pl.DataFrame(value)
            columns = (timed & set(value.columns)) | timed_roles.get(key, set())
            value = value.with_columns(pl.col(c).str.to_datetime() for c in columns if value.schema[c] == pl.String)
        tables[key] = value
    return tables


def port_spec(name: str) -> Path:
    """The file behind a referenced model's name, in ``examples/ports/`` or ``examples/``."""
    spec = PORTS_DIR / f'{name}.yaml'
    return spec if spec.exists() else EXAMPLES_DIR / f'{name}.yaml'


@pytest.fixture(params=sorted(PORT_REFERENCES), ids=str)
def port(request: pytest.FixtureRequest) -> dict[str, Any]:
    """Each referenced model in turn: its name, its file, and what it should reach."""
    return {'name': request.param, 'spec': port_spec(request.param)} | PORT_REFERENCES[request.param]


#: Every model in the repo, ports included, from the list the gallery and docs build from.
SPEC_PATHS = [p for _, p in constructs.models()]


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption(
        '--update-golden',
        action='store_true',
        default=False,
        help='rewrite committed golden output (examples/*.out) from this run instead of asserting on it',
    )
    parser.addoption(
        '--sweep-depth',
        type=int,
        default=2,
        help='how deep tests/test_expression_sweep.py enumerates; 3 is minutes and has its own CI job',
    )
    parser.addoption(
        '--parquet-via-pyarrow',
        action='store_true',
        default=False,
        help='read and write every file through pyarrow, as specsolve does where polars has no parquet',
    )
    parser.addoption(
        '--sweep-shard',
        default='0/1',
        help='run the i-th of n equal strides of the sweep, as `i/n`; the CI job takes one per matrix leg',
    )


def pytest_configure(config: pytest.Config) -> None:
    """Under ``--parquet-via-pyarrow``, specsolve takes this polars for one built without parquet; without it, the run records who asks."""
    from specsolve import _parquet as parquet

    if config.getoption('--parquet-via-pyarrow'):
        parquet._polars_has_parquet = cache(lambda: False)
    else:
        parquet.require = _recording(parquet.require)


# ---------------------------------------------------------------------------
# --parquet-via-pyarrow runs only the tests that reach parquet
# ---------------------------------------------------------------------------

#: The pytest cache key of the tests that asked `_parquet.require` in the last run without the flag.
REACHES_PARQUET = 'specsolve/reaches-parquet'

_REACHED = ('reaches_parquet', True)
_running: list[pytest.Item] = []
_ran: set[str] = set()
_reached: set[str] = set()


def _recording(require: Callable[[str], str]) -> Callable[[str], str]:
    """``require``, marking the running test as one whose outcome ``--parquet-via-pyarrow`` can change.

    Every read and write in ``_parquet`` asks ``require`` first, and the flag
    changes nothing outside ``_parquet``, so a test that never asks runs the
    same code with the flag as without it. The mark is a user property because
    xdist carries those from a worker to the controller, which keeps the record.
    """

    def recorded(what: str) -> str:
        if _running and _REACHED not in _running[0].user_properties:
            _running[0].user_properties.append(_REACHED)
        return require(what)

    return recorded


@pytest.hookimpl(wrapper=True)
def pytest_runtest_protocol(item: pytest.Item, nextitem: pytest.Item | None) -> object:
    _running[:] = [item]
    try:
        return (yield)
    finally:
        _running.clear()


def pytest_runtest_logreport(report: pytest.TestReport) -> None:
    if report.when == 'teardown':
        _ran.add(report.nodeid)
        if _REACHED in report.user_properties:
            _reached.add(report.nodeid)


def pytest_sessionfinish(session: pytest.Session) -> None:
    """Fold this run into the record: a test that ran is in it exactly when it reached parquet; the rest keep their entry."""
    config = session.config
    store = getattr(config, 'cache', None)
    if hasattr(config, 'workerinput') or config.getoption('--parquet-via-pyarrow') or store is None or not _ran:
        return
    known = set(store.get(REACHES_PARQUET, []))
    store.set(REACHES_PARQUET, sorted((known - _ran) | _reached))


def _reaches_parquet(config: pytest.Config) -> set[str] | None:
    """The tests the record holds, or None where there is no record and the flag runs every test."""
    store = getattr(config, 'cache', None)
    if not config.getoption('--parquet-via-pyarrow') or store is None:
        return None
    recorded = store.get(REACHES_PARQUET, None)
    return None if recorded is None else set(recorded)


def pytest_terminal_summary(terminalreporter: pytest.TerminalReporter, config: pytest.Config) -> None:
    if not config.getoption('--parquet-via-pyarrow'):
        return
    if _reaches_parquet(config) is None:
        terminalreporter.write_line('parquet via pyarrow: no record of which tests reach parquet, so every test ran')
    else:
        terminalreporter.write_line(
            'parquet via pyarrow: only the tests that reached parquet in the last run without the flag ran'
        )


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    reached = _reaches_parquet(config)
    if reached is None:
        return
    config.hook.pytest_deselected(items=[item for item in items if item.nodeid not in reached])
    items[:] = [item for item in items if item.nodeid in reached]


@pytest.fixture
def polars_parquet(request: pytest.FixtureRequest) -> None:
    """Skip where ``--parquet-via-pyarrow`` takes away the polars parquet this test needs."""
    if request.config.getoption('--parquet-via-pyarrow'):
        pytest.skip('--parquet-via-pyarrow takes away the polars parquet this test needs')


# ---------------------------------------------------------------------------
# building schemas to test against
# ---------------------------------------------------------------------------


def solve_written_file(path: Path | str) -> float:
    """Objective HiGHS reaches reading a written model back from disk.

    The third opinion in a differential: without it a sink that writes a wrong
    file is invisible. The format is the path's.
    """
    import highspy

    h = highspy.Highs()
    h.setOptionValue('output_flag', False)
    h.readModel(str(path))
    h.run()
    assert h.getModelStatus() == highspy.HighsModelStatus.kOptimal
    return h.getInfo().objective_function_value


def primal_by_coordinate(result: Any, name: str, *dims: str) -> dict[Any, float]:
    """A variable's primal as ``{coordinate: value}`` — tuple keys past one dimension.

    One ``primal`` call: two separate calls are not promised to line up.
    """
    table = result.primal(name)
    columns = [table[dim] for dim in dims]
    keys = columns[0] if len(dims) == 1 else zip(*columns, strict=True)
    return dict(zip(keys, table['value'], strict=True))


# ---------------------------------------------------------------------------
# examples as evidence
# ---------------------------------------------------------------------------


def run_example(path: Path, name: str) -> str:
    """Import a script as module ``name`` and capture what its ``main()`` prints, unstyled."""
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    try:
        spec.loader.exec_module(module)
        buffer = io.StringIO()
        with contextlib.redirect_stdout(buffer):
            module.main()
    finally:
        del sys.modules[name]
    return buffer.getvalue()


def fenced(markdown: str, lang: str) -> list[str]:
    """Every ``lang`` fence, dedented.

    A fence inside a content tab is indented by the tab's four spaces, so that
    indent is stripped from every line that carries it, and a blank line passes
    through.
    """
    bodies = []
    for match in re.finditer(rf'^([ \t]*)```{lang}\n(.*?)^\1```', markdown, re.MULTILINE | re.DOTALL):
        prefix, body = match.group(1), match.group(2)
        bodies.append(''.join(line.removeprefix(prefix) for line in body.splitlines(keepends=True)))
    return bodies


def assert_golden(output: str, golden: Path, pytestconfig: pytest.Config, drifted: str) -> None:
    """``output`` matches the committed golden, or ``--update-golden`` rewrites it.

    Args:
        output: What this run printed.
        golden: The committed file to compare against or rewrite.
        pytestconfig: The fixture, for the ``--update-golden`` flag.
        drifted: What a mismatch means for this example — opens the failure
            message, above the diff, and should say how to regenerate.
    """
    if pytestconfig.getoption('--update-golden'):
        golden.write_text(output)
        pytest.skip(f'rewrote {golden.name} from this run')
    expected = golden.read_text()
    if output != expected:
        diff = '\n'.join(difflib.unified_diff(expected.splitlines(), output.splitlines(), 'committed', 'this run'))
        pytest.fail(f'{drifted}\n{diff}', pytrace=False)


# ---------------------------------------------------------------------------
# data
# ---------------------------------------------------------------------------


@pytest.fixture
def dispatch_yaml() -> Path:
    return EXAMPLES_DIR / 'dispatch.yaml'


@pytest.fixture
def dispatch_spec_inputs():
    """``DISPATCH_SPEC``'s data as pandas, labels included — one mapping, both lanes."""
    import pandas as pd

    return {
        'p_max': pd.Series({'wind': 100.0, 'gas': 200.0}),
        'cost': pd.Series({'wind': 0.0, 'gas': 50.0}),
        'load': pd.Series([80.0] * 4, index=pd.RangeIndex(4, name='snapshot')),
        'snapshot': pd.RangeIndex(4, name='snapshot'),
        'generator': ['wind', 'gas'],
    }


def dispatch_spec_path(directory: Path, **patch: Any) -> Path:
    """``DISPATCH_SPEC``, varied and written to disk — the linopy lane only takes a path."""
    path = directory / 'spec.yaml'
    path.write_text(pyyaml.safe_dump(override(DISPATCH_SPEC, **patch)))
    return path


#: Generators of ``examples/dispatch.yaml``, and the snapshot count. Distinct
#: costs, so the optimal vertex is unique and primals are comparable across
#: lanes.
DISPATCH_GENERATORS = ('wind', 'solar', 'gas')
DISPATCH_P_MAX = (100.0, 60.0, 200.0)
DISPATCH_COST = (1.0, 2.0, 50.0)
DISPATCH_SNAPSHOTS = 48


def _dispatch_load() -> np.ndarray:
    """The load series both shapes below carry — one draw, one seed."""
    rng = np.random.default_rng(3)
    return (rng.uniform(0.2, 0.8, DISPATCH_SNAPSHOTS) * sum(DISPATCH_P_MAX)).round(3)


@pytest.fixture
def dispatch_inputs():
    """Dispatch data as pandas — the shape the linopy lane takes."""
    import pandas as pd

    return {
        'p_max': pd.Series(dict(zip(DISPATCH_GENERATORS, DISPATCH_P_MAX, strict=True))),
        'cost': pd.Series(dict(zip(DISPATCH_GENERATORS, DISPATCH_COST, strict=True))),
        'load': pd.Series(_dispatch_load(), index=pd.RangeIndex(DISPATCH_SNAPSHOTS, name='snapshot')),
        'snapshot': pd.RangeIndex(DISPATCH_SNAPSHOTS, name='snapshot'),
        'generator': list(DISPATCH_GENERATORS),
    }


@pytest.fixture
def dispatch_table_inputs():
    """The same data as tidy tables — the shape the engine documents."""
    generators = list(DISPATCH_GENERATORS)
    return {
        'p_max': pl.DataFrame({'generator': generators, 'value': list(DISPATCH_P_MAX)}),
        'cost': pl.DataFrame({'generator': generators, 'value': list(DISPATCH_COST)}),
        'load': pl.DataFrame({'snapshot': list(range(DISPATCH_SNAPSHOTS)), 'value': _dispatch_load()}),
        'snapshot': pl.DataFrame({'snapshot': range(DISPATCH_SNAPSHOTS)}),
        'generator': pl.DataFrame({'generator': generators}),
    }


def scaled_dispatch(n_generators: int, n_snapshots: int) -> tuple[dict, dict]:
    """``DISPATCH_SPEC`` widened to the given size, with data to match."""
    generators = [f'g{i}' for i in range(n_generators)]
    data = {
        'generator': generators,
        'p_max': pl.DataFrame({'generator': generators, 'value': [100.0 + i for i in range(n_generators)]}),
        'cost': pl.DataFrame({'generator': generators, 'value': [1.0 + i / 8 for i in range(n_generators)]}),
        'snapshot': pl.DataFrame({'snapshot': list(range(n_snapshots))}),
        'load': pl.DataFrame(
            {'snapshot': list(range(n_snapshots)), 'value': [50.0 + t % 7 for t in range(n_snapshots)]}
        ),
    }
    return DISPATCH_SPEC, data


@pytest.fixture
def dispatch_result(dispatch_yaml, dispatch_table_inputs):
    """The dispatch model solved on the native lane, closed after the test."""
    with sps.solve(dispatch_yaml, dispatch_table_inputs) as result:
        yield result


def load_by_scenario(names: list[str]) -> pl.DataFrame:
    """The dispatch load once per name, keyed by a ``scenario`` column: what a sweep of ``dispatch.yaml`` cuts."""
    return pl.concat(
        [
            pl.DataFrame({'snapshot': range(DISPATCH_SNAPSHOTS), 'value': _dispatch_load()}).with_columns(
                pl.lit(name).alias('scenario')
            )
            for name in names
        ]
    )


@pytest.fixture
def commitment_inputs():
    """Data for the unit-commitment MILP in ``tests.test_milp``."""
    import pandas as pd

    rng = np.random.default_rng(5)
    n_s = 24
    p_max = pd.Series({'coal': 120.0, 'gas': 80.0, 'peaker': 60.0})
    data = {
        'p_max': p_max,
        'cost': pd.Series({'coal': 10.0, 'gas': 30.0, 'peaker': 90.0}),
        'fix_cost': pd.Series({'coal': 400.0, 'gas': 150.0, 'peaker': 20.0}),
        'load': pd.Series(
            (rng.uniform(0.3, 0.9, n_s) * p_max.sum()).round(1),
            index=pd.RangeIndex(n_s, name='snapshot'),
        ),
    }
    return data | {
        'snapshot': pd.RangeIndex(n_s, name='snapshot'),
        'generator': pd.Index(p_max.index, name='generator'),
    }


# ---------------------------------------------------------------------------
# the law fixture: one model, one partly absent variable
# ---------------------------------------------------------------------------

#: The two dimensions every expression in the law and sweep tests is written over.
LAW_DIMS = {'f': {'dtype': 'str'}, 't': {'dtype': 'int', 'ordered': True}}


def law_data() -> dict[str, Any]:
    """``gate`` leaves ``y`` absent at ``f=b``; ``w`` is a dense coefficient."""
    import pandas as pd

    return {
        'f': ['a', 'b'],
        't': [0, 1],
        'gate': pd.Series({'a': True}),
        'w': pd.Series({'a': 2.0, 'b': 3.0}),
    }


def law_spec(
    expression: str,
    *,
    dims: list[str],
    objective: str = 'sum(x)',
    also: dict | None = None,
) -> dict:
    """A model whose only variable content is *expression*, in a binding row.

    Args:
        expression: The constraint the model exists to state.
        dims: The dimensions the row is repeated over.
        objective: What is maximised.
        also: A second named constraint, for the cases that need two rules.
    """
    return {
        'dimensions': dict(LAW_DIMS),
        'parameters': {'gate': {'dims': ['f'], 'dtype': 'bool', 'missing': False}, 'w': {'dims': ['f']}},
        'variables': {
            'x': {'dims': ['f', 't'], 'bounds': {'lower': 0, 'upper': 100}},
            'y': {'dims': ['f', 't'], 'where': 'gate', 'bounds': {'lower': 0, 'upper': 50}},
        },
        'constraints': {'c': {'dims': dims, 'expression': expression}, **(also or {})},
        'objective': {'sense': 'maximize', 'expression': objective},
    }


@pytest.fixture
def transport_data():
    """A four-bus ring plus one chord, feasible with zero flow and cheaper with some."""
    import pandas as pd

    rng = np.random.default_rng(11)
    n_s, n_b, n_g, n_l = 24, 4, 9, 5
    buses = [f'b{i}' for i in range(n_b)]
    gens = pd.DataFrame(
        {
            'generator': [f'g{i}' for i in range(n_g)],
            'bus': [buses[i % n_b] for i in range(n_g)],
            'p_max': rng.uniform(80, 150, n_g).round(3),
            'cost': rng.uniform(5, 100, n_g).round(3),
        }
    )
    pairs = [(buses[i], buses[(i + 1) % n_b]) for i in range(n_b)] + [(buses[0], buses[2])]
    lines = pd.DataFrame(
        {
            'line': [f'l{i}' for i in range(n_l)],
            'from_bus': [a for a, _ in pairs],
            'to_bus': [b for _, b in pairs],
            'cap': rng.uniform(60, 120, n_l).round(3),
        }
    )
    local_cap = gens.groupby('bus')['p_max'].sum().reindex(buses).to_numpy()
    factors = rng.uniform(0.3, 0.8, (n_s, n_b))
    load = pd.DataFrame(
        {
            'snapshot': np.repeat(np.arange(n_s), n_b),
            'bus': buses * n_s,
            'value': (factors * local_cap).round(3).ravel(),
        }
    )
    return gens, lines, load


def recomputed_row_values(built, result) -> Any:
    """Every row's left-hand side at the solution, recomputed from the model.

    ``Ax`` for a linear row and ``xᵀQx + Ax`` for a quadratic one, from the
    built tables and the primal alone. Scattered rather than ``reduceat``-ed: a
    purely quadratic row owns no linear coefficients, and ``reduceat`` repeats the
    previous row on an empty span.
    """
    tables = built.tables
    x = np.zeros(tables.column_count)
    for name, indexed in built.variables.items():
        x[indexed.start : indexed.start + indexed.height] = result.primal(name)['value'].to_numpy()

    values = np.zeros(tables.row_count)
    spans = np.diff(tables.row_starts)
    rows = np.repeat(np.arange(tables.row_count), spans)
    np.add.at(values, rows, tables.matrix[COEFF].to_numpy() * x[tables.matrix[COL].to_numpy()])

    quadratic = tables.qmatrix
    if quadratic.height:
        pairs = quadratic[COEFF].to_numpy() * x[quadratic[COL_L].to_numpy()] * x[quadratic[COL_R].to_numpy()]
        np.add.at(values, quadratic[ROW].to_numpy(), pairs)
    return values


#: Three columns and three rows, every declared row built.
SOLVER_VECTOR_SPEC = {
    'dimensions': {'t': {'dtype': 'int', 'ordered': True}},
    'parameters': {'load': {'dims': ['t']}},
    'variables': {'x': {'dims': ['t'], 'bounds': {'lower': 0, 'upper': 10}}},
    'constraints': {'meet': {'dims': ['t'], 'expression': 'x >= load'}},
    'objective': {'sense': 'minimize', 'expression': 'sum(x, over=t)'},
}


SOLVER_VECTOR_LOAD = {'t': [0, 1, 2], 'load': pl.DataFrame({'t': [0, 1, 2], 'value': [1.0, 2.0, 3.0]})}


def sources_annotations(functions: dict[str, Any]) -> set[str]:
    """What each function annotates ``sources`` with, which is one type wherever either lane takes it."""
    import inspect

    return {str(inspect.signature(function).parameters['sources'].annotation) for function in functions.values()}


@pytest.fixture(params=sorted(SOLVERS))
def solver_name(request: pytest.FixtureRequest) -> str:
    """Every sink that can stay loaded, skipping one this build cannot run."""
    if not SOLVERS[request.param].is_available():
        pytest.skip(f'{request.param} is not installed here')
    return str(request.param)


def build_program(program, sources) -> BuiltModel:
    """*program* built over *sources* with no spec behind it, which is what the engine takes below ``specsolve.build``."""
    from specsolve._api import attach_sources
    from specsolve._clock import untimed
    from specsolve._engine import assembly

    return assembly.build(attach_sources(program, sources)[1], assembly.Measured(), untimed)


def solve_built(built: BuiltModel) -> Result:
    """*built* solved by HiGHS and read back, with no model around it."""
    from specsolve._engine import readback

    with Highs(built.tables) as solver:
        return readback.result(built, solver.run(built.tables), 'highs', None)


# ---------------------------------------------------------------------------
# sweeps: what test_solve_over.py and test_solve_over_archive.py share
# ---------------------------------------------------------------------------


@pytest.fixture(scope='module')
def sweep() -> Sweep:
    """The scenario sweep, solved once for every test that only reads it."""
    from tests.models import scenario_sources

    return sps.solve_over(DISPATCH_SPEC, scenario_sources(), sps.EachLabel('scenario'))


@pytest.fixture(scope='module')
def priced() -> Sweep:
    """The overlapping-window sweep of the expression-bearing model, solved once."""
    from tests.models import SPENDING, span_sources

    return sps.solve_over(
        SPENDING,
        span_sources(12),
        sps.EachWindow('snapshot', horizon=3, lookahead=3, carry={'soc_initial': 'soc'}),
    )


@pytest.fixture
def builds(monkeypatch):
    """`spy(module)` — the models `module.build` produces from here on, live."""

    def spy(module) -> list:
        built: list = []
        original = module.build
        monkeypatch.setattr(module, 'build', lambda *a, **k: built.append(original(*a, **k)) or built[-1])
        return built

    return spy


def answer_of(runs: Sweep) -> pl.DataFrame:
    """A sweep's record without `solved_at` and `specsolve_run`, which belong to a *run* rather than an answer."""
    return runs.records.drop('solved_at', 'specsolve_run')


def objective_alone(spec, sources, axis, key, **given) -> float:
    """The objective of one slice, built by `build_slice` and solved alone."""
    with sps.build_slice(spec, sources, axis, key, **given) as model:
        return model.solve().objective


class CrashError(Exception):
    """The process dying while an archive is being written."""


class Inline:
    """The whole protocol `solve_over` needs, in nine lines.

    ``executor=`` takes any :class:`concurrent.futures.Executor`, not only a
    `ProcessPoolExecutor`, so a dask ``Client`` or any other pool plugs in.
    """

    def submit(self, fn, /, *args, **kwargs):
        future: Future = Future()
        try:
            future.set_result(fn(*args, **kwargs))
        except BaseException as exc:  # a pool reports through the future, never raises
            future.set_exception(exc)
        return future


def process_pool(method: str) -> ProcessPoolExecutor:
    return ProcessPoolExecutor(2, mp_context=multiprocessing.get_context(method))


@contextlib.contextmanager
def entered(pool):
    """The live executor: entered where it is a real pool, taken as-is for `Inline`, which has no ``__enter__``."""
    if hasattr(pool, '__enter__'):
        with pool as live:
            yield live
    else:
        yield pool


#: Every executor shape the docs name. `fork` is absent: polars' thread pool
#: does not survive it, and a forked worker *hangs* rather than failing.
EXECUTORS = [
    pytest.param(Inline, id='inline-protocol'),
    pytest.param(lambda: ThreadPoolExecutor(2), id='threads'),
    pytest.param(lambda: process_pool('spawn'), id='processes-spawn'),
    pytest.param(
        lambda: process_pool('forkserver'),
        id='processes-forkserver',
        marks=pytest.mark.skipif(
            'forkserver' not in multiprocessing.get_all_start_methods(),
            reason='forkserver is not available on this platform',
        ),
    ),
]


def rolling_archive(tmp_path: Path, spec: Mapping[str, Any] | None = None, **archive: object) -> Sweep:
    """The carried rolling horizon of *spec*, ``WINDOW`` by default, archived to ``roll.zip`` with *archive*'s keywords."""
    from tests.models import CARRIED_AXIS, WINDOW, span_sources

    return sps.solve_over(spec or WINDOW, span_sources(12), CARRIED_AXIS, archive=tmp_path / 'roll.zip', **archive)


def _pooled(pool):
    def shape(tmp_path, *model, **asked):
        with pool() as live:
            return sps.solve_over(*model, executor=live, **asked)

    return shape


def _archived_as(name: str, reader: str):
    def shape(tmp_path, *model, **asked):
        sps.solve_over(*model, archive=tmp_path / name, **asked)
        return getattr(sps, reader)(tmp_path / name)

    return shape


#: Every shape the answer of a sweep takes, under the name a test id carries.
#: Each solves the sweep it is given, as ``shape(tmp_path, spec, sources, axis, **asked)``,
#: and hands it back in that shape: kept in memory, solved in a pool, archived
#: as it went, and read or scanned off its directory or its zip.
SWEEP_SHAPES = {
    'in-memory': lambda tmp_path, *model, **asked: sps.solve_over(*model, **asked),
    'threaded': _pooled(lambda: ThreadPoolExecutor(2)),
    'in-processes': _pooled(lambda: process_pool('spawn')),
    'archiving': lambda tmp_path, *model, **asked: sps.solve_over(*model, archive=tmp_path / 'run', **asked),
    'read': _archived_as('run', 'read_archive'),
    'scanned': _archived_as('run', 'scan_archive'),
    'archived': _archived_as('run.zip', 'read_archive'),
}


def sweep_shapes(*names: str) -> list:
    """The named `SWEEP_SHAPES` as parameters, or every one of them."""
    return [pytest.param(SWEEP_SHAPES[name], id=name) for name in names or SWEEP_SHAPES]


# ---------------------------------------------------------------------------
# expression_reader: what tests/test_expression_reader.py shares with its tests of the inside
# ---------------------------------------------------------------------------

EXPRESSION_READER_SPEC = {
    'dimensions': {
        'snapshot': {'dtype': 'int', 'ordered': True},
        'generator': {'dtype': 'str'},
    },
    'parameters': {
        'p_max': {'dims': ['generator']},
        'cost': {'dims': ['generator']},
        'load': {'dims': ['snapshot']},
    },
    'variables': {
        'p': {'dims': ['snapshot', 'generator'], 'bounds': {'lower': 0, 'upper': 'p_max'}},
    },
    'expressions': {
        'total_gen': 'sum(p, over=generator)',
        'spend': 'sum(p * cost, over=generator)',
        'answer': '21 * 2',
        'total_cost': 'sum(sum(p * cost, over=generator), over=snapshot)',
        'squared': 'sum(p * p, over=generator)',
        'price': 'dual(balance)',
        'weighted': 'dual(balance) * total_gen',
        'rational': '1 / (1 + total_gen)',
    },
    'constraints': {
        'balance': {'dims': ['snapshot'], 'expression': 'total_gen == load'},
    },
    'objective': {'sense': 'minimize', 'expression': 'sum(sum(p * cost, over=generator), over=snapshot)'},
}


def expression_reader_sources() -> dict[str, pl.DataFrame]:
    return {
        'snapshot': [0, 1, 2],
        'generator': ['g1', 'g2'],
        'p_max': pl.DataFrame({'generator': ['g1', 'g2'], 'value': [100.0, 100.0]}),
        'cost': pl.DataFrame({'generator': ['g1', 'g2'], 'value': [10.0, 20.0]}),
        'load': pl.DataFrame({'snapshot': [0, 1, 2], 'value': [50.0, 120.0, 80.0]}),
    }


@pytest.fixture
def expression_reader_archived(tmp_path):
    """A solve written to an archive, which carries the spec and sources back."""
    with sps.build(EXPRESSION_READER_SPEC, expression_reader_sources()) as model:
        model.solve(archive=tmp_path / 'run.zip')
    return tmp_path / 'run.zip'


# ---------------------------------------------------------------------------
# relational: what tests/test_relational.py shares with its tests of the inside
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# model 1: dispatch (the spec example)
# ---------------------------------------------------------------------------


@pytest.fixture
def relational_dispatch_data():
    """The spec's dispatch instance, with one generator retired to `p_max = 0`, which the `where` leaves absent."""
    from tests.oracle import pd

    rng = np.random.default_rng(7)
    n_s, n_g = 40, 6
    gens = pd.DataFrame(
        {
            'generator': [f'g{i}' for i in range(n_g)],
            'p_max': rng.uniform(50, 200, n_g).round(3),
            'cost': rng.uniform(5, 100, n_g).round(3),
        }
    )
    gens.loc[1, 'p_max'] = 0.0
    load = pd.DataFrame(
        {
            'snapshot': np.arange(n_s),
            'value': (rng.uniform(0.2, 0.7, n_s) * gens['p_max'].sum()).round(3),
        }
    )
    return gens, load


# ---------------------------------------------------------------------------
# update: what tests/test_update.py shares with its tests of the inside
# ---------------------------------------------------------------------------

UPDATE_GENERATORS = ['wind', 'solar', 'gas']
UPDATE_SNAPSHOTS = [0, 1, 2, 3]
UPDATE_COORDINATES = {'snapshot': UPDATE_SNAPSHOTS, 'generator': UPDATE_GENERATORS}


def update_sources() -> dict[str, pl.DataFrame]:
    """`examples/dispatch.yaml`'s data, small enough to read in a failure."""
    return {
        'p_max': pl.DataFrame({'generator': UPDATE_GENERATORS, 'value': [100.0, 60.0, 200.0]}),
        'cost': pl.DataFrame({'generator': UPDATE_GENERATORS, 'value': [1.0, 2.0, 50.0]}),
        'load': pl.DataFrame({'snapshot': UPDATE_SNAPSHOTS, 'value': [40.0, 80.0, 55.0, 95.0]}),
    }


@pytest.fixture
def update_model(dispatch_yaml):
    """The example dispatch on its own data, built and open for the test's duration."""
    with sps.build(dispatch_yaml, update_sources() | UPDATE_COORDINATES) as model:
        yield model
