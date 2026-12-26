"""What tests share that is not a model: building a schema, the examples and ports, reading an answer, sweeping.

Everything here is linopy-free and pandas-free at import, so it loads on a bare
install. A helper that drives the build below ``specsolve.build`` imports what
it drives in its own body: `bench.ab` loads this module against an older
checkout's ``src`` for a port's spec and sources, and that checkout may not
have those names.
"""

from __future__ import annotations

import contextlib
import copy
import difflib
import importlib.util
import io
import json
import multiprocessing
import re
import sys
from collections.abc import Mapping
from concurrent.futures import Future, ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import polars as pl
import pytest
import yaml as pyyaml
from mathspec import override, to_spec
from polars.testing import assert_frame_equal

import specsolve as sps
from specsolve._names import InternalColumn
from specsolve._sources import attachable, table_sources
from tools import constructs

if TYPE_CHECKING:
    from collections.abc import Sequence

    from mathspec.spec import Spec

    from specsolve._engine.assembly import BuiltModel
    from specsolve.types import Sweep


# ---------------------------------------------------------------------------
# building a schema
# ---------------------------------------------------------------------------


#: Every spec a test reads, one model to a file: ``<topic>_<name>.yaml``, or a bare name for a skeleton many topics vary.
SPECS = Path(__file__).parent / 'specs'

#: Each member's own iteration counter — the noise-free observable of warmth.
SIMPLEX_ITERATIONS = {
    'highs': lambda solver: int(solver.handle.getInfo().simplex_iteration_count),
    'gurobi': lambda solver: int(solver.handle.IterCount),
    'xpress': lambda solver: int(solver.handle.attributes.simplexiter),
}


def named_spec(name: str, *patches: Mapping[str, Any]) -> Spec:
    """``tests/specs/<name>.yaml`` with each patch laid over it in turn by ``mathspec.override``, loaded."""
    return override(SPECS / f'{name}.yaml', list(patches))


def patched_file(directory: Path, name: str, *patches: Mapping[str, Any]) -> Path:
    """``tests/specs/<name>.yaml`` with each patch laid over it, written to *directory* and not loaded here.

    For a verb that has to be handed a path, and for a refusal the verb under test has to make itself: its words,
    the file it names, or which of two verbs makes it. ``mathspec.override`` loads what it returns, so a spec meant
    to be refused cannot come out of it; this lays the patches as plain data, mappings merging and ``None``
    dropping a field, as ``override`` does.
    """
    raw = pyyaml.safe_load((SPECS / f'{name}.yaml').read_text())
    for patch in patches:
        raw = _laid(raw, patch)
    path = directory / f'{name}.yaml'
    path.write_text(pyyaml.safe_dump(raw))
    return path


def _laid(under: object, over: object) -> object:
    if not (isinstance(under, dict) and isinstance(over, Mapping)):
        return copy.deepcopy(over)
    laid = dict(under)
    for key, value in over.items():
        if value is None:
            laid.pop(key, None)
        else:
            laid[key] = _laid(laid.get(key), value)
    return laid


# ---------------------------------------------------------------------------
# the examples and the ports
# ---------------------------------------------------------------------------

EXAMPLES_DIR = Path(__file__).parent.parent / 'examples'


#: The referenced models, with their data and the optimum each should reach.
PORTS_DIR = EXAMPLES_DIR / 'ports'


PORT_REFERENCES: dict[str, dict[str, Any]] = constructs.REFERENCES


#: Every model in the repo, ports included, from the list the gallery and docs build from.
SPEC_PATHS = [p for _, p in constructs.models()]


def port_sources(name: str) -> dict[str, Any]:
    """One JSON per port, filtered to what its model declares.

    The file keeps the upstream dump whole as provenance, and attaching refuses a
    name the model does not declare. JSON holds no datetime, so a column over a
    `dtype: datetime` dimension is read from its ISO strings.
    """
    data = json.loads((PORTS_DIR / 'data' / f'{name}.json').read_text())
    spec = PORTS_DIR / f'{name}.yaml'
    program = to_spec(spec if spec.exists() else EXAMPLES_DIR / f'{name}.yaml').expand('piecewise').program
    timed = {d for d, dim in program.dimensions.items() if dim.dtype == 'datetime'}
    timed_roles = {name: {c for c, d in columns if d in timed} for name, columns in table_sources(program).items()}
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
# reading a model and an answer
# ---------------------------------------------------------------------------


def mapping_table(subject: str, mapping: str, labels: Sequence[Any], values: Sequence[Any]) -> pl.DataFrame:
    """The source of mapping *subject*[*mapping*], one value per label, `None` where the label maps nowhere."""
    rows = [(a, b) for a, b in zip(labels, values, strict=True) if b is not None]
    return pl.DataFrame({subject: [a for a, _ in rows], mapping: [b for _, b in rows]})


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


#: Both lanes hand the same numbers to the same solver, so they agree to solver precision.
RTOL = 1e-9


def by_coordinate(table: pl.DataFrame) -> dict[tuple[str, ...], Any]:
    """*table*'s values keyed by coordinate, dimensions sorted by name and labels as text, as the lanes differ in both."""
    dims = sorted(c for c in table.columns if c != 'value')
    return {tuple(str(label) for label in row[:-1]): row[-1] for row in table.select(*dims, 'value').iter_rows()}


def in_coordinate_order(table: pl.DataFrame) -> list[Any]:
    """*table*'s values with its rows sorted by its dimensions in name order."""
    dims = sorted(c for c in table.columns if c != 'value')
    return (table.sort(dims) if dims else table)['value'].to_list()


def recomputed_row_values(built, result) -> Any:
    """The value of every row's terms at the solution, recomputed from the model.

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
    np.add.at(
        values,
        rows,
        tables.matrix[InternalColumn.COEFFICIENT].to_numpy() * x[tables.matrix[InternalColumn.COL].to_numpy()],
    )

    quadratic = tables.qmatrix
    if quadratic.height:
        pairs = (
            quadratic[InternalColumn.COEFFICIENT].to_numpy()
            * x[quadratic[InternalColumn.SMALLER_COL].to_numpy()]
            * x[quadratic[InternalColumn.LARGER_COL].to_numpy()]
        )
        np.add.at(values, quadratic[InternalColumn.ROW].to_numpy(), pairs)
    return values


def sources_annotations(functions: dict[str, Any]) -> set[str]:
    """What each function annotates ``sources`` with, which is one type wherever either lane takes it."""
    import inspect

    return {str(inspect.signature(function).parameters['sources'].annotation) for function in functions.values()}


def build_program(program, sources) -> BuiltModel:
    """*program* built over *sources* with no spec behind it, which is what the engine takes below ``specsolve.build``."""
    from specsolve._api import attach_sources
    from specsolve._clock import untimed
    from specsolve._engine import assembly
    from specsolve._sources import as_sources

    return assembly.Assembly(
        attach_sources(program, as_sources(program, sources))[1], assembly.Measured(), untimed
    ).run()


# ---------------------------------------------------------------------------
# sweeps: their answers, executors and shapes
# ---------------------------------------------------------------------------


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


def rolling_archive(tmp_path: Path, spec: Spec | None = None, **archive: object) -> Sweep:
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


def same_build(got: Any, want: Any) -> None:
    """Two models hold the same tables, number every variable and every row alike, and report the same diagnostics."""
    same_tables(got._built.tables, want._built.tables)
    for kind in ('variables', 'constraints'):
        ours, theirs = getattr(got._built, kind), getattr(want._built, kind)
        assert list(ours) == list(theirs), f'the {kind} are in another order'
        for name, placement in ours.items():
            other = theirs[name]
            assert (placement.start, placement.height, placement.dense) == (other.start, other.height, other.dense), (
                f'{name} is placed elsewhere'
            )
            assert_frame_equal(placement.table.collect(), other.table.collect())
    shapes = [(m.columns, m.rows, m.nonzeros) for m in (got.metrics(), want.metrics())]
    assert shapes[0] == shapes[1], 'another shape'
    said, reference = got.diagnostics(), want.diagnostics()
    for table in ('omissions', 'sparse_parameters', 'coefficient_range', 'bound_range', 'constant_range'):
        assert_frame_equal(getattr(said, table), getattr(reference, table), rel_tol=1e-12, abs_tol=0.0)
    ranges = [d.objective_range or () for d in (said, reference)]
    assert ranges[0] == pytest.approx(ranges[1], rel=1e-12), 'another objective range'


def same_tables(got: Any, want: Any) -> None:
    """Two sets of sink tables hold the same model: every table alike, a sum in another order alike to its last bits."""
    for table in ('cols', 'rows', 'matrix', 'qmatrix', 'quad', 'sos'):
        assert_frame_equal(getattr(got, table), getattr(want, table), rel_tol=1e-12, abs_tol=0.0)
    assert_frame_equal(got.obj.sort(InternalColumn.COL), want.obj.sort(InternalColumn.COL), rel_tol=1e-12, abs_tol=0.0)
    assert (got.row_starts == want.row_starts).all(), 'the matrix rows start elsewhere'
    assert (got.column_count, got.row_count) == (want.column_count, want.row_count), 'another shape'
    assert got.objective_constant == pytest.approx(want.objective_constant, rel=1e-12), 'another constant'
