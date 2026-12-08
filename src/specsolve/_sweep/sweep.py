"""What a sweep returns: the answer over the model's own coordinates, a record per slice, and its files in an archive.

[`read_sweep_answer`][] reads one back out of an archive's ``answer/``. The
caller-facing rules are [sweeps](https://specsolve.readthedocs.io/en/latest/reference/sweeps/).
"""

from __future__ import annotations

import json
from collections import defaultdict
from contextlib import closing
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING

import polars as pl

from specsolve import _parquet as parquet
from specsolve._answer import Answer, merged_reasons, named_reasons, whole_kind_reason
from specsolve._answer.layout import (
    ANSWER_LAYOUT,
    HORIZON_FILE,
    KEYS_FILE,
    MANIFEST_FILE,
    METRICS_FILE,
    RECORD_FILE,
    other_layout,
    read_outputs,
    read_reasons,
    read_spec,
    row_of,
    stored,
    write_answer,
    write_format,
    write_reasons,
    write_spec,
)
from specsolve._answer.outputs import (
    BASES,
    ENTRIES,
    KINDS,
    NO_BASIS,
    OUTPUT_KINDS,
    checked_kind,
    not_requested_message,
)
from specsolve._answer.records import METRICS_SCHEMA, RECORD_SCHEMA, Metrics, Provenance, Record, settings_of
from specsolve._answer.result import tidy_to_dataarray, tidy_to_dataset, tidy_to_pandas
from specsolve._collect import collected
from specsolve._names import RUN, VALUE
from specsolve.errors import LayoutError, SpecsolveError

if TYPE_CHECKING:
    from collections.abc import Callable, Generator, Iterable, Mapping, Sequence
    from pathlib import Path

    import pandas as pd
    import xarray as xr
    from mathspec.spec import Spec

    from specsolve._answer import Reasons
    from specsolve._answer.layout import TableWriter
    from specsolve._answer.outputs import Output
    from specsolve._answer.records import SolverSettings
    from specsolve._inputs import Label, Source
    from specsolve._sweep.solve_over import Axis


def with_key[F: (pl.DataFrame, pl.LazyFrame)](table: F, key_name: str, key: Label, dtype: pl.DataType) -> F:
    """*table* with the slice key prepended as *dtype*, the whole sweep's type rather than ``pl.lit``'s."""
    return table.select(pl.lit(key, dtype=dtype).alias(key_name), pl.all())


def sweep_manifest(keys: pl.Series, horizon: pl.DataFrame | None, outputs: frozenset[Output]) -> dict[str, object]:
    """What ``sweep.json`` names: the key, the keys as text, the windowed dimension and the outputs."""
    return {
        'key_name': keys.name,
        'keys': [str(key) for key in keys.to_list()],
        'stitch': None if horizon is None else {'dim': horizon.columns[1]},
        'outputs': sorted(outputs),
    }


def refuse_another_sweep(directory: Path, manifest: Mapping[str, object]) -> bool:
    """Whether *directory* holds a sweep's stamped answer, refused unless it is the sweep *manifest* names.

    Called before anything is written, so a refused directory is left as it
    was found.

    Raises:
        LayoutError: An answer in another layout.
        SpecsolveError: An answer keyed otherwise, or solved with other outputs.
    """
    record = directory / MANIFEST_FILE
    if not record.exists():
        return False
    if (other := other_layout(directory)) is not None:
        raise LayoutError(
            f'{str(directory)!r} holds a sweep answer {other} and this package writes layout {ANSWER_LAYOUT}, '
            f'so it does not resume it. The layout changes before 1.0 and nothing reads another one back: '
            f'point archive= at an empty directory, or delete this one to solve it again.'
        )
    found = json.loads(record.read_text())
    if {**found, 'outputs': None} != {**manifest, 'outputs': None}:
        raise SpecsolveError(
            f'{str(directory)!r} holds a sweep keyed by {found["key_name"]!r} over {found["keys"]}, and '
            f'this one is keyed by {manifest["key_name"]!r} over {manifest["keys"]}. An archive holds one '
            f'sweep: point archive= at an empty directory, or delete this one to solve it again.'
        )
    if found['outputs'] != manifest['outputs']:
        raise SpecsolveError(
            f'{str(directory)!r} holds this sweep solved with outputs={found["outputs"]}, and this '
            f'run asks for outputs={manifest["outputs"]}. A slice on disk carries only what it was '
            f'solved with, so the two could not be read as one sweep: ask for the same outputs to '
            f'resume it, or point archive= at an empty directory.'
        )
    return True


@dataclass(frozen=True)
class SliceFiles:
    """A sweep's answer being written to disk, as an archive's ``answer/`` holds it, one file per slice and name.

    ``<kind>/<name>/<position>.parquet`` holds the keyed tables, and
    ``record/`` and ``metrics/`` the rows, which name their slice as text in
    ``slice_axis`` and ``slice``; ``keys.parquet`` holds the keys as their own
    type. ``sweep.json`` names the key, the keys and the outputs, so a
    directory answers for one sweep, and ``spec.yaml`` is the spec it
    answered. Every file lands whole. A slice's record file is written last
    and marks it done; ``sweep.json`` lands after the files a scan reads
    beside it and marks the directory stamped.
    """

    directory: Path
    key_name: str
    #: The key column's type, decided once over the sweep's keys, never per file.
    key_dtype: pl.DataType
    #: How each table is written: the archive's writer, which adds its run.
    writer: TableWriter

    @classmethod
    def opened(
        cls,
        directory: Path,
        keys: pl.Series,
        horizon: pl.DataFrame | None,
        outputs: frozenset[Output],
        spec: Spec,
        writer: TableWriter,
    ) -> SliceFiles:
        """The directory ready to take the sweep keyed by *keys*: stamped if it holds none, checked and never re-stamped if it does."""
        manifest = sweep_manifest(keys, horizon, outputs)
        if not refuse_another_sweep(directory, manifest):
            write_format(directory, outputs)
            write_spec(directory, spec)
            writer(keys.to_frame(), directory / KEYS_FILE)
            if horizon is not None:
                writer(horizon, directory / HORIZON_FILE)
            (directory / MANIFEST_FILE).write_text(json.dumps(manifest))
        return cls(directory, keys.name, keys.dtype, writer)

    def write(self, position: int, key: Label, answer: Answer) -> Answer:
        """*answer*'s tables, keyed, its reasons and its rows on disk, and the answer with the tables released.

        Every table an earlier attempt at the slice wrote is removed first: a
        slice whose record did not land is solved again, and a table the retry
        does not produce would be read as part of the answer. The reasons join
        the sweep's before the record lands, since a slice read back on resume
        gives none again; the first slice to give a reason keeps it.
        """
        answer = answer.sliced(self.key_name, key)
        for kind in KINDS:
            under = self.directory / kind
            for named in under.iterdir() if under.is_dir() else []:
                stored(self.directory, f'{kind}/{named.name}.parquet', position).unlink(missing_ok=True)
        if answer.reasons:
            known = read_reasons(self.directory)
            if (gathered := merged_reasons(known, answer.reasons)) != known:
                write_reasons(self.directory, gathered, self.writer)
        keyed = {
            kind: {name: with_key(table, self.key_name, key, self.key_dtype) for name, table in produced.items()}
            for kind, produced in answer.tables.items()
        }
        write_answer(self.directory, replace(answer, tables=keyed), self.writer, position)
        return replace(answer, tables={})

    def read_back(self, position: int, primals: Iterable[str] = ()) -> Answer | None:
        """The slice at *position* if it is done: its record and metrics, with no run, as one solved now has none, and the *primals* it wrote, unkeyed."""
        if not (record := stored(self.directory, RECORD_FILE, position)).exists():
            return None
        files = {name: stored(self.directory, f'primal/{name}.parquet', position) for name in primals}
        return Answer(
            row_of(Record, record)._replace(specsolve_run=None),
            row_of(Metrics, stored(self.directory, METRICS_FILE, position))._replace(specsolve_run=None),
            {
                'primal': {
                    name: parquet.read(file).drop(self.key_name).lazy() for name, file in files.items() if file.exists()
                }
            },
        )


def slice_tables(directory: Path, *, eager: bool) -> dict[str, dict[str, pl.LazyFrame]]:
    """``{kind: {name: table}}`` under *directory*, every slice's table of a name as one, keyed and in slice order.

    Only the files of a slice whose record landed are read, so the tables hold
    the slices the records do. A kind or a name no such slice wrote is absent.
    *eager* reads the files into memory now, rather than as a
    `polars.scan_parquet` collected at the first read.
    """
    out: dict[str, dict[str, pl.LazyFrame]] = {}
    for kind in KINDS:
        under = directory / kind
        for named in sorted(under.iterdir()) if under.is_dir() else []:
            files = [
                file
                for file in sorted(named.glob('*.parquet'))
                if stored(directory, RECORD_FILE, int(file.stem)).exists()
            ]
            if files:
                table = parquet.read(files).lazy() if eager else parquet.scan(files)
                out.setdefault(kind, {})[named.name] = table.drop(RUN, strict=False)
    return out


@dataclass(frozen=True)
class Sweep:
    """What a fold returned: the answer over the model's own coordinates, and a record per slice.

    [`Result`][specsolve._answer.result.Result]'s readers, same names and
    shapes, and each returns **the answer** by default. An [`EachWindow`][]
    sweep is read over the dimension it sliced: each coordinate comes from
    the window whose horizon holds it, and the lookahead rows are dropped. An
    [`EachLabel`][] sweep is keyed by slice, the key
    prepended, each slice being a whole answer. Nothing is combined across
    slices.

    ``per_window=True`` reads an EachWindow sweep one window at a time:
    keyed by where each window started, over the window's own labels,
    lookahead rows included.
    """

    key_name: str
    #: One [`Record`][specsolve._answer.records.Record] per slice, in slice
    #: order — how every slice terminated, whether or not it produced an
    #: answer. The key column comes first, as its own type, so the table joins
    #: to the tables; ``slice_axis`` and ``slice`` name the slice again as
    #: text, and are what an archive writes in its place. A
    #: slice that reached no objective holds null there rather than ``nan``,
    #: so the column aggregates over the slices that solved.
    records: pl.DataFrame
    #: One [`Metrics`][specsolve._answer.records.Metrics] per slice, keyed as
    #: [`records`][] is and in slice order — [`diagnostics`][specsolve._api.Model.diagnostics]
    #: one dimension wider, its counts and clocks only. Each row is the slice's
    #: own share: ``solves`` is ``1``, and ``solver_instances`` is ``1`` where
    #: the slice took a new solver. Under a serial fold the first slice does
    #: and the rest are pushed values, so a later ``1`` is a slice whose data
    #: changed what a condition leaves absent; under an executor every slice
    #: builds alone and takes its own. So a slow sweep says which slice, and which phase of it.
    metrics: pl.DataFrame
    #: The spec every slice answered, as written; ``None`` only for an archive
    #: whose answer holds none.
    spec: Spec | None
    #: The data the sweep was cut from, uncut and keyed as the file declares
    #: it, as its archive holds it; ``None`` where no archive holds this
    #: sweep. A source an EachLabel axis cuts holds the axis column first.
    #: Each is stored as [`Result.sources`][specsolve._answer.result.Result.sources]
    #: holds one: a path into a directory archive, a table for a ``.zip`` and
    #: for a read, a path for a scan.
    sources: Mapping[str, Source] | None = None
    #: What cut the sources, with the ``carry=`` it chained the slices with,
    #: archived or not; ``None`` only for a sweep no ``solve_over`` made.
    #: ``sps.solve_over(sweep.spec, sweep.sources, sweep.axis)`` runs it again.
    axis: Axis | None = None
    #: ``{kind: {name: table}}``, every slice's table of a name as one, keyed,
    #: in memory or scanned off disk; a kind no slice produced is absent.
    _slices: dict[str, dict[str, pl.LazyFrame]] = field(repr=False, default_factory=dict)
    #: ``{kind: {name: reason}}`` for what some slice could not produce: a
    #: name, or the whole kind, as the duals of a mixed-integer slice.
    _reasons: Reasons = field(repr=False, default_factory=dict)
    #: ``(key, dim)`` for the labels of each window's horizon, over which the
    #: answer is stitched; ``None`` unless an [`EachWindow`][] cut the sweep.
    _horizon: pl.DataFrame | None = field(repr=False, default=None)
    #: Each [`Output`][specsolve._answer.outputs.Output] the sweep was
    #: asked for, and so carries.
    _outputs: frozenset[Output] = field(repr=False, default=frozenset())
    #: What [`evaluate`][] compiles an undeclared expression through; ``None``
    #: on a live solve's Sweep, which retains no model.
    _evaluate: Callable[[str | Mapping[str, object]], pl.DataFrame] | None = field(repr=False, default=None)

    @classmethod
    def _folded(
        cls,
        key_name: str,
        horizon: pl.DataFrame | None,
        answered: Generator[tuple[Label, Answer], None, None],
        on_disk: SliceFiles | None,
        key_dtype: pl.DataType,
        outputs: frozenset[Output],
        spec: Spec,
    ) -> Sweep:
        """Every slice's answer absorbed, in the order they arrive.

        Closing the stream releases the serial fold's model when a fold is
        abandoned. A reason a slice lacks something is kept from the first
        slice that gave one. An archived sweep reads its tables and its
        reasons off the archive, where each slice left its own before its
        record, so the slices a resume reads back are counted too.
        """
        keys: list[Label] = []
        rows: list[Record] = []
        taken: list[Metrics] = []
        tables: defaultdict[str, defaultdict[str, list[pl.LazyFrame]]] = defaultdict(lambda: defaultdict(list))
        reasons: Reasons = {}
        with closing(answered) as stream:
            for key, answer in stream:
                reasons = merged_reasons(reasons, answer.reasons)
                named = answer.sliced(key_name, key)
                assert named.metrics is not None, 'a slice is solved, and a solve always hands back its metrics'
                keys.append(key)
                rows.append(named.record)
                taken.append(named.metrics)
                if on_disk is None:
                    for kind, produced in answer.tables.items():
                        for name, table in produced.items():
                            tables[kind][name].append(with_key(table, key_name, key, key_dtype))
        keyed = pl.Series(key_name, keys, dtype=key_dtype)
        texts = [str(key) for key in keys]
        if on_disk is not None:
            slices = slice_tables(on_disk.directory, eager=False)
            reasons = read_reasons(on_disk.directory)
        else:
            slices = {
                kind: {name: pl.concat(slices).pipe(collected).lazy() for name, slices in named.items()}
                for kind, named in tables.items()
            }
        return cls(
            key_name=key_name,
            records=_rekeyed(pl.DataFrame([row._asdict() for row in rows], schema=RECORD_SCHEMA), keyed, texts),
            metrics=_rekeyed(pl.DataFrame([row._asdict() for row in taken], schema=METRICS_SCHEMA), keyed, texts),
            spec=spec,
            _slices=slices,
            _reasons=reasons,
            _horizon=horizon,
            _outputs=outputs,
        )

    @property
    def solver_settings(self) -> SolverSettings:
        """The solver and options every slice was solved with, as the keywords every solving call takes.

        ``sps.solve_over(sweep.spec, sweep.sources, sweep.axis, **sweep.solver_settings)``
        runs the sweep again on the same solver and options. Read off
        [`records`][], as [`Result.solver_settings`][specsolve._answer.result.Result.solver_settings]
        reads one answer's.

        Raises:
            SpecsolveError: The slices were solved with different settings, as a
                resumed directory archive can be, or no solve wrote them.
        """
        settings = self.records.select('solver', 'solver_options').unique(maintain_order=True)
        if settings.height != 1:
            raise SpecsolveError(
                f'the slices of this sweep were solved with {settings.height} different solver settings, so no '
                f"one setting solves it again. Read each slice's from records['solver'] and records['solver_options']."
            )
        row = settings.row(0, named=True)
        return settings_of(Provenance(solver=row['solver'], solver_options=row['solver_options']), 'this sweep')

    @property
    def keys(self) -> list[Label]:
        """Each slice's key, in slice order.

        A key is the label of an [`EachLabel`][] slice, or the first label of
        an [`EachWindow`][] window.
        """
        return self.records[self.key_name].to_list()

    def _start(self, column: str) -> dict[str, dict[str, pl.DataFrame]]:
        """This sweep's answer as tables to start a sweep cut by *column* from, keyed as [`Start`][specsolve.types.Start] is.

        The primal, and the basis where the sweep carries one, each read as
        [`scan`][] reads it: over the dimension an EachWindow sweep cut, or
        keyed by slice, the key column renamed to *column*, whose coordinates
        it holds.
        """
        rename = {} if self._horizon is not None else {self.key_name: column}
        given: dict[str, dict[str, pl.DataFrame]] = {}
        for kind in ('primal', *(sorted(BASES) if 'basis' in self._outputs else ())):
            answered, _ = self._answerable(kind, per_window=False)
            if answered:
                given[kind] = {name: self.scan(name, kind).rename(rename).pipe(collected) for name in answered}
        return given

    def _kind(self, kind: str, name: str, *, per_window: bool) -> Mapping[str, pl.LazyFrame]:
        """The tables of *kind*, as the slices produced them; refused for an output the sweep was not asked for, or for ``per_window`` where there are no windows."""
        if kind in OUTPUT_KINDS and OUTPUT_KINDS[kind].output not in self._outputs:
            raise SpecsolveError(not_requested_message(kind, name))
        if per_window and self._horizon is None:
            raise SpecsolveError(
                f'per_window=True reads an EachWindow sweep one window at a time, and this sweep was not cut '
                f'into windows: its answer already is one table per slice, keyed by {self.key_name!r}. Read '
                f'it without per_window.'
            )
        return self._slices.get(kind, {})

    def _unstitchable(self, table: pl.DataFrame | pl.LazyFrame) -> str | None:
        """Why *table*, as the slices produced it, has no answer; ``None`` where it has one.

        Only an EachWindow sweep stitches, and a table with no column of the
        windowed dimension is over no label of a window's horizon. The archive
        leaves out the file of a name this refuses, and [`to_dataset`][] leaves
        the name out, so the two agree.
        """
        if self._horizon is None or (dim := self._horizon.columns[1]) in table.collect_schema().names():
            return None
        return (
            f'this has no answer over {dim!r}: the quantity is not over the windowed dimension, so '
            f'each row covers a whole window, lookahead included under an overlapping window. Read it '
            f'with per_window=True for the value of each window, or read a quantity that keeps '
            f'{dim!r} and aggregate its answer.'
        )

    def _answered[F: (pl.DataFrame, pl.LazyFrame)](self, table: F, *, per_window: bool) -> F:
        """*table*, as the slices produced it, read the way the caller asked; lazy in, lazy out.

        An EachWindow sweep's answer is *table* without its key and its
        lookahead rows, sorted on the dimension the axis cut. Any other axis,
        and a read per window the caller has already checked, gets *table*
        unchanged.

        Raises:
            SpecsolveError: *table* is [`_unstitchable`][].
        """
        if per_window or self._horizon is None:
            return table
        if why := self._unstitchable(table):
            raise SpecsolveError(why)
        dim = self._horizon.columns[1]
        rest = [column for column in table.collect_schema().names() if column not in (self.key_name, dim, VALUE)]
        kept = table.lazy().join(self._horizon.lazy(), on=[self.key_name, dim], how='semi')
        stitched = kept.drop(self.key_name).sort(dim, *rest)
        return stitched if isinstance(table, pl.LazyFrame) else stitched.pipe(collected)  # pyrefly: ignore[bad-return]  — the branch matches the frame's own kind

    def scan(self, name: str, kind: str = 'primal', *, per_window: bool = False) -> pl.LazyFrame:
        """One name's answer as a `polars.LazyFrame`: [`primal`][], [`dual`][], [`evaluate`][] or an output, not collected.

        On a sweep whose tables lie on disk — solved with ``archive=`` a
        directory, or read by
        [`scan_archive`][specsolve._archive.scan_archive] — nothing is read
        until the table is collected, so a filter or a select runs before the
        bytes move.

        Args:
            name: A variable, a constraint or a named expression the spec
                declares, as *kind* says.
            kind: ``primal``, ``dual``, ``expression``, or an
                [`Output`][specsolve.types.Output] the sweep was asked for —
                the reader this stands in for.
            per_window: Read an EachWindow sweep one window at a time instead
                of its answer.

        Raises:
            SpecsolveError: No slice produced *name*, a *kind* that names no
                reader, an output the sweep was not asked for, or
                ``per_window`` where there are no windows to read.
        """
        kind = checked_kind(kind)
        if kind == 'expression' and not self._holds_expression(name):
            return self.evaluate(name, per_window=per_window).lazy()
        produced = self._kind(kind, name, per_window=per_window)
        if (table := produced.get(name)) is None:
            absent = named_reasons(self._reasons, kind).get(name) or _whole_kind_absent(
                kind, produced, self._reasons, self.records
            )
            raise SpecsolveError(absent or _nothing_to_read(ENTRIES[kind], name, produced, self.records))
        return self._answered(table, per_window=per_window)

    def primal(self, name: str, *, per_window: bool = False) -> pl.DataFrame:
        """One variable's answer.

        A slice that reached no solution contributes no rows, so this can be
        shorter than the sweep; [`records`][] is one row per slice always.

        Args:
            name: A variable the sweep's spec declares.
            per_window: Read an EachWindow sweep one window at a time instead
                of its answer.

        Raises:
            SpecsolveError: No slice of the sweep produced *name*; a variable
                that is not over an EachWindow sweep's windowed dimension,
                which has an answer only per window; or ``per_window`` on a
                sweep that was not cut into windows.
        """
        return self.scan(name, 'primal', per_window=per_window).pipe(collected)

    def dual(self, name: str, *, per_window: bool = False) -> pl.DataFrame:
        """One constraint's shadow prices.

        [`primal`][]'s shape and arguments. A slice whose model had an
        integer variable contributes no duals. In the answer of an EachWindow
        sweep each coordinate carries the price of the window whose horizon
        holds it, never a blend of several.

        Raises:
            SpecsolveError: No slice produced duals for *name* — the message says
                which of the two it was — or as [`primal`][] raises.
        """
        return self.scan(name, 'dual', per_window=per_window).pipe(collected)

    def activity(self, name: str, *, per_window: bool = False) -> pl.DataFrame:
        """The value of one constraint's terms at every slice's solution.

        [`primal`][]'s shape and arguments, and carried only where the sweep
        was asked for it with ``outputs={'activity'}``. In the answer of an
        EachWindow sweep each coordinate carries the window whose horizon
        holds it.

        Raises:
            SpecsolveError: The sweep was not asked for its activity, or as
                [`primal`][] raises.
        """
        return self.scan(name, 'activity', per_window=per_window).pipe(collected)

    def slack(self, name: str, *, per_window: bool = False) -> pl.DataFrame:
        """One constraint's distance to binding at every slice's solution.

        [`primal`][]'s shape and arguments, and
        [`Result.slack`][specsolve._answer.result.Result.slack]'s sign.
        Carried only where the sweep was asked for it with
        ``outputs={'slack'}``.

        Raises:
            SpecsolveError: The sweep was not asked for its slack, or as
                [`primal`][] raises.
        """
        return self.scan(name, 'slack', per_window=per_window).pipe(collected)

    def reduced_cost(self, name: str, *, per_window: bool = False) -> pl.DataFrame:
        """One variable's reduced costs at every slice's solution.

        [`primal`][]'s shape and arguments, and
        [`Result.reduced_cost`][specsolve._answer.result.Result.reduced_cost]'s
        sign. Carried only where the sweep was asked for it with
        ``outputs={'reduced_cost'}``. A slice whose model had an integer
        variable contributes none, as it contributes no duals.

        Raises:
            SpecsolveError: The sweep was not asked for reduced costs, no
                slice produced them — the message says why — or as
                [`primal`][] raises.
        """
        return self.scan(name, 'reduced_cost', per_window=per_window).pipe(collected)

    def variable_basis(self, name: str, *, per_window: bool = False) -> pl.DataFrame:
        """One variable's basis status where every slice's solve ended.

        [`primal`][]'s shape and arguments, and
        [`Result.variable_basis`][specsolve._answer.result.Result.variable_basis]'s
        words. Carried only where the sweep was asked for it with
        ``outputs={'basis'}``. A slice that ended on no basis contributes
        none.

        Raises:
            SpecsolveError: The sweep was not asked for its basis, no slice
                ended on one, or as [`primal`][] raises.
        """
        return self.scan(name, 'variable_basis', per_window=per_window).pipe(collected)

    def constraint_basis(self, name: str, *, per_window: bool = False) -> pl.DataFrame:
        """One constraint's basis status where every slice's solve ended.

        [`primal`][]'s shape and arguments, and
        [`Result.constraint_basis`][specsolve._answer.result.Result.constraint_basis]'s
        words. Carried only where the sweep was asked for it with
        ``outputs={'basis'}``. A slice that ended on no basis contributes
        none.

        Raises:
            SpecsolveError: The sweep was not asked for its basis, no slice
                ended on one, or as [`primal`][] raises.
        """
        return self.scan(name, 'constraint_basis', per_window=per_window).pipe(collected)

    def evaluate(self, expression: str | Mapping[str, object], *, per_window: bool = False) -> pl.DataFrame:
        """The value of *expression* at every slice's solution, as an answer.

        [`evaluate`][specsolve._answer.result.Result.evaluate] over the
        sweep, with [`primal`][]'s shape. A declared name is read from what
        the sweep holds, live or off disk. Anything else is valued at each
        slice's own solution with no re-solve, which needs the spec, sources
        and axis the sweep [`read_archive`][specsolve._archive.read_archive]
        hands back carries; a Sweep a live solve returned retains no model. An
        expression over a parameter the sweep **carried** is refused, that
        value being a previous slice's answer rather than stored data.

        In an EachWindow sweep's answer each coordinate carries the value of
        the window whose horizon holds it, so a sum does not double-count the
        lookahead.

        Args:
            expression: A declared name, an expression string, or the ``cases:``
                mapping, as one ``expressions:`` entry takes.
            per_window: Read an EachWindow sweep one window at a time instead
                of its answer.

        Raises:
            SpecsolveError: No slice produced a declared *expression* (an
                evaluation that failed on every slice carries its own reason);
                an undeclared expression on a Sweep with no model behind it, or
                one that reads a parameter the sweep carried; a quantity
                reduced over an EachWindow sweep's windowed dimension, which
                has an answer only per window; or ``per_window`` as
                [`primal`][] raises it.
            LanguageError: A construct outside the language, or a name the spec
                does not declare.
        """
        if isinstance(expression, str) and self._holds_expression(expression):
            return self.scan(expression, 'expression', per_window=per_window).pipe(collected)
        if self._evaluate is None:
            no_model = (
                'this sweep has no model behind it, so a quantity the file never named cannot be read from it: a '
                'sweep holds the values of each slice without the models that solved them. Solve it with '
                "archive=, and sps.read_archive(path) reads any expression at each slice's solution; a name "
                'the spec declares is readable either way.'
            )
            if not isinstance(expression, str):
                raise SpecsolveError(no_model)
            answered = self._slices.get('expression', {})
            raise SpecsolveError(
                f'{_nothing_to_read(ENTRIES["expression"], expression, answered, self.records)} {no_model}'
            )
        self._kind('expression', 'anything', per_window=per_window)
        return self._answered(self._evaluate(expression), per_window=per_window)

    def _holds_expression(self, name: str) -> bool:
        """Whether *name* is a declared expression the sweep holds, or one it says why it lacks."""
        return name in self._slices.get('expression', {}) or name in named_reasons(self._reasons, 'expression')

    def to_pandas(self, name: str, kind: str = 'primal', *, per_window: bool = False) -> pd.DataFrame:
        """One name's answer as a tidy `pandas.DataFrame`; [`scan`][]'s arguments.

        The name is resolved before pandas is imported, so a sweep that never
        answered *name* says so on any install.
        """
        return tidy_to_pandas(self.scan(name, kind, per_window=per_window).pipe(collected))

    def to_dataarray(self, name: str, kind: str = 'primal', *, per_window: bool = False) -> xr.DataArray:
        """One name's answer as a `xarray.DataArray`; [`to_pandas`][]'s arguments.

        An EachWindow sweep's answer is indexed by the dimension it sliced.
        Any other sweep adds the slice key as a dimension named by the axis,
        ``(scenario, …)``, and a read per window adds ``<dim>_start``; there a
        slice that reached no solution comes back NaN, as an absent coordinate
        does from ``Result``.
        """
        return tidy_to_dataarray(self.to_pandas(name, kind, per_window=per_window), name)

    def to_dataset(self, *names: str, kind: str = 'primal', per_window: bool = False) -> xr.Dataset:
        """The named answers of one *kind* as one `xarray.Dataset`; all of that kind by default.

        Args:
            names: What to include; none means every name of *kind* the
                sweep has an answer for. A name an EachWindow sweep cannot
                stitch is left out, as an archive leaves out its file; named,
                or read ``per_window``, it is read as [`primal`][] reads it.
            kind: As [`scan`][] takes it.
            per_window: Read an EachWindow sweep one window at a time instead
                of its answer.

        Raises:
            SpecsolveError: The sweep has no answer of *kind* at all — the
                message names each name it left out, and why — or as
                [`primal`][] raises.
        """
        if not names:
            kind = checked_kind(kind)
            self._kind(kind, 'anything', per_window=per_window)
            answered, left_out = self._answerable(kind, per_window=per_window)
            if not answered:
                entry = ENTRIES[kind]
                none = '\n'.join(f'  {name}: {why}' for name, why in sorted(left_out.items()))
                raise SpecsolveError(
                    _whole_kind_absent(kind, answered, self._reasons, self.records)
                    or (f'no {entry} of this sweep has an answer, and each one says why:\n{none}' if left_out else None)
                    or _nothing_to_read(entry, 'anything', answered, self.records)
                )
            names = tuple(sorted(answered))
        return tidy_to_dataset(names, lambda name: self.to_dataarray(name, kind, per_window=per_window))

    def _answerable(self, kind: str, *, per_window: bool) -> tuple[dict[str, object], dict[str, str]]:
        """Every name of *kind* there is an answer for, and why each name left out of the answer is.

        Per window, every name the windows hold. A live sweep leaves out what
        [`_unstitchable`][] refuses, which an archive's answer already lacks.
        """
        left_out = named_reasons(self._reasons, kind)
        answered: dict[str, object] = {}
        for name, table in self._slices.get(kind, {}).items():
            if not per_window and (why := self._unstitchable(table)):
                left_out[name] = why
            else:
                answered[name] = table
        return answered, left_out

    def __len__(self) -> int:
        return self.records.height


def _whole_kind_absent(
    kind: str, answered: Mapping[str, object], reasons: Reasons, records: pl.DataFrame
) -> str | None:
    """Why no slice holds *kind*: the reason a slice gave, or [`NO_BASIS`][] where slices solved and none ended on a basis."""
    if (why := whole_kind_reason(reasons, kind)) is not None:
        return why
    if kind in BASES and not answered and records['has_primal'].any():
        return NO_BASIS
    return None


def _nothing_to_read(kind: str, name: str, answered: Mapping[str, object], records: pl.DataFrame) -> str:
    """The message for *name* having no table, whether undeclared or produced by no slice.

    A sweep with no table of a kind solved nothing only where no slice left
    values: a spec that declares no expression leaves none however it solved.
    """
    conditions = ', '.join(sorted(set(records['termination_condition'].to_list())))
    if answered:
        listed = ', '.join(repr(k) for k in sorted(answered))
        return (
            f'no {kind} {name!r} in this sweep — it holds {listed}. '
            f'If the spec declares it, no slice produced one: all {records.height} terminated {conditions}.'
        )
    if solved := records['has_primal'].sum():
        return (
            f'this sweep holds no {kind} tables, though {solved} of its {records.height} slices left values '
            f'(they terminated {conditions}). If the spec declares one, no slice produced it.'
        )
    return (
        f'this sweep holds no {kind} tables at all — every one of its {records.height} slices '
        f'terminated {conditions}. The fold ran; the models did not solve. '
        f'sweep.records carries the status of each slice.'
    )


def read_sweep_answer(under: Path, *, eager: bool) -> Sweep:
    """The sweep an archive holds under *under*, its tables read into memory now where *eager*, else scanned.

    Scanned, *under* has to outlive the sweep: only the record is read until a
    reader asks for a name.

    Raises:
        LayoutError: *under* holds no ``sweep.json``, misses a record every
            fold writes, or is in a layout that has changed since it was written.
    """
    manifest = under / MANIFEST_FILE
    if not manifest.is_file():
        raise LayoutError(
            f'{str(under)!r} holds no {MANIFEST_FILE!r}, so it is not a sweep this package wrote. A single '
            f'solve writes no manifest.'
        )
    found = json.loads(manifest.read_text())
    keys = parquet.read(under / KEYS_FILE, columns=[found['key_name']]).to_series()
    rows = {}
    for file in (RECORD_FILE, METRICS_FILE):
        apart = stored(under, file, 0).parent
        if not (files := sorted(apart.glob('*.parquet'))):
            raise LayoutError(
                f'{str(under)!r} holds no slice under {apart.name!r}, so it is not a sweep this package wrote, or '
                f'its first slice never landed. Every record here is written as the fold goes, one file per slice, '
                f'whether or not a slice produced values.'
            )
        rows[file] = _rekeyed(pl.concat([parquet.read(path) for path in files]), keys, found['keys'])
    return Sweep(
        key_name=keys.name,
        records=rows[RECORD_FILE],
        metrics=rows[METRICS_FILE],
        spec=read_spec(under),
        _slices=slice_tables(under, eager=eager),
        _reasons=read_reasons(under),
        _outputs=read_outputs(under),
        _horizon=None if found['stitch'] is None else parquet.read(under / HORIZON_FILE).drop(RUN, strict=False),
    )


def _rekeyed(table: pl.DataFrame, keys: pl.Series, texts: Sequence[str]) -> pl.DataFrame:
    """*table* with the typed key prepended, matched on the text each row's ``slice`` holds.

    Matched rather than placed by position, so an archive an interrupted fold
    left reads back the slices it finished. *texts* are the keys as the solve
    wrote them, in the order of *keys*: an archive holds a datetime key in
    UTC, whose own text is no longer the one a record names its slice by.
    """
    return table.select(pl.col('slice').replace_strict(texts, keys, return_dtype=keys.dtype).alias(keys.name), pl.all())
