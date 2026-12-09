"""What a sweep returns: the answer over the model's own coordinates, a record per slice, and its files in an archive.

[`read_sweep_answer`][] reads one back out of an archive's ``answer/``. The
caller-facing rules are [sweeps](https://specsolve.readthedocs.io/en/latest/reference/sweeps/).
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from contextlib import closing
from dataclasses import dataclass, field, replace
from pathlib import Path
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
    consolidated,
    other_layout,
    read_outputs,
    read_reasons,
    read_spec,
    row_file,
    row_of,
    table_file,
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
from specsolve._names import InternalColumn
from specsolve._sweep.axes import Stitch, bulleted
from specsolve.errors import LayoutError, SpecsolveError

if TYPE_CHECKING:
    from collections.abc import Callable, Generator, Iterable, Mapping, Sequence

    import pandas as pd
    import xarray as xr
    from mathspec.spec import Spec

    from specsolve._answer import Reasons
    from specsolve._answer.layout import TableWriter
    from specsolve._answer.outputs import Output
    from specsolve._answer.records import SolverSettings
    from specsolve._inputs import Label, Source
    from specsolve._sweep.axes import Axis


def one_key_type(keys: Sequence[Label], key_name: str) -> pl.DataType:
    """The type every file writes *key_name* as; keys that fit no one type are refused, never coerced."""
    try:
        typed = pl.Series(keys)
    except TypeError as apart:
        kinds = sorted({type(key).__name__ for key in keys})
        raise SpecsolveError(
            f'the keys of this sweep fit no one column type ({", ".join(kinds)}), so its files could not all '
            f'write {key_name!r} as one. Every file carries the key, and a column that changes type between '
            f'them cannot be concatenated or loaded into one table. Give the labels one type in every source.'
        ) from apart
    _one_slice_per_text(keys)
    return typed.dtype


def _one_slice_per_text(keys: Sequence[Label]) -> None:
    """Refuse two keys of one text, which the record and metrics name a slice by.

    ``_rekeyed`` matches each row's ``slice`` text against the keys' text,
    when the fold ends and when an archive is read, so two keys of one text
    would fail there, after every slice has solved.
    """
    texts = Counter(str(key) for key in keys)
    repeated = [text for text, count in texts.items() if count > 1]
    if repeated:
        raise SpecsolveError(
            f'the key {repeated[0]!r} names more than one slice of this sweep, and the record names a slice '
            f'by its key as text, so those slices could not be told apart. Give each slice its own key.'
        )


def with_key[F: (pl.DataFrame, pl.LazyFrame)](table: F, key_name: str, key: Label, dtype: pl.DataType) -> F:
    """*table* with the slice key prepended as *dtype*, the whole sweep's type rather than ``pl.lit``'s."""
    return table.select(pl.lit(key, dtype=dtype).alias(key_name), pl.all())


def sweep_manifest(
    key_name: str, keys: Sequence[Label], stitch: Stitch | None, outputs: frozenset[Output]
) -> dict[str, object]:
    """What ``sweep.json`` names: the key, the keys as text, the stitch and the outputs."""
    return {
        'key_name': key_name,
        'keys': [str(key) for key in keys],
        'stitch': None if stitch is None else {'dim': stitch.dim},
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
    """A sweep's answer on disk, as an archive's ``answer/`` holds it, one file per slice and name.

    ``<kind>/<name>/<position>.parquet`` holds the keyed tables, and
    ``record/`` and ``metrics/`` the rows, which name their slice as text in
    ``slice_axis`` and ``slice``; ``keys.parquet`` holds the keys as their own
    type. ``sweep.json`` names the key, the keys and the outputs, so a
    directory answers for one sweep, and ``spec.yaml`` is the spec it answered. Every file lands whole. A slice's record file is written
    last and marks it done; ``sweep.json`` lands after the files a scan reads
    beside it and marks the directory stamped.
    """

    directory: Path
    key_name: str
    #: The key column's type, decided once over the sweep's keys, never per file.
    key_dtype: pl.DataType
    #: How each table is written: the archive's writer, which adds its run;
    #: ``None`` only where the files are read and not written.
    writer: TableWriter | None = None

    def _write(self, table: pl.DataFrame | pl.LazyFrame, path: Path) -> None:
        """*table* at *path*, through [`writer`][]."""
        assert self.writer is not None, 'only a sweep being solved writes, and it opens its files with a writer'
        self.writer(table, path)

    @classmethod
    def opened(
        cls,
        directory: str | Path,
        key_name: str,
        keys: Sequence[Label],
        key_dtype: pl.DataType,
        stitch: Stitch | None,
        outputs: frozenset[Output],
        spec: Spec,
        writer: TableWriter,
    ) -> SliceFiles:
        """The directory ready to take this sweep: stamped if it holds none, checked and never re-stamped if it does."""
        directory = Path(directory)
        files = cls(directory, key_name, key_dtype, writer)
        manifest = sweep_manifest(key_name, keys, stitch, outputs)
        record = directory / MANIFEST_FILE
        if not refuse_another_sweep(directory, manifest):
            write_format(directory, outputs)
            write_spec(directory, spec)
            files._write(pl.DataFrame([pl.Series(key_name, keys, dtype=key_dtype)]), directory / KEYS_FILE)
            if stitch is not None:
                files._write(stitch.horizon, directory / HORIZON_FILE)
            record.write_text(json.dumps(manifest))
        return files

    def done(self, position: int) -> bool:
        return row_file(self.directory, RECORD_FILE, position).exists()

    def write(self, position: int, key: Label, answer: Answer) -> Answer:
        """*answer*'s tables, keyed, and its rows on disk, and the answer with the tables released."""
        answer = answer.sliced(self.key_name, key)
        self._clear(position)
        self._keep_reasons(answer.reasons)
        keyed = {
            kind: {name: with_key(table, self.key_name, key, self.key_dtype) for name, table in produced.items()}
            for kind, produced in answer.tables.items()
        }
        write_answer(self.directory, replace(answer, tables=keyed), self._write, position)
        return replace(answer, tables={})

    def _clear(self, position: int) -> None:
        """Remove every table an earlier attempt at the slice at *position* wrote.

        A slice whose record did not land is solved again, and the retry
        writes only the tables it produced, so one the first attempt wrote and
        the retry does not would be read as part of the answer.
        """
        for kind in KINDS:
            under = self.directory / kind
            for named in under.iterdir() if under.is_dir() else []:
                table_file(self.directory, kind, named.name, position).unlink(missing_ok=True)

    def _keep_reasons(self, reasons: Reasons) -> None:
        """A slice's *reasons* for what it lacks, added to the sweep's on disk before its record lands.

        A slice read back on resume gives no reason again, so one written
        only when the fold ends is lost to a sweep that stopped before then.
        The first slice to give a reason keeps it.
        """
        if not reasons:
            return
        known = read_reasons(self.directory)
        gathered = merged_reasons(known, reasons)
        if gathered != known:
            write_reasons(self.directory, gathered, self._write)

    def read_back(self, position: int) -> Answer:
        """A done slice's record and metrics, with no tables, and with no run, as one solved now has none."""
        row = {
            **parquet.read(row_file(self.directory, RECORD_FILE, position)).row(0, named=True),
            InternalColumn.RUN: None,
        }
        metrics = {
            **parquet.read(row_file(self.directory, METRICS_FILE, position)).row(0, named=True),
            InternalColumn.RUN: None,
        }
        return Answer(row_of(Record, row, self.directory), row_of(Metrics, metrics, self.directory))

    def written(self, kind: str, position: int, names: Iterable[str]) -> dict[str, pl.DataFrame]:
        """The named tables of *kind* a done slice wrote; a name it did not write is absent."""
        found = {name: table_file(self.directory, kind, name, position) for name in names}
        return {name: parquet.read(path).drop(self.key_name) for name, path in found.items() if path.exists()}

    def tables(self, *, eager: bool) -> dict[str, dict[str, pl.LazyFrame]]:
        """``{kind: {name: table}}``, every slice's table of a name as one, keyed and in slice order.

        Only a done slice's files are read, so the tables hold the slices the
        records do. A kind or a name no done slice wrote is absent. *eager* reads the files into
        memory now, rather than as a `polars.scan_parquet` collected at the
        first read.
        """
        out: dict[str, dict[str, pl.LazyFrame]] = {}
        for kind in KINDS:
            under = self.directory / kind
            for named in sorted(under.iterdir()) if under.is_dir() else []:
                files = [file for file in sorted(named.glob('*.parquet')) if self.done(int(file.stem))]
                if not files:
                    continue
                table = parquet.read(files).lazy() if eager else parquet.scan(files)
                out.setdefault(kind, {})[named.name] = table.drop(InternalColumn.RUN, strict=False)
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
    _stitch: Stitch | None = field(repr=False, default=None)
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
        stitch: Stitch | None,
        answered: Generator[tuple[Label, Answer], None, None],
        on_disk: SliceFiles | None,
        key_dtype: pl.DataType,
        outputs: frozenset[Output],
        spec: Spec,
    ) -> Sweep:
        """Every slice's answer absorbed, in the order they arrive.

        Closing the stream releases the serial fold's model when a fold is
        abandoned. A reason a slice lacks something is kept from the first
        slice that gave one. An archived sweep reads its reasons off the
        archive, where each slice left its own before its record, so the
        slices a resume reads back are counted too.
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
                for kind, produced in answer.tables.items():
                    for name, table in produced.items():
                        tables[kind][name].append(with_key(table, key_name, key, key_dtype))
        keyed = pl.Series(key_name, keys, dtype=key_dtype)
        texts = [str(key) for key in keys]
        if on_disk is not None:
            slices = on_disk.tables(eager=False)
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
            _stitch=stitch,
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
        rename = {} if self._stitch is not None else {self.key_name: column}
        given: dict[str, dict[str, pl.DataFrame]] = {}
        for kind in ('primal', *(sorted(BASES) if 'basis' in self._outputs else ())):
            answered, _ = self._answerable(kind, per_window=False)
            if answered:
                given[kind] = {name: self.scan(name, kind).rename(rename).pipe(collected) for name in answered}
        return given

    def _refuse_per_window_without_windows(self) -> None:
        """Refuse ``per_window=True`` where there are no windows to read."""
        if self._stitch is None:
            raise SpecsolveError(
                f'per_window=True reads an EachWindow sweep one window at a time, and this sweep was not cut '
                f'into windows: its answer already is one table per slice, keyed by {self.key_name!r}. Read '
                f'it without per_window.'
            )

    def _refuse_an_unrequested_kind(self, kind: str, name: str) -> None:
        """Refuse a kind of the [`OUTPUT_KINDS`][specsolve._answer.outputs.OUTPUT_KINDS] the sweep was not asked for."""
        if kind in OUTPUT_KINDS and OUTPUT_KINDS[kind].output not in self._outputs:
            raise SpecsolveError(not_requested_message(kind, name))

    def _named(self, kind: str, name: str, *, per_window: bool) -> pl.LazyFrame:
        """*name*'s table of *kind*, lazily: the answer, or the tables per window."""
        self._refuse_an_unrequested_kind(kind, name)
        if per_window:
            self._refuse_per_window_without_windows()
        slices = self._slices.get(kind, {})
        table = slices.get(name)
        if table is None:
            absent = named_reasons(self._reasons, kind).get(name) or _whole_kind_absent(
                kind, slices, self._reasons, self.records
            )
            raise SpecsolveError(absent or _nothing_to_read(ENTRIES[kind], name, slices, self.records))
        return self._answered(table, per_window=per_window)

    def _answered[F: (pl.DataFrame, pl.LazyFrame)](self, table: F, *, per_window: bool) -> F:
        """*table*, as the slices produced it, read the way the caller asked.

        [`EachWindow`][] stitches through its [`Stitch`][]. Any other axis, and
        a read per window the caller has already checked, gets *table* unchanged.
        """
        if per_window or self._stitch is None:
            return table
        return self._stitch.restore(table, self.key_name)

    def _unstitchable(self, table: pl.DataFrame | pl.LazyFrame) -> str | None:
        """Why *table*, as the slices produced it, has no answer; ``None`` where it has one.

        Only an EachWindow sweep stitches, so only its tables can lack an
        answer. The archive leaves out the file of a name this refuses, and
        [`to_dataset`][] leaves the name out, so the two agree.
        """
        return None if self._stitch is None else self._stitch.unstitchable(table)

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
        return self._named(kind, name, per_window=per_window)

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
        return self._named('primal', name, per_window=per_window).pipe(collected)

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
        return self._named('dual', name, per_window=per_window).pipe(collected)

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
        return self._named('activity', name, per_window=per_window).pipe(collected)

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
        return self._named('slack', name, per_window=per_window).pipe(collected)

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
        return self._named('reduced_cost', name, per_window=per_window).pipe(collected)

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
        return self._named('variable_basis', name, per_window=per_window).pipe(collected)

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
        return self._named('constraint_basis', name, per_window=per_window).pipe(collected)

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
            return self._named('expression', expression, per_window=per_window).pipe(collected)
        if self._evaluate is None:
            raise SpecsolveError(self._nothing_to_evaluate(expression))
        if per_window:
            self._refuse_per_window_without_windows()
        return self._answered(self._evaluate(expression), per_window=per_window)

    def _expression_names(self) -> Mapping[str, object]:
        """The declared expressions the sweep holds."""
        return self._slices.get('expression', {})

    def _holds_expression(self, name: str) -> bool:
        """Whether *name* is a declared expression the sweep holds, or one it says why it lacks."""
        return name in self._expression_names() or name in named_reasons(self._reasons, 'expression')

    def _nothing_to_evaluate(self, expression: str | Mapping[str, object]) -> str:
        """Why a sweep with no model behind it cannot value *expression*; a string is also answered as a name.

        The way back to its models is an archive, which holds what rebuilds
        each slice. One solve of the sweep's sources is another question, and
        for a label sweep one [`tidy_sources`][specsolve._sources.tidy_sources] refuses.
        """
        no_model = (
            'this sweep has no model behind it, so a quantity the file never named cannot be read from it: a '
            'sweep holds the values of each slice without the models that solved them. Solve it with '
            "archive=, and sps.read_archive(path) reads any expression at each slice's solution; a name "
            'the spec declares is readable either way.'
        )
        if not isinstance(expression, str):
            return no_model
        return (
            f'{_nothing_to_read(ENTRIES["expression"], expression, self._expression_names(), self.records)} {no_model}'
        )

    def _table(self, name: str, kind: str, *, per_window: bool) -> pl.DataFrame:
        """*name* through the reader *kind* names."""
        kind = checked_kind(kind)
        if kind == 'expression':
            return self.evaluate(name, per_window=per_window)
        return self._named(kind, name, per_window=per_window).pipe(collected)

    def to_pandas(self, name: str, kind: str = 'primal', *, per_window: bool = False) -> pd.DataFrame:
        """One name's answer as a tidy `pandas.DataFrame`; [`scan`][]'s arguments.

        The name is resolved before pandas is imported, so a sweep that never
        answered *name* says so on any install.
        """
        return tidy_to_pandas(self._table(name, kind, per_window=per_window))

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
        answered = names or self._names_answered(kind, per_window=per_window)
        return tidy_to_dataset(answered, lambda name: self.to_dataarray(name, kind, per_window=per_window))

    def _tables_by_slice(
        self, kinds: Sequence[str] = KINDS
    ) -> list[tuple[int, Label, dict[str, dict[str, pl.DataFrame]]]]:
        """``(position, key, {kind: {name: table}})`` per slice over *kinds*, the key column dropped; a slice with no rows of a name lacks it."""
        by_key = {kind: self._by_slice(kind) for kind in kinds}
        return [
            (
                position,
                key,
                {
                    kind: {name: keyed[key] for name, keyed in names.items() if key in keyed}
                    for kind, names in by_key.items()
                },
            )
            for position, key in enumerate(self.keys)
        ]

    def _by_slice(self, kind: str) -> dict[str, dict[Label, pl.DataFrame]]:
        """``{name: {slice key: table}}`` for *kind*, the key column dropped; a slice with no rows is absent."""
        key = self.key_name
        return {
            name: {
                part[key][0]: part.drop(key) for part in table.pipe(collected).partition_by(key, maintain_order=True)
            }
            for name, table in self._slices.get(kind, {}).items()
        }

    def _names_answered(self, kind: str, *, per_window: bool) -> tuple[str, ...]:
        """Every name of *kind* there is an answer for, sorted; none at all is refused.

        Per window, every name the windows hold. A live sweep leaves out what
        ``_unstitchable`` refuses, which an archive's answer already lacks.
        """
        kind = checked_kind(kind)
        self._refuse_an_unrequested_kind(kind, 'anything')
        if per_window:
            self._refuse_per_window_without_windows()
        answered, left_out = self._answerable(kind, per_window=per_window)
        if not answered:
            absent = _whole_kind_absent(kind, answered, self._reasons, self.records) or _none_answered(
                ENTRIES[kind], left_out
            )
            raise SpecsolveError(absent or _nothing_to_read(ENTRIES[kind], 'anything', answered, self.records))
        return tuple(sorted(answered))

    def _answerable(self, kind: str, *, per_window: bool) -> tuple[dict[str, object], dict[str, str]]:
        """Every name of *kind* there is an answer for, and why each name left out of the answer is."""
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


def _none_answered(kind: str, left_out: Mapping[str, str]) -> str | None:
    """The message for a sweep whose every *kind* was left out of its answer, or ``None`` where none was."""
    if not left_out:
        return None
    return f'no {kind} of this sweep has an answer, and each one says why:\n{bulleted(dict(sorted(left_out.items())))}'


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
    opened = _opened_sweep(under)
    files = SliceFiles(under, opened.key_name, opened.records[opened.key_name].dtype)
    return replace(opened, _slices=files.tables(eager=eager))


def _opened_sweep(under: Path) -> Sweep:
    """The sweep whose manifest is under *under*: its records and reasons, and none of its tables."""
    manifest = under / MANIFEST_FILE
    if not manifest.is_file():
        raise LayoutError(
            f'{str(under)!r} holds no {MANIFEST_FILE!r}, so it is not a sweep this package wrote. A single '
            f'solve writes no manifest.'
        )
    found = json.loads(manifest.read_text())
    stitch = found['stitch']
    key_name = found['key_name']
    keys = parquet.read(under / KEYS_FILE, columns=[key_name]).to_series()
    return Sweep(
        key_name=key_name,
        records=_rekeyed(consolidated(under, RECORD_FILE), keys, found['keys']),
        metrics=_rekeyed(consolidated(under, METRICS_FILE), keys, found['keys']),
        spec=read_spec(under),
        _reasons=read_reasons(under),
        _outputs=read_outputs(under),
        _stitch=None
        if stitch is None
        else Stitch(stitch['dim'], parquet.read(under / HORIZON_FILE).drop(InternalColumn.RUN, strict=False)),
    )


def _rekeyed(table: pl.DataFrame, keys: pl.Series, texts: Sequence[str]) -> pl.DataFrame:
    """*table* with the typed key prepended, matched on the text each row's ``slice`` holds.

    Matched rather than placed by position, so an archive an interrupted fold
    left reads back the slices it finished. *texts* are the keys as the solve
    wrote them, in the order of *keys*: an archive holds a datetime key in
    UTC, whose own text is no longer the one a record names its slice by.
    """
    return table.select(pl.col('slice').replace_strict(texts, keys, return_dtype=keys.dtype).alias(keys.name), pl.all())
