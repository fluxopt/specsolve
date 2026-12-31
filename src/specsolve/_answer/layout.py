"""The answer's layout on disk, a result's or a sweep's, and the writer that lands a file whole.

``<kind>/<name>.parquet`` per name, or ``<kind>/<name>/<position>.parquet``
per slice; ``record.parquet`` and ``metrics.parquet``, one row each per result
or slice; ``reasons.parquet`` for what is deliberately absent;
``format.json`` stamping [`ANSWER_LAYOUT`][]. A sweep adds ``sweep.json``,
``keys.parquet`` and, where it cut windows, ``horizon.parquet``. An archive
holds this under its own ``answer/``, beside the ``spec.yaml`` the answer came
from.
"""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

import polars as pl
import polars.selectors as cs

from specsolve import _parquet as parquet
from specsolve._answer import ENTRIES, OUTPUTS, WHOLE, Answer, kinds_of
from specsolve._answer.records import METRICS_SCHEMA, RECORD_SCHEMA, Metrics, Record, installed_version
from specsolve._collect import collected
from specsolve._names import PublicColumn
from specsolve.errors import LayoutError

if TYPE_CHECKING:
    from collections.abc import Collection, Iterable, Sequence
    from pathlib import Path

    from mathspec.program import Program

    from specsolve._answer import Output, Reasons

#: The layout of what an archive holds under its ``answer/``, a result's or a
#: sweep's. A change to any of them raises it. Compared, never branched on.
ANSWER_LAYOUT = 9
FORMAT_FILE = 'format.json'

#: The three files beside the tables: how the solve terminated, what reaching
#: it cost, and the reasons behind whatever is deliberately not there.
RECORD_FILE = 'record.parquet'
METRICS_FILE = 'metrics.parquet'
REASONS_FILE = 'reasons.parquet'
#: A sweep's manifest, its keys as their own type, and the coordinates
#: of each window's horizon.
MANIFEST_FILE = 'sweep.json'
KEYS_FILE = 'keys.parquet'
HORIZON_FILE = 'horizon.parquet'


def write_format(directory: Path, outputs: Iterable[Output] | None = None, layout: int = ANSWER_LAYOUT) -> None:
    """Stamp *directory* with its layout, the specsolve that wrote it, and the outputs an answer carries; an archive's own stamp names none."""
    directory.mkdir(parents=True, exist_ok=True)
    stamp: dict[str, object] = {'layout': layout, 'specsolve': installed_version('specsolve')}
    if outputs is not None:
        stamp['outputs'] = sorted(outputs)
    (directory / FORMAT_FILE).write_text(json.dumps(stamp))


def read_outputs(directory: Path) -> frozenset[Output]:
    """The outputs the answer under *directory* carries.

    A name this package has no output for is dropped rather than refused: a
    later specsolve added it, and the rest of the answer is in this layout.
    """
    return frozenset(OUTPUTS).intersection(json.loads((directory / FORMAT_FILE).read_text())['outputs'])


def other_layout(directory: Path, layout: int = ANSWER_LAYOUT) -> str | None:
    """How *directory*'s stamp differs from *layout*, as a refusal names it, or ``None`` where it does not."""
    file = directory / FORMAT_FILE
    stamp = json.loads(file.read_text()) if file.is_file() else {}
    found = stamp.get('layout')
    if found == layout:
        return None
    writer = stamp.get('specsolve')
    which = f'in layout {found}' if found is not None else 'with no layout stamp'
    return f'{which}, written by specsolve {writer},' if writer else which


def _refuse_short(file: Path, columns: Collection[str], needed: Iterable[str]) -> None:
    """Refuse *file*, whose columns are *columns*, where it is short of one *needed* to read it."""
    if missing := [column for column in needed if column not in columns]:
        raise LayoutError(
            f'{str(file)!r} is short of {missing}, which specsolve needs to read this archive. Put the missing '
            f'column back, or solve the model again and archive it.'
        )


def table_at(files: Sequence[Path], needed: Sequence[str], *, eager: bool) -> pl.LazyFrame:
    """The *needed* columns of the one table *files* make up, any other column a file has left unread.

    Read now where *eager*, and then every file short of a column is refused by
    name. Scanned, only the first file is opened, so a sweep of many slices
    opens one per table, and polars refuses a later one at the collect.
    """
    for file in files if eager else files[:1]:
        _refuse_short(file, parquet.columns_of(file), needed)
    table = parquet.scan(files, columns=needed)
    return table.pipe(collected).lazy() if eager else table


def entry_columns(program: Program, kind: str) -> dict[str, tuple[str, ...]]:
    """The columns each table of *kind* is read by, by name: the dimensions *program* declares the entry over, then its value."""
    entries = {
        'variable': program.variables,
        'constraint': program.constraints,
        'named expression': program.expressions,
    }
    return {name: (*entry.dims, PublicColumn.VALUE) for name, entry in entries[ENTRIES[kind]].items()}


def row_at(file: Path, row_type: type[Record] | type[Metrics]) -> pl.DataFrame:
    """The one row of *file* with the columns of *row_type*, refused where it is short of one."""
    row = parquet.read(file)
    _refuse_short(file, row.columns, row_type._fields)
    return row.select(row_type._fields)


def row_of[R: (Record, Metrics)](row_type: type[R], file: Path) -> R:
    """The one row of *file* as a *row_type*, by [`row_at`][]'s rule."""
    return row_type(**row_at(file, row_type).row(0, named=True))


def stored(under: Path, file: str, position: int | None = None) -> Path:
    """Where *file* lies under *under*: there, or for the sweep slice at *position*, in a directory named for its stem."""
    return under / file if position is None else under / file.removesuffix('.parquet') / f'{position:06d}.parquet'


def write_reasons(directory: Path, reasons: Reasons) -> None:
    """*reasons* as ``(kind, name, reason)`` rows, no file where there are none; an empty *name* is the whole kind."""
    rows = [
        {'kind': kind, 'name': name, 'reason': why} for kind, names in reasons.items() for name, why in names.items()
    ]
    if rows:
        write_whole(pl.DataFrame(rows), directory / REASONS_FILE)


def read_reasons(directory: Path) -> dict[str, dict[str, str]]:
    """What [`write_reasons`][] wrote, as ``{kind: {name: reason}}``; empty where it wrote no file."""
    file = directory / REASONS_FILE
    rows: list[tuple[str, str, str]] = (
        table_at([file], ['kind', 'name', 'reason'], eager=True).pipe(collected).rows() if file.is_file() else []
    )
    reasons: dict[str, dict[str, str]] = {}
    for kind, name, why in rows:
        reasons.setdefault(kind, {})[name or WHOLE] = why
    return reasons


def write_answer(under: Path, answer: Answer, position: int | None = None) -> None:
    """*answer*'s tables, metrics and record under *under*, per name or, at *position*, per slice.

    The record is written last, so a slice whose record landed is whole. The
    reasons are the caller's to write: a sweep keeps one file for all slices.
    """
    for kind, tables in answer.tables.items():
        for name, table in tables.items():
            write_whole(table, stored(under, f'{kind}/{name}.parquet', position))
    if answer.metrics is not None:
        metrics = pl.DataFrame([answer.metrics._asdict()], schema=METRICS_SCHEMA)
        write_whole(metrics, stored(under, METRICS_FILE, position))
    write_whole(pl.DataFrame([answer.record._asdict()], schema=RECORD_SCHEMA), stored(under, RECORD_FILE, position))


def read_answer(under: Path, program: Program, position: int | None = None, *, eager: bool) -> Answer:
    """The answer to *program* one solve, or the sweep slice at *position*, left under *under*, read now where *eager*, else scanned, so *under* has to outlive it.

    A table is read by its [`entry_columns`][], so it equals the one the solve
    returned. A sweep keeps its reasons in one file, so a slice's answer has
    every slice's.
    """
    record = stored(under, RECORD_FILE, position)
    if not record.is_file():
        raise LayoutError(
            f'{str(under)!r} holds no {RECORD_FILE!r}, so it is not an answer this package wrote. Every one '
            f'carries that record whether or not the solve produced values.'
        )
    tables: dict[str, dict[str, pl.LazyFrame]] = {}
    for kind in ('primal', 'dual', 'expression', *kinds_of(read_outputs(under))):
        tables[kind] = {
            name: table_at([file], columns, eager=eager)
            for name, columns in sorted(entry_columns(program, kind).items())
            if (file := stored(under, f'{kind}/{name}.parquet', position)).is_file()
        }
    return Answer(
        row_of(Record, record),
        row_of(Metrics, stored(under, METRICS_FILE, position)),
        tables,
        read_reasons(under),
    )


def write_whole(table: pl.DataFrame | pl.LazyFrame, path: Path) -> None:
    """*table* at *path* as [`as_written`][] types it, written beside it and renamed into place so it arrives whole."""
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + '.part')
    parquet.write(as_written(table), part)
    part.replace(path)


def as_written(table: pl.DataFrame | pl.LazyFrame) -> pl.LazyFrame:
    """*table* in the types an archive holds it in, which parquet readers agree on.

    An unsigned integer up to ``UInt32`` becomes ``Int64``; ``UInt64`` stays,
    as ``Int64`` cannot hold it. A timestamp in a time zone becomes UTC.
    """
    return table.lazy().with_columns(
        cs.by_dtype(pl.UInt8, pl.UInt16, pl.UInt32).cast(pl.Int64),
        cs.datetime(time_zone='*').dt.convert_time_zone('UTC'),
    )
