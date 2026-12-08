"""The answer's layout on disk, a result's or a sweep's, and the writer that lands a file whole.

``<kind>/<name>.parquet`` per name, or ``<kind>/<name>/<position>.parquet``
per slice; ``record.parquet`` and ``metrics.parquet``, one row each per result
or slice; ``spec.yaml``; ``reasons.parquet`` for what is deliberately absent;
``format.json`` stamping [`ANSWER_LAYOUT`][]. A sweep adds ``sweep.json``,
``keys.parquet`` and, where it cut windows, ``horizon.parquet``. An archive
holds this under its own ``answer/``.
"""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

import polars as pl
from mathspec import to_spec

from specsolve import _parquet as parquet
from specsolve._answer import WHOLE, Answer, is_output, kinds_of
from specsolve._answer.records import METRICS_SCHEMA, RECORD_SCHEMA, Metrics, Record, installed_version
from specsolve._names import RUN
from specsolve.errors import LayoutError

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable
    from pathlib import Path

    from mathspec.spec import Spec

    from specsolve._answer import Output, Reasons

#: The layout of what an archive holds under its ``answer/``, a result's or a
#: sweep's. A change to any of them raises it. Compared, never branched on.
ANSWER_LAYOUT = 6

#: How an answer's writer puts one table at one path: [`write_whole`][], or
#: the writer an archive hands it.
type TableWriter = Callable[[pl.DataFrame | pl.LazyFrame, Path], None]


def write_format(directory: Path, outputs: Iterable[Output] | None = None, layout: int = ANSWER_LAYOUT) -> None:
    """Stamp *directory* with its layout, the specsolve that wrote it, and the outputs an answer carries; an archive's own stamp names none."""
    directory.mkdir(parents=True, exist_ok=True)
    stamp: dict[str, object] = {'layout': layout, 'specsolve': installed_version('specsolve')}
    if outputs is not None:
        stamp['outputs'] = sorted(outputs)
    (directory / 'format.json').write_text(json.dumps(stamp))


def read_outputs(directory: Path) -> frozenset[Output]:
    """The outputs the answer under *directory* carries.

    A name this package has no output for is dropped rather than refused: a
    later specsolve added it, and the rest of the answer is in this layout.
    """
    return frozenset(name for name in json.loads((directory / 'format.json').read_text())['outputs'] if is_output(name))


def other_layout(directory: Path, layout: int = ANSWER_LAYOUT) -> str | None:
    """How *directory*'s stamp differs from *layout*, as a refusal names it, or ``None`` where it does not."""
    file = directory / 'format.json'
    stamp = json.loads(file.read_text()) if file.is_file() else {}
    found = stamp.get('layout')
    if found == layout:
        return None
    writer = stamp.get('specsolve')
    which = f'in layout {found}' if found is not None else 'with no layout stamp'
    return f'{which}, written by specsolve {writer},' if writer else which


def row_of[R](row_type: Callable[..., R], file: Path) -> R:
    """The one row of *file* as *row_type*, refused where its columns are not the ones *row_type* declares."""
    columns = parquet.read(file).row(0, named=True)
    declared = set(row_type._fields)  # pyrefly: ignore[missing-attribute] — every caller passes a NamedTuple
    if (missing := sorted(declared - set(columns))) or (stray := sorted(set(columns) - declared)):
        short = f'is short of {missing}' if missing else f'holds {stray}'
        raise LayoutError(
            f'{str(file)!r} holds a saved {row_type.__name__} row that {short}, so it was written in a '
            f'layout this package does not read. The layout changes before 1.0 and '
            f'nothing reads an older one back: solve the model again and archive it.'
        )
    return row_type(**columns)


def stored(under: Path, file: str, position: int | None = None) -> Path:
    """Where *file* lies under *under*: there, or for the sweep slice at *position*, in a directory named for its stem."""
    return under / file if position is None else under / file.removesuffix('.parquet') / f'{position:06d}.parquet'


def write_spec(directory: Path, spec: Spec | None) -> None:
    """*spec* as ``spec.yaml`` in *directory*; no file where there is none."""
    if spec is not None:
        directory.mkdir(parents=True, exist_ok=True)
        (directory / 'spec.yaml').write_text(spec.to_yaml())


def read_spec(directory: Path) -> Spec | None:
    """The spec [`write_spec`][] left in *directory*, or ``None`` where it left none."""
    path = directory / 'spec.yaml'
    return to_spec(path) if path.is_file() else None


def write_reasons(directory: Path, reasons: Reasons, write: TableWriter) -> None:
    """*reasons* as ``(kind, name, reason)`` rows, no file where there are none; an empty *name* is the whole kind."""
    rows = [
        {'kind': kind, 'name': name, 'reason': why} for kind, names in reasons.items() for name, why in names.items()
    ]
    if rows:
        write(pl.DataFrame(rows), directory / 'reasons.parquet')


def read_reasons(directory: Path) -> dict[str, dict[str, str]]:
    """What [`write_reasons`][] wrote, as ``{kind: {name: reason}}``; empty where it wrote no file."""
    file = directory / 'reasons.parquet'
    rows: list[tuple[str, str, str]] = (
        parquet.read(file, columns=['kind', 'name', 'reason']).rows() if file.is_file() else []
    )
    reasons: dict[str, dict[str, str]] = {}
    for kind, name, why in rows:
        reasons.setdefault(kind, {})[name or WHOLE] = why
    return reasons


def write_answer(under: Path, answer: Answer, write: TableWriter, position: int | None = None) -> None:
    """*answer*'s tables, metrics and record under *under*, per name or, at *position*, per slice.

    The record is written last, so a slice whose record landed is whole. The
    reasons are the caller's to write: a sweep keeps one file for all slices.
    """
    for kind, tables in answer.tables.items():
        for name, table in tables.items():
            write(table, stored(under, f'{kind}/{name}.parquet', position))
    if answer.metrics is not None:
        metrics = pl.DataFrame([answer.metrics._asdict()], schema=METRICS_SCHEMA)
        write(metrics, stored(under, 'metrics.parquet', position))
    write(pl.DataFrame([answer.record._asdict()], schema=RECORD_SCHEMA), stored(under, 'record.parquet', position))


def read_answer(under: Path, *, eager: bool) -> Answer:
    """The answer one solve left under *under*, read now where *eager*, else scanned, so *under* has to outlive it.

    An archive's [`RUN`][] column is left on disk, so a table read out of one
    equals the table the solve returned.
    """
    if not (under / 'record.parquet').is_file():
        raise LayoutError(
            f"{str(under)!r} holds no 'record.parquet', so it is not an answer this package wrote. Every one "
            f'carries that record whether or not the solve produced values.'
        )
    tables: dict[str, dict[str, pl.LazyFrame]] = {}
    for kind in ('primal', 'dual', 'expression', *kinds_of(read_outputs(under))):
        files = sorted((under / kind).glob('*.parquet'))
        read = [parquet.read(file).lazy() if eager else parquet.scan(file) for file in files]
        tables[kind] = {file.stem: table.drop(RUN, strict=False) for file, table in zip(files, read, strict=True)}
    return Answer(
        row_of(Record, under / 'record.parquet'),
        row_of(Metrics, under / 'metrics.parquet'),
        tables,
        read_reasons(under),
    )


def write_whole(table: pl.DataFrame | pl.LazyFrame, path: Path) -> None:
    """*table* at *path*, written beside it and renamed into place so it arrives whole."""
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + '.part')
    parquet.write(table, part)
    part.replace(path)
