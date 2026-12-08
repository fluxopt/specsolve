"""The archive's layout: a spec, its data and its answer as a directory, or that directory zipped.

``spec.yaml``, one ``sources/<key>.parquet`` per key the file declares,
``catalog.parquet`` saying what each file holds, ``answer/`` in the answer's own layout
([`specsolve._answer.layout`][]), ``axis.json`` where the
sources are cut, and ``format.json`` stamping [`INPUTS_LAYOUT`][]. A
directory archive is read where it lies; a zip is unpacked first. Reading
one back is [`specsolve._archive`][].
"""

from __future__ import annotations

import json
import shutil
import tempfile
import zipfile
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING

import polars as pl
import polars.selectors as cs

from specsolve import _parquet as parquet
from specsolve._answer.layout import FORMAT_FILE, HORIZON_FILE, METRICS_FILE, other_layout, write_format, write_whole
from specsolve._answer.outputs import OUTPUT_KINDS
from specsolve._collect import collected
from specsolve._inputs import as_program
from specsolve._names import RESERVED_PREFIX, RUN, VALUE
from specsolve.errors import LayoutError, SpecsolveError

if TYPE_CHECKING:
    from collections.abc import Callable, Generator, Iterable, Mapping

    from mathspec.program import Program
    from mathspec.spec import Spec

    from specsolve._answer.layout import TableWriter

#: The archive's one layout. ``axis.json`` also marks a sweep archive.
SPEC_MEMBER = 'spec.yaml'
AXIS_MEMBER = 'axis.json'
SOURCES_DIR = 'sources'
ANSWER_DIR = 'answer'

#: The layout of the spec and the data an archive holds: ``spec.yaml``,
#: ``sources/`` and ``axis.json``. A change to any of them raises it; any other
#: change to what an archive writes, ``catalog.parquet`` included, raises
#: [`ANSWER_LAYOUT`][specsolve._answer.layout.ANSWER_LAYOUT] instead.
#: Stamped in the archive's own ``format.json``.
INPUTS_LAYOUT = 3


def check_the_target(out: Path, *, resumable: bool = False) -> None:
    """Refuse a directory target that already holds something, before anything is solved.

    Where *resumable*, a directory holding a sweep's ``axis.json`` is taken,
    for the sweep to check its answer is its own and resume it, unless its
    spec and sources are in another layout.
    """
    if out.suffix == '.zip' or not out.is_dir() or not any(out.iterdir()):
        return
    if resumable and (out / AXIS_MEMBER).is_file():
        if (other := other_layout(out, INPUTS_LAYOUT)) is not None:
            raise LayoutError(
                f'{str(out)!r} holds a sweep archive whose spec and sources are {other}, and this package '
                f'writes layout {INPUTS_LAYOUT}, so it does not resume it. Name a directory that does not '
                f'exist, or delete this one.'
            )
        return
    what = 'something other than a sweep archive to resume' if resumable else 'something'
    raise LayoutError(
        f'{str(out)!r} already holds {what}, and a directory archive is written into an empty directory '
        f'rather than merged into what is there. Name a directory that does not exist, or delete this one. '
        f'A .zip target is replaced instead.'
    )


def _staging_for(out: Path) -> Path:
    """A staging directory of this writer's own, beside *out*.

    One per writer, so two writers to one path do not clear each other's
    members; beside *out*, so landing it is a rename. The archive is staged
    one level down in it, so no ``<parent>/*/<member>`` glob reads it early.
    """
    out.parent.mkdir(parents=True, exist_ok=True)
    return Path(tempfile.mkdtemp(dir=out.parent, prefix=out.name + '.'))


def write_archive(
    out: Path,
    spec: Spec,
    tables: Mapping[str, pl.DataFrame | pl.LazyFrame],
    *,
    answer: Callable[[Path, TableWriter], object],
    metrics: Callable[[], pl.DataFrame],
) -> Path:
    """Write a spec, its data and one solve's answer to *out*: a directory, or one zip where the suffix is ``.zip``.

    Args:
        out: Where to write; its parent is made if it does not exist. Its
            name without ``.zip`` is the ``specsolve_run`` every table carries.
        spec: The spec as written, stored as ``spec.yaml``.
        tables: The tidy table each source stands for, keyed as the file
            declares, each written as ``sources/<key>.parquet``.
        answer: Lays the answer out in the directory it is given, writing
            each table with the writer it is given, which adds the run.
        metrics: The row ``answer/metrics.parquet`` holds, called once every
            other member is written and packed, so a clock it reads covers
            them. Appended to a zip rather than packed with the rest, since
            what packing costs is one of the clocks the row records.

    Returns:
        *out*, which lands whole or not at all.
    """
    zipped = out.suffix == '.zip'
    run = out.name.removesuffix('.zip')
    write = _writer_for(run)
    staging = _staging_for(out)
    part = staging / out.name
    tree = staging / 'tree' if zipped else part
    member = f'{ANSWER_DIR}/{METRICS_FILE}'
    try:
        _write_inputs(tree, spec, tables, None, write)
        answer(tree / ANSWER_DIR, write)
        _write_catalog(as_program(spec), tree, run, {})
        if zipped:
            _pack(tree, part)
            shutil.rmtree(tree)
        write(metrics(), tree / member)
        if zipped:
            with zipfile.ZipFile(part, 'a', compression=zipfile.ZIP_STORED) as appended:
                appended.write(tree / member, member)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    if not zipped and out.is_dir():
        out.rmdir()
    part.replace(out)
    shutil.rmtree(staging)
    return out


@contextmanager
def sweep_archive(
    out: Path,
    spec: Spec,
    tables: Mapping[str, pl.DataFrame | pl.LazyFrame],
    axis: Mapping[str, object],
    key_name: str,
) -> Generator[tuple[Path, TableWriter], None, None]:
    """A sweep's archive at *out*, open for its answer to be written into slice by slice.

    Yields the directory the answer goes in and the writer that adds the run.
    A directory archive is written where it lies: its spec, sources and axis
    first, ``axis.json`` last of them, so a resume holds the data of the run
    that finished it. ``catalog.parquet`` lands once the body ends without
    raising, so an interrupted sweep leaves a directory that reads back the
    slices it finished. A zip is staged beside *out* and packed at the end; an
    interrupted one leaves nothing, and is not resumed.

    *tables* are as [`write_archive`][] takes them, *axis* as its ``to_dict``
    writes it, and *key_name* is the column naming each slice.

    A resume is refused where *tree* holds another spec, axis or sources than
    this call passes, before anything is written: the slices on disk were
    solved from what it holds. ``sweep.json`` names the keys and not the carry
    or the lookahead, so the axis is compared as ``axis.json`` holds it. A
    source is compared as the table it is written as, without its run, rather
    than hashed: encoding it again costs what writing it did.

    Raises:
        SpecsolveError: A resume from a spec, an axis or a source that differs, each named.
    """
    zipped = out.suffix == '.zip'
    run = out.name.removesuffix('.zip')
    write = _writer_for(run)
    staging = _staging_for(out) if zipped else None
    tree = out if staging is None else staging / 'tree'
    try:
        if staging is None and (tree / AXIS_MEMBER).is_file():
            differ = [SPEC_MEMBER] if (tree / SPEC_MEMBER).read_text() != spec.to_yaml() else []
            stored_axis, asked_axis = json.loads((tree / AXIS_MEMBER).read_text()), json.loads(json.dumps(axis))
            if stored_axis != asked_axis:
                differ.append(f'{AXIS_MEMBER} (holding {stored_axis}, and this call asks for {asked_axis})')
            stored = {member.stem: member for member in (tree / SOURCES_DIR).glob('*.parquet')}
            differ += [
                f'{SOURCES_DIR}/{name}.parquet'
                for name in sorted(stored.keys() | tables.keys())
                if name not in stored
                or name not in tables
                or not parquet.read(stored[name]).drop(RUN, strict=False).equals(tables[name].lazy().pipe(collected))
            ]
            if differ:
                raise SpecsolveError(
                    f'{str(tree)!r} holds this sweep solved from other inputs than this call passes: '
                    f'{", ".join(differ)} differ, and the slices it holds were solved from what it holds. Archive '
                    f'to a new directory, or delete this one to solve it again.'
                )
        else:
            _write_inputs(tree, spec, tables, axis, write)
        yield tree / ANSWER_DIR, write
        dim = str(axis['dim'])
        _write_catalog(as_program(spec), tree, run, {dim: dim, key_name: dim})
        if staging is not None:
            _pack(tree, staging / out.name)
            (staging / out.name).replace(out)
    finally:
        if staging is not None:
            shutil.rmtree(staging, ignore_errors=True)


def _writer_for(run: str) -> TableWriter:
    """The writer that lands a table whole as an archive named *run* holds it: in types parquet readers agree on, with [`RUN`][] set to *run*.

    An unsigned integer up to ``UInt32`` becomes ``Int64``; ``UInt64`` stays,
    as ``Int64`` cannot hold it. A timestamp in a time zone becomes the same
    instant in UTC.
    """

    def write(table: pl.DataFrame | pl.LazyFrame, path: Path) -> None:
        archived = table.lazy().with_columns(
            cs.by_dtype(pl.UInt8, pl.UInt16, pl.UInt32).cast(pl.Int64),
            cs.datetime(time_zone='*').dt.convert_time_zone('UTC'),
            pl.lit(run, dtype=pl.String).alias(RUN),
        )
        write_whole(archived, path)

    return write


def _write_inputs(
    tree: Path,
    spec: Spec,
    tables: Mapping[str, pl.DataFrame | pl.LazyFrame],
    axis: Mapping[str, object] | None,
    write: TableWriter,
) -> None:
    """The stamp, ``spec.yaml``, ``sources/`` and, for a sweep, ``axis.json``, into *tree*."""
    (tree / SOURCES_DIR).mkdir(parents=True, exist_ok=True)
    write_format(tree, layout=INPUTS_LAYOUT)
    (tree / SPEC_MEMBER).write_bytes(spec.to_yaml().encode())
    for name, source in tables.items():
        write(source, tree / SOURCES_DIR / f'{name}.parquet')
    if axis is not None:
        (tree / AXIS_MEMBER).write_text(json.dumps(axis))


def carried_sources(
    out: Path, tables: Mapping[str, pl.DataFrame | pl.LazyFrame]
) -> dict[str, Path] | dict[str, pl.DataFrame | pl.LazyFrame]:
    """The sources an answer archived at *out* carries: the path to each member of a directory, *tables* for a zip.

    A zip has no member a path reaches, so its answer holds the tables it was
    written from, which are in memory already; a directory's holds none of them.
    """
    if out.suffix == '.zip':
        return dict(tables)
    return {name: out / SOURCES_DIR / f'{name}.parquet' for name in tables}


def _write_catalog(program: Program, tree: Path, run: str, axis_dims: Mapping[str, str]) -> None:
    """``catalog.parquet``: what each file of *tree* holds, one row per column of labels as the file is written.

    ``path`` and ``column`` are the key, because a constraint may share its
    name with a parameter. A file is one name's, or a sweep's directory of
    slices, whose first slice is read. A column's dimension is the one the spec
    declares for it, else the one *axis_dims* gives for a sweep's columns,
    else the dimension of its own name. A name with no file has no row, and
    ``answer/horizon.parquet``, where a sweep cut windows, has its own though
    the spec declares nothing for it.
    """
    under = {
        'dimension': [SOURCES_DIR],
        'relation': [SOURCES_DIR],
        'parameter': [SOURCES_DIR],
        'variable': [f'{ANSWER_DIR}/primal'],
        'constraint': [f'{ANSWER_DIR}/dual'],
        'expression': [f'{ANSWER_DIR}/expression'],
    }
    for kind, carried in OUTPUT_KINDS.items():
        under[carried.per].append(f'{ANSWER_DIR}/{kind}')
    declared: list[tuple[str, str, str | None, str | None, Iterable[tuple[str, str]]]] = [
        *((name, 'dimension', d.description, d.dtype, [(name, name)]) for name, d in program.dimensions.items()),
        *((name, 'relation', r.description, None, r.columns) for name, r in program.relations.items()),
        *(
            (name, 'parameter', p.description, p.dtype, [(d, d) for d in p.dims])
            for name, p in program.parameters.items()
        ),
    ]
    for kind, entries in (
        ('variable', program.variables),
        ('constraint', program.constraints),
        ('expression', program.expressions),
    ):
        declared += [
            (name, kind, entry.description, None, [(d, d) for d in entry.dims]) for name, entry in entries.items()
        ]
    files = [
        (path, name, kind, description, dtype, dict(columns))
        for name, kind, description, dtype, columns in declared
        for directory in under[kind]
        for path in (f'{directory}/{name}.parquet', f'{directory}/{name}')
        if (tree / path).exists()
    ]
    horizon = f'{ANSWER_DIR}/{HORIZON_FILE}'
    if (tree / horizon).is_file():
        why = "the labels of the windowed dimension in each window's horizon, by window"
        files.append((horizon, 'horizon', 'window', why, None, {}))
    named = {name: name for name in program.dimensions}
    rows: list[tuple[object, ...]] = []
    for path, name, kind, description, dtype, columns in files:
        file = tree / path
        written = parquet.columns(min(file.glob('*.parquet')) if file.is_dir() else file)
        labels = [column for column in written if column != VALUE and not column.startswith(RESERVED_PREFIX)]
        dims = {**named, **axis_dims, **columns}
        head = (run, path, name, kind, description, dtype)
        rows.extend([(*head, column, dims.get(column)) for column in labels] or [(*head, None, None)])
    schema = dict.fromkeys((RUN, 'path', 'name', 'kind', 'description', 'dtype', 'column', 'dim'), pl.String)
    write_whole(pl.DataFrame(rows, schema=schema, orient='row').sort('path', 'column'), tree / 'catalog.parquet')


def _pack(tree: Path, into: Path) -> None:
    """*tree* as one zip at *into*, its members stored rather than compressed, parquet being compressed already."""
    with zipfile.ZipFile(into, 'w', compression=zipfile.ZIP_STORED) as packed:
        for file in sorted(tree.rglob('*')):
            if file.is_file():
                packed.write(file, file.relative_to(tree).as_posix())


@contextmanager
def opened(path: Path, into: str | Path | None) -> Generator[Path, None, None]:
    """Where an archive's members are on disk, for the length of the block, unpacking it first if it is a zip.

    Args:
        path: The archive, a ``.zip`` or a directory.
        into: Where to unpack a zip, made if it does not exist and kept.
            Without it a zip unpacks to a scratch directory removed when the
            block ends. Refused for a directory archive, which is read where
            it lies.

    Yields:
        *path* for a directory archive, *into* or the scratch directory for a zip.

    Raises:
        LayoutError: A member outside the layout, no ``spec.yaml``, or an
            *into* given for a directory. Nothing is unpacked.
        zipfile.BadZipFile: A file that is not a zip archive.
    """
    parquet.require('reading an archive')
    if path.is_dir():
        if into is not None:
            raise LayoutError(
                f'{str(path)!r} is a directory archive, so it is read where it lies and into= has nothing to '
                f'do. Drop into=; it is for unpacking a .zip.'
            )
        _refuse_stray_or_missing_members(
            path, (file.relative_to(path).as_posix() for file in path.rglob('*') if file.is_file())
        )
        yield path
        return
    with zipfile.ZipFile(path) as zipped, tempfile.TemporaryDirectory() as scratch:
        _refuse_stray_or_missing_members(path, (name for name in zipped.namelist() if not name.endswith('/')))
        zipped.extractall(scratch if into is None else into)
        yield Path(scratch if into is None else into)


def _refuse_stray_or_missing_members(named: Path, members: Iterable[str]) -> None:
    """Refuse anything that is not this layout, before a byte is unpacked."""
    found = sorted(members)
    strays = [
        member
        for member in found
        if member not in {SPEC_MEMBER, AXIS_MEMBER, 'catalog.parquet', FORMAT_FILE}
        and not member.startswith(f'{ANSWER_DIR}/')
        and not (member.startswith(f'{SOURCES_DIR}/') and member.endswith('.parquet') and member.count('/') == 1)
    ]
    if strays or SPEC_MEMBER not in found:
        what = f'holds {strays}' if strays else f'has no {SPEC_MEMBER!r}'
        raise LayoutError(
            f'{named} is not an archive: it {what}. One that archive= writes holds exactly '
            f"'spec.yaml', one 'sources/<key>.parquet' per key the file declares, "
            f"'catalog.parquet' saying what each file holds, 'answer/' holding what the solve returned, "
            f"'axis.json' where its sources are sliced, and 'format.json' stamping its layout."
        )
