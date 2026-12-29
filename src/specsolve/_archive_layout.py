"""The archive's layout: a spec, its data and its answer as a directory, or that directory zipped.

``spec.yaml``, one ``sources/<key>.parquet`` per key the file declares,
``catalog.parquet`` saying what each file holds, ``answer/`` in
[`specsolve._answer.layout`][], ``axis.json`` where the sources are cut, and
``format.json`` stamping [`INPUTS_LAYOUT`][]. Reading one back is
[`specsolve._archive`][].
"""

from __future__ import annotations

import json
import shutil
import tempfile
import zipfile
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import polars as pl
import polars.selectors as cs

from specsolve import _parquet as parquet
from specsolve._answer import ENTRIES
from specsolve._answer.layout import (
    ANSWER_LAYOUT,
    FORMAT_FILE,
    HORIZON_FILE,
    KEYS_FILE,
    MANIFEST_FILE,
    METRICS_FILE,
    other_layout,
    write_format,
    write_whole,
)
from specsolve._collect import collected
from specsolve._inputs import as_program
from specsolve._names import RESERVED_PREFIX, InternalColumn, PublicColumn
from specsolve._sources import table_sources
from specsolve.errors import LayoutError, SpecsolveError

if TYPE_CHECKING:
    from collections.abc import Callable, Generator, Iterator, Mapping, Sequence

    from mathspec.program import Program
    from mathspec.spec import Spec

    from specsolve._answer import Output
    from specsolve._answer.layout import TableWriter
    from specsolve._sweep.axes import Stitch

#: The layout of the spec and the data an archive holds: ``spec.yaml``,
#: ``sources/`` and ``axis.json``. A change to any of them raises it; any other
#: change to what an archive writes, ``catalog.parquet`` included, raises
#: [`ANSWER_LAYOUT`][specsolve._answer.layout.ANSWER_LAYOUT] instead.
#: Stamped in the archive's own ``format.json``.
INPUTS_LAYOUT = 6

#: The archive's one layout. ``axis.json`` also marks a sweep archive.
SPEC_MEMBER = 'spec.yaml'
AXIS_MEMBER = 'axis.json'
CATALOG_MEMBER = 'catalog.parquet'
SOURCES_DIR = 'sources'
ANSWER_DIR = 'answer'


def check_the_target(out: Path, *, resumable: bool = False) -> None:
    """Refuse a directory target that already holds something, before anything is solved.

    Where *resumable*, a directory holding a sweep's ``axis.json`` in this
    layout is taken, for the sweep to check it is its own and resume it.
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
    """A staging directory of this writer's own, beside *out*, so landing it is a rename.

    One per writer, so two writers to one path do not clear each other's
    members. The archive is staged one level down in it, so no
    ``<parent>/*/<member>`` glob reads it early.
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
    """Write a spec, its data and one solve's answer to *out*, a directory or a ``.zip``, landing whole or not at all.

    *out*'s name without ``.zip`` is the run every table carries. *answer*
    lays the answer out with the writer it is given. *metrics* is called once
    every other member is written and packed, so a clock it reads covers them;
    it is appended to a zip, since what packing costs is one of its clocks.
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
    keys: pl.Series,
    stitch: Stitch | None,
    outputs: frozenset[Output],
) -> Generator[tuple[Path, TableWriter], None, None]:
    """A sweep's archive at *out*, yielding its stamped answer directory and the writer that adds the run.

    The caller asks [`refuse_another_sweep`][] of *out* before it tidies
    *tables*. A directory archive is written where it lies, ``axis.json`` last
    of its inputs, so a resume holds the data of the run that finished it, and
    ``catalog.parquet`` lands once the body ends without raising. A zip is
    staged and packed at the end; an interrupted one leaves nothing.
    ``sweep.json`` lands after the files a scan reads beside it.
    """
    zipped = out.suffix == '.zip'
    run = out.name.removesuffix('.zip')
    write = _writer_for(run)
    staging = _staging_for(out) if zipped else None
    tree = out if staging is None else staging / 'tree'
    answer = tree / ANSWER_DIR
    manifest = _sweep_manifest(keys, stitch, outputs)
    stamped = (answer / MANIFEST_FILE).exists()
    try:
        _refuse_other_inputs(tree, spec, tables, axis)
        if not (tree / AXIS_MEMBER).is_file():
            _write_inputs(tree, spec, tables, axis, write)
        if not stamped:
            write_format(answer, outputs)
            write(keys.to_frame(), answer / KEYS_FILE)
            if stitch is not None:
                write(stitch.horizon, answer / HORIZON_FILE)
            (answer / MANIFEST_FILE).write_text(json.dumps(manifest))
        yield answer, write
        dim = str(axis['dim'])
        _write_catalog(as_program(spec), tree, run, {dim: dim, keys.name: dim})
        if staging is not None:
            _pack(tree, staging / out.name)
            (staging / out.name).replace(out)
    finally:
        if staging is not None:
            shutil.rmtree(staging, ignore_errors=True)


def _sweep_manifest(keys: pl.Series, stitch: Stitch | None, outputs: frozenset[Output]) -> dict[str, object]:
    """What ``sweep.json`` names: the key, the keys as text, the stitched dimension and the outputs."""
    return {
        'key_name': keys.name,
        'keys': [str(key) for key in keys.to_list()],
        'stitch': None if stitch is None else {'dim': stitch.dim},
        'outputs': sorted(outputs),
    }


def refuse_another_sweep(out: Path, keys: pl.Series, stitch: Stitch | None, outputs: frozenset[Output]) -> None:
    """Refuse a resume into the directory *out* whose answer holds another sweep, or this one in another layout or outputs.

    Asked before the sources are tidied and anything is written, so a refused
    directory is left as it was found. A zip is staged afresh, and holds none.
    """
    answer = out / ANSWER_DIR
    if out.suffix == '.zip' or not (answer / MANIFEST_FILE).exists():
        return
    manifest = _sweep_manifest(keys, stitch, outputs)
    if (other := other_layout(answer)) is not None:
        raise LayoutError(
            f'{str(answer)!r} holds a sweep answer {other} and this package writes layout {ANSWER_LAYOUT}, '
            f'so it does not resume it. The layout changes before 1.0 and nothing reads another one back: '
            f'point archive= at an empty directory, or delete this one to solve it again.'
        )
    found = json.loads((answer / MANIFEST_FILE).read_text())
    if {**found, 'outputs': None} != {**manifest, 'outputs': None}:
        raise SpecsolveError(
            f'{str(answer)!r} holds a sweep keyed by {found["key_name"]!r} over {found["keys"]}, and '
            f'this one is keyed by {manifest["key_name"]!r} over {manifest["keys"]}. An archive holds one '
            f'sweep: point archive= at an empty directory, or delete this one to solve it again.'
        )
    if found['outputs'] != manifest['outputs']:
        raise SpecsolveError(
            f'{str(answer)!r} holds this sweep solved with outputs={found["outputs"]}, and this '
            f'run asks for outputs={manifest["outputs"]}. A slice on disk carries only what it was '
            f'solved with, so the two could not be read as one sweep: ask for the same outputs to '
            f'resume it, or point archive= at an empty directory.'
        )


def _refuse_other_inputs(
    tree: Path, spec: Spec, tables: Mapping[str, pl.DataFrame | pl.LazyFrame], axis: Mapping[str, object]
) -> None:
    """Refuse a resume of the sweep archived at *tree* from another spec, axis or sources than it holds.

    The slices on disk were solved from what *tree* holds. A source is
    compared as the table it is written as, since hashing it costs what
    writing it did.
    """
    if not (tree / AXIS_MEMBER).is_file():
        return
    differ = [SPEC_MEMBER] if (tree / SPEC_MEMBER).read_text() != spec.to_yaml() else []
    stored_axis, asked_axis = json.loads((tree / AXIS_MEMBER).read_text()), json.loads(json.dumps(axis))
    if stored_axis != asked_axis:
        differ.append(f'{AXIS_MEMBER} (holding {stored_axis}, and this call asks for {asked_axis})')
    stored = {member.stem: member for member in (tree / SOURCES_DIR).glob('*.parquet')}
    differ += [
        f'{SOURCES_DIR}/{name}.parquet'
        for name in sorted(stored.keys() | tables.keys())
        if name not in stored.keys() & tables.keys()
        or not parquet.read(stored[name])
        .drop(InternalColumn.RUN, strict=False)
        .equals(tables[name].lazy().pipe(collected))
    ]
    if differ:
        raise SpecsolveError(
            f'{str(tree)!r} holds this sweep solved from other inputs than this call passes: '
            f'{", ".join(differ)} differ, and the slices it holds were solved from what it holds. Archive '
            f'to a new directory, or delete this one to solve it again.'
        )


def _writer_for(run: str) -> TableWriter:
    """The writer that lands a table whole with [`InternalColumn.RUN`][] set to *run*, in types parquet readers agree on.

    An unsigned integer up to ``UInt32`` becomes ``Int64``; ``UInt64`` stays,
    as ``Int64`` cannot hold it. A timestamp in a time zone becomes UTC.
    """

    def write(table: pl.DataFrame | pl.LazyFrame, path: Path) -> None:
        archived = table.lazy().with_columns(
            cs.by_dtype(pl.UInt8, pl.UInt16, pl.UInt32).cast(pl.Int64),
            cs.datetime(time_zone='*').dt.convert_time_zone('UTC'),
            pl.lit(run, dtype=pl.String).alias(InternalColumn.RUN),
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
    """The sources an answer archived at *out* carries: the path to each member of a directory, *tables* for a zip, which no path reaches."""
    if out.suffix == '.zip':
        return dict(tables)
    return {name: out / SOURCES_DIR / f'{name}.parquet' for name in tables}


@dataclass(frozen=True)
class _Cataloged:
    """What the catalog says of one file: the name and kind it is written for, and the dimension of each column the spec declares."""

    name: str
    kind: str
    description: str | None
    dtype: str | None
    dims: Mapping[str, str]


def _write_catalog(program: Program, tree: Path, run: str, axis_dims: Mapping[str, str]) -> None:
    """``catalog.parquet``: what each file of *tree* holds, one row per column of labels as the file is written.

    ``path`` and ``column`` are the key, because a constraint may share its
    name with a parameter. A sweep's directory of slices is read off its first
    slice. A column's dimension is the one the spec declares for it, else the
    one *axis_dims* gives.
    ``answer/horizon.parquet`` has a row though the spec declares nothing for it.
    """
    files = _catalog_files(program, tree)
    horizon = f'{ANSWER_DIR}/{HORIZON_FILE}'
    if (tree / horizon).is_file():
        why = "the labels of the windowed dimension in each window's horizon, by window"
        files.append((horizon, _Cataloged('horizon', 'window', why, None, {})))
    rows = [
        row
        for path, entry in files
        for row in _rows(
            (run, path, entry.name, entry.kind, entry.description, entry.dtype),
            tree / path,
            {**axis_dims, **entry.dims},
        )
    ]
    schema = dict.fromkeys(
        (InternalColumn.RUN, 'path', 'name', 'kind', 'description', 'dtype', 'column', 'dim'), pl.String
    )
    write_whole(pl.DataFrame(rows, schema=schema, orient='row').sort('path', 'column'), tree / CATALOG_MEMBER)


#: The directories that hold one file per name of each kind: the sources, and each answer kind's own.
_STORED_UNDER: Mapping[str, tuple[str, ...]] = {
    **dict.fromkeys(('dimension', 'mapping', 'parameter'), (SOURCES_DIR,)),
    **{
        entry: tuple(f'{ANSWER_DIR}/{kind}' for kind, per in ENTRIES.items() if per.removeprefix('named ') == entry)
        for entry in ('variable', 'constraint', 'expression')
    },
}


def _catalog_files(program: Program, tree: Path) -> list[tuple[str, _Cataloged]]:
    """Each file of *tree* that holds a name the spec declares, by its path.

    A name is stored as one file or as a sweep's directory of slices, and a
    name with neither has no file.
    """
    return [
        (path, entry)
        for entry in _declared_files(program)
        for directory in _STORED_UNDER[entry.kind]
        for path in (f'{directory}/{entry.name}.parquet', f'{directory}/{entry.name}')
        if (tree / path).exists()
    ]


def _declared_files(program: Program) -> Iterator[_Cataloged]:
    """Every name the spec declares, in the order it declares them."""
    rows = table_sources(program)
    for name, dimension in program.dimensions.items():
        if dimension.alias is None:
            yield _Cataloged(
                name, 'dimension', dimension.description, dimension.dtype, dict(rows.get(name, [(name, name)]))
            )
    for name, columns in rows.items():
        if name not in program.dimensions:
            yield _Cataloged(name, 'mapping', None, None, dict(columns))
    for name, parameter in program.parameters.items():
        yield _Cataloged(name, 'parameter', parameter.description, parameter.dtype, {d: d for d in parameter.dims})
    answered = {'variable': program.variables, 'constraint': program.constraints, 'expression': program.expressions}
    for kind, entries in answered.items():
        for name, entry in entries.items():
            yield _Cataloged(name, kind, entry.description, None, {d: d for d in entry.dims})


def _rows(head: tuple[object, ...], file: Path, dims: Mapping[str, str]) -> list[tuple[object, ...]]:
    """*head* once per column of labels *file* is written with, and once with no column where it has none."""
    written = parquet.scan(min(file.glob('*.parquet')) if file.is_dir() else file).collect_schema().names()
    labels = [column for column in written if column != PublicColumn.VALUE and not column.startswith(RESERVED_PREFIX)]
    return [(*head, column, dims.get(column)) for column in labels] or [(*head, None, None)]


def _pack(tree: Path, into: Path) -> None:
    """*tree* as one zip at *into*, stored rather than compressed, parquet being compressed already."""
    with zipfile.ZipFile(into, 'w', compression=zipfile.ZIP_STORED) as packed:
        for file in sorted(tree.rglob('*')):
            if file.is_file():
                packed.write(file, file.relative_to(tree).as_posix())


@contextmanager
def opened(path: Path, into: str | Path | None) -> Generator[Path, None, None]:
    """Where an archive's members are on disk for the block: *path* for a directory, else a zip unpacked to *into*, or to scratch removed at the end.

    Anything outside the layout is refused before a byte is unpacked, and so
    is *into* for a directory, which is read where it lies.
    """
    parquet.require('reading an archive')
    if path.is_dir() and into is not None:
        raise LayoutError(
            f'{str(path)!r} is a directory archive, so it is read where it lies and into= has nothing to '
            f'do. Drop into=; it is for unpacking a .zip.'
        )
    _refuse_stray_or_missing_members(path, _members(path))
    if path.is_dir():
        yield path
        return
    with zipfile.ZipFile(path) as zipped, tempfile.TemporaryDirectory() as scratch:
        zipped.extractall(scratch if into is None else into)
        yield Path(scratch if into is None else into)


def _members(path: Path) -> list[str]:
    """The files of the archive at *path*, a directory or a zip, as paths from its root."""
    if path.is_dir():
        return sorted(file.relative_to(path).as_posix() for file in path.rglob('*') if file.is_file())
    with zipfile.ZipFile(path) as zipped:
        return sorted(name for name in zipped.namelist() if not name.endswith('/'))


def _refuse_stray_or_missing_members(path: Path, found: Sequence[str]) -> None:
    """Refuse anything that is not this layout, before a byte is unpacked."""
    strays = [
        member
        for member in found
        if member not in {SPEC_MEMBER, AXIS_MEMBER, CATALOG_MEMBER, FORMAT_FILE}
        and not member.startswith(f'{ANSWER_DIR}/')
        and not (member.startswith(f'{SOURCES_DIR}/') and member.endswith('.parquet') and member.count('/') == 1)
    ]
    if strays or SPEC_MEMBER not in found:
        what = f'holds {strays}' if strays else f'has no {SPEC_MEMBER!r}'
        raise LayoutError(
            f'{path} is not an archive: it {what}. One that archive= writes holds exactly '
            f"'spec.yaml', one 'sources/<key>.parquet' per key the file declares, "
            f"'catalog.parquet' saying what each file holds, 'answer/' holding what the solve returned, "
            f"'axis.json' where its sources are sliced, and 'format.json' stamping its layout."
        )
