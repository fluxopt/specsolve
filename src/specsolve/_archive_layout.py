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
import warnings
import zipfile
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import polars as pl

from specsolve import _parquet as parquet
from specsolve._answer import ENTRIES
from specsolve._answer.layout import (
    ANSWER_LAYOUT,
    HORIZON_FILE,
    KEYS_FILE,
    MANIFEST_FILE,
    METRICS_FILE,
    RECORD_FILE,
    other_layout,
    table_at,
    write_format,
    write_whole,
)
from specsolve._answer.records import NOT_RECORDED, Provenance, settings_of
from specsolve._collect import collected
from specsolve._inputs import as_program
from specsolve._names import PublicColumn
from specsolve._sources import table_sources
from specsolve.errors import LayoutError, SpecsolveError, SpecsolveWarning

if TYPE_CHECKING:
    from collections.abc import Callable, Generator, Iterator, Mapping

    from mathspec.program import Program
    from mathspec.spec import Spec

    from specsolve._answer import Output
    from specsolve._answer.records import SolverSettings
    from specsolve._sweep.solve_over import CutSources

#: The layout of the spec and the data an archive holds: ``spec.yaml``,
#: ``sources/`` and ``axis.json``. A change to any of them raises it; any other
#: change to what an archive writes, ``catalog.parquet`` included, raises
#: [`ANSWER_LAYOUT`][specsolve._answer.layout.ANSWER_LAYOUT] instead.
#: Stamped in the archive's own ``format.json``.
INPUTS_LAYOUT = 6

#: The archive's one layout. ``axis.json`` also marks a sweep archive.
SPEC_FILE = 'spec.yaml'
AXIS_FILE = 'axis.json'
CATALOG_FILE = 'catalog.parquet'
SOURCES_DIR = 'sources'
ANSWER_DIR = 'answer'


def check_the_target(out: Path, *, resumable: bool = False) -> None:
    """Refuse a directory target that already holds something, before anything is solved.

    Where *resumable*, a directory holding a sweep's ``axis.json`` is taken,
    for [`refuse_another_sweep`][] to check it is this one.
    """
    if out.suffix == '.zip' or not out.is_dir() or not any(out.iterdir()):
        return
    if resumable and (out / AXIS_FILE).is_file():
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
    files. The archive is staged one level down in it, so no
    ``<parent>/*/<file>`` glob reads it early.
    """
    out.parent.mkdir(parents=True, exist_ok=True)
    return Path(tempfile.mkdtemp(dir=out.parent, prefix=out.name + '.'))


def write_archive(
    out: Path,
    spec: Spec,
    tables: Mapping[str, pl.DataFrame | pl.LazyFrame],
    *,
    answer: Callable[[Path], object],
    metrics: Callable[[], pl.DataFrame],
) -> Path:
    """Write a spec, its data and one solve's answer to *out*, a directory or a ``.zip``, landing whole or not at all.

    *answer* lays the answer out in the directory it is given. *metrics* is
    called once every other file is written and packed, so a clock it reads
    covers them; it is appended to a zip, since what packing costs is one of
    its clocks.
    """
    zipped = out.suffix == '.zip'
    staging = _staging_for(out)
    part = staging / out.name
    tree = staging / 'tree' if zipped else part
    last = f'{ANSWER_DIR}/{METRICS_FILE}'
    try:
        _write_inputs(tree, spec, tables, None)
        answer(tree / ANSWER_DIR)
        _write_catalog(as_program(spec), tree, {})
        if zipped:
            _pack(tree, part)
            shutil.rmtree(tree)
        write_whole(metrics(), tree / last)
        if zipped:
            with zipfile.ZipFile(part, 'a', compression=zipfile.ZIP_STORED) as appended:
                appended.write(tree / last, last)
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
    out: Path, cut: CutSources, tables: Mapping[str, pl.DataFrame | pl.LazyFrame], outputs: frozenset[Output]
) -> Generator[Path, None, None]:
    """The archive at *out* of the sweep over *cut*, whose uncut sources are *tables*, yielding its stamped answer directory.

    The caller asks [`refuse_another_sweep`][] of *out* before it tidies
    *tables*. A directory archive is written where it lies, ``axis.json`` last
    of its inputs, so a resume holds the data of the run that finished it, and
    ``catalog.parquet`` lands once the body ends without raising. A zip is
    staged and packed at the end; an interrupted one leaves nothing.
    ``sweep.json`` lands after the files a scan reads beside it.
    """
    zipped = out.suffix == '.zip'
    staging = _staging_for(out) if zipped else None
    tree = out if staging is None else staging / 'tree'
    answer = tree / ANSWER_DIR
    keys, stitch, dim = cut.keys, cut.stitch, cut.axis.dim
    try:
        if (tree / AXIS_FILE).is_file():
            _refuse_other_sources(tree, tables)
        else:
            _write_inputs(tree, cut.spec, tables, cut.axis.to_dict())
        if not (answer / MANIFEST_FILE).is_file():
            write_format(answer, outputs)
            write_whole(keys.to_frame(), answer / KEYS_FILE)
            if stitch is not None:
                write_whole(stitch.horizon, answer / HORIZON_FILE)
            manifest = {
                'key_name': keys.name,
                'keys': _as_text(keys),
                'stitch': None if stitch is None else {'dim': stitch.dim},
                'outputs': sorted(outputs),
            }
            (answer / MANIFEST_FILE).write_text(json.dumps(manifest))
        yield answer
        _write_catalog(as_program(cut.spec), tree, {dim: dim, keys.name: dim})
        if staging is not None:
            _pack(tree, staging / out.name)
            (staging / out.name).replace(out)
    finally:
        if staging is not None:
            shutil.rmtree(staging, ignore_errors=True)


def _as_text(keys: pl.Series) -> list[str]:
    """*keys* as ``sweep.json`` and every table of an archive name them."""
    return [str(key) for key in keys.to_list()]


#: How the refusal of a directory to resume ends: where this call can archive instead.
_ARCHIVE_ELSEWHERE = (
    'Archive to a new directory, or delete this one to solve it again. Where only the data differ, pass this '
    'one as reuse= there, and only the slices that changed are solved.'
)


def refuse_another_sweep(out: Path, cut: CutSources, outputs: frozenset[Output]) -> None:
    """Refuse a resume into the directory *out* of another sweep than the one over *cut*, or of one in another layout or *outputs*.

    Asked before the sources are tidied and anything is written, so a refused
    directory is left as it was found. A zip is staged afresh, and holds none.
    """
    if out.suffix == '.zip' or not (out / AXIS_FILE).is_file():
        return
    begun = (out / ANSWER_DIR / MANIFEST_FILE).is_file()
    answer = {'keys': _as_text(cut.keys), 'outputs': sorted(outputs)} if begun else {}
    _refuse_where_it_differs(out, cut, answer, f'archive={str(out)!r}', _ARCHIVE_ELSEWHERE)


@contextmanager
def earlier_sweep(
    archive: str | Path | None, cut: CutSources, outputs: frozenset[Output]
) -> Generator[Path | None, None, None]:
    """The answer directory of the sweep at *archive* for the block, or ``None`` without one; refused where more than its data differ from the sweep over *cut*."""
    if archive is None:
        yield None
        return
    with opened(Path(archive), None) as tree:
        instead = 'Only the data may differ, so drop reuse= to solve every slice.'
        _refuse_where_it_differs(tree, cut, {'outputs': sorted(outputs)}, f'reuse={str(archive)!r}', instead)
        yield tree / ANSWER_DIR


def _refuse_where_it_differs(
    tree: Path, cut: CutSources, answer: Mapping[str, object], given: str, instead: str
) -> None:
    """Refuse the archive at *tree* in another layout, or with another spec, axis or *answer* entry of ``sweep.json`` than the sweep over *cut*.

    The message opens with *given*, the keyword that named the archive, and
    ends with *instead*.
    """
    axis, manifest = tree / AXIS_FILE, tree / ANSWER_DIR / MANIFEST_FILE
    stamped = [('spec and sources', tree, INPUTS_LAYOUT)]
    if manifest.is_file():
        stamped.append(('answer', manifest.parent, ANSWER_LAYOUT))
    for what, directory, layout in stamped:
        if other := other_layout(directory, layout):
            raise LayoutError(
                f'{given} holds a sweep whose {what} are {other} and this package writes layout {layout}. The '
                f'layout changes before 1.0, and nothing reads another one back. {instead}'
            )
    asked = {SPEC_FILE: cut.spec.to_yaml(), AXIS_FILE: cut.axis.to_dict(), **answer}
    found = {
        SPEC_FILE: (tree / SPEC_FILE).read_text(),
        AXIS_FILE: json.loads(axis.read_text() if axis.is_file() else 'null'),
        **json.loads(manifest.read_text() if manifest.is_file() else '{}'),
    }
    differ = [
        name if name in (SPEC_FILE, 'keys') else f'{name} (holding {found.get(name)}, and this call asks for {value})'
        for name, value in asked.items()
        if found.get(name) != value
    ]
    if differ:
        raise SpecsolveError(f'{given} holds another sweep: {", ".join(differ)} differ. {instead}')


def _refuse_other_sources(tree: Path, tables: Mapping[str, pl.DataFrame | pl.LazyFrame]) -> None:
    """Refuse a resume of the sweep archived at *tree* from other sources than it holds, which its slices were solved from.

    A source is compared as the table it is written as, since hashing it costs
    what writing it did.
    """
    stored = {file.stem: file for file in (tree / SOURCES_DIR).glob('*.parquet')}
    differ = [
        f'{SOURCES_DIR}/{name}.parquet'
        for name in sorted(stored.keys() | tables.keys())
        if name not in stored.keys() & tables.keys()
        or not parquet.read(stored[name]).equals(tables[name].lazy().pipe(collected))
    ]
    if differ:
        raise SpecsolveError(
            f'archive={str(tree)!r} holds this sweep solved from other data: {", ".join(differ)} differ. '
            f'{_ARCHIVE_ELSEWHERE}'
        )


def warn_of_other_settings(answer: Path, asked: SolverSettings) -> None:
    """Warn of the finished slices under *answer* that another solver or other options than *asked* solved.

    A resume reads those slices back, so *asked* reaches only the rest (#2561).
    An option either side holds as [`NOT_RECORDED`][specsolve._answer.records.NOT_RECORDED]
    is passed over, since the two cannot be told apart.
    """
    files = sorted((answer / Path(RECORD_FILE).stem).glob('*.parquet'))
    if not files:
        return
    solved = (
        table_at(files, ('slice', 'solver', 'solver_options'), eager=True)
        .group_by('solver', 'solver_options', maintain_order=True)
        .agg(pl.col('slice').first(), pl.len().alias('slices'))
        .pipe(collected)
    )
    others = []
    for row in solved.to_dicts():
        found = settings_of(Provenance(row['solver'], solver_options=row['solver_options']), f'slice {row["slice"]!r}')
        if _recorded_by_both(found, asked) != _recorded_by_both(asked, found):
            more = f' and {row["slices"] - 1} more' if row['slices'] > 1 else ''
            others.append(f'  slice {row["slice"]!r}{more}: {_as_keywords(found)}')
    if others:
        warnings.warn(
            f'{str(answer)!r} holds slices solved with other settings than this call asks for, and a finished '
            f'slice is read back rather than solved again:\n' + '\n'.join(others) + f'\n  this call: '
            f'{_as_keywords(asked)}\nTo solve every slice with the settings of this call, archive to a new '
            f'directory, or delete {ANSWER_DIR!r} in this one first, and pass no reuse=.',
            SpecsolveWarning,
            stacklevel=3,
        )


def _recorded_by_both(settings: SolverSettings, other: SolverSettings) -> tuple[str, dict[str, object]]:
    """The solver and options of *settings*, less each option that it or *other* holds no value of."""
    options, others = settings['solver_options'], other['solver_options']
    compared = {name: value for name, value in options.items() if NOT_RECORDED not in (value, others.get(name))}
    return settings['solver_name'], compared


def _as_keywords(settings: SolverSettings) -> str:
    """*settings* as a call passes them."""
    return ', '.join(f'{keyword}={value!r}' for keyword, value in settings.items())


def _write_inputs(
    tree: Path,
    spec: Spec,
    tables: Mapping[str, pl.DataFrame | pl.LazyFrame],
    axis: Mapping[str, object] | None,
) -> None:
    """The stamp, ``spec.yaml``, ``sources/`` and, for a sweep, ``axis.json``, into *tree*."""
    (tree / SOURCES_DIR).mkdir(parents=True, exist_ok=True)
    write_format(tree, layout=INPUTS_LAYOUT)
    (tree / SPEC_FILE).write_bytes(spec.to_yaml().encode())
    for name, source in tables.items():
        write_whole(source, tree / SOURCES_DIR / f'{name}.parquet')
    if axis is not None:
        (tree / AXIS_FILE).write_text(json.dumps(axis))


def carried_sources(
    out: Path, tables: Mapping[str, pl.DataFrame | pl.LazyFrame]
) -> dict[str, Path] | dict[str, pl.DataFrame | pl.LazyFrame]:
    """The sources an answer archived at *out* carries: the path to each file of a directory, *tables* for a zip, which no path reaches."""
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


def _write_catalog(program: Program, tree: Path, axis_dims: Mapping[str, str]) -> None:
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
        why = "the labels of the cut dimension in each window's horizon, by window"
        files.append((horizon, _Cataloged('horizon', 'window', why, None, {})))
    rows = [
        row
        for path, entry in files
        for row in _rows(
            (path, entry.name, entry.kind, entry.description, entry.dtype),
            tree / path,
            {**axis_dims, **entry.dims},
        )
    ]
    schema = dict.fromkeys(('path', 'name', 'kind', 'description', 'dtype', 'column', 'dim'), pl.String)
    write_whole(pl.DataFrame(rows, schema=schema, orient='row').sort('path', 'column'), tree / CATALOG_FILE)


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
    written = parquet.columns_of(min(file.glob('*.parquet')) if file.is_dir() else file)
    labels = [column for column in written if column != PublicColumn.VALUE]
    return [(*head, column, dims.get(column)) for column in labels] or [(*head, None, None)]


def _pack(tree: Path, into: Path) -> None:
    """*tree* as one zip at *into*, stored rather than compressed, parquet being compressed already."""
    with zipfile.ZipFile(into, 'w', compression=zipfile.ZIP_STORED) as packed:
        for file in sorted(tree.rglob('*')):
            if file.is_file():
                packed.write(file, file.relative_to(tree).as_posix())


@contextmanager
def opened(path: Path, into: str | Path | None) -> Generator[Path, None, None]:
    """Where an archive's files are on disk for the block: *path* for a directory, else a zip unpacked to *into*, or to scratch removed at the end.

    One with no spec is refused before a byte is unpacked, and so is *into*
    for a directory, which is read where it lies.
    """
    parquet.require('reading an archive')
    if path.is_dir() and into is not None:
        raise LayoutError(
            f'{str(path)!r} is a directory archive, so it is read where it lies and into= has nothing to '
            f'do. Drop into=; it is for unpacking a .zip.'
        )
    _refuse_without_a_spec(path)
    if path.is_dir():
        yield path
        return
    with zipfile.ZipFile(path) as zipped, tempfile.TemporaryDirectory() as scratch:
        zipped.extractall(scratch if into is None else into)
        yield Path(scratch if into is None else into)


def _refuse_without_a_spec(path: Path) -> None:
    """Refuse a directory or a zip at *path* with no ``spec.yaml``, before a byte is unpacked; any file of the caller's own is left alone."""
    if path.is_dir():
        found = (path / SPEC_FILE).is_file()
    else:
        with zipfile.ZipFile(path) as zipped:
            found = SPEC_FILE in zipped.namelist()
    if not found:
        raise LayoutError(
            f'{path} is not an archive: it has no {SPEC_FILE!r}. One that archive= writes holds '
            f"'spec.yaml', one 'sources/<key>.parquet' per key the file declares, "
            f"'catalog.parquet' saying what each file holds, 'answer/' holding what the solve returned, "
            f"'axis.json' where its sources are cut, and 'format.json' stamping its layout."
        )
