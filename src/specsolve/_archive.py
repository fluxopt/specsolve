"""Reading an archive back: the spec, the data it was solved with, and what came back.

[`read_archive`][] reads it whole; [`scan_archive`][] leaves the tables on
disk; [`read_inputs`][] reads the spec and the data without the answer.
``archive=`` on the verbs that solve writes one, through
[`specsolve._archive_layout`][].
"""

from __future__ import annotations

import json
from dataclasses import dataclass, replace
from functools import cache
from pathlib import Path
from typing import TYPE_CHECKING

import polars as pl
from mathspec import to_spec
from mathspec.program import parameters_of

from specsolve import _parquet as parquet
from specsolve._answer import whole_kind_reason
from specsolve._answer.layout import (
    ANSWER_LAYOUT,
    HORIZON_FILE,
    KEYS_FILE,
    MANIFEST_FILE,
    METRICS_FILE,
    RECORD_FILE,
    entry_columns,
    other_layout,
    read_outputs,
    read_reasons,
    row_at,
    stored,
    table_at,
)
from specsolve._answer.records import Metrics, Record
from specsolve._answer.result import read_result
from specsolve._api import build
from specsolve._archive_layout import ANSWER_DIR, AXIS_FILE, INPUTS_LAYOUT, SOURCES_DIR, SPEC_FILE, opened
from specsolve._collect import collected
from specsolve._inputs import as_program, expression_node
from specsolve._sweep.axes import Stitch, as_built, axis_from
from specsolve._sweep.solve_over import cut_sources
from specsolve._sweep.sweep import Sweep, slice_tables
from specsolve.errors import LayoutError, SpecsolveError

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

    from mathspec.program import Program
    from mathspec.spec import Spec

    from specsolve._answer.result import Result
    from specsolve._inputs import Label, Source
    from specsolve._sweep.axes import Axis


@dataclass(frozen=True)
class ArchivedInputs:
    """A spec and the data it was solved with, read off an archive without its answer.

    ``sps.solve(inputs.spec, inputs.sources)`` asks the question again, and
    ``sps.solve_over(inputs.spec, inputs.sources, inputs.axis)`` runs a sweep
    again.

    Attributes:
        spec: The spec as written.
        sources: What was attached, keyed as the file declares it, as the
            tables [`tidy`][specsolve._api.tidy] returns. A sweep's are uncut,
            as [`Sweep.sources`][specsolve._sweep.sweep.Sweep.sources] holds them.
        axis: What cut the sources, with the ``carry=`` it chained the slices
            with, or ``None`` for an archive of one solve.
    """

    spec: Spec
    sources: Mapping[str, Source]
    axis: Axis | None


def read_inputs(path: str | Path, into: str | Path | None = None) -> ArchivedInputs:
    """Read the spec and the data an archive holds, without its answer.

    The spec and the sources have a layout of their own, so this reads an
    archive whose answer [`read_archive`][] refuses because its layout has
    moved.

    Args:
        path: The archive, a ``.zip`` or the directory one was written to.
        into: Where to unpack a zip, kept afterwards. Without it a zip
            unpacks to a scratch directory removed before this returns.
            Refused for a directory archive, which is read where it lies.

    Raises:
        LanguageError: A ``spec.yaml`` the language does not accept.
        LayoutError: A path with no ``spec.yaml``, an *into* given for a
            directory, or a spec and sources whose layout has changed since
            they were written.
        zipfile.BadZipFile: A file that is not a zip archive.
    """
    with opened(Path(path), into) as tree:
        return _inputs(tree, Path(path), eager=True)


def read_archive(path: str | Path, into: str | Path | None = None) -> Result | Sweep:
    """Read an archive back whole: the answer, its tables in memory, carrying the spec and the sources as tables.

    ``sps.solve(result.spec, result.sources)`` asks the question again, and
    ``sps.solve_over(sweep.spec, sweep.sources, sweep.axis)`` runs a sweep
    again.

    Args:
        path: The archive, a ``.zip`` or the directory one was written to.
        into: Where to unpack a zip, kept afterwards. Without it a zip
            unpacks to a scratch directory removed before this returns.
            Refused for a directory archive, which is read where it lies.

    Returns:
        The [`Sweep`][] where the archive carries an axis, with its
        [`sources`][specsolve._sweep.sweep.Sweep.sources] uncut and its
        [`axis`][specsolve._sweep.sweep.Sweep.axis]; the
        [`Result`][specsolve._answer.result.Result] where it does not, with its
        [`sources`][specsolve._answer.result.Result.sources] and the
        [`metrics`][specsolve._answer.result.Result.metrics] reaching it took.

    Raises:
        LanguageError: A ``spec.yaml`` the language does not accept.
        LayoutError: A path with no ``spec.yaml``, an *into* given for a
            directory, a spec, sources or answer whose layout has changed
            since it was written, or a file of the answer short of a column
            it is read by. Where only the answer is refused,
            [`read_inputs`][] still reads the spec and the sources.
        SpecsolveError: An answer that names a different spec than the one
            beside it.
        zipfile.BadZipFile: A file that is not a zip archive.
    """
    with opened(Path(path), into) as tree:
        return _read(tree, Path(path), eager=True)


def scan_archive(path: str | Path, into: str | Path | None = None) -> Result | Sweep:
    """Read an archive back off disk: the sources as paths, each table read at the call that asks for it.

    As [`read_archive`][], except that *into* is required for a zip, and kept,
    since the files have to outlive the value; a zip with no *into* raises
    ``LayoutError``. Of a sweep's table it opens the first slice alone, so
    polars refuses a later one short of a column at the call that reads it.
    """
    archive = Path(path)
    if into is None and not archive.is_dir():
        raise LayoutError(
            f'{str(archive)!r} is one file, so reading it needs somewhere to unpack: pass into=. A directory '
            f'archive is read where it lies and needs none.'
        )
    with opened(archive, into) as tree:
        return _read(tree, archive, eager=False)


def _inputs(tree: Path, archive: Path, *, eager: bool) -> ArchivedInputs:
    """The inputs the archive unpacked at *tree* holds, its sources as tables where *eager*, else as paths."""
    if (other := other_layout(tree, INPUTS_LAYOUT)) is not None:
        raise LayoutError(
            f'{str(archive)!r} holds a spec and sources {other} and this package reads layout '
            f'{INPUTS_LAYOUT}. The layout changes before 1.0 and nothing reads another one back. The files are '
            f"plain: 'spec.yaml' is the spec, and each 'sources/<key>.parquet' is one source as the solve read "
            f'it. Read the spec with mathspec.to_spec, pass each source as its path, and solve again. A sweep '
            f"archive also holds 'axis.json', which names the axis and the carry the sweep ran with. A .zip "
            f'archive holds the same files.'
        )
    spec = to_spec(tree / SPEC_FILE)
    sources: dict[str, Source] = {
        file.stem: parquet.read(file) if eager else file for file in sorted((tree / SOURCES_DIR).glob('*.parquet'))
    }
    axis_file = tree / AXIS_FILE
    axis = axis_from(json.loads(axis_file.read_text())) if axis_file.is_file() else None
    return ArchivedInputs(spec, sources, axis)


def _read(tree: Path, archive: Path, *, eager: bool) -> Result | Sweep:
    """The answer the archive unpacked at *tree* holds, carrying its inputs, an undeclared expression evaluated on a rebuilt model."""
    inputs = _inputs(tree, archive, eager=eager)
    spec, sources = inputs.spec, inputs.sources
    directory = tree / ANSWER_DIR
    if (other := other_layout(directory)) is not None:
        raise LayoutError(
            f'{str(archive)!r} holds an answer {other} and this package reads layout {ANSWER_LAYOUT}, so it '
            f'does not read the answer back. The spec and the data are in a layout this package reads: '
            f'sps.read_inputs({str(archive)!r}) returns them, to solve again.'
        )
    if inputs.axis is not None:
        return _read_sweep(directory, inputs, eager=eager)
    answer = replace(read_result(directory, as_program(spec), eager=eager), _spec=spec, _sources=sources)
    if not answer.has_primal:
        return answer
    tables = answer._readable('primal', 'the solution')
    dual_tables = answer._readable('dual', 'the duals')
    no_duals = whole_kind_reason(answer._answer.reasons, 'dual')

    @cache
    def evaluator() -> Callable[[str | Mapping[str, object]], pl.DataFrame]:
        """The rebuilt model's evaluator, built at the first undeclared expression and kept."""
        primals = {name: table.pipe(collected) for name, table in tables.items()}
        duals = {name: table.pipe(collected) for name, table in dual_tables.items()} if no_duals is None else None
        return build(spec, sources)._evaluator(primals, duals or None, no_duals)

    return replace(
        answer, _expressions=replace(answer._unclosed('the solution'), undeclared=lambda written: evaluator()(written))
    )


def _read_sweep(directory: Path, inputs: ArchivedInputs, *, eager: bool) -> Sweep:
    """The sweep whose answer is in *directory*, read now where *eager*, else scanned, so *directory* has to outlive it.

    An undeclared expression is valued on each slice's rebuilt model.
    """
    manifest = directory / MANIFEST_FILE
    if not manifest.is_file():
        raise LayoutError(
            f'{str(directory)!r} holds no {MANIFEST_FILE!r}, so it is not a sweep this package wrote. A single '
            f'solve writes no manifest.'
        )
    found = json.loads(manifest.read_text())
    key_name = found['key_name']
    keys = table_at([directory / KEYS_FILE], [key_name], eager=True).pipe(collected).to_series()
    spec, sources, axis = inputs.spec, inputs.sources, inputs.axis
    assert axis is not None, 'an archive is read as a sweep only where it carries an axis'
    sweep = Sweep(
        key_name=key_name,
        records=_slice_rows(directory, RECORD_FILE, Record, found['keys'], keys),
        metrics=_slice_rows(directory, METRICS_FILE, Metrics, found['keys'], keys),
        spec=spec,
        sources=sources,
        axis=axis,
        _slices=slice_tables(directory, as_program(spec), key_name, eager=eager),
        _reasons=read_reasons(directory),
        _outputs=read_outputs(directory),
        _stitch=None if found['stitch'] is None else _stitch(directory, key_name, found['stitch']['dim']),
    )
    return replace(sweep, _evaluate=_sweep_evaluator(sweep, spec, sources, axis))


def _stitch(directory: Path, key_name: str, dim: str) -> Stitch:
    """The stitch over *dim* of the sweep whose answer is in *directory*."""
    return Stitch(dim, table_at([directory / HORIZON_FILE], [key_name, dim], eager=True).pipe(collected))


def _slice_rows(
    directory: Path, file: str, row_type: type[Record] | type[Metrics], written: list[str], keys: pl.Series
) -> pl.DataFrame:
    """Every slice's row of *file*, a *row_type*, under its typed key.

    The key is matched on the text each row's ``slice`` holds rather than
    placed by position, so an interrupted sweep's archive reads back the slices
    it finished; *written* holds the keys as the solve wrote them, and a
    datetime key archived in UTC has another text of its own.
    """
    apart = stored(directory, file, 0).parent
    if not (files := sorted(apart.glob('*.parquet'))):
        raise LayoutError(
            f'{str(directory)!r} holds no slice under {apart.name!r}, so it is not a sweep this package wrote, or '
            f'its first slice never finished. Every record here is written as the sweep goes, one file per slice, '
            f'whether or not a slice produced values.'
        )
    typed = pl.col('slice').replace_strict(written, keys, return_dtype=keys.dtype).alias(keys.name)
    return pl.concat([row_at(path, row_type) for path in files]).select(typed, pl.all())


def _sweep_evaluator(
    sweep: Sweep, spec: Spec, sources: Mapping[str, Source], axis: Axis
) -> Callable[[str | Mapping[str, object]], pl.DataFrame]:
    """One expression at every slice's solution, keyed by slice, nothing solved again.

    A slice a carry wrote into is rebuilt from the saved primal of the slice
    before it: from the seed alone it is another model wherever a ``where``
    reads the carried parameter. A carried sweep stops at its first slice
    without a primal, or wherever it was cut off, so no slice past that one
    was built, and none is read.
    """
    key_name = sweep.key_name

    def evaluate(expression: str | Mapping[str, object]) -> pl.DataFrame:
        _refuse_carried(spec, axis, expression)
        cut = cut_sources(spec, sources, axis)
        solved = _solved_by_slice(sweep, cut.program)
        pieces = []
        no_duals = whole_kind_reason(sweep._reasons, 'dual')
        for current in as_built(cut.slices, cut.carry, lambda before: solved[before.key]['primal']):
            answered = solved.get(current.key, {})
            if not answered.get('primal'):
                if cut.carry:
                    break
                continue
            one = build(cut.slice_spec, current.sources)._evaluator(
                answered['primal'], answered['dual'] or None, no_duals
            )
            key = pl.lit(current.key, dtype=sweep.records.schema[key_name]).alias(key_name)
            pieces.append(one(expression).select(key, pl.exclude(key_name)))
        if not pieces:
            raise SpecsolveError('no slice of this sweep produced a solution, so an expression has nothing to read at.')
        return pl.concat(pieces)

    return evaluate


def _refuse_carried(spec: Spec, axis: Axis, expression: str | Mapping[str, object]) -> None:
    """Refuse an expression that reads a parameter the sweep carried: its value is not stored per slice."""
    if touched := sorted(set(parameters_of(expression_node(spec, expression))) & set(axis.carry)):
        raise SpecsolveError(
            f'this expression reads {touched}, which the sweep carried from one slice into the next, and a '
            f"carried value is a previous slice's answer rather than stored data — so it cannot be put back "
            f'per slice from the archive. Re-run the sweep with sps.solve_over(spec, sources, axis) '
            f'and evaluate on what comes back, or read a quantity over the sweep that reads no carried parameter.'
        )


def _solved_by_slice(sweep: Sweep, program: Program) -> dict[Label, dict[str, dict[str, pl.DataFrame]]]:
    """Each recorded slice's primal and dual tables by name, over the dimensions *program* gives them, under its key."""
    key_name = sweep.key_name
    solved: dict[Label, dict[str, dict[str, pl.DataFrame]]] = {
        key: {'primal': {}, 'dual': {}} for key in sweep.records[key_name]
    }
    for kind in ('primal', 'dual'):
        columns = entry_columns(program, kind)
        for name, table in sweep._slices.get(kind, {}).items():
            for part in table.pipe(collected).partition_by(key_name, maintain_order=True):
                solved[part[key_name][0]][kind][name] = part.select(columns[name])
    return solved
