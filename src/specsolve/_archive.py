"""Reading an archive back: the spec, the data it was solved with, and what came back.

[`read_archive`][] reads it whole; [`scan_archive`][] leaves the tables on
disk; [`read_inputs`][] reads the spec and the data without the answer.
``archive=`` on the verbs that solve writes one, through
[`specsolve._archive_layout`][].
"""

from __future__ import annotations

import json
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING

import polars as pl
from mathspec import to_spec
from mathspec.program import parameters_of

from specsolve import _parquet as parquet
from specsolve._answer import whole_kind_reason
from specsolve._answer.layout import ANSWER_LAYOUT, other_layout
from specsolve._answer.result import read_result
from specsolve._api import build
from specsolve._archive_layout import (
    ANSWER_DIR,
    AXIS_MEMBER,
    INPUTS_LAYOUT,
    SOURCES_DIR,
    SPEC_MEMBER,
    opened,
)
from specsolve._collect import collected
from specsolve._names import RUN
from specsolve._sources import as_program, expression_node
from specsolve._sweep.solve_over import as_built, axis_from, carry_plan
from specsolve._sweep.sweep import Sweep, read_sweep_answer, with_key
from specsolve.errors import LayoutError, SpecsolveError

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

    from mathspec.spec import Spec

    from specsolve._answer.result import Result
    from specsolve._sources import Label, Source, SpecLike
    from specsolve._sweep.solve_over import Axis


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
        LayoutError: A member outside the layout, an *into* given for a
            directory, or a spec and sources whose layout has changed since
            they were written.
        zipfile.BadZipFile: A file that is not a zip archive.
    """
    with opened(Path(path), into) as under:
        return _inputs(under, Path(path), eager=True)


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
        LayoutError: A member outside the layout, an *into* given for a
            directory, or a spec, sources or answer whose layout has changed
            since it was written. Where only the answer's has,
            [`read_inputs`][] still reads the spec and the sources.
        SpecsolveError: An answer that names a different spec than the one
            beside it.
        zipfile.BadZipFile: A file that is not a zip archive.
    """
    with opened(Path(path), into) as under:
        return _read(under, Path(path), eager=True)


def scan_archive(path: str | Path, into: str | Path | None = None) -> Result | Sweep:
    """Read an archive back off disk: the sources as paths, each table read at the call that asks for it.

    As [`read_archive`][], except that *into* is required for a zip, and kept,
    since the members have to outlive the value; a zip with no *into* raises
    ``LayoutError``.
    """
    archive = Path(path)
    if into is None and not archive.is_dir():
        raise LayoutError(
            f'{str(archive)!r} is one file, so reading it needs somewhere to unpack: pass into=. A directory '
            f'archive is read where it lies and needs none.'
        )
    with opened(archive, into) as under:
        return _read(under, archive, eager=False)


def _inputs(under: Path, archive: Path, *, eager: bool) -> ArchivedInputs:
    """The spec, the sources and the axis the archive *under* holds, its sources as tables where *eager*, else as paths.

    A spec and sources in another layout are refused, naming the files that
    solve the model again by hand.
    """
    if (other := other_layout(under, INPUTS_LAYOUT)) is not None:
        raise LayoutError(
            f'{str(archive)!r} holds a spec and sources {other} and this package reads layout '
            f'{INPUTS_LAYOUT}. The layout changes before 1.0 and nothing reads another one back. The files are '
            f"plain: 'spec.yaml' is the spec, and each 'sources/<key>.parquet' is one source as the solve read "
            f'it. Read the spec with mathspec.to_spec, pass each source as its path, and solve again. A sweep '
            f"archive also holds 'axis.json', which names the axis and the carry the sweep ran with. A .zip "
            f'archive holds the same files as members.'
        )
    spec = to_spec(under / SPEC_MEMBER)
    sources: dict[str, Source] = {
        member.stem: parquet.read(member).drop(RUN, strict=False) if eager else member
        for member in sorted((under / SOURCES_DIR).glob('*.parquet'))
    }
    axis_member = under / AXIS_MEMBER
    axis = axis_from(json.loads(axis_member.read_text())) if axis_member.is_file() else None
    return ArchivedInputs(spec, sources, axis)


def _read(under: Path, archive: Path, *, eager: bool) -> Result | Sweep:
    """The answer the archive *under* holds, carrying its inputs, an undeclared expression readable off a rebuilt model.

    An answer in another layout is refused before it is read, naming the
    reader that still takes the spec and the sources.
    """
    inputs = _inputs(under, archive, eager=eager)
    spec, sources, axis = inputs.spec, inputs.sources, inputs.axis
    saved = under / ANSWER_DIR
    if (other := other_layout(saved)) is not None:
        raise LayoutError(
            f'{str(archive)!r} holds an answer {other} and this package reads layout {ANSWER_LAYOUT}, so it '
            f'does not read the answer back. The spec and the data are in a layout this package reads: '
            f'sps.read_inputs({str(archive)!r}) returns them, to solve again.'
        )
    if axis is None:
        answer = _attach_readers(read_result(saved, eager=eager), spec, sources)
        return replace(answer, _spec=spec, _sources=sources)
    sweep = read_sweep_answer(saved, eager=eager)
    evaluate = _sweep_evaluator(sweep, spec, sources, axis)
    return replace(sweep, spec=spec, sources=sources, axis=axis, _evaluate=evaluate)


def _attach_readers(answer: Result, spec: SpecLike, sources: Mapping[str, Source]) -> Result:
    """*answer* with an undeclared expression readable through [`evaluate`][specsolve._answer.result.Result.evaluate].

    *spec* is rebuilt over *sources* at the first undeclared read, never
    solved, and cached. *answer* comes back unchanged where the solve left no
    values.
    """
    if not answer.has_primal:
        return answer
    tables = answer._readable('primal', 'the solution')
    dual_tables = answer._readable('dual', 'the duals')
    no_duals = whole_kind_reason(answer._answer.reasons, 'dual')
    built: list[Callable[[str | Mapping[str, object]], pl.DataFrame]] = []

    def evaluate(written: str | Mapping[str, object]) -> pl.DataFrame:
        if not built:
            primals = {name: table.pipe(collected) for name, table in tables.items()}
            duals = (
                {name: table.pipe(collected) for name, table in dual_tables.items()}
                if no_duals is None and dual_tables
                else None
            )
            built.append(build(spec, sources)._evaluator(primals, duals, no_duals))
        return built[0](written)

    return replace(answer, _expressions=replace(answer._open_expressions(), undeclared=evaluate))


def _sweep_evaluator(
    sweep: Sweep,
    spec: Spec,
    sources: Mapping[str, Source],
    axis: Axis,
) -> Callable[[str | Mapping[str, object]], pl.DataFrame]:
    """One expression at every slice's solution, keyed by slice, each slice's saved primal put back against its rebuilt model.

    Nothing is re-solved. A slice a carry wrote into takes what the slice
    before it handed on, read off that slice's saved primal: from the seed
    alone it is another model wherever a ``where`` reads the carried
    parameter. An expression that reads a carried parameter is refused, its
    value not being stored per slice.
    """
    carried = set(axis.carry)
    key_name = sweep.key_name
    key_dtype = sweep.records.schema[key_name]

    def evaluate(expression: str | Mapping[str, object]) -> pl.DataFrame:
        if touched := sorted(set(parameters_of(expression_node(spec, expression))) & carried):
            raise SpecsolveError(
                f'this expression reads {touched}, which the sweep carried from one slice into the next, and a '
                f"carried value is a previous slice's answer rather than stored data — so it cannot be put back "
                f'per slice from the archive. Re-run the sweep with sps.solve_over(spec, sources, axis) '
                f'and evaluate on what comes back, or read a quantity over the sweep that reads no carried parameter.'
            )
        program = as_program(spec)
        solved: dict[Label, dict[str, dict[str, pl.DataFrame]]] = {
            key: {'primal': {}, 'dual': {}} for key in sweep.keys
        }
        for kind in ('primal', 'dual'):
            for name, table in sweep._slices.get(kind, {}).items():
                for part in table.pipe(collected).partition_by(key_name, maintain_order=True):
                    solved[part[key_name][0]][kind][name] = part.drop(key_name)
        slices, _ = axis._slice(program, sources, key_name)
        pieces = []
        no_duals = whole_kind_reason(sweep._reasons, 'dual')
        for current in as_built(
            slices, carry_plan(program, axis, sources), lambda before: solved[before.key]['primal']
        ):
            tables = solved.get(current.key, {})
            if tables.get('primal'):
                one = build(spec, current.sources)._evaluator(tables['primal'], tables['dual'] or None, no_duals)
                pieces.append(with_key(one(expression), key_name, current.key, key_dtype))
        if not pieces:
            raise SpecsolveError('no slice of this sweep produced a solution, so an expression has nothing to read at.')
        return pl.concat(pieces)

    return evaluate
