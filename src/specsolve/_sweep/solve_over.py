"""``solve_over``: one spec solved once per slice of an axis, and the answers folded into a sweep.

A program cannot contain a loop; a process may loop over programs. This is the
driver above [`specsolve._api`][], built from the public verbs. The
caller-facing rules are [sweeps](https://specsolve.readthedocs.io/en/latest/reference/sweeps/).
"""

from __future__ import annotations

import io
import json
import warnings
from collections import defaultdict
from collections.abc import Mapping
from concurrent.futures import Executor, Future, ThreadPoolExecutor
from contextlib import closing
from dataclasses import dataclass, replace
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, cast

import polars as pl

from specsolve import _parquet as parquet
from specsolve._answer import ENTRIES, Answer, merged_reasons
from specsolve._answer.layout import (
    MANIFEST_FILE,
    RECORD_FILE,
    entry_columns,
    read_reasons,
    stored,
    write_reasons,
)
from specsolve._answer.records import METRICS_SCHEMA, RECORD_SCHEMA, Metrics, Record
from specsolve._answer.result import Result
from specsolve._api import SolveOptions, attach_sources, build, check, refuse_unknown_start
from specsolve._archive_layout import (
    SOURCES_DIR,
    carried_sources,
    check_the_target,
    earlier_sweep,
    refuse_another_sweep,
    sweep_archive,
    warn_of_other_settings,
)
from specsolve._collect import collected
from specsolve._encoding import refuse_unknown_statuses, start_parameter
from specsolve._inputs import as_spec, as_table
from specsolve._names import PublicColumn, refuse_reserved
from specsolve._sources import as_parameter_source, as_sources, labels_of
from specsolve._sweep.axes import (
    Axis,
    CarryRule,
    EachLabel,
    EachWindow,
    Slice,
    Stitch,
    as_built,
    axis_from,
    with_aliases_uncut,
    with_member_column,
)
from specsolve._sweep.sweep import SliceFiles, Sweep
from specsolve.errors import DataError, SpecsolveError, SpecsolveWarning

if TYPE_CHECKING:
    from collections.abc import Generator, Iterable, Sequence

    from mathspec.program import Program
    from mathspec.spec import Spec

    from specsolve._answer import Output, Reasons
    from specsolve._api import Model, Start
    from specsolve._inputs import Label, ReadSource, Source, SpecLike


def solve_over(
    spec: SpecLike,
    sources: Mapping[str, Source],
    over: Axis | Mapping[str, Any],  # pyrefly: ignore[explicit-any] — plain data, as JSON reads it
    *,
    executor: Executor | None = None,
    solver_options: Mapping[str, object] | None = None,
    also_record: Sequence[str] | None = None,
    solver_name: str = 'highs',
    archive: str | Path | None = None,
    outputs: Iterable[Output] = (),
    start: Sweep | Result | Start | Literal['previous'] | None = 'previous',
    reuse: str | Path | None = None,
) -> Sweep:
    """Solve *spec* once per slice of *over* and fold the answers together.

    The rules are [sweeps](https://specsolve.readthedocs.io/en/latest/reference/sweeps/).

    Args:
        spec: As [`check`][specsolve._api.check] takes it. Parsed once, whichever
            executor runs the slices.
        sources: As [`build`][specsolve._api.build] takes them, every shape
            included; the axis filters the parameters and mappings over its
            dimension and passes the rest through.
        over: The axis: [`EachLabel`][] or [`EachWindow`][], or the plain
            data its ``to_dict`` writes. An axis's ``carry=`` chains its
            slices.
        executor: Any `concurrent.futures.Executor`; ``None`` runs the
            slices in order on one model. A process pool must be ``spawn``
            or ``forkserver`` — a forked worker hangs. A source given as a
            path crosses as the path, so every worker has to read it; pass
            the table instead where they cannot, and it crosses as parquet
            bytes.
        solver_options: As [`solve`][specsolve._api.Model.solve] takes them.
        also_record: As [`solve`][specsolve._api.Model.solve] takes them,
            reaching every slice.
        solver_name: As [`solve`][specsolve._api.Model.solve] takes it.
        archive: Where to write the model, the sources the sweep was cut from,
            the axis that cut them and every slice's answer, so that
            [`read_archive`][specsolve._archive.read_archive] gives all four
            back and the sweep runs again from the file alone. A sliced source
            is archived whole. Anything but a ``.zip`` is a directory, and
            each slice's tables are written into it as the fold goes, one
            file per slice of each name under ``answer/<kind>/<name>/``, so
            the sweep holds one slice in memory however many there are and
            [`Sweep.scan`][] reads a name off it lazily. A directory holds one
            sweep: the same sweep run at it again does not solve the slices
            already there, which is how an interrupted sweep resumes. To
            solve them again, delete ``answer/`` in the directory first. A
            ``.zip`` is packed into one file once the sweep ends, and the
            sweep returned then holds its answer in memory; an interrupted one
            leaves no file, and is not resumed. The sweep returned carries
            the archived [`sources`][specsolve._sweep.sweep.Sweep.sources]: the
            paths under ``sources/`` for a directory, the tables for a zip.
        outputs: As [`solve`][specsolve._api.Model.solve] takes them, reaching
            every slice. The sweep and its archive carry these and nothing
            else; an *archive* directory solved with others is refused rather
            than resumed.
        start: What each slice starts from, as
            [`solve`][specsolve._api.Model.solve] takes it: an earlier answer,
            an earlier sweep, or a [`Start`][specsolve.types.Start] of tables.
            Each table is cut by the axis as a source is: one that carries the
            sliced dimension gives each slice its own rows, and one without
            reaches every slice whole. An
            earlier sweep is its answer, so each slice starts from the earlier
            slice of its key, and each window from the hours it covers.
            ``'previous'``, the default, carries each slice on from the one
            before it on the model updated in place, as
            [`solve`][specsolve._api.Model.solve] does, and under an executor
            starts every slice from nothing. ``None`` starts every slice from
            nothing.
        reuse: An earlier archive of this sweep, a directory or a ``.zip``,
            solved from other data. Each slice whose data did not change is
            copied from it into *archive*, which is then resumed, so only the
            other slices are solved. Under a ``carry=``, every slice after the
            first that changed is one of those. An *archive* that already has
            a slice is resumed as it is.

    Returns:
        The sweep, which reads its answer and carries the [`axis`][specsolve._sweep.sweep.Sweep.axis] that cut it.

    Raises:
        SpecsolveError: Before a slice is taken: an *over* that is no axis,
            or a mapping whose keys name none; a carry that cannot line up,
            has no seed, collapses a dimension the axis does not advance
            along, or is asked together with an executor; a key that collides
            with a column the tables carry; an axis the program does not
            allow; an *archive* directory holding another sweep, or this one
            solved from another spec, axis or sources; *outputs* that [`solve`][specsolve._api.Model.solve]
            refuses; a *start* word other than ``'previous'`` — each answerable from the entries alone; a *start*
            [`solve`][specsolve._api.Model.solve] refuses; or a *reuse* without
            an *archive*, or of another spec, axis or *outputs*.
        LayoutError: An *archive* directory that holds something other than
            a sweep archive, a *reuse* that is no archive, or either in a
            layout that has changed since it was written.
        zipfile.BadZipFile: A *reuse* file that is not a zip archive.
        DataError: The axis's dimension has no labels, or the axis produced
            no slices.

    Warns:
        SpecsolveWarning: A *start* that leaves a slice no row, which starts
            that slice from nothing. An *archive* directory or a *reuse* with
            slices that another solver or other options solved, which are read
            back.
    """
    axis = axis_from(over)
    if axis.carry and executor is not None:
        raise SpecsolveError(
            'carry and executor are mutually exclusive: a carried value makes slice i+1 depend on '
            "slice i's answer, so the slices cannot run concurrently. Drop the executor, or drop the carry."
        )
    out = None if archive is None else Path(archive)
    if out is None and reuse is not None:
        raise SpecsolveError('reuse= copies slices into the archive of this sweep, so it needs one: pass archive=.')
    if out is not None:
        parquet.require('archive=')
        check_the_target(out, resumable=True)
    options = SolveOptions.of(solver_name, solver_options, also_record, outputs)
    slicing = slice_sources(spec, sources, axis)
    spec, sources, program, keys, slices = slicing.spec, slicing.sources, slicing.program, slicing.keys, slicing.slices
    starts = _slice_starts(start, axis, slices, program)
    if out is None:
        return _swept(slicing, axis, options, starts, executor, None)
    refuse_another_sweep(out, keys, slicing.stitch, options.outputs)
    tables = attach_sources(program, sources)[0]
    with (
        earlier_sweep(reuse, spec, axis.to_dict(), options.outputs) as earlier,
        sweep_archive(out, spec, tables, axis.to_dict(), keys, slicing.stitch, options.outputs) as answer,
    ):
        on_disk = SliceFiles(answer, keys, program, _time_zones(program, tables, keys))
        if earlier is not None:
            _copy_unchanged(earlier, on_disk, spec, axis)
        warn_of_other_settings(answer, options.settings)
        sweep = _swept(slicing, axis, options, starts, executor, on_disk)
        sweep = replace(sweep, sources=carried_sources(out, tables))
        if out.suffix == '.zip':
            sweep = replace(sweep, _slices=on_disk.tables(eager=True))
    return sweep


def _time_zones(program: Program, tables: Mapping[str, pl.DataFrame], keys: pl.Series) -> dict[str, str]:
    """The time zone of each column of labels in the answer that has one: of *keys*, and of the dimensions of *program* in its *tables*."""
    labels = [keys, *(labels_of(program, tables, dim) for dim in program.dimensions)]
    return {
        column.name: column.dtype.time_zone
        for column in labels
        if isinstance(column.dtype, pl.Datetime) and column.dtype.time_zone
    }


def _copy_unchanged(earlier: Path, on_disk: SliceFiles, spec: Spec, axis: Axis) -> None:
    """Copy each slice of the answer *earlier* that was built from the same data into *on_disk*, for the sweep to read back.

    Both are in an archive of *spec* swept along *axis*, and each is sliced
    from the sources beside it. A source that is equal whole is cut equal, so
    only the others are compared slice by slice, with what the slicing adds
    for an alias of the cut dimension. Under a carry a slice is also built
    from the answer before it, so the copying stops at the first slice that
    differs. An answer that has a slice already is left alone, so a chain
    never mixes two runs.
    """
    answer = on_disk.directory
    if stored(answer, RECORD_FILE, 0).parent.exists():
        return
    before, now = (
        {file.stem: parquet.read(file) for file in (at.parent / SOURCES_DIR).glob('*.parquet')}
        for at in (earlier, answer)
    )
    cuts_before, cuts_now = (slice_sources(spec, tables, axis).slices for tables in (before, now))
    keys_before, keys_now = (json.loads((at / MANIFEST_FILE).read_text())['keys'] for at in (earlier, answer))
    positions = {key: position for position, key in enumerate(keys_before)}
    compared = [name for name in cuts_now[0].sources if name not in now or not _same(now[name], before[name])]
    unchanged: dict[int, int] = {}
    for position, key in enumerate(keys_now):
        there = positions.get(key)
        if (
            there is not None
            and (there == position or not axis.carry)
            and all(_same(cuts_now[position].sources[name], cuts_before[there].sources[name]) for name in compared)
        ):
            unchanged[position] = there
        elif axis.carry:
            break
    write_reasons(answer, read_reasons(earlier))
    on_disk.copy(earlier, unchanged)


def _same(one: ReadSource, other: ReadSource) -> bool:
    """Whether two sources are one table, types and row order included, since the files of a sweep are read as one."""
    ours, theirs = (
        pl.DataFrame({'label': source}) if (table := as_table(source)) is None else table.pipe(collected)
        for source in (one, other)
    )
    return ours.schema == theirs.schema and ours.equals(theirs)


def _swept(
    slicing: Slicing,
    axis: Axis,
    options: SolveOptions,
    starts: Sequence[Start | Literal['previous'] | None],
    executor: Executor | None,
    on_disk: SliceFiles | None,
) -> Sweep:
    """Every slice's answer absorbed in slice order, whatever a slice raises noting the slice.

    Closing the stream releases the serial fold's model. An archived sweep
    reads its tables and reasons off the archive, so a resume counts the
    slices it reads back.
    """
    slices, keys = slicing.slices, slicing.keys
    if executor is None:
        answered = _serially(slicing.slice_spec, slices, options, slicing.carry, on_disk, starts)
    else:
        answered = _pooled(executor, slicing.slice_spec, slices, options, on_disk, starts)
    rows: list[Record] = []
    taken: list[Metrics] = []
    tables: defaultdict[str, defaultdict[str, list[pl.LazyFrame]]] = defaultdict(lambda: defaultdict(list))
    reasons: Reasons = {}
    with closing(answered) as stream:
        try:
            for key, answer in stream:
                reasons = merged_reasons(reasons, answer.reasons)
                named = answer.as_slice(key, keys)
                assert named.metrics is not None, 'a slice is solved, and a solve always hands back its metrics'
                rows.append(named.record)
                taken.append(named.metrics)
                for kind, produced in named.tables.items() if on_disk is None else ():
                    for name, keyed in produced.items():
                        tables[kind][name].append(keyed)
        except Exception as exc:
            exc.add_note(f'in slice {slices[len(rows)].key!r} ({len(rows) + 1} of {len(slices)})')
            raise
    ran = keys[: len(rows)]
    if on_disk is None:
        per_name = _collected_per_name(tables)
    else:
        per_name = on_disk.tables(eager=False)
        reasons = read_reasons(on_disk.directory)
    return Sweep(
        key_name=keys.name,
        records=_by_slice(rows, RECORD_SCHEMA, ran),
        metrics=_by_slice(taken, METRICS_SCHEMA, ran),
        spec=slicing.spec,
        axis=axis,
        _slices=per_name,
        _reasons=reasons,
        _stitch=slicing.stitch,
        _outputs=options.outputs,
    )


def _slice_starts(
    start: Sweep | Result | Start | Literal['previous'] | None,
    axis: Axis,
    slices: Sequence[Slice],
    program: Program,
) -> Sequence[Start | Literal['previous'] | None]:
    """What each slice starts from: its cut of *start*, as it cut its sources, or the slice before it.

    Every cut is taken and checked before a slice is built, so a bad start
    stops the sweep before anything is solved, and a slice in another process
    takes its start as data in memory. A table without the sliced column, or a
    shape that is no table, reaches every slice whole.
    """
    if start is None or isinstance(start, str):
        refuse_unknown_start(start, program)
        return [start] * len(slices)
    column = axis.dim
    given = _start_tables(start, column)
    refuse_unknown_start(given, program)
    tables = {
        reader: {name: _start_table(program, reader, name, obj, column) for name, obj in named.items()}
        for reader, named in given.items()
    }
    _refuse_unknown_statuses_of(tables)
    starts = [_slice_start(tables, column, current) for current in slices]
    if empty := [current.key for current, cut in zip(slices, starts, strict=True) if cut is None]:
        warnings.warn(
            f'start= gives the slices {empty} no row, so they start from nothing: no table carries their '
            f'{column!r}, and none reaches every slice. The answer is the same; only the time it takes changes.',
            SpecsolveWarning,
            stacklevel=3,
        )
    return starts


def _start_table(
    program: Program, reader: str, name: str, obj: Source, column: str
) -> tuple[ReadSource, pl.LazyFrame | None]:
    """One table of a start, read as a single solve reads it, and as a table to cut on *column*, or ``None`` for another shape."""
    values, kind = start_parameter(program, reader, name)
    source = as_parameter_source(program, name, values.dims, obj, kind)
    table = as_table(source)
    return source, None if table is None else with_member_column(program, table, values.dims, column)


type _StartTables = Mapping[str, Mapping[str, tuple[ReadSource, pl.LazyFrame | None]]]


def _start_tables(start: Sweep | Result | Start, column: str) -> Mapping[str, Mapping[str, Source]]:
    """*start* as tables keyed as [`Start`][] is, an earlier sweep's keyed by *column*."""
    if isinstance(start, Result):
        return {
            reader: {name: table.pipe(collected) for name, table in tables.items()}
            for reader, tables in start._start().items()
        }
    if isinstance(start, Sweep):
        return start._start(column)
    return cast('Mapping[str, Mapping[str, Source]]', start)


def _refuse_unknown_statuses_of(tables: _StartTables) -> None:
    """Refuse a basis table of a start that holds a status outside the basis statuses, before a slice is cut.

    Each slice checks its own cut when it is solved, which is after the
    slices before it have solved and been archived.
    """
    for reader, named in tables.items():
        for name, (_, table) in named.items():
            if reader != 'primal' and table is not None and PublicColumn.VALUE in table.collect_schema().names():
                refuse_unknown_statuses(f'start= under {reader!r} for {ENTRIES[reader]}', name, table)


def _slice_start(tables: _StartTables, column: str, current: Slice) -> Start | None:
    """What *current* starts from, or ``None`` where its cut leaves no table a row."""
    cut: dict[str, dict[str, ReadSource]] = {}
    for reader, named in tables.items():
        for name, (obj, table) in named.items():
            if (piece := _cut_one(obj, table, column, current)) is not None:
                cut.setdefault(reader, {})[name] = piece
    return cast('Start', cut) if cut else None


def _cut_one(obj: ReadSource, table: pl.LazyFrame | None, column: str, current: Slice) -> ReadSource | None:
    """*obj* as one slice takes it: a table cut, read into memory to cross a process, or ``None`` where the cut leaves no row.

    A shape that is not a table, such as one number, carries no column to cut
    on and reaches the slice whole.
    """
    if table is None:
        return obj
    piece = (current.cut(table) if column in table.collect_schema().names() else table).pipe(collected)
    return piece if piece.height else None


def _collected_per_name(tables: Mapping[str, Mapping[str, list[pl.LazyFrame]]]) -> dict[str, dict[str, pl.LazyFrame]]:
    """Each name's keyed slices concatenated and collected into one table, by kind and name."""
    return {
        kind: {name: pl.concat(parts).pipe(collected).lazy() for name, parts in named.items()}
        for kind, named in tables.items()
    }


def _by_slice(
    rows: Sequence[Record] | Sequence[Metrics], schema: Mapping[str, pl.DataType | type[pl.DataType]], ran: pl.Series
) -> pl.DataFrame:
    """*rows*, one per slice that ran, as a table whose first column is the slice's key."""
    return pl.DataFrame([row._asdict() for row in rows], schema=schema).insert_column(0, ran)


def build_slice(
    spec: SpecLike,
    sources: Mapping[str, Source],
    over: Axis | Mapping[str, Any],  # pyrefly: ignore[explicit-any] — plain data, as JSON reads it
    key: Label,
    *,
    sweep: Sweep | None = None,
) -> Model:
    """Build the model of one slice of *over*, as [`solve_over`][] builds it.

    For looking at one slice alone: writing its LP file, reading a row, or
    solving it with other options.

    Args:
        spec: As [`solve_over`][] takes it.
        sources: The sources the sweep is cut from, as [`solve_over`][] takes
            them. A parameter the axis carries is a source like any other:
            the slice is built from the value given here, whichever slice it
            is.
        over: The axis, as [`solve_over`][] takes it.
        key: The slice's key, one of [`Sweep.keys`][]: the label of an
            [`EachLabel`][] slice, or the first label of an [`EachWindow`][]
            window.
        sweep: A sweep solved over these sources and this axis. Each carried
            parameter is then what the slice before *key* left in it, in
            place of the value in *sources*, so the model is the one that
            sweep solved. The first slice has none before it and takes
            *sources* as given, and so does every slice of an axis without a
            carry.

    Returns:
        The slice's model, as [`build`][specsolve._api.build] returns it. In
        its spec, an alias of the dimension that is cut is a dimension of its
        own, with every label.

    Raises:
        SpecsolveError: A *key* that is no slice of the axis, a *sweep* in
            which the slice before *key* did not run or left no values, or an
            axis or a carry [`solve_over`][] refuses.
        DataError: As [`solve_over`][] raises it.
    """
    axis = axis_from(over)
    slicing = slice_sources(spec, sources, axis)
    spec, slices = slicing.slice_spec, slicing.slices
    keys = [current.key for current in slices]
    if key not in keys:
        raise SpecsolveError(
            f'key={key!r} is no slice of this axis, whose {len(keys)} slices are keyed {_listed(keys)}. A key is '
            f'the label of an EachLabel slice, or the first label of an EachWindow window.'
        )
    position = keys.index(key)
    if sweep is None or position == 0:
        return build(spec, slices[position].sources)
    columns = entry_columns(slicing.program, 'primal')
    carried = {name: columns[name] for name in sorted({rule.variable for rule in slicing.carry.values()})}
    left = partial(_left_in, sweep, carried, isinstance(axis, EachWindow), key)
    *_, current = as_built(slices[position - 1 : position + 1], slicing.carry, left)
    return build(spec, current.sources)


def _left_in(
    sweep: Sweep, carried: Mapping[str, Sequence[str]], per_window: bool, key: Label, before: Slice
) -> dict[str, pl.DataFrame]:
    """What the slice *before* left in *sweep* of each variable *carried* gives the columns of, for the slice *key* to be built from.

    A carried sweep stopped at the first slice that left nothing, and built none after it.
    """
    column = sweep.key_name
    ran = sweep.records.filter(pl.col(column) == before.key)
    if ran.is_empty():
        raise SpecsolveError(
            f'sweep= did not run slice {before.key!r}, the one before {key!r}, so it holds no {[*carried]} '
            f'to build slice {key!r} from. It ran {len(sweep)} slice(s), keyed {_listed(sweep.keys)}. Without '
            f'sweep=, the slice is built from the sources as given.'
        )
    if not ran['has_primal'][0]:
        raise SpecsolveError(
            f'slice {before.key!r} terminated {ran["termination_condition"][0]} in sweep=, so it left no '
            f'{[*carried]} to build slice {key!r} from. A carried sweep stops at the first slice that '
            f'leaves nothing to carry, so slice {before.key!r} is the one to build.'
        )
    return {
        name: sweep.scan(name, per_window=per_window)
        .filter(pl.col(column) == before.key)
        .select(columns)
        .pipe(collected)
        for name, columns in carried.items()
    }


def _listed(keys: Sequence[Label]) -> str:
    """*keys* as a message names them: the first five, and how many follow."""
    shown = ', '.join(repr(key) for key in keys[:5])
    return shown if len(keys) <= 5 else f'{shown} and {len(keys) - 5} more'


@dataclass(frozen=True)
class Slicing:
    """A sweep's sources sliced along its axis, with what sliced them."""

    spec: Spec
    #: What each slice is built from: ``spec``, where an alias of the cut dimension is a dimension of its own.
    slice_spec: Spec
    #: A one-shot iterator read into a list, since every slice reads a source the axis does not cut.
    sources: dict[str, ReadSource]
    program: Program
    #: Each carry by the parameter it writes.
    carry: dict[str, CarryRule]
    keys: pl.Series
    slices: list[Slice]
    #: ``None`` for an [`EachLabel`][specsolve.EachLabel], whose slices are the answer.
    stitch: Stitch | None


def slice_sources(spec: SpecLike, sources: Mapping[str, Source], axis: Axis) -> Slicing:
    """*sources* sliced along *axis*, with every refusal of the spec, the axis and its carry.

    The one slicing a sweep, a slice built alone and an archive read back
    share, so each is refused and sliced as the sweep's, reading no data
    before the slices. Every carry is checked against the spec before any is
    checked against the sources and the axis, then the axis against the
    program, then the key name, then the slicing itself.
    """
    spec = as_spec(spec)
    program = check(spec)
    carry = {parameter: CarryRule.resolved(program, parameter, variable) for parameter, variable in axis.carry.items()}
    for parameter, rule in carry.items():
        rule.refuse_unseeded_or_misshapen(program, sources, parameter, axis.dim)
    sources = as_sources(program, sources)
    axis._refuse_an_uncuttable_program(program, sources)
    key_name = _key_name(program, axis)
    slices, stitch = axis._slice(program, sources, key_name)
    slice_spec = with_aliases_uncut(spec, axis.dim)
    return Slicing(spec, slice_spec, sources, program, carry, _slice_keys(key_name, slices), slices, stitch)


def _slice_keys(key_name: str, slices: Sequence[Slice]) -> pl.Series:
    """Each slice's key, as the column *key_name* every table of the sweep carries; no slice at all is refused."""
    if not slices:
        raise DataError('the axis produced no slices')
    return pl.Series(key_name, [current.key for current in slices])


def _key_name(program: Program, axis: Axis) -> str:
    """The column a sweep along *axis* is keyed by: the dimension of an [`EachLabel`][], and a name beside it for windows.

    A window's name is its ``key_name=``, else ``<dim>_start``. It is refused
    where it is reserved or a dimension the spec declares, and either axis's
    where a sweep table has a column of that name.
    """
    if isinstance(axis, EachLabel):
        name, given = axis.dim, f'EachLabel({axis.dim!r}) keys its slices by {axis.dim!r}, which'
    else:
        name = f'{axis.dim}_start' if axis.key_name is None else axis.key_name
        given = f'key_name={name!r}'
        refuse_reserved(name, given)
        if name in program.dimensions:
            raise SpecsolveError(
                f'{given} is a dimension the spec declares, so the slice key would collide '
                f'with a column the tables already carry. Name it something the spec does not use.'
            )
    fixed = tuple(dict.fromkeys((PublicColumn.VALUE, *Record._fields, *Metrics._fields)))
    if name in fixed:
        raise SpecsolveError(
            f'{given} is a column a sweep table carries ({", ".join(fixed)}), so the slice '
            f'key would replace it rather than sit beside it. Name it something else.'
        )
    return name


def _serially(
    spec: Spec,
    slices: Sequence[Slice],
    options: SolveOptions,
    carry: Mapping[str, CarryRule],
    on_disk: SliceFiles | None,
    starts: Sequence[Start | Literal['previous'] | None],
) -> Generator[tuple[Label, Answer], None, None]:
    """Each slice's answer, off one model updated in place; the caller closes the generator to release the model.

    A slice's metrics are its own solve's, although the model keeps summing across slices.
    """
    model: Model | None = None
    carried = {rule.variable for rule in carry.values()}
    last: tuple[int, Answer, Mapping[str, pl.DataFrame]] | None = None

    def left(before: Slice) -> Mapping[str, pl.DataFrame]:
        """The primal *before* left; a carried sweep stops at a slice that left none."""
        assert last is not None, 'a slice is asked for only after it was solved or read back'
        position, answer, primals = last
        if not primals:
            raise SpecsolveError(
                f'slice {before.key!r} ({position + 1} of {len(slices)}) terminated '
                f'{answer.record.termination_condition}, so slice {slices[position + 1].key!r} has no '
                f'{sorted(carried)} to start from. A carried sweep '
                f'stops at the first slice that leaves nothing to carry; the {position} before it solved.'
            )
        return primals

    try:
        for position, current in enumerate(as_built(slices, carry, left)):
            archived = None if on_disk is None else on_disk.read_back(position, carried)
            if archived is None:
                if model is None:
                    model = build(spec, current.sources)
                else:
                    model.update(current.sources)
                answer = model._solve(options, starts[position])._whole().in_memory()
            else:
                answer = archived
            primals = {name: table.pipe(collected) for name, table in answer.tables.get('primal', {}).items()}
            if archived is None and on_disk is not None:
                answer = on_disk.write(position, current.key, answer)
            last = (position, answer, primals)
            yield current.key, answer
    finally:
        if model is not None:
            model.close()


def _pooled(
    executor: Executor,
    spec: Spec,
    slices: Sequence[Slice],
    options: SolveOptions,
    on_disk: SliceFiles | None,
    starts: Sequence[Start | Literal['previous'] | None],
) -> Generator[tuple[Label, Answer], None, None]:
    """Each slice's answer in slice order, each built on its own, possibly in another process.

    A built model cannot cross a process, so only a thread pool shares the
    caller's memory. A slice that comes back is written here, by the process
    that owns the archive.
    """
    crosses = not isinstance(executor, ThreadPoolExecutor)
    memo: dict[str, tuple[Any, Any]] = {}  # pyrefly: ignore[explicit-any] — a source beside its encoding
    pending: list[Answer | Future[Answer]] = []
    for position, current in enumerate(slices):
        if (archived := None if on_disk is None else on_disk.read_back(position)) is not None:
            pending.append(archived)
        else:
            sources = _encode(current.sources, memo) if crosses else dict(current.sources)
            pending.append(executor.submit(_run_slice, spec, sources, crosses, options, starts[position]))
    for position, (current, done) in enumerate(zip(slices, pending, strict=True)):
        if isinstance(done, Answer):
            yield current.key, done
            continue
        answer = done.result()
        tables = {kind: {name: t.lazy() for name, t in _decode(named).items()} for kind, named in answer.tables.items()}
        answer = replace(answer, tables=tables)
        yield current.key, on_disk.write(position, current.key, answer) if on_disk is not None else answer


def _run_slice(
    spec: Spec,
    encoded: dict[str, Any],  # pyrefly: ignore[explicit-any] — what crossed to the worker
    encode_out: bool,
    options: SolveOptions,
    start: Start | Literal['previous'] | None,
) -> Answer:
    """One slice, start to finish, over plain data; module-level so a remote executor can pickle it."""
    sources = _decode(encoded)
    for name, obj in sources.items():
        if isinstance(obj, (str, Path)) and not Path(obj).exists():
            raise SpecsolveError(
                f'source {name!r}: the worker that runs this slice cannot read {str(obj)!r}, because a path '
                f'crosses to the workers as the path. Pass the table instead, such as pl.read_parquet({str(obj)!r}), '
                'and it crosses as parquet bytes.'
            )
    with build(spec, sources) as model, model._solve(options, start) as result:
        answer = result._whole().in_memory()
        if not encode_out:
            return answer
        return replace(answer, tables={kind: _encode(named, {}) for kind, named in answer.tables.items()})


# ---------------------------------------------------------------------------
# the wire
# ---------------------------------------------------------------------------


def _encode(
    sources: Mapping[str, ReadSource],
    memo: dict[str, tuple[Any, Any]],  # pyrefly: ignore[explicit-any] — a source beside its encoding
) -> dict[str, Any]:  # pyrefly: ignore[explicit-any] — a table crosses as parquet bytes
    """Sources as a worker is handed them: a table as parquet ``bytes``, anything else as itself, *memo* encoding each table once."""
    for name, obj in sources.items():
        if name in memo and memo[name][0] is obj:
            continue
        if (table := None if isinstance(obj, (str, Path)) else as_table(obj)) is None:
            memo[name] = (obj, obj)
        else:
            buffer = io.BytesIO()
            parquet.write(table.pipe(collected), buffer)
            memo[name] = (obj, buffer.getvalue())
    return {name: memo[name][1] for name in sources}


def _decode(encoded: Mapping[str, Any]) -> dict[str, Any]:  # pyrefly: ignore[explicit-any] — a table crosses as parquet bytes
    """The inverse of [`_encode`][]; anything not ``bytes`` passes through."""
    return {name: parquet.read(io.BytesIO(v)) if isinstance(v, bytes) else v for name, v in encoded.items()}
