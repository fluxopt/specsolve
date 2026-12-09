"""``solve_over``: one spec solved once per slice of an axis, and the answers folded into a sweep.

A program cannot contain a loop; a process may loop over programs. This is the
driver above [`specsolve._api`][], built from the public verbs. The
caller-facing rules are [sweeps](https://specsolve.readthedocs.io/en/latest/reference/sweeps/).
"""

from __future__ import annotations

import io
from collections import Counter, defaultdict
from collections.abc import Iterator, Mapping
from concurrent.futures import Executor, Future, ThreadPoolExecutor
from contextlib import closing
from dataclasses import replace
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, NamedTuple

import polars as pl

from specsolve import _parquet as parquet
from specsolve._answer import Answer, merged_reasons
from specsolve._answer.layout import read_reasons
from specsolve._answer.records import METRICS_SCHEMA, RECORD_SCHEMA, Metrics, Record
from specsolve._api import SolveOptions, attach_sources, build, check, slice_starts
from specsolve._archive_layout import carried_sources, check_the_target, sweep_archive
from specsolve._collect import collected
from specsolve._inputs import as_spec, as_table
from specsolve._names import VALUE, refuse_reserved
from specsolve._sweep.axes import Axis, EachWindow, Slice, as_built, axis_from
from specsolve._sweep.sweep import SliceFiles, Sweep, slice_tables
from specsolve.errors import DataError, SpecsolveError

if TYPE_CHECKING:
    from collections.abc import Generator, Iterable, Sequence

    from mathspec.program import Program
    from mathspec.spec import Spec

    from specsolve._answer import Output, Reasons
    from specsolve._answer.result import Result
    from specsolve._api import Model, Start
    from specsolve._inputs import Label, Source, SpecLike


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
) -> Sweep:
    """Solve *spec* once per slice of *over* and fold the answers together.

    The rules are [sweeps](https://specsolve.readthedocs.io/en/latest/reference/sweeps/).

    Args:
        spec: As [`check`][specsolve._api.check] takes it. Parsed once, whichever
            executor runs the slices.
        sources: As [`build`][specsolve._api.build] takes them, every shape
            included; the axis filters the parameters and relations that carry
            it and passes the rest through.
        over: The axis: [`EachLabel`][] or [`EachWindow`][], or the plain
            data its ``to_dict`` writes. An axis's ``carry=`` chains its
            slices, and its ``key_name=`` names the slice column.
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
            already there, which is how an interrupted sweep resumes. A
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
            refuses; a *start* word other than ``'previous'`` — each answerable from the entries alone; keys of more than one
            type, or two keys of one text; or a *start*
            [`solve`][specsolve._api.Model.solve] refuses.
        LayoutError: An *archive* directory that holds something other than
            a sweep archive, or one in a layout that has changed since it was
            written.
        DataError: No source carries an EachLabel axis, a labels table
            carries it, an EachWindow axis's dimension has no labels, or the
            axis produced no slices.

    Warns:
        SpecsolveWarning: A source carrying an EachLabel axis that is
            short of a label another has — that slice builds it empty —
            or a *start* that leaves a slice no row, which starts that slice
            from nothing.
    """
    axis = axis_from(over)
    if axis.carry and executor is not None:
        raise SpecsolveError(
            'carry and executor are mutually exclusive: a carried value makes slice i+1 depend on '
            "slice i's answer, so the slices cannot run concurrently. Drop the executor, or drop the carry."
        )
    out = None if archive is None else Path(archive)
    if out is not None:
        parquet.require('archive=')
        check_the_target(out, resumable=True)
    options = SolveOptions.of(solver_name, solver_options, also_record, outputs)
    spec, sources, program, carry, keys, slices, horizon = slice_sources(spec, sources, axis)
    starts = slice_starts(start, axis, slices, program)

    def folded(on_disk: SliceFiles | None) -> Sweep:
        """Every slice's answer absorbed in slice order, whatever a slice raises noting the slice.

        Closing the stream releases the serial fold's model. An archived sweep
        reads its tables and reasons off the archive, so a resume counts the
        slices it reads back.
        """
        if executor is None:
            answered = _serially(spec, slices, options, carry, on_disk, starts)
        else:
            answered = _pooled(executor, spec, slices, options, on_disk, starts)
        rows: list[Record] = []
        taken: list[Metrics] = []
        tables: defaultdict[str, defaultdict[str, list[pl.LazyFrame]]] = defaultdict(lambda: defaultdict(list))
        reasons: Reasons = {}
        with closing(answered) as stream:
            try:
                for key, answer in stream:
                    reasons = merged_reasons(reasons, answer.reasons)
                    named = answer.sliced(keys.name, key)
                    assert named.metrics is not None, 'a slice is solved, and a solve always hands back its metrics'
                    rows.append(named.record)
                    taken.append(named.metrics)
                    for kind, name, keyed in _keyed_tables(answer, keys, key) if on_disk is None else ():
                        tables[kind][name].append(keyed)
            except Exception as exc:
                exc.add_note(f'in slice {slices[len(rows)].key!r} ({len(rows) + 1} of {len(slices)})')
                raise
        ran = keys[: len(rows)]
        if on_disk is None:
            per_name = _collected_per_name(tables)
        else:
            per_name = slice_tables(on_disk.directory, eager=False)
            reasons = read_reasons(on_disk.directory)
        return Sweep(
            key_name=keys.name,
            records=_by_slice(rows, RECORD_SCHEMA, ran),
            metrics=_by_slice(taken, METRICS_SCHEMA, ran),
            spec=spec,
            axis=axis,
            _slices=per_name,
            _reasons=reasons,
            _horizon=horizon,
            _outputs=options.outputs,
        )

    if out is None:
        return folded(None)
    tables = _archived_sources(program, axis, sources, slices[0].sources)
    with sweep_archive(out, spec, tables, axis.to_dict(), keys, horizon, options.outputs) as (answer, write):
        on_disk = SliceFiles(answer, keys, write)
        sweep = replace(folded(on_disk), sources=carried_sources(out, tables))
        if out.suffix == '.zip':
            sweep = replace(sweep, _slices=slice_tables(answer, eager=True))
    return sweep


def _keyed_tables(answer: Answer, keys: pl.Series, key: Label) -> Iterator[tuple[str, str, pl.LazyFrame]]:
    """Each table of one slice's answer, by kind and name, with the slice's *key* as its first column, typed as *keys*."""
    for kind, produced in answer.tables.items():
        for name, table in produced.items():
            yield kind, name, table.select(pl.lit(key, dtype=keys.dtype).alias(keys.name), pl.all())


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


def _archived_sources(
    program: Program, axis: Axis, sources: Mapping[str, Source], one_slice: Mapping[str, Source]
) -> dict[str, pl.DataFrame | pl.LazyFrame]:
    """The tidy table each source of the sweep is archived as, keyed as *sources* are.

    A windowed sweep's sources are the ones a single solve attaches, so they
    are tidied whole. An [`EachLabel`][] sweep's are tidied from *one_slice*,
    except the ones the axis cuts, which are archived whole. Either is refused
    where a build would refuse it, before the archive is written from it.
    """
    if isinstance(axis, EachWindow):
        return dict(attach_sources(program, sources)[0])
    tables: dict[str, pl.DataFrame | pl.LazyFrame] = dict(attach_sources(program, one_slice)[0])
    for name, obj in sources.items():
        if (table := as_table(obj)) is not None and axis.dim in table.collect_schema().names():
            tables[name] = _uncut(program, axis.dim, name, table)
    return {name: tables[name] for name in sources}


def _uncut(program: Program, dim: str, name: str, table: pl.LazyFrame) -> pl.LazyFrame:
    """A source an [`EachLabel`][] sweep cuts, as its tidy columns with the axis column *dim* first."""
    entry = program.parameters.get(name)
    return table.select(dim, *([*entry.dims, VALUE] if entry else program.relations[name].roles))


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
        The slice's model, as [`build`][specsolve._api.build] returns it.

    Raises:
        SpecsolveError: A *key* that is no slice of the axis, a *sweep* in
            which the slice before *key* did not run or left no values, or an
            axis or a carry [`solve_over`][] refuses.
        DataError: As [`solve_over`][] raises it.
    """
    axis = axis_from(over)
    slicing = slice_sources(spec, sources, axis)
    spec, slices = slicing.spec, slicing.slices
    keys = [current.key for current in slices]
    if key not in keys:
        raise SpecsolveError(
            f'key={key!r} is no slice of this axis, whose {len(keys)} slices are keyed {_listed(keys)}. A key is '
            f'the label of an EachLabel slice, or the first label of an EachWindow window.'
        )
    position = keys.index(key)
    if sweep is None or position == 0:
        return build(spec, slices[position].sources)
    carried = sorted({variable for variable, _ in slicing.carry.values()})
    left = partial(_left_in, sweep, carried, isinstance(axis, EachWindow), key)
    *_, current = as_built(slices[position - 1 : position + 1], slicing.carry, left)
    return build(spec, current.sources)


def _left_in(
    sweep: Sweep, carried: Sequence[str], per_window: bool, key: Label, before: Slice
) -> dict[str, pl.DataFrame]:
    """What the slice *before* left in *sweep* of each *carried* variable, for the slice *key* to be built from.

    A carried sweep stopped at the first slice that left nothing, and built none after it.
    """
    column = sweep.key_name
    ran = sweep.records.filter(pl.col(column) == before.key)
    if ran.is_empty():
        raise SpecsolveError(
            f'sweep= did not run slice {before.key!r}, the one before {key!r}, so it holds no {carried} '
            f'to build slice {key!r} from. It ran {len(sweep)} slice(s), keyed {_listed(sweep.keys)}. Without '
            f'sweep=, the slice is built from the sources as given.'
        )
    if not ran['has_primal'][0]:
        raise SpecsolveError(
            f'slice {before.key!r} terminated {ran["termination_condition"][0]} in sweep=, so it left no '
            f'{carried} to build slice {key!r} from. A carried sweep stops at the first slice that '
            f'leaves nothing to carry, so slice {before.key!r} is the one to build.'
        )
    return {
        name: sweep.scan(name, per_window=per_window).filter(pl.col(column) == before.key).drop(column).pipe(collected)
        for name in carried
    }


def _listed(keys: Sequence[Label]) -> str:
    """*keys* as a message names them: the first five, and how many follow."""
    shown = ', '.join(repr(key) for key in keys[:5])
    return shown if len(keys) <= 5 else f'{shown} and {len(keys) - 5} more'


class Slicing(NamedTuple):
    """A sweep's sources sliced along its axis: the spec, the sources, its program, the carry, the keys, the slices and the horizon.

    ``sources`` holds a one-shot iterator read into a list, since every slice
    reads a source the axis does not cut. ``carry`` is ``{parameter:
    (variable, dropped)}``, ``dropped`` being the one dimension the carry
    collapses, the one an [`EachWindow`][] advances along, or ``None`` where
    the whole table moves forward. ``horizon`` is the labels each window
    keeps, or ``None`` for an [`EachLabel`][specsolve.EachLabel].
    """

    spec: Spec
    sources: dict[str, Source]
    program: Program
    carry: dict[str, tuple[str, str | None]]
    keys: pl.Series
    slices: list[Slice]
    horizon: pl.DataFrame | None


def slice_sources(spec: SpecLike, sources: Mapping[str, Source], axis: Axis) -> Slicing:
    """*sources* sliced along *axis*, with every refusal of the spec, the axis and its carry.

    The one slicing a sweep, a slice built alone and an archive read back
    share, so each is refused and sliced as the sweep's, reading no data
    before the slices.
    """
    spec = as_spec(spec)
    sources = {name: list(obj) if isinstance(obj, Iterator) else obj for name, obj in sources.items()}
    program = check(spec)
    windowed = axis.dim if isinstance(axis, EachWindow) else None
    carry = {
        parameter: _carried(program, sources, windowed, parameter, variable)
        for parameter, variable in axis.carry.items()
    }
    default = f'{axis.dim}_start' if isinstance(axis, EachWindow) else axis.dim
    key_name = default if axis.key_name is None else axis.key_name
    slices, horizon = axis._slice(program, sources, key_name)
    return Slicing(spec, sources, program, carry, _slice_keys(program, key_name, slices), slices, horizon)


def _carried(
    program: Program, sources: Mapping[str, Source], windowed: str | None, parameter: str, variable: str
) -> tuple[str, str | None]:
    """The carry of *variable* into *parameter*: the variable, and the one dimension it collapses, or ``None``.

    A carry hands on the row at a slice's horizon end, so it collapses at most
    the dimension *windowed*, the one an [`EachWindow`][] advances along. Its
    parameter needs a seed in *sources* for the first slice.
    """
    dropped = _collapsed(program, parameter, variable)
    over = list(program.parameters[parameter].dims)
    if parameter not in sources:
        raise SpecsolveError(
            f'carry writes {parameter!r} from the second slice on, and the first slice has nothing to '
            f'start from: supply {parameter!r} in sources as the seed.'
        )
    if windowed in over:
        raise SpecsolveError(
            f'carry {parameter!r} <- {variable!r} keeps {windowed!r}, the dimension the sweep windows, '
            f'and no two windows hold the same labels: the rows one window solved are at labels the next '
            f'does not have. Carry into a parameter that is not over {windowed!r}, which takes the row at '
            f"a window's horizon end."
        )
    if dropped is not None and dropped != windowed:
        advance = 'this axis advances along none' if windowed is None else f'this axis advances along {windowed!r}'
        raise SpecsolveError(
            f'carry {parameter!r} <- {variable!r} collapses {dropped!r}, and {advance}: a carry hands '
            f"on the row at a slice's horizon end, so it can only collapse the dimension the sweep advances "
            f'along. Reduce {dropped!r} in the YAML — a derived variable is where the linopy lane can see '
            f'the math — so that {parameter!r} and {variable!r} are over the same dimensions.'
        )
    return variable, dropped


def _collapsed(program: Program, parameter: str, variable: str) -> str | None:
    """The one dimension a carry of *variable* into *parameter* collapses, or ``None``; refuses one the spec cannot line up.

    Asked of the spec alone, before the carry's seed and the axis are.
    """
    if parameter not in program.parameters:
        raise SpecsolveError(f'carry writes parameter {parameter!r}, which the spec does not declare')
    if variable not in program.variables:
        raise SpecsolveError(f'carry reads variable {variable!r}, which the spec does not declare')
    over = list(program.parameters[parameter].dims)
    source = list(program.variables[variable].dims)
    if missing := [d for d in over if d not in source]:
        raise SpecsolveError(
            f'carry {parameter!r} <- {variable!r} cannot line up: {parameter!r} is over {over}, and '
            f'{variable!r} is over {source}, which has no {missing}. A carry copies a variable into a '
            f'parameter, so the parameter cannot be over more than the variable is.'
        )
    dropped = [d for d in source if d not in over]
    if len(dropped) > 1:
        raise SpecsolveError(
            f'carry {parameter!r} <- {variable!r} would collapse {dropped} at once: {variable!r} is over '
            f'{source} and {parameter!r} over {over}. A carry collapses the one dimension the sweep '
            f'advances along, so reduce the others in the YAML — a derived variable is where the linopy lane '
            f'can see the math.'
        )
    return dropped[0] if dropped else None


def _slice_keys(program: Program, key_name: str, slices: Sequence[Slice]) -> pl.Series:
    """Each slice's key, as the column *key_name* every table of the sweep carries.

    Refused: no slice at all, keys that fit no one type, which are refused
    rather than coerced, and two keys of one text, which the record names a
    slice by.
    """
    _refuse_a_taken_key_name(program, key_name)
    if not slices:
        raise DataError('the axis produced no slices')
    labels = [current.key for current in slices]
    try:
        keys = pl.Series(key_name, labels)
    except TypeError as apart:
        kinds = sorted({type(key).__name__ for key in labels})
        raise SpecsolveError(
            f'the keys of this sweep fit no one column type ({", ".join(kinds)}), so its files could not all '
            f'write {key_name!r} as one. Every file carries the key, and a column that changes type between '
            f'them cannot be concatenated or loaded into one table. Give the labels one type in every source.'
        ) from apart
    if repeated := [text for text, count in Counter(map(str, labels)).items() if count > 1]:
        raise SpecsolveError(
            f'the key {repeated[0]!r} names more than one slice of this sweep, and the record names a slice '
            f'by its key as text, so those slices could not be told apart. Give each slice its own key.'
        )
    return keys


def _refuse_a_taken_key_name(program: Program, key_name: str) -> None:
    """Refuse a *key_name* that is reserved, a dimension the spec declares, or a column a sweep table carries."""
    refuse_reserved(key_name, f'key_name={key_name!r}')
    if key_name in program.dimensions:
        raise SpecsolveError(
            f'key_name={key_name!r} is a dimension the spec declares, so the slice key would collide '
            f'with a column the tables already carry. Name it something the spec does not use.'
        )
    fixed = tuple(dict.fromkeys((VALUE, *Record._fields, *Metrics._fields)))
    if key_name in fixed:
        raise SpecsolveError(
            f'key_name={key_name!r} is a column a sweep table carries ({", ".join(fixed)}), so the slice '
            f'key would replace it rather than sit beside it. Name it something else.'
        )


def _serially(
    spec: Spec,
    slices: Sequence[Slice],
    options: SolveOptions,
    carry: Mapping[str, tuple[str, str | None]],
    on_disk: SliceFiles | None,
    starts: Sequence[Start | Literal['previous'] | None],
) -> Generator[tuple[Label, Answer], None, None]:
    """Each slice's answer, off one model updated in place; the caller closes the generator to release the model."""
    model: Model | None = None
    carried = {variable for variable, _ in carry.values()}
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
                answer = _answers(model._solve(options, starts[position]))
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


def _answers(result: Result) -> Answer:
    """One slice's answer as plain data, every declared expression evaluated now.

    Its metrics are the result's, already its own share although a serial
    fold's model keeps summing across slices.
    """
    assert result.metrics is not None, 'a solve always hands back its metrics'
    if not result.has_primal:
        return replace(result._answer, tables={}, reasons={})
    return result._whole().in_memory()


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
        answer = _answers(result)
        if not encode_out:
            return answer
        return replace(answer, tables={kind: _encode(named, {}) for kind, named in answer.tables.items()})


# ---------------------------------------------------------------------------
# the wire
# ---------------------------------------------------------------------------


def _encode(
    sources: Mapping[str, Source],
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
