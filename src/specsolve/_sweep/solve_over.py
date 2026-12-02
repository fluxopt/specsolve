"""``solve_over``: one spec solved once per slice of an axis, and the answers folded into a sweep.

A program cannot contain a loop; a process may loop over programs. This is the
driver above [`specsolve._api`][], built from the public verbs.

    scenario / sweep    ``EachLabel('scenario')``            independent
    myopic pathway      ``EachLabel('period', carry=...)``
    rolling horizon     ``EachWindow('snapshot', horizon=24, lookahead=24, carry=...)``

The axes are [`specsolve._sweep.axes`][] and what a fold returns is
[`specsolve._sweep.sweep`][]. [`build_slice`][] builds the model of one slice alone,
as the driver builds it. The caller-facing rules are [sweeps](https://specsolve.readthedocs.io/en/latest/reference/sweeps/).
"""

from __future__ import annotations

import io
from collections.abc import Iterator, Mapping
from concurrent.futures import Executor, ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import replace
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, NamedTuple

import polars as pl

from specsolve import _parquet as parquet
from specsolve._answer.records import Metrics, Record
from specsolve._api import SolveOptions, attach_sources, build, check
from specsolve._archive_layout import ANSWER_DIR, carried_sources, check_the_target, sweep_archive
from specsolve._collect import collected
from specsolve._inputs import as_spec, as_table
from specsolve._names import VALUE, refuse_reserved
from specsolve._start import slice_starts
from specsolve._sweep.axes import Axis, EachWindow, as_built, axis_from, carry_plan, sources_with_column
from specsolve._sweep.sweep import SliceFiles, Sweep, one_key_type, refuse_another_sweep, sweep_manifest
from specsolve.errors import DataError, SpecsolveError

if TYPE_CHECKING:
    from collections.abc import Generator, Iterable, Sequence

    from mathspec.program import Program
    from mathspec.spec import Spec

    from specsolve._answer import Answer
    from specsolve._answer.outputs import Output
    from specsolve._answer.result import Result
    from specsolve._api import Model
    from specsolve._benders import Benders
    from specsolve._inputs import Label, Source, SpecLike
    from specsolve._start import Start
    from specsolve._sweep.axes import CarryRule, Slice, Stitch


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
    decomposition: Benders | None = None,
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
        decomposition: How each slice is solved, as
            [`solve`][specsolve._api.solve] takes it: a
            [`Benders`][specsolve._benders.Benders] solves each slice by
            decomposition and folds its answer as any other. *start* then
            gives each slice's loop the first stage it begins from:
            ``'previous'`` the first stage the slice before it chose, without
            an executor. No cut crosses from one slice to the next, since a
            slice's data differs.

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
    axis = _as_axis(over)
    carry = axis.carry
    if carry and executor is not None:
        raise SpecsolveError(
            'carry and executor are mutually exclusive: a carried value makes slice i+1 depend on '
            "slice i's answer, so the slices cannot run concurrently. Drop the executor, or drop the carry."
        )
    out = None if archive is None else Path(archive)
    if out is not None:
        parquet.require('archive=')
        check_the_target(out, resumable=True)
    options = SolveOptions.of(solver_name, solver_options, also_record, outputs)
    asked = options.outputs
    spec, sources, program, plan, key_name, slices, stitch = _cut_slices(spec, sources, axis)
    keys = [current.key for current in slices]
    key_dtype = one_key_type(keys, key_name)
    starts = slice_starts(start, axis, slices, program)

    def folded(on_disk: SliceFiles | None) -> Sweep:
        if executor is None:
            answered = _serially(spec, slices, options, plan, on_disk, starts, decomposition)
        else:
            answered = _pooled(executor, spec, slices, options, on_disk, starts, decomposition)
        return replace(Sweep._folded(key_name, stitch, answered, on_disk, key_dtype, asked, spec), axis=axis)

    if out is None:
        return folded(None)
    if out.suffix != '.zip':
        refuse_another_sweep(out / ANSWER_DIR, sweep_manifest(key_name, keys, stitch, asked))
    tables = _archived_sources(program, axis, sources, slices[0].sources)
    with sweep_archive(out, spec, tables, axis.to_dict()) as (answer, write):
        on_disk = SliceFiles.opened(
            answer, key_name, keys, key_dtype, stitch, asked, spec, write, decomposed=decomposition is not None
        )
        sweep = replace(folded(on_disk), sources=carried_sources(out, tables))
        if out.suffix == '.zip':
            sweep = replace(sweep, _slices=on_disk.tables(eager=True))
    return sweep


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
    axis = _as_axis(over)
    spec, sources, _, plan, _, slices, _ = _cut_slices(spec, sources, axis)
    keys = [current.key for current in slices]
    if key not in keys:
        raise SpecsolveError(
            f'key={key!r} is no slice of this axis, whose {len(keys)} slices are keyed {_listed(keys)}. A key is '
            f'the label of an EachLabel slice, or the first label of an EachWindow window.'
        )
    position = keys.index(key)
    if sweep is None or position == 0:
        return build(spec, slices[position].sources)
    carried = sorted({rule.variable for rule in plan.values()})
    left = partial(_left_in, sweep, carried, isinstance(axis, EachWindow), key)
    *_, current = as_built(slices[position - 1 : position + 1], plan, left)
    return build(spec, current.sources)


class _Slices(NamedTuple):
    """A sweep's slices, with what cut them: the spec, its program, the carry plan, the key name and the stitch."""

    spec: Spec
    sources: dict[str, Source]
    program: Program
    plan: Mapping[str, CarryRule]
    key_name: str
    slices: list[Slice]
    stitch: Stitch | None


def _cut_slices(spec: SpecLike, sources: Mapping[str, Source], axis: Axis) -> _Slices:
    """*sources* cut along *axis* into slices, with every refusal of the spec, the axis and its carry.

    [`solve_over`][] and [`build_slice`][] both cut through this, so a slice
    built alone is refused where the sweep would be and cut as the sweep cuts it.
    """
    spec = as_spec(spec)
    sources = _materialised(sources)
    program = check(spec)
    plan = carry_plan(program, axis)
    _refuse_an_unseeded_or_misshapen_carry(plan, axis, sources, program)
    axis._refuse_an_uncuttable_program(program, sources)
    key_name = _key_column(axis, program)
    slices, stitch = axis._slice(program, sources, key_name)
    if not slices:
        raise DataError('the axis produced no slices')
    return _Slices(spec, sources, program, plan, key_name, slices, stitch)


def _as_axis(over: Axis | Mapping[str, Any]) -> Axis:  # pyrefly: ignore[explicit-any] — plain data, as JSON reads it
    """*over* as the axis it names, a mapping read as an axis's ``to_dict`` writes it."""
    axis = axis_from(over) if isinstance(over, Mapping) else over
    if not isinstance(axis, Axis):
        raise SpecsolveError(
            f"over= takes EachLabel or EachWindow, or the mapping an axis's to_dict writes (got {type(over).__name__})."
        )
    return axis


def _left_in(
    sweep: Sweep, variables: Sequence[str], per_window: bool, key: Label, before: Slice
) -> dict[str, pl.DataFrame]:
    """What the slice *before* left in *sweep* of each of *variables*, for the slice *key* to be built from.

    A carried sweep stops at the first slice that leaves nothing to carry, so
    the slice after one that did not solve was never built, and neither was
    any slice after that one. Both are refused, since the tables read here
    would be empty and the model built from them one no sweep solved.
    """
    column = sweep.key_name
    ran = sweep.records.filter(pl.col(column) == before.key)
    if ran.is_empty():
        raise SpecsolveError(
            f'sweep= did not run slice {before.key!r}, the one before {key!r}, so it holds no {list(variables)} '
            f'to build slice {key!r} from. It ran {len(sweep)} slice(s), keyed {_listed(sweep.keys)}. Without '
            f'sweep=, the slice is built from the sources as given.'
        )
    if not ran['has_primal'][0]:
        raise SpecsolveError(
            f'slice {before.key!r} terminated {ran["termination_condition"][0]} in sweep=, so it left no '
            f'{list(variables)} to build slice {key!r} from. A carried sweep stops at the first slice that '
            f'leaves nothing to carry, so slice {before.key!r} is the one to build.'
        )
    return {
        name: sweep.scan(name, per_window=per_window).filter(pl.col(column) == before.key).drop(column).pipe(collected)
        for name in variables
    }


def _listed(keys: Sequence[Label]) -> str:
    """*keys* as a message names them: the first five, and how many follow."""
    shown = ', '.join(repr(key) for key in keys[:5])
    return shown if len(keys) <= 5 else f'{shown} and {len(keys) - 5} more'


def _materialised(sources: Mapping[str, Source]) -> dict[str, Source]:
    """*sources* with each one-shot iterator read into a list.

    Every slice and the archive read a source the axis does not cut, so an
    iterator would be spent after the first read.
    """
    return {name: list(obj) if isinstance(obj, Iterator) else obj for name, obj in sources.items()}


def _archived_sources(
    program: Program,
    axis: Axis,
    sources: Mapping[str, Source],
    one_slice: Mapping[str, Source],
) -> dict[str, pl.DataFrame | pl.LazyFrame]:
    """The tidy table each source of the sweep is archived as, keyed as *sources* are.

    A windowed sweep's sources are the ones a single solve attaches, so they
    are tidied whole. An [`EachLabel`][] sweep's are tidied from *one_slice*, except
    the ones the axis cut, which [`_uncut`][] gives. Either is refused here
    where a build would refuse it, before the archive is written from it.

    Raises:
        DataError: As [`build`][] refuses the sources.
    """
    if isinstance(axis, EachWindow):
        return dict(attach_sources(program, sources)[0])
    tidied, _ = attach_sources(program, one_slice)
    cut = {name: _uncut(program, axis, name, t) for name, t in sources_with_column(sources, axis.dim).items()}
    held = {**tidied, **cut}
    return {name: held[name] for name in sources}


def _uncut(program: Program, axis: Axis, name: str, table: pl.LazyFrame) -> pl.LazyFrame:
    """A source an [`EachLabel`][] sweep cuts, as its tidy columns with the axis column first."""
    declared = [*program.parameters[name].dims, VALUE] if name in program.parameters else program.relations[name].roles
    return table.select(axis.dim, *declared)


def _refuse_an_unseeded_or_misshapen_carry(
    plan: Mapping[str, CarryRule],
    axis: Axis,
    first: Mapping[str, Source],
    program: Program,
) -> None:
    """Refuse a carry with no seed, one that keeps the dimension an [`EachWindow`][] cuts, or one that collapses another.

    Reads no source: the seed is a key of *first*, and the windowed dimension
    is the axis's own.
    """
    for parameter, rule in plan.items():
        if parameter not in first:
            raise SpecsolveError(
                f'carry writes {parameter!r} from the second slice on, and the first slice has nothing to '
                f'start from: supply {parameter!r} in sources as the seed.'
            )
        if isinstance(axis, EachWindow) and axis.dim in program.parameters[parameter].dims:
            raise SpecsolveError(
                f'carry {parameter!r} <- {rule.variable!r} keeps {axis.dim!r}, the dimension the sweep windows, '
                f'and no two windows hold the same labels: the rows one window solved are at labels the next '
                f'does not have. Carry into a parameter that is not over {axis.dim!r}, which takes the row at '
                f"a window's horizon end."
            )
        if rule.dropped is None:
            continue
        if isinstance(axis, EachWindow) and rule.dropped == axis.dim:
            continue
        advance = (
            f'this axis advances along {axis.dim!r}'
            if isinstance(axis, EachWindow)
            else 'this axis advances along none'
        )
        raise SpecsolveError(
            f'carry {parameter!r} <- {rule.variable!r} collapses {rule.dropped!r}, and {advance}: a carry hands '
            f"on the row at a slice's horizon end, so it can only collapse the dimension the sweep advances "
            f'along. Reduce {rule.dropped!r} in the YAML — a derived variable is where the linopy lane can see the '
            f'math — so that {parameter!r} and {rule.variable!r} are over the same dimensions.'
        )


def _serially(
    spec: Spec,
    slices: Sequence[Slice],
    options: SolveOptions,
    plan: Mapping[str, CarryRule],
    on_disk: SliceFiles | None,
    starts: Sequence[Start | Literal['previous'] | None],
    decomposition: Benders | None = None,
) -> Generator[tuple[Label, Answer], None, None]:
    """Each slice's answer, off one model updated in place, or decomposed afresh per slice where *decomposition* is given.

    A generator, since a slice is built from what the one before it left;
    the caller closes it to release the model. A slice the archive holds is
    read back, and one solved here is written before it is yielded.
    """
    model: Model | None = None
    carried = {rule.variable for rule in plan.values()}
    last: tuple[int, Answer, Mapping[str, pl.DataFrame]] | None = None

    def left(before: Slice) -> Mapping[str, pl.DataFrame]:
        """The primal *before* left for the slice after it; a carried sweep stops at a slice that left none."""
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
        for position, current in enumerate(as_built(slices, plan, left)):
            if on_disk is not None and on_disk.done(position):
                answer = on_disk.read_back(position)
                primals = on_disk.written('primal', position, carried)
            else:
                with _named_slice(current.key, position, len(slices)):
                    if decomposition is not None:
                        begin = starts[position]
                        if begin == 'previous':
                            begin = _first_stage_of(last, decomposition)
                        answer = _answers(decomposition._solve(spec, current.sources, options, None, begin))
                    else:
                        if model is None:
                            model = build(spec, current.sources)
                        else:
                            model.update(current.sources)
                        answer = _answers(model._solve(options, starts[position]))
                primals = {name: table.pipe(collected) for name, table in answer.tables.get('primal', {}).items()}
                if on_disk is not None:
                    answer = on_disk.write(position, current.key, answer)
            last = (position, answer, primals)
            yield current.key, answer
    finally:
        if model is not None:
            model.close()


def _first_stage_of(
    last: tuple[int, Answer, Mapping[str, pl.DataFrame]] | None, decomposition: Benders
) -> Start | None:
    """The first stage the slice before chose, for the next slice's loop to begin from; ``None`` where none came before."""
    if last is None:
        return None
    primals = last[2]
    held = {v: primals[v] for v in decomposition.first_stage if v in primals}
    return {'primal': held} if held else None


@contextmanager
def _named_slice(key: Label, position: int, count: int) -> Generator[None, None, None]:
    """Whatever a slice raises leaves naming the slice, as a note, so the error stays the engine's own."""
    try:
        yield
    except Exception as exc:
        exc.add_note(f'in slice {key!r} ({position + 1} of {count})')
        raise


def _pooled(
    executor: Executor,
    spec: Spec,
    slices: Sequence[Slice],
    options: SolveOptions,
    on_disk: SliceFiles | None,
    starts: Sequence[Start | Literal['previous'] | None],
    decomposition: Benders | None = None,
) -> Generator[tuple[Label, Answer], None, None]:
    """The same, from slices built independently and possibly elsewhere.

    Yielded in slice order, never completion order. A built model cannot cross
    a process, so each slice builds its own. A slice the archive holds is never
    submitted; one that comes back is written here, by the process that owns
    the archive.
    """
    crosses = _crosses_a_process(executor)
    memo: dict[str, tuple[Any, Any]] = {}  # pyrefly: ignore[explicit-any] — a source beside its encoding
    futures = [
        None
        if on_disk is not None and on_disk.done(position)
        else executor.submit(
            _run_slice,
            spec,
            _encode(current.sources, memo) if crosses else dict(current.sources),
            crosses,
            options,
            starts[position],
            decomposition,
        )
        for position, current in enumerate(slices)
    ]
    for position, (current, future) in enumerate(zip(slices, futures, strict=True)):
        if future is None:
            assert on_disk is not None, 'a slice is skipped only where the archive holds it'
            yield current.key, on_disk.read_back(position)
            continue
        with _named_slice(current.key, position, len(slices)):
            answer = future.result()
        answer = replace(answer, tables={kind: _decoded_tables(named) for kind, named in answer.tables.items()})
        yield current.key, on_disk.write(position, current.key, answer) if on_disk is not None else answer


def _answers(result: Result) -> Answer:
    """One slice's answer as plain data, read out of *result*, every declared expression evaluated now.

    A slice with no primal, or with undefined duals, is not a failure: the
    reason ``Result.dual`` gives is carried. Its metrics are the result's: a
    serial fold's model keeps summing across slices, and a result's row is
    already its own share.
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
    decomposition: Benders | None = None,
) -> Answer:
    """One slice, start to finish, over plain data; module-level so a remote executor can pickle it."""
    sources = _decode(encoded)
    _refuse_a_path_the_worker_cannot_read(sources)
    if decomposition is not None:
        begin = None if start == 'previous' else start
        with decomposition._solve(spec, sources, options, None, begin) as result:
            answer = _answers(result)
    else:
        with build(spec, sources) as model, model._solve(options, start) as result:
            answer = _answers(result)
    if not encode_out:
        return answer
    return replace(answer, tables={kind: _encode(named, {}) for kind, named in answer.tables.items()})


def _refuse_a_path_the_worker_cannot_read(sources: Mapping[str, Any]) -> None:  # pyrefly: ignore[explicit-any] — what crossed to the worker
    """Refuse a path source the worker running the slice cannot see: a path crosses as itself, so only the caller can ship the table."""
    for name, obj in sources.items():
        if isinstance(obj, (str, Path)) and not Path(obj).exists():
            raise SpecsolveError(
                f'source {name!r}: the worker that runs this slice cannot read {str(obj)!r}, because a path '
                f'crosses to the workers as the path. Pass the table instead, such as pl.read_parquet({str(obj)!r}), '
                'and it crosses as parquet bytes.'
            )


def _key_column(axis: Axis, program: Program) -> str:
    """What *axis* calls the column holding the slice key; never a column the tables already carry."""
    key_name = axis._key_name()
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
    return key_name


# ---------------------------------------------------------------------------
# the wire
# ---------------------------------------------------------------------------


def _crosses_a_process(executor: Executor) -> bool:
    """Whether a slice's sources have to be encoded to reach *executor*: all but a thread pool's."""
    return not isinstance(executor, ThreadPoolExecutor)


def _encode(
    sources: Mapping[str, Source],
    memo: dict[str, tuple[Any, Any]],  # pyrefly: ignore[explicit-any] — a source beside its encoding
) -> dict[str, Any]:  # pyrefly: ignore[explicit-any] — a table crosses as parquet bytes
    """Sources in the shape a worker can be handed.

    A path stays a path, and a table becomes parquet ``bytes``; anything else
    crosses as itself.
    *memo* encodes a source no slice rewrote once.
    """
    out: dict[str, Any] = {}  # pyrefly: ignore[explicit-any] — a table crosses as parquet bytes
    for name, obj in sources.items():
        if isinstance(obj, (str, Path)):
            out[name] = obj
            continue
        cached = memo.get(name)
        if cached is not None and cached[0] is obj:
            out[name] = cached[1]
            continue
        if (table := as_table(obj)) is None:
            out[name] = obj
        else:
            buffer = io.BytesIO()
            parquet.write(table.pipe(collected), buffer)
            out[name] = buffer.getvalue()
        memo[name] = (obj, out[name])
    return out


def _decode(encoded: Mapping[str, Any]) -> dict[str, Any]:  # pyrefly: ignore[explicit-any] — a table crosses as parquet bytes
    """The inverse of [`_encode`][]; anything not ``bytes`` passes through."""
    return {name: parquet.read(io.BytesIO(v)) if isinstance(v, bytes) else v for name, v in encoded.items()}


def _decoded_tables(encoded: Mapping[str, Any]) -> dict[str, pl.LazyFrame]:  # pyrefly: ignore[explicit-any] — a table crosses as parquet bytes
    """A slice's tables of one kind as its answer holds them, each read back where it crossed as ``bytes``."""
    return {name: table.lazy() for name, table in _decode(encoded).items()}
