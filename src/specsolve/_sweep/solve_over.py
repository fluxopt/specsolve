"""``solve_over``: one spec solved once per slice of an axis, and the answers folded into a sweep.

A program cannot contain a loop; a process may loop over programs. This is the
driver above [`specsolve._api`][], built from the public verbs.

    scenario / sweep    ``EachLabel('scenario')``            independent
    myopic pathway      ``EachLabel('period', carry=...)``
    rolling horizon     ``EachWindow('snapshot', horizon=24, lookahead=24, carry=...)``

An [`EachLabel`][] axis squeezes a dimension the model does not declare: each
slice is the sources at one label, without its column, and a whole answer. An
[`EachWindow`][] axis keeps a dimension the model does declare and cuts it
into windows of its labels, and records each window's horizon, over which its
tables are stitched back. An axis's ``carry=`` is threaded by [`as_built`][].
What a fold returns is [`specsolve._sweep.sweep`][]. [`build_slice`][] builds
the model of one slice alone, as the driver builds it. The caller-facing rules
are [sweeps](https://specsolve.readthedocs.io/en/latest/reference/sweeps/).
"""

from __future__ import annotations

import io
import warnings
from collections import Counter
from collections.abc import Iterator, Mapping
from concurrent.futures import Executor, ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import MISSING, dataclass, field, fields, replace
from datetime import datetime
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, NamedTuple

import polars as pl
import polars.selectors as cs
from mathspec.errors import did_you_mean

from specsolve import _parquet as parquet
from specsolve._answer.records import Metrics, Record
from specsolve._api import SolveOptions, attach_sources, build, check
from specsolve._archive_layout import ANSWER_DIR, carried_sources, check_the_target, sweep_archive
from specsolve._collect import collected
from specsolve._inputs import as_spec, as_table
from specsolve._names import VALUE, refuse_reserved
from specsolve._sources import declared_dtype_of, dimension_labels, in_microseconds, least_value, parameter_table
from specsolve._start import slice_starts
from specsolve._sweep.sweep import SliceFiles, Sweep, refuse_another_sweep, slice_tables, sweep_manifest
from specsolve.errors import DataError, SpecsolveError, SpecsolveWarning

if TYPE_CHECKING:
    from collections.abc import Callable, Generator, Iterable, Sequence

    from mathspec.program import Program
    from mathspec.spec import Spec

    from specsolve._answer import Answer
    from specsolve._answer.outputs import Output
    from specsolve._answer.result import Result
    from specsolve._api import Model
    from specsolve._inputs import Label, Source, SpecLike
    from specsolve._start import Start


class Slice(NamedTuple):
    """One slice of a sweep: the key, the sources that build it, and where it ends.

    ``horizon_end`` is the last label of this slice's horizon, the labels after
    it being lookahead, or ``None`` where the axis windows nothing. A ``carry``
    hands on the row there.
    """

    key: Label
    sources: Mapping[str, Source]
    #: How this slice cuts a table that carries the sliced dimension, as it
    #: cut its sources.
    cut: Callable[[pl.LazyFrame], pl.LazyFrame]
    horizon_end: Label | None = None


@dataclass(frozen=True)
class EachLabel:
    """One slice per label of *dim*, a dimension the sources carry and the spec does not declare.

    Scenarios, draws and investment periods are such dimensions.

    Each slice squeezes *dim*: the parameters and relations carrying it are
    cut to one label and the column dropped, so the model never mentions it.
    A *dim* the spec declares is refused, and so is a labels table that carries it.
    Every other source passes through untouched. Slices run in sorted label
    order, and the answer lifts each label back as the key column, named
    *dim* unless ``key_name=`` names it.

    ``carry={parameter: variable}`` chains them in that order: each slice's
    answer is copied into the next slice's data, and the first slice takes
    the parameter from the sources as its seed.
    """

    dim: str
    #: ``{parameter: variable}`` handed from each slice to the next; empty for
    #: slices that do not depend on one another.
    carry: Mapping[str, str] = field(default_factory=dict, kw_only=True, hash=False)
    #: What to call the key column in every table of the answer; ``None``
    #: takes the default the class documents.
    key_name: str | None = field(default=None, kw_only=True)

    def __post_init__(self) -> None:
        object.__setattr__(self, 'carry', dict(self.carry))

    def to_dict(self) -> dict[str, object]:
        """This axis as plain data, which [`solve_over`][] takes in its place.

        ``json.dumps`` writes it, and an archive's ``axis.json`` is this. It
        holds ``carry`` and ``key_name`` only where the axis sets them.
        """
        return {'each': 'label', 'dim': self.dim, **_where_set(self)}

    def _refuse_an_uncuttable_program(self, program: Program, sources: Mapping[str, Source]) -> None:
        """Refuse a *dim* the spec declares, and a labels table that carries it.

        Every slice squeezes *dim* out of its sources, so nothing would supply
        a dimension of that name. A dimension's labels say which labels the
        model has, so labels carrying *dim* would make each slice a model over
        other labels.
        """
        if self.dim in program.dimensions:
            raise SpecsolveError(
                f'EachLabel({self.dim!r}) squeezes {self.dim!r} out of every source, and the spec declares '
                f'it, so each slice would build a dimension nothing supplies. EachLabel cuts a dimension the '
                f'model does not have; EachWindow cuts one it does, and keeps it.'
            )
        for dim in program.dimensions:
            table = as_table(sources[dim]) if dim in sources else None
            if table is not None and self.dim in table.collect_schema().names():
                raise DataError(
                    f"the labels table of dimension '{dim}' carries a '{self.dim}' column, and EachLabel"
                    f"('{self.dim}') cuts every table that carries '{self.dim}'. A dimension's labels are not cut: "
                    f"they are the labels every slice has. Pass the '{dim}' labels alone, and say which of them "
                    f"each slice has in a parameter or a relation over ('{dim}', '{self.dim}'), where a missing "
                    f'row already reads as absent.'
                )

    def _slice(self, program: Program, sources: Mapping[str, Source], key_name: str) -> tuple[list[Slice], None]:
        """One slice per label the sources carry, sorted by value and keyed by it; no horizon, the slices being the answer."""
        del program, key_name
        dim = self.dim
        carrying = sources_with_column(sources, dim)
        if not carrying:
            raise DataError(
                f"no source carries a '{dim}' column, so there is nothing to slice over. "
                f'EachLabel names a dimension the data has and the spec does not; a span of consecutive labels '
                f'of a dimension the spec declares is EachWindow.'
            )
        columns = {name: table.collect_schema()[dim] for name, table in carrying.items()}
        kinds = {
            name: (f'datetime in {column.time_zone}' if column.time_zone else 'datetime')
            if isinstance(column, pl.Datetime)
            else declared_dtype_of(column) or str(column)
            for name, column in columns.items()
        }
        first, kind = next(iter(kinds.items()))
        if apart := next((name for name, other in kinds.items() if other != kind), None):
            raise DataError(
                f"sources '{first}' and '{apart}' carry '{dim}' as {kind} and {kinds[apart]}, and a sweep keys "
                f"its slices by one type. Cast '{dim}' in one of them to match the other."
            )
        unique = {name: table.select(pl.col(dim).unique()).pipe(collected) for name, table in carrying.items()}
        if unlabelled := next((name for name, labels in unique.items() if labels[dim].null_count()), None):
            raise DataError(
                f"source '{unlabelled}' holds a null '{dim}'. A slice is keyed by a label, and a null names none. "
                f'Drop those rows: polars .drop_nulls({dim!r}), pandas .dropna(subset=[{dim!r}]).'
            )
        per_source = {name: set(in_microseconds(labels, f"source '{name}'")[dim]) for name, labels in unique.items()}
        labels = sorted(set().union(*per_source.values()))
        for name, mine in per_source.items():
            if missing := sorted(set(labels) - mine):
                other = next(o for o, theirs in per_source.items() if missing[0] in theirs)
                warnings.warn(
                    f"'{name}' has no rows for {dim} {missing[0]!r}, which '{other}' has, so the slice at "
                    f"{missing[0]!r} builds '{name}' empty and every row of it reads as absent. Supply the rows "
                    f'if a value was meant; where the absence is, this is the record of it.',
                    SpecsolveWarning,
                    stacklevel=3,
                )
        out: list[Slice] = []
        for key in labels:
            cut = partial(_cut, dim, [key], True)
            out.append(Slice(key, {**sources, **{name: cut(table) for name, table in carrying.items()}}, cut))
        return out, None


@dataclass(frozen=True)
class EachWindow:
    """One slice per window of consecutive labels of *dim*, an ordered dimension the spec declares.

    Each window keeps *dim* and is the model over its own labels: the labels
    of *dim* are narrowed to them, and every parameter and relation over *dim*
    is cut to the rows they hold. Nothing is squeezed or renamed, so the spec
    and the sources are the ones a single solve takes, and every table comes
    back over *dim*'s own labels.

    Each window keeps ``horizon`` labels and sees ``lookahead`` labels
    beyond them, so a ``lookahead`` above zero is overlap. An ``int``
    keeps the same number every window; a sequence keeps those numbers in
    order, for horizons that grow window by window or a month at a time. Both
    count labels in label order, not values, so datetimes, strings and gapped
    integers all work.

    A rule for a window's first row is written ``position(dim) == 0``: a
    position counts within the window, which is what a rolling horizon seeding
    its opening state means. A label written as a literal names that one label
    in whichever window holds it.

    Whether the model *can* be cut this way is asked before a slice is taken
    ([separability](https://mathspec.readthedocs.io/en/latest/reference/reading/#asking-whether-an-axis-can-be-cut)):
    a coupling along *dim* is refused, naming the entry and the change
    that would lift it, and ``lookahead`` has to cover what the rows read
    ahead. What the rows read *behind* is the rolling-horizon seed, met by the
    edge policy, and is not refused.

    ``carry={parameter: variable}`` chains the windows in order: each window's
    answer is copied into the next window's data. Where the two are over
    different dimensions, the dropped one is *dim*, and the row at the
    window's horizon end is handed on. The first window takes the parameter
    from the sources as its seed.

    ``per_window=True`` reads each window under the key column, named
    ``<dim>_start`` unless ``key_name=`` names it.
    """

    dim: str
    horizon: int | Sequence[int] = field(kw_only=True)
    lookahead: int = field(kw_only=True)
    #: ``{parameter: variable}`` handed from each window to the next; empty for
    #: windows that do not depend on one another.
    carry: Mapping[str, str] = field(default_factory=dict, kw_only=True, hash=False)
    #: What to call the key column in every table of the answer; ``None``
    #: takes the default the class documents.
    key_name: str | None = field(default=None, kw_only=True)

    def __post_init__(self) -> None:
        horizons = [self.horizon] if isinstance(self.horizon, int) else list(self.horizon)
        if not horizons:
            raise ValueError('horizon is empty, so no window would keep anything — pass an int, or one size per window')
        if short := [horizon for horizon in horizons if horizon < 1]:
            raise ValueError(f'every window must keep at least one label (got horizon with {short})')
        if self.lookahead < 0:
            raise ValueError(
                f'lookahead={self.lookahead} is negative; zero is contiguous windows, and above it overlaps'
            )
        if not isinstance(self.horizon, int):
            object.__setattr__(self, 'horizon', tuple(horizons))
        object.__setattr__(self, 'carry', dict(self.carry))

    def to_dict(self) -> dict[str, object]:
        """This axis as plain data, which [`solve_over`][] takes in its place.

        ``json.dumps`` writes it, and an archive's ``axis.json`` is this. It
        holds ``carry`` and ``key_name`` only where the axis sets them.
        """
        horizon = self.horizon if isinstance(self.horizon, int) else list(self.horizon)
        return {'each': 'window', 'dim': self.dim, 'horizon': horizon, 'lookahead': self.lookahead, **_where_set(self)}

    def _refuse_an_uncuttable_program(self, program: Program, sources: Mapping[str, Source]) -> None:
        """Refuse a window the program's rows cannot be whole inside, before one is taken.

        The program's `separability` answers; a reach the data decides is
        resolved from the parameter's least value.
        """
        dim = self.dim
        if dim not in program.dimensions:
            raise SpecsolveError(
                f'EachWindow({dim!r}) windows a dimension the spec declares, and it declares no '
                f'{dim!r}. {did_you_mean(dim, program.dimensions)} A dimension the model does '
                f'not declare is sliced with EachLabel.'
            )
        if not program.dimensions[dim].ordered:
            raise SpecsolveError(
                f'EachWindow({dim!r}) reads the order of {dim!r}, which is not declared ordered, so '
                f'the windows would come from the row order of the data. Declare '
                f"'{dim}: {{ordered: true}}' under dimensions:."
            )
        verdict = program.separability[dim]
        named = {reach.name for reach in verdict.undecided if reach.kind == 'offset'}
        verdict = verdict.resolved({name: least_value(program, sources, name) for name in named})
        if verdict.coupled:
            coupled = '\n'.join(f'  {label}: {reason}' for label, reason in verdict.coupled.items())
            raise SpecsolveError(
                f"EachWindow('{dim}', …) windows '{dim}', which the model ties together, so no "
                f'window holds every row whole:\n{coupled}\n'
                f'Each names the change that would lift it.'
            )
        if verdict.undecided:
            undecided = '\n'.join(f'  {r.label}: through the relation {r.name!r}' for r in verdict.undecided)
            raise SpecsolveError(
                f"EachWindow('{dim}', …) windows '{dim}', which the model reaches along through a "
                f'relation whose groups a window may split, and this driver does not resolve a reach the '
                f'relation decides:\n{undecided}\n'
                f'Cut a dimension the relation does not group.'
            )
        if self.lookahead < verdict.ahead:
            raise SpecsolveError(
                f'EachWindow(lookahead={self.lookahead}) looks ahead by {self.lookahead} label(s), and '
                f"the model reads {verdict.ahead} ahead along '{dim}' — a row near a window's end would "
                f'read past it. Raise lookahead to at least {verdict.ahead}.'
            )

    def _slice(
        self, program: Program, sources: Mapping[str, Source], key_name: str
    ) -> tuple[list[Slice], pl.DataFrame]:
        """One slice per window, keyed by its first label, and the horizon: ``(key, dim)`` for each window's horizon labels.

        An ``int`` horizon repeats, the last window taking what is left; a
        sequence that stops short of the axis is refused.
        """
        dim = self.dim
        labels = dimension_labels(program, sources, dim).to_list()
        horizons = [self.horizon] * -(-len(labels) // self.horizon) if isinstance(self.horizon, int) else self.horizon
        if sum(horizons) < len(labels):
            raise DataError(
                f'horizon keeps {sum(horizons)} label(s) across {len(horizons)} window(s), and '
                f"'{dim}' has {len(labels)} — the last {len(labels) - sum(horizons)} would be solved by no window. "
                f'List a horizon for them, or pass an int to repeat one size to the end.'
            )
        tables = _tables_over(program, sources, dim, labels)
        out: list[Slice] = []
        kept: list[dict[str, object]] = []
        start = 0
        for horizon in horizons:
            if start >= len(labels):
                break
            length = min(horizon, len(labels) - start)
            window = labels[start : start + length + self.lookahead]
            cut: dict[str, Source] = {dim: window}
            for name, (table, columns, strangers) in tables.items():
                inside = table.filter(pl.all_horizontal(pl.col(column).is_in(window) for column in columns))
                cut[name] = pl.concat([inside, strangers.lazy()]) if strangers.height else inside
            out.append(Slice(window[0], {**sources, **cut}, partial(_cut, dim, window, False), window[length - 1]))
            kept.extend({key_name: window[0], dim: label} for label in window[:length])
            start += length
        return out, pl.DataFrame(kept)


#: An axis that cuts one set of sources into slices.
Axis = EachLabel | EachWindow


def _where_set(axis: Axis) -> dict[str, object]:
    """The keys an axis's ``to_dict`` writes only where the axis sets them."""
    out: dict[str, object] = {}
    if axis.carry:
        out['carry'] = dict(axis.carry)
    if axis.key_name is not None:
        out['key_name'] = axis.key_name
    return out


def axis_from(given: Axis | Mapping[str, Any]) -> Axis:  # pyrefly: ignore[explicit-any] — plain data, as JSON reads it
    """*given* as the axis it is or names, plain data read as [`EachLabel.to_dict`][] and [`EachWindow.to_dict`][] write it.

    Raises:
        SpecsolveError: Neither an axis nor a mapping, an ``each`` that names
            no axis, or a key the axis does not take or needs and is not
            given; the message names the keys it takes.
    """
    if isinstance(given, (EachLabel, EachWindow)):
        return given
    if not isinstance(given, Mapping):
        raise SpecsolveError(
            f"over= takes EachLabel or EachWindow, or the mapping an axis's to_dict writes (got {type(given).__name__})."
        )
    each = {'label': EachLabel, 'window': EachWindow}
    if (named := given.get('each')) not in each:
        raise SpecsolveError(
            f"an axis given as a mapping names its kind under 'each', one of {sorted(each)} (got {named!r})"
        )
    kind = each[named]
    taken = {f.name: f for f in fields(kind)}
    keys = {key: value for key, value in given.items() if key != 'each'}
    needed = [name for name, f in taken.items() if f.default is MISSING and f.default_factory is MISSING]
    if (unknown := sorted(set(keys) - set(taken))) or (missing := [name for name in needed if name not in keys]):
        wrong = f'{unknown} is not one of them' if unknown else f'{missing} is missing'
        raise SpecsolveError(
            f"{kind.__name__} given as a mapping takes 'each' and {list(taken)}, of which {needed} are "
            f'required: {wrong}.'
        )
    return kind(**keys)


def carry_plan(program: Program, axis: Axis, sources: Mapping[str, Source]) -> dict[str, tuple[str, str | None]]:
    """Each carry of *axis* as ``{parameter: (variable, dropped)}``, checked against *program* and reading no data.

    ``dropped`` is the one dimension the carry collapses, the one an
    [`EachWindow`][] advances along, or ``None`` where the whole table moves
    forward. The seed is the parameter's key in *sources*.

    Raises:
        SpecsolveError: A carry that names an undeclared entry, cannot line
            up, has no seed, keeps the dimension an [`EachWindow`][] cuts, or
            collapses another.
    """
    windowed = axis.dim if isinstance(axis, EachWindow) else None
    plan: dict[str, tuple[str, str | None]] = {}
    for parameter, variable in axis.carry.items():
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
        if dropped and dropped[0] != windowed:
            advance = 'this axis advances along none' if windowed is None else f'this axis advances along {windowed!r}'
            raise SpecsolveError(
                f'carry {parameter!r} <- {variable!r} collapses {dropped[0]!r}, and {advance}: a carry hands '
                f"on the row at a slice's horizon end, so it can only collapse the dimension the sweep advances "
                f'along. Reduce {dropped[0]!r} in the YAML — a derived variable is where the linopy lane can see '
                f'the math — so that {parameter!r} and {variable!r} are over the same dimensions.'
            )
        plan[parameter] = (variable, dropped[0] if dropped else None)
    return plan


def as_built(
    slices: Sequence[Slice],
    plan: Mapping[str, tuple[str, str | None]],
    primals_of: Callable[[Slice], Mapping[str, pl.DataFrame]],
) -> Iterator[Slice]:
    """Each slice as it is built: its sources are its cut, and what the slice before it handed on.

    This is the one place a carry is threaded, whether the slices are being
    solved, read back on a resume, or rebuilt from an archive. *primals_of*
    gives a slice's primal. It is asked for a slice only when the one after
    it is asked for, so a caller that solves as it goes has the primal by
    then, and it is never asked for the last slice, which hands nothing on.
    A carry that collapses a dimension hands on the row at the horizon end,
    never a lookahead row.
    """
    handed: dict[str, pl.DataFrame] = {}
    before: Slice | None = None
    for current in slices:
        if before is not None and plan:
            primals = primals_of(before)
            handed = {}
            for parameter, (variable, dropped) in plan.items():
                table = primals[variable]
                if dropped is not None:
                    table = table.filter(pl.col(dropped) == before.horizon_end).drop(dropped)
                    if table.is_empty():
                        raise SpecsolveError(
                            f'carry {parameter!r} <- {variable!r} has nothing to copy: slice {before.key!r} built no '
                            f'{variable!r} at {dropped} == {before.horizon_end!r}, its horizon end, so there is no '
                            f'value there to hand forward.'
                        )
                handed[parameter] = table
        yield current._replace(sources={**current.sources, **handed})
        before = current


def _cut(dim: str, labels: Sequence[Label], squeeze: bool, table: pl.LazyFrame) -> pl.LazyFrame:
    """*table*'s rows at *labels* along its *dim* column, the column dropped where *squeeze*."""
    kept = _as_the_labels_hold(table, [dim], labels).filter(pl.col(dim).is_in(labels))
    return kept.drop(dim) if squeeze else kept


def _tables_over(
    program: Program, sources: Mapping[str, Source], dim: str, labels: Sequence[Label]
) -> dict[str, tuple[pl.LazyFrame, tuple[str, ...], pl.DataFrame]]:
    """Each source a window cuts, by name: its table, its columns that hold labels of *dim*, and its strangers.

    A parameter over *dim* is cut on its *dim* column, and a relation on every
    column it declares over *dim*. One number is every window's number and is
    not cut. A mapping or a sequence is spread over all of *dim*'s labels first, as
    ``tidy_sources`` reads it, so a window cuts the same table a single solve attaches.
    The strangers are the rows holding a null or a label *dim* does not have. They
    are found once, and every window keeps them, so ``tidy_sources`` refuses them as
    it does for a single solve. A table short of a column it is cut on is left
    for ``tidy_sources`` to refuse.

    Raises:
        DataError: A label finer than a microsecond, which the cast that
            matches it to the labels would round onto another label.
    """
    listed = {dim: pl.DataFrame({dim: labels})}
    found: dict[str, tuple[pl.LazyFrame, tuple[str, ...], str]] = {}
    for name, parameter in program.parameters.items():
        if dim in parameter.dims and name in sources and not isinstance(sources[name], (bool, int, float)):
            found[name] = (parameter_table(name, parameter, sources[name], listed), (dim,), 'parameter')
    for name, relation in program.relations.items():
        columns = tuple(role for role, over in relation.columns if over == dim)
        if columns and name in sources and (table := as_table(sources[name], relation.roles)) is not None:
            found[name] = (table, columns, 'relation')
    out = {}
    for name, (table, columns, kind) in found.items():
        schema = table.collect_schema()
        if set(columns) <= set(schema.names()):
            if finer := [column for column in columns if schema[column] == pl.Datetime('ns')]:
                in_microseconds(table.select(finer).unique().pipe(collected), f"{kind} '{name}'")
            shaped = _as_the_labels_hold(table, columns, labels)
            strange = pl.any_horizontal(~pl.col(column).is_in(labels).fill_null(False) for column in columns)
            out[name] = (shaped, columns, shaped.filter(strange).pipe(collected))
    return out


def _as_the_labels_hold(table: pl.LazyFrame, columns: Sequence[str], labels: Sequence[Label]) -> pl.LazyFrame:
    """*table* with *columns* typed as *labels* are, so that a membership test compares like with like.

    A datetime is stored in microseconds, as attach stores a label. Where the
    labels are datetimes, a date is the microsecond its day starts on, as
    attach reads one.
    """
    shaped = table.with_columns((cs.by_name(columns) & cs.datetime()).dt.cast_time_unit('us'))
    if labels and isinstance(labels[0], datetime):
        shaped = shaped.with_columns((cs.by_name(columns) & cs.date()).cast(pl.Datetime('us')))
    return shaped


def sources_with_column(sources: Mapping[str, Source], dim: str) -> dict[str, pl.LazyFrame]:
    """The sources that carry a column called *dim*, by name; an [`EachLabel`][] sweep and its archive both cut these."""
    tables = {name: table for name, obj in sources.items() if (table := as_table(obj)) is not None}
    return {name: table for name, table in tables.items() if dim in table.collect_schema().names()}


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
    spec, sources, program, plan, keys, slices, horizon = _cut_slices(spec, sources, axis)
    starts = slice_starts(start, axis, slices, program)

    def folded(on_disk: SliceFiles | None) -> Sweep:
        if executor is None:
            answered = _serially(spec, slices, options, plan, on_disk, starts)
        else:
            answered = _pooled(executor, spec, slices, options, on_disk, starts)
        sweep = Sweep._folded(keys.name, horizon, answered, on_disk, keys.dtype, options.outputs, spec)
        return replace(sweep, axis=axis)

    if out is None:
        return folded(None)
    if out.suffix != '.zip':
        refuse_another_sweep(out / ANSWER_DIR, sweep_manifest(keys, horizon, options.outputs))
    tables = _archived_sources(program, axis, sources, slices[0].sources)
    with sweep_archive(out, spec, tables, axis.to_dict(), keys.name) as (answer, write):
        on_disk = SliceFiles.opened(answer, keys, horizon, options.outputs, spec, write)
        sweep = replace(folded(on_disk), sources=carried_sources(out, tables))
        if out.suffix == '.zip':
            sweep = replace(sweep, _slices=slice_tables(answer, eager=True))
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
    axis = axis_from(over)
    spec, sources, _, plan, _, slices, _ = _cut_slices(spec, sources, axis)
    keys = [current.key for current in slices]

    def listed(keys: Sequence[Label]) -> str:
        shown = ', '.join(repr(key) for key in keys[:5])
        return shown if len(keys) <= 5 else f'{shown} and {len(keys) - 5} more'

    if key not in keys:
        raise SpecsolveError(
            f'key={key!r} is no slice of this axis, whose {len(keys)} slices are keyed {listed(keys)}. A key is '
            f'the label of an EachLabel slice, or the first label of an EachWindow window.'
        )
    position = keys.index(key)
    if sweep is None or position == 0:
        return build(spec, slices[position].sources)
    carried = sorted({variable for variable, _ in plan.values()})

    def left_in(before: Slice) -> dict[str, pl.DataFrame]:
        """What *before* left in *sweep*; a carried sweep stopped at the first slice that left nothing, and built none after it."""
        column = sweep.key_name
        ran = sweep.records.filter(pl.col(column) == before.key)
        if ran.is_empty():
            raise SpecsolveError(
                f'sweep= did not run slice {before.key!r}, the one before {key!r}, so it holds no {carried} '
                f'to build slice {key!r} from. It ran {len(sweep)} slice(s), keyed {listed(sweep.keys)}. Without '
                f'sweep=, the slice is built from the sources as given.'
            )
        if not ran['has_primal'][0]:
            raise SpecsolveError(
                f'slice {before.key!r} terminated {ran["termination_condition"][0]} in sweep=, so it left no '
                f'{carried} to build slice {key!r} from. A carried sweep stops at the first slice that '
                f'leaves nothing to carry, so slice {before.key!r} is the one to build.'
            )
        per_window = isinstance(axis, EachWindow)
        return {
            name: sweep.scan(name, per_window=per_window)
            .filter(pl.col(column) == before.key)
            .drop(column)
            .pipe(collected)
            for name in carried
        }

    *_, current = as_built(slices[position - 1 : position + 1], plan, left_in)
    return build(spec, current.sources)


def _cut_slices(
    spec: SpecLike, sources: Mapping[str, Source], axis: Axis
) -> tuple[
    Spec,
    dict[str, Source],
    Program,
    dict[str, tuple[str, str | None]],
    pl.Series,
    list[Slice],
    pl.DataFrame | None,
]:
    """*sources* cut along *axis*: the spec, the sources, the program, the carry plan, the keys, the slices and the horizon.

    [`solve_over`][] and [`build_slice`][] both cut through this, so a slice
    built alone is refused where the sweep would be and cut as the sweep cuts
    it. A one-shot iterator is read into a list, since every slice and the
    archive read a source the axis does not cut. The key column is never one
    the tables already carry, and its type is the one every file writes it as:
    keys that fit no one type are refused rather than coerced, and so are two
    keys of one text, which the record names a slice by.
    """
    spec = as_spec(spec)
    sources = {name: list(obj) if isinstance(obj, Iterator) else obj for name, obj in sources.items()}
    program = check(spec)
    plan = carry_plan(program, axis, sources)
    axis._refuse_an_uncuttable_program(program, sources)
    if axis.key_name is not None:
        key_name = axis.key_name
    else:
        key_name = f'{axis.dim}_start' if isinstance(axis, EachWindow) else axis.dim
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
    slices, horizon = axis._slice(program, sources, key_name)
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
    if repeated := [text for text, count in Counter(str(key) for key in labels).items() if count > 1]:
        raise SpecsolveError(
            f'the key {repeated[0]!r} names more than one slice of this sweep, and the record names a slice '
            f'by its key as text, so those slices could not be told apart. Give each slice its own key.'
        )
    return spec, sources, program, plan, keys, slices, horizon


def _archived_sources(
    program: Program,
    axis: Axis,
    sources: Mapping[str, Source],
    one_slice: Mapping[str, Source],
) -> dict[str, pl.DataFrame | pl.LazyFrame]:
    """The tidy table each source of the sweep is archived as, keyed as *sources* are.

    A windowed sweep's sources are the ones a single solve attaches, so they
    are tidied whole. An [`EachLabel`][] sweep's are tidied from *one_slice*,
    except the ones the axis cut, which are archived uncut as their tidy
    columns with the axis column first. Either is refused here where a build
    would refuse it, before the archive is written from it.

    Raises:
        DataError: As [`build`][] refuses the sources.
    """
    if isinstance(axis, EachWindow):
        return dict(attach_sources(program, sources)[0])
    tidied: dict[str, pl.DataFrame | pl.LazyFrame] = dict(attach_sources(program, one_slice)[0])
    for name, table in sources_with_column(sources, axis.dim).items():
        declared = (
            [*program.parameters[name].dims, VALUE] if name in program.parameters else program.relations[name].roles
        )
        tidied[name] = table.select(axis.dim, *declared)
    return {name: tidied[name] for name in sources}


def _serially(
    spec: Spec,
    slices: Sequence[Slice],
    options: SolveOptions,
    plan: Mapping[str, tuple[str, str | None]],
    on_disk: SliceFiles | None,
    starts: Sequence[Start | Literal['previous'] | None],
) -> Generator[tuple[Label, Answer], None, None]:
    """Each slice's answer, off one model updated in place.

    A generator, since a slice is built from what the one before it left;
    the caller closes it to release the model. A slice the archive holds is
    read back, and one solved here is written before it is yielded.
    """
    model: Model | None = None
    carried = {variable for variable, _ in plan.values()}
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
            held = None if on_disk is None else on_disk.read_back(position, carried)
            if held is None:
                with _named_slice(current.key, position, len(slices)):
                    if model is None:
                        model = build(spec, current.sources)
                    else:
                        model.update(current.sources)
                    answer = _answers(model._solve(options, starts[position]))
            else:
                answer = held
            primals = {name: table.pipe(collected) for name, table in answer.tables.get('primal', {}).items()}
            if held is None and on_disk is not None:
                answer = on_disk.write(position, current.key, answer)
            last = (position, answer, primals)
            yield current.key, answer
    finally:
        if model is not None:
            model.close()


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
) -> Generator[tuple[Label, Answer], None, None]:
    """The same, from slices built independently and possibly elsewhere.

    Yielded in slice order, never completion order. A built model cannot cross
    a process, so each slice builds its own, and only a thread pool shares the
    caller's memory. A slice the archive holds is never submitted; one that
    comes back is written here, by the process that owns the archive.
    """
    crosses = not isinstance(executor, ThreadPoolExecutor)
    memo: dict[str, tuple[Any, Any]] = {}  # pyrefly: ignore[explicit-any] — a source beside its encoding
    held = [None if on_disk is None else on_disk.read_back(position) for position in range(len(slices))]
    futures = [
        None
        if answer is not None
        else executor.submit(
            _run_slice,
            spec,
            _encode(current.sources, memo) if crosses else dict(current.sources),
            crosses,
            options,
            starts[position],
        )
        for position, (current, answer) in enumerate(zip(slices, held, strict=True))
    ]
    for position, (current, answer, future) in enumerate(zip(slices, held, futures, strict=True)):
        if future is None:
            assert answer is not None, 'a slice is skipped only where the archive holds it'
            yield current.key, answer
            continue
        with _named_slice(current.key, position, len(slices)):
            answer = future.result()
        tables = {kind: {name: t.lazy() for name, t in _decode(named).items()} for kind, named in answer.tables.items()}
        answer = replace(answer, tables=tables)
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
) -> Answer:
    """One slice, start to finish, over plain data; module-level so a remote executor can pickle it.

    A path crosses to the worker as itself, so one the worker cannot see is
    refused here: only the caller can ship the table.
    """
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
