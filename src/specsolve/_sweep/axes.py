"""How a sweep cuts its sources into slices: one per label, or one per window.

Both cut a dimension the spec declares, out of the sources a single solve
takes. An [`EachLabel`][] axis solves each label on its own, and each slice is
a whole answer. An [`EachWindow`][] axis solves windows of consecutive labels.
An axis's ``carry=`` is threaded here too: [`as_built`][] gives each slice as
it is built.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from dataclasses import MISSING, dataclass, field, fields
from datetime import datetime
from functools import partial
from typing import TYPE_CHECKING, Any, NamedTuple

import polars as pl
import polars.selectors as cs
from mathspec import to_spec
from mathspec.errors import did_you_mean

from specsolve._collect import collected
from specsolve._inputs import as_table, mapping_source
from specsolve._messages import coordinate_text, missing_row_message
from specsolve._names import PublicColumn
from specsolve._sources import (
    dimension_labels,
    in_microseconds,
    least_value,
    parameter_table,
    table_sources,
)
from specsolve.errors import DataError, SpecsolveError

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from mathspec.program import Program, Separability
    from mathspec.spec import Spec

    from specsolve._inputs import Label, ReadSource


class Slice(NamedTuple):
    """One slice of a sweep: its key, its sources, how it cuts a table, and the last label of its horizon."""

    key: Label
    sources: Mapping[str, ReadSource]
    cut: Callable[[pl.LazyFrame], pl.LazyFrame]
    horizon_end: Label


@dataclass(frozen=True)
class Stitch:
    """The way from a windowed sweep's tables to its answer over the dimension it cut."""

    dim: str
    #: ``(key, dim)`` for the labels of each window's horizon; the lookahead rows are not in it.
    horizon: pl.DataFrame

    def unstitchable(self, table: pl.DataFrame | pl.LazyFrame) -> str | None:
        """Why *table*, lacking [`dim`][], has no answer over it; ``None`` where it has one."""
        if self.dim in table.collect_schema().names():
            return None
        return (
            f'this has no answer over {self.dim!r}: the quantity is not over the windowed dimension, so '
            f'each row covers a whole window, lookahead included under an overlapping window. Read it '
            f'with per_window=True for the value of each window, or read a quantity that keeps '
            f'{self.dim!r} and aggregate its answer.'
        )

    def restore(self, table: pl.LazyFrame, key_name: str) -> pl.LazyFrame:
        """*table* without its key and its lookahead rows, sorted on [`dim`][].

        Raises:
            SpecsolveError: *table* is [`unstitchable`][].
        """
        if why := self.unstitchable(table):
            raise SpecsolveError(why)
        rest = [
            column
            for column in table.collect_schema().names()
            if column not in (key_name, self.dim, PublicColumn.VALUE)
        ]
        kept = table.join(self.horizon.lazy(), on=[key_name, self.dim], how='semi')
        return kept.drop(key_name).sort(self.dim, *rest)


@dataclass(frozen=True)
class CarryRule:
    """One carry checked against the program: the variable that moves into a parameter, and the dimension it collapses."""

    variable: str
    #: The one dimension the carry collapses, the one the axis advances along; ``None`` where the whole table moves.
    dropped: str | None

    @classmethod
    def resolved(cls, program: Program, parameter: str, variable: str) -> CarryRule:
        """The carry ``parameter <- variable`` checked against the spec alone: every carry is, before any is checked against the axis."""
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
        return cls(variable, dropped[0] if dropped else None)

    def refuse_unseeded_or_misshapen(
        self, program: Program, sources: Mapping[str, object], parameter: str, cut: str
    ) -> None:
        """Refuse this carry into *parameter* without a seed in *sources*, or shaped against an axis that cuts *cut*; reads no data."""
        if parameter not in sources:
            raise SpecsolveError(
                f'carry writes {parameter!r} from the second slice on, and the first slice has nothing to '
                f'start from: supply {parameter!r} in sources as the seed.'
            )
        if cut in program.parameters[parameter].dims:
            raise SpecsolveError(
                f'carry {parameter!r} <- {self.variable!r} keeps {cut!r}, the dimension the sweep cuts, '
                f'and no two slices hold the same labels: the rows one slice solved are at labels the next '
                f'does not have. Carry into a parameter that is not over {cut!r}, which takes the row at '
                f"a slice's horizon end."
            )
        if self.dropped is not None and self.dropped != cut:
            raise SpecsolveError(
                f'carry {parameter!r} <- {self.variable!r} collapses {self.dropped!r}, and this axis advances '
                f"along {cut!r}: a carry hands on the row at a slice's horizon end, so it can only collapse the "
                f'dimension the sweep advances along. Reduce {self.dropped!r} in the YAML — a derived variable is '
                f'where the linopy lane can see the math — so that {parameter!r} and {self.variable!r} are over the '
                f'same dimensions.'
            )

    def handed_on(self, parameter: str, before: Slice, primals: Mapping[str, pl.DataFrame]) -> pl.DataFrame:
        """What *before* hands the next slice through this carry: the row at its horizon end, never a lookahead row."""
        table = primals[self.variable]
        if self.dropped is None:
            return table
        picked = table.filter(pl.col(self.dropped) == before.horizon_end).drop(self.dropped)
        if picked.is_empty():
            raise SpecsolveError(
                f'carry {parameter!r} <- {self.variable!r} has nothing to copy: slice {before.key!r} built no '
                f'{self.variable!r} at {self.dropped} == {before.horizon_end!r}, its horizon end, so there is no '
                f'value there to hand forward.'
            )
        return picked


@dataclass(frozen=True)
class EachLabel:
    """One slice per label of *dim*, a dimension the spec declares, each label solved on its own.

    Scenarios, draws and investment periods are such dimensions. Each slice
    is the model over one label, so the spec and the sources are the ones a
    single solve takes. Slices run in the order of the labels in the sources,
    and every table of the answer, and the record, has the label of its slice
    in the column *dim*.

    A variable or a constraint that is not over *dim* is one per slice here,
    where a single solve has one for all labels. A model that ties labels
    together is refused, as [`EachWindow`][] refuses it, and a row that reads
    an earlier label meets its edge policy. An alias of *dim* is not cut: each
    slice has all of its labels.

    ``carry={parameter: variable}`` chains the slices in order, so *dim* is
    then declared ordered: each slice's answer is copied into the next
    slice's data, and the first slice takes the parameter from the sources as
    its seed. Where the two are over different dimensions, the dropped one is
    *dim*.
    """

    dim: str
    #: ``{parameter: variable}`` handed from each slice to the next; empty for
    #: slices that do not depend on one another.
    carry: Mapping[str, str] = field(default_factory=dict, kw_only=True, hash=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, 'carry', dict(self.carry))

    def to_dict(self) -> dict[str, object]:
        """This axis as plain data, which [`solve_over`][specsolve._sweep.solve_over.solve_over] takes in its place.

        ``json.dumps`` writes it, and an archive's ``axis.json`` is this. It
        holds ``carry`` only where the axis sets it.
        """
        written: dict[str, object] = {'each': 'label', 'dim': self.dim}
        return {**written, 'carry': dict(self.carry)} if self.carry else written

    def _refuse_an_uncuttable_program(self, program: Program, sources: Mapping[str, ReadSource]) -> None:
        """Refuse a *program* no label can be solved alone in: *dim* without labels to cut, unordered under a carry, or its labels tied."""
        dim = self.dim
        _refuse_a_dimension_without_labels(f"EachLabel('{dim}')", program, dim)
        if self.carry and not program.dimensions[dim].ordered:
            raise SpecsolveError(
                f"EachLabel('{dim}', carry=…) hands each label's answer to the next label, and '{dim}' is not "
                f'declared ordered, so the chain would follow the row order of the data. Declare '
                f"'{dim}: {{ordered: true}}' under dimensions:."
            )
        verdict = _resolved_separability(program, sources, dim)
        _refuse_tied_labels(f"EachLabel('{dim}')", verdict)
        if verdict.ahead:
            raise SpecsolveError(
                f"EachLabel('{dim}') solves each label on its own, and the model reads {verdict.ahead} label(s) "
                f"ahead along '{dim}'. Solve it with EachWindow('{dim}', horizon=1, lookahead={verdict.ahead})."
            )

    def _slice(self, program: Program, sources: Mapping[str, ReadSource], key_name: str) -> tuple[list[Slice], None]:
        """One slice per label, cut as a window of one and keyed by it; no stitch, the slices being the answer."""
        return EachWindow(self.dim, horizon=1, lookahead=0)._slice(program, sources, key_name)[0], None


@dataclass(frozen=True)
class EachWindow:
    """One slice per window of consecutive labels of *dim*, an ordered dimension the spec declares.

    Each window keeps *dim* and is the model over its own labels: the labels
    of *dim* are narrowed to them, and every parameter and mapping over *dim*
    is cut to the rows they hold. Nothing is renamed, so the spec and the
    sources are the ones a single solve takes, and every table comes back over
    *dim*'s own labels. An alias of *dim* is not cut: each window has all of its
    labels.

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
        """This axis as plain data, which [`solve_over`][specsolve._sweep.solve_over.solve_over] takes in its place.

        ``json.dumps`` writes it, and an archive's ``axis.json`` is this. It
        holds ``carry`` and ``key_name`` only where the axis sets them.
        """
        horizon = self.horizon if isinstance(self.horizon, int) else list(self.horizon)
        written = {'each': 'window', 'dim': self.dim, 'horizon': horizon, 'lookahead': self.lookahead}
        written |= {'carry': dict(self.carry), 'key_name': self.key_name}
        return {key: value for key, value in written.items() if value not in ({}, None)}

    def _slice(self, program: Program, sources: Mapping[str, ReadSource], key_name: str) -> tuple[list[Slice], Stitch]:
        """One slice per window, keyed by its first label, and the way back from the windows to one answer.

        An ``int`` horizon repeats, the last window taking what is left; a
        sequence that stops short is refused, once the tables are cut.

        A table over *dim* is cut on the columns that hold its labels, and
        keeps its strangers in every window; a table short of such a column
        is kept whole, for attach to refuse as it does for one solve.
        """
        dim = self.dim
        labels = dimension_labels(program, sources, dim).to_list()
        tables = _tables_over(program, sources, dim, labels)
        uncut, onto_dim = _sources_of_the_aliases(program, sources, dim, labels)
        tables |= onto_dim
        horizons = [self.horizon] * -(-len(labels) // self.horizon) if isinstance(self.horizon, int) else self.horizon
        if sum(horizons) < len(labels):
            raise DataError(
                f'horizon keeps {sum(horizons)} label(s) across {len(horizons)} window(s), and '
                f"'{dim}' has {len(labels)} — the last {len(labels) - sum(horizons)} would be solved by no window. "
                f'List a horizon for them, or pass an int to repeat one size to the end.'
            )
        out: list[Slice] = []
        kept: list[dict[str, object]] = []
        start = 0
        for horizon in horizons:
            if start >= len(labels):
                break
            length = min(horizon, len(labels) - start)
            window = labels[start : start + length + self.lookahead]
            cut: dict[str, ReadSource] = {dim: pl.Series(dim, window)}
            cut.update({name: table.within(window) for name, table in tables.items()})
            cut.update(uncut | _links_to_the_aliases(program, dim, window))
            out.append(Slice(window[0], {**sources, **cut}, partial(_cut, dim, window), window[length - 1]))
            kept.extend({key_name: window[0], dim: label} for label in window[:length])
            start += length
        return out, Stitch(dim, pl.DataFrame(kept))

    def _refuse_an_uncuttable_program(self, program: Program, sources: Mapping[str, ReadSource]) -> None:
        """Refuse a *program* no window can hold whole: *dim* without labels to cut, unordered, or its rows tied along *dim*.

        Read off the program's separability; a reach the data decides is
        resolved from the parameter's least value in *sources*.
        """
        dim = self.dim
        _refuse_a_dimension_without_labels(f"EachWindow('{dim}', …)", program, dim)
        if not program.dimensions[dim].ordered:
            raise SpecsolveError(
                f'EachWindow({dim!r}) reads the order of {dim!r}, which is not declared ordered, so '
                f'the windows would come from the row order of the data. Declare '
                f"'{dim}: {{ordered: true}}' under dimensions:. EachLabel solves each label on its own, in any order."
            )
        verdict = _resolved_separability(program, sources, dim)
        _refuse_tied_labels(f"EachWindow('{dim}', …)", verdict)
        if self.lookahead < verdict.ahead:
            raise SpecsolveError(
                f'EachWindow(lookahead={self.lookahead}) looks ahead by {self.lookahead} label(s), and '
                f"the model reads {verdict.ahead} ahead along '{dim}' — a row near a window's end would "
                f'read past it. Raise lookahead to at least {verdict.ahead}.'
            )


@dataclass(frozen=True)
class _WindowedTable:
    """A source a window cuts: its table, its columns holding labels of the windowed dimension, and its strangers.

    The strangers, rows holding a null or a label the dimension lacks, are
    found once and kept by every window, for attach to refuse as it does for
    one solve.
    """

    table: pl.LazyFrame
    columns: tuple[str, ...]
    strangers: pl.DataFrame

    @classmethod
    def of(
        cls, subject: str, table: pl.LazyFrame, columns: tuple[str, ...], labels: Sequence[Label]
    ) -> _WindowedTable | None:
        """*table* cut on *columns*, or ``None`` where it lacks one, for every window to keep whole."""
        schema = table.collect_schema()
        if not set(columns) <= set(schema.names()):
            return None
        if finer := [column for column in columns if schema[column] == pl.Datetime('ns')]:
            in_microseconds(table.select(finer).unique().pipe(collected), subject)
        shaped = _as_the_labels_hold(table, columns, labels)
        strange = pl.any_horizontal(~pl.col(column).is_in(labels).fill_null(False) for column in columns)
        return cls(shaped, columns, shaped.filter(strange).pipe(collected))

    def within(self, window: Sequence[Label]) -> pl.LazyFrame:
        """The rows whose label columns all hold a label of *window*, and the strangers."""
        inside = self.table.filter(pl.all_horizontal(pl.col(column).is_in(window) for column in self.columns))
        return pl.concat([inside, self.strangers.lazy()]) if self.strangers.height else inside


#: An axis that cuts one set of sources into slices.
Axis = EachLabel | EachWindow


def _refuse_a_dimension_without_labels(axis: str, program: Program, dim: str) -> None:
    """Refuse to cut a *dim* that has no list of single labels: an undeclared one, an alias, or one with members."""
    if dim not in program.dimensions:
        raise SpecsolveError(
            f'{axis} cuts a dimension the spec declares, and it declares no {dim!r}. '
            f'{did_you_mean(dim, program.dimensions)} To cut along a column that only the data has, declare it under '
            f'dimensions:, and add it to the dims: of each parameter, variable and constraint that varies along it.'
        )
    declared = program.dimensions[dim]
    if declared.alias is not None:
        raise SpecsolveError(
            f'{axis} cannot cut {dim!r}, which is an alias of {declared.alias!r} and has no labels of its own. Cut '
            f'{declared.alias!r} instead: each slice then has every label of {dim!r}.'
        )
    if declared.over:
        raise SpecsolveError(
            f'{axis} cannot cut {dim!r}, whose labels are tuples of its members. Cut one of the members instead: '
            f'{", ".join(map(repr, declared.over))}.'
        )


def _refuse_tied_labels(axis: str, verdict: Separability) -> None:
    """Refuse a *verdict* that ties labels of the dimension *axis* cuts, or reaches along it through a table.

    A slice that splits such rows would build each of them short of what it reads.
    """
    dim = verdict.dimension
    if verdict.coupled:
        coupled = '\n'.join(f'  {label}: {reason}' for label, reason in verdict.coupled.items())
        raise SpecsolveError(
            f"{axis} cuts '{dim}', which the model ties together, so no slice holds every row whole:\n{coupled}\n"
            f'Each names the change that would lift it.'
        )
    if verdict.undecided:
        undecided = '\n'.join(f'  {r.label}: through {r.name}' for r in verdict.undecided)
        raise SpecsolveError(
            f"{axis} cuts '{dim}', which the model reaches along through a table whose groups a slice may "
            f'split, and this driver does not resolve a reach the table decides:\n{undecided}\n'
            f'Cut a dimension the table does not group.'
        )


def _resolved_separability(program: Program, sources: Mapping[str, ReadSource], dim: str) -> Separability:
    """What cutting *dim* breaks, a reach the data decides resolved from the parameter's least value."""
    verdict = program.separability[dim]
    named = {reach.name for reach in verdict.undecided if reach.kind == 'offset'}
    return verdict.resolved({name: least_value(program, sources, name) for name in named})


def axis_from(given: Axis | Mapping[str, Any]) -> Axis:  # pyrefly: ignore[explicit-any] — plain data, as JSON reads it
    """*given* as the axis it is or names, plain data read as [`EachLabel.to_dict`][] and [`EachWindow.to_dict`][] write it."""
    if isinstance(given, (EachLabel, EachWindow)):
        return given
    kind = _kind_named(given)
    keys = {key: value for key, value in given.items() if key != 'each'}
    _refuse_unknown_or_missing_keys(kind, keys)
    return kind(**keys)


def _kind_named(given: object) -> type[EachLabel] | type[EachWindow]:
    """The kind of axis *given*, plain data, names under ``each``; refuses what is no mapping or names no kind."""
    if not isinstance(given, Mapping):
        raise SpecsolveError(
            f"over= takes EachLabel or EachWindow, or the mapping an axis's to_dict writes (got {type(given).__name__})."
        )
    each = {'label': EachLabel, 'window': EachWindow}
    if (named := given.get('each')) not in each:
        raise SpecsolveError(
            f"an axis given as a mapping names its kind under 'each', one of {sorted(each)} (got {named!r})"
        )
    return each[named]


def _refuse_unknown_or_missing_keys(kind: type[EachLabel] | type[EachWindow], keys: Mapping[str, object]) -> None:
    """Refuse a key *kind* does not take, or one it needs that *keys* lacks; the message names the keys it takes."""
    taken = {f.name: f for f in fields(kind)}
    needed = [name for name, f in taken.items() if f.default is MISSING and f.default_factory is MISSING]
    if (unknown := sorted(set(keys) - set(taken))) or (missing := [name for name in needed if name not in keys]):
        wrong = f'{unknown} is not one of them' if unknown else f'{missing} is missing'
        raise SpecsolveError(
            f"{kind.__name__} given as a mapping takes 'each' and {list(taken)}, of which {needed} are "
            f'required: {wrong}.'
        )


def as_built(
    slices: Sequence[Slice],
    carry: Mapping[str, CarryRule],
    primals_of: Callable[[Slice], Mapping[str, pl.DataFrame]],
) -> Iterator[Slice]:
    """Each slice as it is built: its cut, and what the slice before it handed on.

    The one place a carry is threaded, whether the slices are solved, read
    back on a resume, or rebuilt from an archive. *primals_of* is asked for a
    slice's primal only once the slice after it is wanted, so a caller that
    solves as it goes has it by then.
    """
    handed: dict[str, pl.DataFrame] = {}
    before: Slice | None = None
    for current in slices:
        if before is not None and carry:
            primals = primals_of(before)
            handed = {parameter: rule.handed_on(parameter, before, primals) for parameter, rule in carry.items()}
        yield current._replace(sources={**current.sources, **handed})
        before = current


def _cut(dim: str, labels: Sequence[Label], table: pl.LazyFrame) -> pl.LazyFrame:
    """*table*'s rows at *labels* along its *dim* column."""
    return _as_the_labels_hold(table, [dim], labels).filter(pl.col(dim).is_in(labels))


def _as_the_labels_hold(table: pl.LazyFrame, columns: Sequence[str], labels: Sequence[Label]) -> pl.LazyFrame:
    """*table* with *columns* typed as attach types *labels*: datetimes in microseconds, a date as its day's first microsecond."""
    shaped = table.with_columns((cs.by_name(columns) & cs.datetime()).dt.cast_time_unit('us'))
    if labels and isinstance(labels[0], datetime):
        shaped = shaped.with_columns((cs.by_name(columns) & cs.date()).cast(pl.Datetime('us')))
    return shaped


def _aliases_of(program: Program, dim: str) -> list[str]:
    """The dimensions that alias *dim*."""
    return [name for name, declared in program.dimensions.items() if declared.alias == dim]


def with_aliases_uncut(spec: Spec, dim: str) -> Spec:
    """The spec a slice along *dim* is built from: *spec* with each alias of *dim* a dimension of its own.

    An alias has the labels of its dimension, so narrowing *dim* would narrow
    it too, and a row between two labels would be in no slice. What a spec
    reads through an alias is a mapping here: the mappings of *dim*, and the
    two columns between the alias and *dim*. One that gives a label of *dim*
    is absent where the slice lacks that label. [`_sources_of_the_aliases`][]
    and [`_links_to_the_aliases`][] are their data.
    """
    if not (aliases := _aliases_of(spec.program, dim)):
        return spec
    written: dict[str, Any] = spec.to_dict()  # pyrefly: ignore[explicit-any] — a spec as plain data
    dimensions, mappings = written['dimensions'], written.setdefault('mappings', {})
    own = mappings.get(dim, {})
    onto_dim = {name: {**entry, 'missing': 'absent'} for name, entry in own.items() if entry['dim'] == dim}
    for alias in aliases:
        dimensions[alias] = dimensions[dim]
        mappings[alias] = {**own, **onto_dim, dim: {'dim': dim, 'missing': 'absent'}}
    mappings[dim] = {**own, **{alias: {'dim': alias} for alias in aliases}}
    return to_spec(written)


def _sources_of_the_aliases(
    program: Program, sources: Mapping[str, ReadSource], dim: str, labels: Sequence[Label]
) -> tuple[dict[str, ReadSource], dict[str, _WindowedTable]]:
    """What the slices give each alias of *dim*, by source name: what each has whole, and what a window cuts.

    All of *labels* and each mapping of *dim*, as the alias's own, are whole.
    A mapping of *dim* onto itself is cut on the label it gives.
    """
    found: dict[str, ReadSource] = {}
    onto_dim: dict[str, _WindowedTable] = {}
    for alias in _aliases_of(program, dim):
        found[alias] = pl.Series(alias, labels)
        for mapping in program.mappings_of(dim):
            source, own = mapping_source(dim, mapping), mapping_source(alias, mapping)
            if source not in sources or (table := as_table(sources[source])) is None:
                continue
            declared = program.dimension_tables[dim]
            if mapping not in declared.partial:
                _refuse_a_label_without_a_row(source, table, dim, labels)
            whole = table.drop(alias, strict=False).rename({dim: alias}, strict=False)
            if dict(declared.columns)[mapping] == dim and (
                cut := _WindowedTable.of(f"mapping '{source}'", whole, (mapping,), labels)
            ):
                onto_dim[own] = cut
            else:
                found[own] = whole
    return found, onto_dim


def _refuse_a_label_without_a_row(source: str, table: pl.LazyFrame, dim: str, labels: Sequence[Label]) -> None:
    """Refuse a mapping short of one of *labels* by *source*, the name the caller gave it.

    A slice reads it whole under its alias's name, and would refuse it by
    that. A table without *dim* is left for attach to refuse.
    """
    if dim not in table.collect_schema().names():
        return
    given = set(_as_the_labels_hold(table.select(dim), [dim], labels).unique().pipe(collected)[dim])
    if missing := [label for label in labels if label not in given]:
        raise DataError(missing_row_message('mapping', source, coordinate_text({dim: missing[0]}), len(missing)))


def _links_to_the_aliases(program: Program, dim: str, window: Sequence[Label]) -> dict[str, ReadSource]:
    """The two columns between *dim* and each of its aliases in one slice, each label of *window* sent to itself."""
    found: dict[str, ReadSource] = {}
    for alias in _aliases_of(program, dim):
        link = pl.LazyFrame({dim: window, alias: window})
        found |= {mapping_source(alias, dim): link, mapping_source(dim, alias): link}
    return found


def _tables_over(
    program: Program, sources: Mapping[str, ReadSource], dim: str, labels: Sequence[Label]
) -> dict[str, _WindowedTable]:
    """Each source a window cuts, by name.

    A parameter is cut on its *dim* column, which [`with_member_column`][]
    gives one over a dimension with *dim* among its members; and a dimension's
    tuples or a mapping on every column over *dim*. One number is every window's number and is
    not cut. A mapping or a sequence is spread over all of *labels* first, so a
    window cuts the table a single solve attaches. A table short of a column it
    is cut on is left out.
    """
    found = {**_parameters_over(program, sources, dim, labels), **_table_sources_over(program, sources, dim)}
    windowed = {
        name: _WindowedTable.of(f"{kind} '{name}'", table, columns, labels)
        for name, (table, columns, kind) in found.items()
    }
    return {name: table for name, table in windowed.items() if table is not None}


def _parameters_over(
    program: Program, sources: Mapping[str, ReadSource], dim: str, labels: Sequence[Label]
) -> dict[str, tuple[pl.LazyFrame, tuple[str, ...], str]]:
    """Each parameter over *dim*, or over a dimension with *dim* among its members, that *sources* gives as more than one number, as the table a single solve attaches."""
    listed = {dim: pl.Series(dim, labels)}
    found: dict[str, tuple[pl.LazyFrame, tuple[str, ...], str]] = {}
    for name, parameter in program.parameters.items():
        if name not in sources or isinstance(sources[name], (bool, int, float)):
            continue
        if dim in parameter.dims or any(dim in program.dimensions[d].over for d in parameter.dims):
            table = parameter_table(name, parameter, sources[name], listed)
            found[name] = (with_member_column(program, table, parameter.dims, dim), (dim,), 'parameter')
    return found


def with_member_column(program: Program, table: pl.LazyFrame, dims: Sequence[str], dim: str) -> pl.LazyFrame:
    """*table*, over *dims*, with the *dim* field of a dimension that has *dim* as a member copied out as a column.

    A sweep cuts on that column, and the check of a source does not select it.
    At most one of *dims* has *dim* as a member, since mathspec refuses two
    that share one. A column without such a field is left for that check
    to refuse.
    """
    over = next((d for d in dims if dim in program.dimensions[d].over), None)
    if over is None:
        return table
    dtype = table.collect_schema().get(over)
    if not isinstance(dtype, pl.Struct) or dim not in {field.name for field in dtype.fields}:
        return table
    return table.with_columns(pl.col(over).struct.field(dim).alias(dim))


def _table_sources_over(
    program: Program, sources: Mapping[str, ReadSource], dim: str
) -> dict[str, tuple[pl.LazyFrame, tuple[str, ...], str]]:
    """Each dimension's tuples or mapping *sources* gives as a table, with its columns over *dim*, where it has one."""
    found: dict[str, tuple[pl.LazyFrame, tuple[str, ...], str]] = {}
    for name, declared in table_sources(program).items():
        columns = tuple(column for column, over in declared if over == dim)
        if columns and name in sources and (table := as_table(sources[name])) is not None:
            found[name] = (table, columns, 'dimension' if name in program.dimensions else 'mapping')
    return found
