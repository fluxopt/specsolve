"""How a sweep cuts its sources into slices: one per label, or one per window.

An [`EachLabel`][] axis squeezes a dimension the model does not declare: each
slice is the sources at one label, without its column, and a whole answer. An
[`EachWindow`][] axis keeps a dimension the model does declare and cuts it
into windows of its labels. An axis's ``carry=`` is threaded here too:
[`as_built`][] gives each slice as it is built.
"""

from __future__ import annotations

import warnings
from collections.abc import Iterator, Mapping
from dataclasses import MISSING, dataclass, field, fields
from datetime import datetime
from functools import partial
from typing import TYPE_CHECKING, Any, NamedTuple

import polars as pl
import polars.selectors as cs
from mathspec.errors import did_you_mean

from specsolve._collect import collected
from specsolve._inputs import as_table
from specsolve._sources import declared_dtype_of, dimension_labels, in_microseconds, least_value, parameter_table
from specsolve.errors import DataError, SpecsolveError, SpecsolveWarning

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from mathspec.program import Program, Separability

    from specsolve._inputs import Label, Source


class Slice(NamedTuple):
    """One slice of a sweep: its key, its sources, how it cuts a table, and the last label of its horizon, if windowed."""

    key: Label
    sources: Mapping[str, Source]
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
        """This axis as plain data, which [`solve_over`][specsolve._sweep.solve_over.solve_over] takes in its place.

        ``json.dumps`` writes it, and an archive's ``axis.json`` is this. It
        holds ``carry`` and ``key_name`` only where the axis sets them.
        """
        written = {'each': 'label', 'dim': self.dim, 'carry': dict(self.carry), 'key_name': self.key_name}
        return {key: value for key, value in written.items() if value not in ({}, None)}

    def _slice(self, program: Program, sources: Mapping[str, Source], key_name: str) -> tuple[list[Slice], None]:
        """One slice per label the sources carry, sorted by value and keyed by it; no horizon, the slices being the answer.

        Refused first: a *dim* the spec declares, which no slice would supply,
        and a labels table carrying it, which would make each slice a model
        over other labels.
        """
        if self.dim in program.dimensions:
            raise SpecsolveError(
                f'EachLabel({self.dim!r}) squeezes {self.dim!r} out of every source, and the spec declares '
                f'it, so each slice would build a dimension nothing supplies. EachLabel cuts a dimension the '
                f'model does not have; EachWindow cuts one it does, and keeps it.'
            )
        del key_name
        dim = self.dim
        carrying = {
            name: table
            for name, obj in sources.items()
            if (table := as_table(obj)) is not None and dim in table.collect_schema().names()
        }
        if labelled := next((name for name in program.dimensions if name in carrying), None):
            raise DataError(
                f"the labels table of dimension '{labelled}' carries a '{dim}' column, and EachLabel"
                f"('{dim}') cuts every table that carries '{dim}'. A dimension's labels are not cut: "
                f"they are the labels every slice has. Pass the '{labelled}' labels alone, and say which of them "
                f"each slice has in a parameter or a relation over ('{labelled}', '{dim}'), where a missing "
                f'row already reads as absent.'
            )
        out: list[Slice] = []
        for key in _labels_along(dim, carrying):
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
        """This axis as plain data, which [`solve_over`][specsolve._sweep.solve_over.solve_over] takes in its place.

        ``json.dumps`` writes it, and an archive's ``axis.json`` is this. It
        holds ``carry`` and ``key_name`` only where the axis sets them.
        """
        horizon = self.horizon if isinstance(self.horizon, int) else list(self.horizon)
        written = {'each': 'window', 'dim': self.dim, 'horizon': horizon, 'lookahead': self.lookahead}
        written |= {'carry': dict(self.carry), 'key_name': self.key_name}
        return {key: value for key, value in written.items() if value not in ({}, None)}

    def _slice(
        self, program: Program, sources: Mapping[str, Source], key_name: str
    ) -> tuple[list[Slice], pl.DataFrame]:
        """One slice per window, keyed by its first label, and the horizon: ``(key, dim)`` for each window's horizon labels.

        A window the program's rows cannot be whole inside is refused first.
        An ``int`` horizon repeats, the last window taking what is left; a
        sequence that stops short is refused.

        A table over *dim* is cut on the columns that hold its labels, and
        keeps its strangers in every window; a table short of such a column
        is kept whole, for attach to refuse as it does for one solve.
        """
        dim = self.dim
        self._refuse_an_uncuttable_program(program, sources)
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

    def _refuse_an_uncuttable_program(self, program: Program, sources: Mapping[str, Source]) -> None:
        """Refuse a *program* no window can hold whole: *dim* undeclared or unordered, or its rows tied along *dim*.

        Read off the program's separability; a reach the data decides is
        resolved from the parameter's least value in *sources*.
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
        self._refuse_rows_a_window_splits(_resolved_separability(program, sources, dim))

    def _refuse_rows_a_window_splits(self, verdict: Separability) -> None:
        """Refuse a *verdict* that ties rows along *dim*, reaches along it through a relation, or ahead past the lookahead.

        A window that splits such rows would build each of them short of what it reads.
        """
        dim = self.dim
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


#: An axis that cuts one set of sources into slices.
Axis = EachLabel | EachWindow


def _resolved_separability(program: Program, sources: Mapping[str, Source], dim: str) -> Separability:
    """What cutting *dim* into windows breaks, a reach the data decides resolved from the parameter's least value."""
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
    carry: Mapping[str, tuple[str, str | None]],
    primals_of: Callable[[Slice], Mapping[str, pl.DataFrame]],
) -> Iterator[Slice]:
    """Each slice as it is built: its cut, and what the slice before it handed on.

    The one place a carry is threaded, whether the slices are solved, read
    back on a resume, or rebuilt from an archive. *primals_of* is asked for a
    slice's primal only once the slice after it is wanted, so a caller that
    solves as it goes has it by then. A carry that collapses a dimension hands
    on the row at the horizon end, never a lookahead row.
    """
    handed: dict[str, pl.DataFrame] = {}
    before: Slice | None = None
    for current in slices:
        if before is not None and carry:
            primals = primals_of(before)
            handed = {}
            for parameter, (variable, dropped) in carry.items():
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


def _as_the_labels_hold(table: pl.LazyFrame, columns: Sequence[str], labels: Sequence[Label]) -> pl.LazyFrame:
    """*table* with *columns* typed as attach types *labels*: datetimes in microseconds, a date as its day's first microsecond."""
    shaped = table.with_columns((cs.by_name(columns) & cs.datetime()).dt.cast_time_unit('us'))
    if labels and isinstance(labels[0], datetime):
        shaped = shaped.with_columns((cs.by_name(columns) & cs.date()).cast(pl.Datetime('us')))
    return shaped


def _labels_along(dim: str, carrying: Mapping[str, pl.LazyFrame]) -> list[Label]:
    """Every label of *dim* the *carrying* tables hold, sorted by value.

    Refused: no table carrying *dim*, two carrying it as two kinds of column,
    since a sweep keys its slices by one type, and a null label, which names
    no slice. A table short of a label another holds is warned of, since that
    slice builds it empty.
    """
    if not carrying:
        raise DataError(
            f"no source carries a '{dim}' column, so there is nothing to slice over. "
            f'EachLabel names a dimension the data has and the spec does not; a span of consecutive labels '
            f'of a dimension the spec declares is EachWindow.'
        )
    _refuse_types_apart(carrying, dim)
    unique = {name: table.select(pl.col(dim).unique()).pipe(collected) for name, table in carrying.items()}
    if unlabelled := next((name for name, labels in unique.items() if labels[dim].null_count()), None):
        raise DataError(
            f"source '{unlabelled}' holds a null '{dim}'. A slice is keyed by a label, and a null names none. "
            f'Drop those rows: polars .drop_nulls({dim!r}), pandas .dropna(subset=[{dim!r}]).'
        )
    per_source = {name: set(in_microseconds(labels, f"source '{name}'")[dim]) for name, labels in unique.items()}
    labels = sorted(set().union(*per_source.values()))
    _warn_of_missing_labels(dim, per_source, labels)
    return labels


def _refuse_types_apart(carrying: Mapping[str, pl.LazyFrame], dim: str) -> None:
    """Refuse sources that carry *dim* as two kinds of column, from their schemas alone.

    The labels of every source become one sorted list of keys, written as one
    column type.
    """
    kinds = {name: _label_kind(table.collect_schema()[dim]) for name, table in carrying.items()}
    first, kind = next(iter(kinds.items()))
    if apart := next((name for name, other in kinds.items() if other != kind), None):
        raise DataError(
            f"sources '{first}' and '{apart}' carry '{dim}' as {kind} and {kinds[apart]}, and a sweep keys "
            f"its slices by one type. Cast '{dim}' in one of them to match the other."
        )


def _warn_of_missing_labels(dim: str, per_source: Mapping[str, set[Label]], labels: Sequence[Label]) -> None:
    """Warn of a source short of a label another holds, once per source, naming the first label it lacks.

    The slice at that label builds the source empty, which reads as absent.
    """
    for name, mine in per_source.items():
        if missing := sorted(set(labels) - mine):
            other = next(o for o, theirs in per_source.items() if missing[0] in theirs)
            warnings.warn(
                f"'{name}' has no rows for {dim} {missing[0]!r}, which '{other}' has, so the slice at "
                f"{missing[0]!r} builds '{name}' empty and every row of it reads as absent. Supply the rows "
                f'if a value was meant; where the absence is, this is the record of it.',
                SpecsolveWarning,
                stacklevel=5,
            )


def _tables_over(
    program: Program, sources: Mapping[str, Source], dim: str, labels: Sequence[Label]
) -> dict[str, tuple[pl.LazyFrame, tuple[str, ...], pl.DataFrame]]:
    """Each source a window cuts, by name: its table typed as *labels* are, the columns that hold them, and its strangers.

    A parameter over *dim* is cut on its *dim* column, and a relation on every
    column it declares over *dim*. One number is every window's number and is
    not cut. A mapping or a sequence is spread over all of *labels* first, so a
    window cuts the table a single solve attaches. A table short of a column it
    is cut on is left out.
    """
    found = {**_parameters_over(program, sources, dim, labels), **_relations_over(program, sources, dim)}
    tables: dict[str, tuple[pl.LazyFrame, tuple[str, ...], pl.DataFrame]] = {}
    for name, (table, columns, kind) in found.items():
        if set(columns) <= set(table.collect_schema().names()):
            shaped, strangers = _with_strangers(table, columns, labels, f"{kind} '{name}'")
            tables[name] = (shaped, columns, strangers)
    return tables


def _parameters_over(
    program: Program, sources: Mapping[str, Source], dim: str, labels: Sequence[Label]
) -> dict[str, tuple[pl.LazyFrame, tuple[str, ...], str]]:
    """Each parameter over *dim* that *sources* gives as more than one number, as the table a single solve attaches."""
    listed = {dim: pl.DataFrame({dim: labels})}
    return {
        name: (parameter_table(name, parameter, sources[name], listed), (dim,), 'parameter')
        for name, parameter in program.parameters.items()
        if dim in parameter.dims and name in sources and not isinstance(sources[name], (bool, int, float))
    }


def _relations_over(
    program: Program, sources: Mapping[str, Source], dim: str
) -> dict[str, tuple[pl.LazyFrame, tuple[str, ...], str]]:
    """Each relation *sources* gives as a table, with the columns it declares over *dim*, where it declares one."""
    found: dict[str, tuple[pl.LazyFrame, tuple[str, ...], str]] = {}
    for name, relation in program.relations.items():
        columns = tuple(role for role, over in relation.columns if over == dim)
        if columns and name in sources and (table := as_table(sources[name], relation.roles)) is not None:
            found[name] = (table, columns, 'relation')
    return found


def _label_kind(column: pl.DataType) -> str:
    """What a column of labels is, as a refusal names it; the labels of two columns of one kind sort as one list."""
    if isinstance(column, pl.Datetime):
        return 'datetime' if column.time_zone is None else f'datetime in {column.time_zone}'
    return declared_dtype_of(column) or str(column)


def _with_strangers(
    table: pl.LazyFrame, columns: tuple[str, ...], labels: Sequence[Label], owner: str
) -> tuple[pl.LazyFrame, pl.DataFrame]:
    """*table* typed as *labels* are, and its strangers: the rows whose *columns* hold a null or a label *labels* lacks.

    The strangers are found once, and every window keeps them, so attach
    refuses them as it does for one solve. A label finer than a microsecond
    is refused, naming *owner*, since the cast that matches it to the labels
    would round it onto another.
    """
    schema = table.collect_schema()
    if finer := [column for column in columns if schema[column] == pl.Datetime('ns')]:
        in_microseconds(table.select(finer).unique().pipe(collected), owner)
    shaped = _as_the_labels_hold(table, columns, labels)
    strange = pl.any_horizontal(~pl.col(column).is_in(labels).fill_null(False) for column in columns)
    return shaped, shaped.filter(strange).pipe(collected)
