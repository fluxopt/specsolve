"""Each source read into its tidy table: [`tidy_sources`][], the one function both lanes read data through.

It checks a source's shape: the labels of each dimension, the columns of each
parameter and mapping, and the dtype each declares. Its content is checked by
[`encoded`][specsolve._encoding.encoded], once each label is in its dimension's
own type.
"""

from __future__ import annotations

from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING, cast

import numpy as np
import polars as pl
import polars.selectors as cs
from mathspec.errors import did_you_mean

from specsolve._attached import Relabelling, at_labels
from specsolve._clock import untimed
from specsolve._collect import collected, collected_all, in_memory
from specsolve._inputs import (
    as_table,
    is_dense_array,
    is_multi_indexed,
    is_pandas_series,
    mapping_source,
    read_column,
    read_table,
    read_tuples,
)
from specsolve._messages import coordinates_text, member_shapes_message
from specsolve._names import InternalColumn, PublicColumn
from specsolve.errors import DataError

if TYPE_CHECKING:
    import pandas as pd
    from mathspec.program import Parameter, Program

    from specsolve._clock import Lap
    from specsolve._inputs import Label, ReadSource, Source


def attachable(program: Program) -> frozenset[str]:
    """Every name data may be attached to: a parameter, a dimension that is no alias, and a mapping as ``subject.mapping``."""
    return frozenset(
        (
            *program.parameters,
            *(name for name, d in program.dimensions.items() if d.alias is None),
            *(source for _, source, _ in mapping_sources(program)),
        )
    )


def mapping_sources(program: Program) -> tuple[tuple[str, str, str], ...]:
    """Each mapping of *program* as ``(subject, source, mapping)``, its source named ``subject.mapping``."""
    return tuple(
        (subject, mapping_source(subject, mapping), mapping)
        for subject in program.dimension_tables
        for mapping in program.mappings_of(subject)
    )


def subject_key(program: Program, subject: str) -> tuple[str, ...]:
    """The columns a row of *subject*'s data is identified by: its members, or the dimension itself."""
    return program.dimensions[subject].over or (subject,)


def member_columns(program: Program, dim: str) -> tuple[tuple[str, str], ...]:
    """The columns of the tuples of *dim*, a dimension with members, ``(column, dimension)``: one per member, named after it."""
    return tuple((m, m) for m in program.dimensions[dim].over)


def mapping_columns(program: Program, subject: str, mapping: str) -> tuple[tuple[str, str], ...]:
    """The columns of the source of *subject*'s *mapping*, ``(column, dimension)``: the subject's key, then the mapping."""
    return (*((c, c) for c in subject_key(program, subject)), (mapping, program.dimension_tables[subject].dim(mapping)))


def table_sources(program: Program) -> dict[str, tuple[tuple[str, str], ...]]:
    """Each source of rows over labels, by name: a dimension's tuples and each mapping, as ``(column, dimension)``."""
    return {name: member_columns(program, name) for name, d in program.dimensions.items() if d.over} | {
        source: mapping_columns(program, subject, mapping) for subject, source, mapping in mapping_sources(program)
    }


def labels_of(program: Program, tidy: Mapping[str, pl.DataFrame], dim: str) -> pl.Series:
    """The labels of *dim* as they arrived: its own, its aliased dimension's, or one struct of its members per tuple.

    A tuple's struct holds one field per member, named after it, in the order
    of ``over`` and in the type of that member's labels, so two structs of one
    dimension always compare.
    """
    declared = program.dimensions[dim]
    if declared.alias is not None:
        return labels_of(program, tidy, declared.alias).rename(dim)
    if not declared.over:
        return tidy[dim][dim]
    fields = (pl.col(m).cast(labels_of(program, tidy, m).dtype) for m in declared.over)
    return tidy[dim].select(pl.struct(*fields).alias(dim)).to_series()


def refuse_unknown_sources(program: Program, data: Mapping[str, object]) -> None:
    """Refuse a key of *data* that names nothing *program* declares data for."""
    known = attachable(program)
    if not (unknown := sorted(set(data) - known)):
        return
    lead = f'source key {unknown[0]!r} names' if len(unknown) == 1 else f'source keys {unknown} name'
    raise DataError(
        f'{lead} neither a parameter, a dimension nor a mapping this spec declares. '
        f'{did_you_mean(unknown[0], known, label="Declared")} Pass only what the '
        f'spec takes — a table carrying more than that is filtered here, not attached.'
    )


def as_sources(program: Program, sources: Mapping[str, Source]) -> dict[str, ReadSource]:
    """Every source as the shape each reader after a verb's entry takes it in: the one place a source's shape is decided.

    A table of any library becomes a polars one, and a sequence of any kind
    one column, by [`read_column`][specsolve._inputs.read_column]'s rule, so each is
    converted once however often it is read. A path stays one until
    [`tidy_sources`][] reads it. What a source's kind alone refuses is refused
    here, naming the type the caller passed; what needs a dimension's labels
    is left to [`tidy_sources`][].

    Raises:
        DataError: A key the spec declares no data for, or a source no reader
            of its kind takes.
    """
    refuse_unknown_sources(program, sources)
    tables = table_sources(program)
    read: dict[str, ReadSource] = {}
    for name, obj in sources.items():
        if name in tables:
            kind = 'dimension' if name in program.dimensions else 'mapping'
            read[name] = _as_table_source(f"{kind} '{name}'", obj, [c for c, _ in tables[name]])
        elif name in program.dimensions:
            read[name] = _as_labels_source(name, obj)
        else:
            read[name] = as_parameter_source(program, name, program.parameters[name].dims, obj)
    return read


def as_parameter_source(
    program: Program, name: str, dims: Sequence[str], obj: Source, kind: str = 'parameter'
) -> ReadSource:
    """One source of the values of *name*, over *dims*, as [`as_sources`][] reads it; *kind* names the entry in a refusal.

    A label of a dimension with members is packed into its struct here, since a
    sweep cuts a source by a member before any dimension's labels are read.
    """
    owner = f"{kind} '{name}'"
    members = {d: program.dimensions[d].over for d in dims if program.dimensions[d].over}
    if is_multi_indexed(obj) or (is_pandas_series(obj) and len(dims) == 1):
        obj = _series_as_table(owner, cast('pd.Series', obj), dims, members)
    if (table := _as_table_or_path(owner, obj, [*dims, PublicColumn.VALUE], members)) is not None:
        return _with_members_packed(table, members) if members else table
    if isinstance(obj, (bool, int, float)):
        return obj
    if isinstance(obj, Mapping) or _is_sequence(obj):
        if len(dims) != 1:
            said = (
                'a dict maps one label to one value'
                if isinstance(obj, Mapping)
                else 'a sequence runs along one dimension'
            )
            raise DataError(
                f"{owner}: {said}, and '{name}' is over {list(dims)}. Pass a table with columns "
                f'{[*dims, PublicColumn.VALUE]} instead.'
            )
        if not isinstance(obj, Mapping):
            return _sequence(owner, obj)
        if dims[0] in members:
            keys = read_tuples(list(obj), dims[0], members[dims[0]], owner)
            return pl.LazyFrame({dims[0]: keys, PublicColumn.VALUE: list(obj.values())})
        return cast('Mapping[Label, float]', obj)
    raise DataError(
        f'{owner}: cannot adapt {type(obj).__name__} to a tidy table — pass any table polars can read with columns '
        f'{[*dims, PublicColumn.VALUE]} (polars, pyarrow, pandas), a parquet path, or the plain-Python shapes: a '
        f'dict, a sequence, or one number.'
    )


def _series_as_table(
    owner: str, series: pd.Series, dims: Sequence[str], members: Mapping[str, Sequence[str]]
) -> pd.DataFrame:
    """A pandas Series over *dims* as a table of its index levels, each a column, and its values.

    One level is the one dimension, named after it where it has no name:
    renaming a named level would transpose the data when two dimensions share
    a label space. Several levels are read by name, one per dimension or, for
    a dimension with *members*, one per member, in any order.

    Raises:
        DataError: Several levels that are not those names.
    """
    if series.index.nlevels == 1:
        series = series.rename_axis(dims[0]) if series.index.name is None else series
    else:
        names = [m for d in dims for m in members.get(d, (d,))]
        levels = list(series.index.names)
        if len(levels) != len(names) or set(levels) != set(names):
            raise DataError(
                f'{owner}: a pandas Series with a MultiIndex is read by the names of its levels, and this one has the '
                f'levels {levels}, not {names}. Name each level after the member or the dimension it holds: '
                f'series.rename_axis([...]).'
            )
    return series.rename(PublicColumn.VALUE).reset_index()


def _with_members_packed(
    table: pl.LazyFrame | pl.DataFrame | str | Path, members: Mapping[str, Sequence[str]]
) -> pl.LazyFrame | pl.DataFrame | str | Path:
    """*table* with one struct column per dimension of *members* it carries as a column per member.

    The dimension's own column is read where the table has one, so its members
    beside it are undeclared columns. No name is ambiguous: mathspec refuses an
    entry over two dimensions that share a member, or over a dimension and its
    member. A path with nothing to pack stays a path.
    """
    scan = cast('pl.LazyFrame', as_table(table))
    carried = set(scan.collect_schema().names())
    packed = {d: over for d, over in members.items() if d not in carried and carried.issuperset(over)}
    if not packed:
        return table
    return scan.with_columns(pl.struct(over).alias(d) for d, over in packed.items()).drop(
        m for over in packed.values() for m in over
    )


def _as_labels_source(dim: str, obj: Source) -> ReadSource:
    """The labels of *dim* as a table, a path or one column; a shape whose labels would be a guess is refused."""
    owner = f"dimension '{dim}'"
    if (table := _as_table_or_path(owner, obj, [dim])) is not None:
        return table
    if is_pandas_series(obj):
        raise DataError(
            f"the labels of dimension '{dim}' are a pandas Series, which holds labels twice over: in its index and in "
            f'its values. Pass the ones you mean: series.to_numpy() for its values, series.index for its index.'
        )
    if isinstance(obj, Mapping):
        raise DataError(
            f"the labels of dimension '{dim}' are a dict, whose keys would be the labels and whose values nothing "
            f'reads. Pass the labels alone: list(labels).'
        )
    if not _is_sequence(obj):
        raise DataError(
            f"dimension '{dim}': cannot read labels out of {type(obj).__name__} — pass a sequence of labels, a "
            f'table polars can read with a {dim!r} column, or a parquet path'
        )
    return _sequence(owner, obj)


def _as_table_source(owner: str, obj: Source, columns: Sequence[str]) -> ReadSource:
    """The rows of a dimension with members, or of a mapping, as a table or a path: no other shape carries its columns."""
    if (table := _as_table_or_path(owner, obj, columns)) is not None:
        return table
    raise DataError(
        f'{owner}: cannot adapt {type(obj).__name__} to a table — pass any table polars can read with '
        f'columns {list(columns)} (polars, pyarrow, pandas), or a parquet path.'
    )


def _as_table_or_path(
    owner: str, obj: Source, columns: Sequence[str], members: Mapping[str, Sequence[str]] = MappingProxyType({})
) -> pl.LazyFrame | pl.DataFrame | str | Path | None:
    """*obj* as a table, a path as itself, or ``None`` for a shape that is no table; *columns* are its entry's, *members* as [`read_table`][specsolve._inputs.read_table] takes them.

    An xarray array is refused here, and so is a pandas Series over two levels
    where [`as_parameter_source`][] has not read it.
    """
    if isinstance(obj, (str, Path)):
        return obj
    if is_dense_array(obj):
        raise DataError(
            f'{owner}: an xarray.DataArray is not a source. specsolve reads tables — rows under named columns — and '
            f'hands arrays back rather than taking them. Pass array.to_series().reset_index(name={columns[-1]!r}) for a '
            f'tidy table, whose columns attach by name. Result.to_dataarray() is the way back out.'
        )
    if is_multi_indexed(obj):
        raise DataError(
            f'{owner}: a pandas Series with a MultiIndex is read only for a parameter. Pass a table carrying '
            f'{list(columns)}: series.reset_index(name={columns[-1]!r}) makes one of its levels and its values, and '
            f'series.index.to_frame(index=False) of its levels alone.'
        )
    return read_table(obj, owner, members)


def _is_sequence(obj: object) -> bool:
    """Whether *obj* is read as one column: a numpy array, a polars or pandas sequence, or any iterable but a string."""
    return isinstance(obj, Iterable) and not isinstance(obj, (str, bytes, Mapping))


def _sequence(owner: str, obj: Source) -> pl.Series:
    """A sequence as one column: a polars Series as it is, a numpy array of one dimension by [`read_column`][specsolve._inputs.read_column]'s rule."""
    if isinstance(obj, pl.Series):
        return obj
    if isinstance(obj, np.ndarray) and obj.ndim != 1:
        raise DataError(
            f'{owner}: a numpy array of shape {obj.shape} is not a source. A sequence runs along one dimension; '
            f'pass a table to cover more.'
        )
    return read_column(obj, owner)


@in_memory()
def tidy_sources(
    program: Program,
    data: Mapping[str, ReadSource],
    lap: Lap = untimed,
    last: Mapping[str, pl.DataFrame] | None = None,
    kept: Collection[str] = (),
) -> tuple[dict[str, pl.DataFrame], frozenset[str]]:
    """Read the caller's ``sources`` into the tables both lanes build against, as [`tidy`][specsolve._api.tidy] returns them.

    Every read holds one table whole, so it runs on polars' in-memory engine.
    A source in *kept* is taken from *last* unread, with no lap. The
    parameters' lazy shaping runs before the first parameter's check, and is in
    its lap. A parameter read off a path is in no memory a caller can write
    into, so it is not copied, and keeps the chunks its encoding runs in parallel over.

    Returns:
        The tables, and the names of the parameters among them that list the
        coordinates they do in *last*, each new label in the place of an old
        one, so that their values alone were read.
    """
    data = {name: source for name, source in data.items() if name not in kept} if kept else data
    _refuse_unsupplied_or_misplaced_mappings(program, data, kept)
    paths = {name for name, source in data.items() if isinstance(source, (str, Path))}
    data = _read_at_once(program, data)
    lap('tidy', 'read', None)
    sources: dict[str, pl.DataFrame] = {}
    labels_by_dimension: dict[str, pl.Series] = {}
    if last is not None:
        sources |= {name: last[name] for name in kept if name not in program.parameters}
        labels_by_dimension |= {
            dim: labels_of(program, last, dim) for dim, d in program.dimensions.items() if (d.alias or dim) in kept
        }
    for dim, declared in program.dimensions.items():
        if dim in data and not declared.over:
            sources[dim] = in_own_memory(_labels_table(data[dim], dim, declared.dtype))
            labels_by_dimension[dim] = sources[dim][dim]
            lap('tidy', 'shape', dim)
    for dim, declared in program.dimensions.items():
        if declared.alias is not None and declared.alias in labels_by_dimension:
            labels_by_dimension[dim] = labels_of(program, sources, dim)
    for dim, declared in program.dimensions.items():
        if dim in data and declared.over:
            columns = member_columns(program, dim)
            rows = _read_rows(data[dim], f"dimension '{dim}'", columns, declared.over, labels_by_dimension)
            sources[dim] = in_own_memory(rows)
            if set(declared.over) <= labels_by_dimension.keys():
                labels_by_dimension[dim] = labels_of(program, sources, dim)
            lap('tidy', 'shape', dim)
    for subject, source, mapping in mapping_sources(program):
        if source in kept:
            continue
        columns = mapping_columns(program, subject, mapping)
        key = subject_key(program, subject)
        rows = _read_rows(data[source], f"mapping '{source}'", columns, key, labels_by_dimension)
        sources[source] = in_own_memory(rows)
        lap('tidy', 'shape', source)
    revalued = (
        dict[str, pl.DataFrame]() if last is None else _at_new_values(program, last, data, labels_by_dimension, kept)
    )
    shaped = _shaped_parameters(program, data, labels_by_dimension, {*kept, *revalued})
    for name, p in program.parameters.items():
        if name in kept:
            sources[name] = (last or {})[name]
            continue
        if name in revalued:
            sources[name] = revalued[name]
        else:
            checked = checked_parameter(name, p, shaped[name], labels_by_dimension)
            sources[name] = checked if name in paths else in_own_memory(checked)
        lap('tidy', 'shape', name)

    _refuse_a_dimension_without_labels(program, sources)
    lap('tidy', 'shape', None)
    return sources, frozenset(revalued)


def _at_new_values(
    program: Program,
    last: Mapping[str, pl.DataFrame],
    data: Mapping[str, ReadSource],
    labels: Mapping[str, pl.Series],
    kept: Collection[str],
) -> dict[str, pl.DataFrame]:
    """The parameters in *data* that bring new finite values alone, each as its table in *last* at those: that passed every check the new one would.

    A dimension with as many labels as it had counts as having them, each new
    one in the place of an old one.
    """
    changes: dict[str, Relabelling] = {}
    stands = set[str]()
    for d, now in labels.items():
        was = labels_of(program, last, d)
        if (program.dimensions[d].alias or d) in kept or was.equals(now, check_dtypes=True):
            stands.add(d)
        elif was.len() == now.len():
            changes[d] = Relabelling(was, now)
    revalued: dict[str, pl.DataFrame] = {}
    for name, source in data.items():
        if name in program.parameters and {*program.parameters[name].dims} <= stands | {*changes}:
            table = _revalued(source, last[name], changes)
            if table is not None:
                revalued[name] = table
    return revalued


def _revalued(source: ReadSource, was: pl.DataFrame, changes: Mapping[str, Relabelling]) -> pl.DataFrame | None:
    """*was*, its labels at *changes*, at the values in *source*, or ``None`` where that may differ from it in more than finite numbers.

    A table in memory differs in them alone where it lists the coordinates of
    *was* in the same order and types. Any other shape is not looked at, but
    for the number of a parameter over no dimension.
    """
    values = None
    if isinstance(source, pl.DataFrame):
        was = at_labels(was, changes)
        values = _values_at(source, was)
    elif isinstance(source, int | float) and was.width == 1:
        values = pl.Series(PublicColumn.VALUE, [source])
    if values is None or values.dtype != was.schema[PublicColumn.VALUE]:
        return None
    numbers = values.to_numpy().copy()
    if numbers.dtype.kind not in 'iuf' or not np.isfinite(numbers).all():
        return None
    return was.clone().replace_column(was.width - 1, pl.Series(PublicColumn.VALUE, numbers))


def _values_at(table: pl.DataFrame, was: pl.DataFrame) -> pl.Series | None:
    """The values of *table* where it lists the coordinates *was* does, in the same order and types, else ``None``."""
    if table.height != was.height or not set(was.columns) <= set(table.columns):
        return None
    listed = all(table.get_column(d).equals(was.get_column(d), check_dtypes=True) for d in was.columns[:-1])
    return table.get_column(PublicColumn.VALUE) if listed else None


def added_rows(
    program: Program,
    dimension: str,
    had: Mapping[str, pl.DataFrame],
    sources: Mapping[str, ReadSource],
    changed: Collection[str],
) -> dict[str, pl.DataFrame] | None:
    """The rows of each of *sources* over *dimension* after the ones it *had*, or ``None`` where that is not all that is new.

    Of those *changed* only a table in memory with the columns it had is looked
    at, and *dimension*, which has neither members nor an alias, has to have a
    label more. One it had already is refused by a build of them all, and not
    by one of the added labels alone. A source left as it was has no row for an added label, unless
    it is one number or a column by position, which is read over the labels
    there are.
    """
    mappings = [source for subject, source, _ in mapping_sources(program) if subject == dimension]
    parameters = [name for name, p in program.parameters.items() if dimension in p.dims]
    added: dict[str, pl.DataFrame] = {}
    for name in (dimension, *mappings, *parameters):
        was, now = had[name], sources.get(name)
        if name not in changed:
            if isinstance(now, (bool, int, float, pl.Series)):
                return None
            added[name] = was.clear()
            continue
        if isinstance(now, pl.Series):
            now = now.rename(dimension).to_frame()
        if not isinstance(now, pl.DataFrame) or set(was.columns) != set(now.columns):
            return None
        now = now[was.columns]
        if now.schema != was.schema or not now.head(was.height).equals(was):
            return None
        added[name] = now.slice(was.height)
    labels = had[dimension].get_column(dimension).clone().append(added[dimension].get_column(dimension))
    return None if added[dimension].is_empty() or labels.n_unique() != labels.len() else added


def _read_at_once(program: Program, data: Mapping[str, ReadSource]) -> dict[str, ReadSource]:
    """*data* with every parquet path and lazy table read in one concurrent pass, since a file costs a fixed time however small.

    A table short of a column its entry reads stays as it is, so the reader
    that names the missing column refuses it.
    """
    unread = {name: source for name, source in data.items() if isinstance(source, (str, Path, pl.LazyFrame))}
    if not unread:
        return dict(data)
    wanted = (
        {name: list(subject_key(program, name)) for name in program.dimensions}
        | {
            source: [c for c, _ in mapping_columns(program, subject, m)]
            for subject, source, m in mapping_sources(program)
        }
        | {name: [*p.dims, PublicColumn.VALUE] for name, p in program.parameters.items()}
    )
    scans: dict[str, pl.LazyFrame] = {}
    for name, source in unread.items():
        table = as_table(source)
        if table is not None and set(wanted[name]) <= set(table.collect_schema().names()):
            scans[name] = table.select(wanted[name])
    return {**data, **dict(zip(scans, collected_all(scans.values()), strict=True))}


def _refuse_unsupplied_or_misplaced_mappings(
    program: Program, data: Mapping[str, ReadSource], kept: Collection[str]
) -> None:
    """Refuse a mapping nothing supplies, a source for an alias, and a mapping carried beside its subject's labels."""
    for subject, source, mapping in mapping_sources(program):
        if source not in data and source not in kept:
            columns = [c for c, _ in mapping_columns(program, subject, mapping)]
            raise DataError(
                f"no data provided for mapping '{source}'. Pass it under key '{source}' as a table with columns "
                f'{columns}: one row per label of {subject!r} it maps, and no row for one it gives no label.'
            )
    for dim, declared in program.dimensions.items():
        if declared.alias is not None and dim in data:
            raise DataError(
                f"dimension '{dim}' is an alias of '{declared.alias}' and takes its labels from it, so it has no "
                f'source. Drop sources[{dim!r}].'
            )
        if dim in data and not declared.over:
            _refuse_a_mapping_on_the_labels(program, dim, data[dim])


def _shaped_parameters(
    program: Program, data: Mapping[str, ReadSource], labels: Mapping[str, pl.Series], kept: Collection[str]
) -> dict[str, pl.LazyFrame]:
    """Every parameter not in *kept* as its lazy table, so a parameter with no source is refused before any is checked."""
    shaped: dict[str, pl.LazyFrame] = {}
    for name, p in program.parameters.items():
        if name in kept:
            continue
        if name not in data:
            raise DataError(f"no data provided for parameter '{name}'")
        shaped[name] = parameter_table(name, p, data[name], labels)
    return shaped


def _refuse_a_dimension_without_labels(program: Program, sources: Mapping[str, pl.DataFrame]) -> None:
    """Refuse a dimension with no labels once every source is read, so a source's own refusal is raised first."""
    for dim, declared in program.dimensions.items():
        if dim not in sources and declared.alias is None:
            raise DataError(_no_labels_message(dim))


def _no_labels_message(dim: str) -> str:
    return (
        f"dimension '{dim}' has no labels: pass them under key '{dim}' — a table "
        f'carrying that column, a parquet path, or a bare sequence of them. Its labels are what '
        f'say which coordinates exist, and without them a mistyped label is indistinguishable from '
        f'a new one.'
    )


#: Whether a label column's type is one the declared dimension dtype holds: any width of integer,
#: any encoding of string, any unit or time zone of datetime. A date under ``datetime`` arrives here as a
#: datetime already, [`in_microseconds`][] having read it as the microsecond its day starts on.
_HOLDS: dict[str, Callable[[pl.DataType], bool]] = {
    'int': lambda t: t.is_integer(),
    'str': lambda t: t == pl.String or isinstance(t, (pl.Categorical, pl.Enum)),
    'datetime': lambda t: isinstance(t, pl.Datetime),
}

_DECLARED: dict[str, pl.DataType] = {
    'int': pl.Int64(),
    'str': pl.String(),
    'datetime': pl.Datetime('us'),
}


def _dtype_holding(column: pl.DataType) -> str | None:
    """The declared dimension dtype whose labels are of type *column*, if one is ([`_HOLDS`][])."""
    return next((name for name, holds in _HOLDS.items() if holds(column)), None)


def in_own_memory(table: pl.DataFrame) -> pl.DataFrame:
    """*table* in memory of its own, so a caller who writes into an array and passes it again is seen to have changed it.

    Rows appended to a table are written into new memory with it. On a small
    table that takes a sixtieth of the time of gathering every row (#2511).
    A struct column so appended still shares its fields with the caller, and
    gathering its rows copies them (#2507).
    """
    if any(dtype.is_nested() for dtype in table.dtypes):
        return table.select(pl.all().gather(pl.int_range(pl.len())))
    return table.head(1).extend(table).slice(1)


def _labels_table(source: ReadSource, dim: str, dtype: str) -> pl.DataFrame:
    """One dimension as ``(dim)``: its labels in the order they arrived, a label's row its position."""
    given = as_table(source)
    table = cast('pl.Series', source).rename(dim).to_frame().lazy() if given is None else given
    available = table.collect_schema().names()
    if dim not in available:
        raise DataError(
            f"the labels of dimension '{dim}' are a table without a '{dim}' column (has "
            f'{list(available)}). The label column is named after the dimension.'
        )
    labels = in_microseconds(
        table.select(dim).pipe(collected),
        f"the labels table of dimension '{dim}'",
        (dim,) if dtype == 'datetime' else (),
    )
    _refuse_null_labels(dim, labels[dim])
    labels = _of_declared_dtype(dim, labels, dtype)
    _refuse_repeated_labels(dim, labels[dim], given_as_table=given is not None)
    return labels


def _refuse_null_labels(dim: str, labels: pl.Series) -> None:
    """Refuse labels holding a null: a coordinate is a label, and a null names none."""
    if nulls := labels.null_count():
        raise DataError(
            f"the labels of dimension '{dim}' hold a null ({nulls} row(s)). A coordinate is a label, and a "
            'null names none. Drop it: polars .drop_nulls(), pandas .dropna().'
        )


def _of_declared_dtype(dim: str, labels: pl.DataFrame, dtype: str) -> pl.DataFrame:
    """*labels* if their type is one *dtype* names; an empty table, holding no label to misread, takes it.

    Strings come back as plain ``String``, since a ``Categorical`` or an
    ``Enum`` of the caller's neither joins nor compares with another encoding.
    """
    given = labels.schema[dim]
    if _HOLDS[dtype](given):
        return labels.with_columns(pl.col(dim).cast(pl.String)) if dtype == 'str' else labels
    if labels.height == 0:
        return labels.with_columns(pl.col(dim).cast(_DECLARED[dtype]))
    own = _dtype_holding(given) or ('datetime' if given == pl.Date else None)
    instead = f'Declare `dtype: {own}` for labels of that type, or convert' if own else 'Convert'
    raise DataError(
        f"the labels of dimension '{dim}' are {given}, and the spec declares `dtype: {dtype}`"
        f'{" (`str` unless it says otherwise)" if dtype == "str" else ""}. {instead} the labels to '
        f'{_DECLARED[dtype]} before attaching.'
    )


def _refuse_repeated_labels(dim: str, labels: pl.Series, *, given_as_table: bool) -> None:
    """Refuse labels that hold one twice: a label's position is the row it is on."""
    if labels.n_unique() == labels.len():
        return
    twice = labels.filter(labels.is_duplicated()).unique(maintain_order=True).to_list()
    shown = ', '.join(repr(label) for label in twice[:5]) + (' …' if len(twice) > 5 else '')
    rewrite = (
        f'Pass the label column alone, each label once: table.select({dim!r}).unique(maintain_order=True)'
        if given_as_table
        else 'Pass each label once: list(dict.fromkeys(labels))'
    )
    raise DataError(
        f"the labels of dimension '{dim}' hold {len(twice)} label(s) more than once: {shown}. A dimension's "
        f"labels list each label once, and a label's row is the position `shift` counts. {rewrite} keeps the "
        f'first occurrence of each.'
    )


def dimension_labels(program: Program, data: Mapping[str, ReadSource], dim: str) -> pl.Series:
    """*dim*'s labels as [`tidy_sources`][] reads them out of *data*, in label order."""
    if dim not in data:
        raise DataError(_no_labels_message(dim))
    _refuse_a_mapping_on_the_labels(program, dim, data[dim])
    return _labels_table(data[dim], dim, program.dimensions[dim].dtype)[dim]


def _refuse_a_mapping_on_the_labels(program: Program, dim: str, source: ReadSource) -> None:
    """Refuse labels of *dim* that carry a column named for a mapping of *dim*."""
    table = as_table(source)
    carried = frozenset(table.collect_schema().names()) if table is not None else frozenset()
    for mapping in program.mappings_of(dim):
        if mapping in carried:
            raise DataError(
                f"the labels table of dimension '{dim}' carries a '{mapping}' column, and '{mapping}' is a "
                f"mapping of '{dim}'. A mapping is supplied under its own key, not beside the labels of its "
                f"subject: pass sources['{mapping_source(dim, mapping)}'], a table of '{dim}' and '{mapping}'."
            )


def in_microseconds(table: pl.DataFrame, owner: str, midnight: Collection[str] = ()) -> pl.DataFrame:
    """*table* with its datetime columns in microseconds, so a join never meets two units; *owner* names it in a refusal.

    A date in a *midnight* column, a label of a datetime dimension, becomes
    the microsecond its day starts on. A table with nothing to cast is returned
    with no query run.
    """
    for column, dtype in table.schema.items():
        if isinstance(dtype, pl.Datetime) and dtype.time_unit == 'ns':
            finer = table[column].filter(table[column].to_physical() % 1000 != 0)
            if finer.len():
                raise DataError(
                    f"{owner} holds '{column}' label(s) finer than a microsecond, such as {finer.cast(pl.String)[0]}. "
                    f"Round them before attaching: polars .dt.round('1us'), pandas .dt.round('us')."
                )
    if not any(
        (isinstance(dtype, pl.Datetime) and dtype.time_unit != 'us') or (column in midnight and dtype == pl.Date)
        for column, dtype in table.schema.items()
    ):
        return table
    return table.with_columns(
        cs.datetime().dt.cast_time_unit('us'), (cs.by_name(midnight) & cs.date()).cast(pl.Datetime('us'))
    )


def _as_labels(
    owner: str, table: pl.DataFrame, columns: Collection[tuple[str, str]], labels_by_dimension: Mapping[str, pl.Series]
) -> pl.DataFrame:
    """*table* with each label column, ``(column, dimension)`` in *columns*, of a type its dimension's labels compare with.

    A column follows its dimension's labels rather than its entry, so a date
    beside labels that are dates stays a date. An empty column takes the
    labels' type. A dimension whose labels are not read yet is checked when
    they are.
    """
    listed = {column: dim for column, dim in columns if dim in labels_by_dimension}
    midnight = [c for c, dim in listed.items() if isinstance(labels_by_dimension[dim].dtype, pl.Datetime)]
    table = in_microseconds(table, owner, midnight)
    casts = []
    for column, dim in listed.items():
        given, labels = table.schema[column], labels_by_dimension[dim].dtype
        if table.height and given != pl.Null:
            _refuse_another_label_dtype(owner, column, dim, given, labels)
        elif given != labels:
            casts.append(pl.col(column).cast(labels))
    return table.with_columns(casts) if casts else table


def _refuse_another_label_dtype(owner: str, column: str, dim: str, given: pl.DataType, labels: pl.DataType) -> None:
    """Refuse a column of labels that cannot compare with its dimension's: another kind of label, or another clock."""
    if _dtype_holding(given) != _dtype_holding(labels):
        raise DataError(
            f"{owner} holds '{column}' as {given}, and the labels of dimension '{dim}' are {labels}. "
            f'A label compares only with labels of its own type, so a row of another would match '
            f'none of them. Convert the column to theirs before attaching it.'
        )
    if isinstance(given, pl.Datetime) and isinstance(labels, pl.Datetime) and given.time_zone != labels.time_zone:
        raise DataError(
            f"{owner} holds '{column}' in {given.time_zone or 'no time zone'}, and the labels of dimension "
            f"'{dim}' are in {labels.time_zone or 'no time zone'}. Put it on theirs first: polars "
            f'.dt.convert_time_zone, or .dt.replace_time_zone for a column without one.'
        )


def _read_rows(
    source: ReadSource,
    owner: str,
    columns: tuple[tuple[str, str], ...],
    key: tuple[str, ...],
    labels_by_dimension: Mapping[str, pl.Series],
) -> pl.DataFrame:
    """The tuples of a dimension with members, or a mapping, as the table both lanes read: one column per label column.

    *columns* are ``(column, dimension)``, and *key* the columns a row is
    identified by. A column is read in its dimension's label type, from
    *labels_by_dimension*. [`as_sources`][] leaves such a source only a table
    or a path.

    Raises:
        DataError: A table short of a column, one carrying a null, or one
            holding a key twice.
    """
    names = [c for c, _ in columns]
    table = cast('pl.LazyFrame', as_table(source))
    available = table.collect_schema().names()
    if any(c not in available for c in names):
        raise DataError(f'{owner} must carry the columns {names} (has {list(available)}).')
    rows = _as_labels(owner, table.select(*names).pipe(collected), columns, labels_by_dimension)
    nulls = rows.filter(pl.any_horizontal(pl.col(c).is_null() for c in names))
    if nulls.height:
        empty = [c for c in names if nulls[c].null_count()]
        where = repr(empty[0]) if len(empty) == 1 else str(empty)
        shown = coordinates_text(names, nulls.head(5).rows())
        raise DataError(
            f'{owner} carries {nulls.height} row(s) with a null in {where}: {shown}. A gap is a row left out, '
            f'not a row holding a null: drop the row.'
        )
    if (repeated := rows.select(key).is_duplicated()).any():
        twice = rows.filter(repeated).select(key).unique(maintain_order=True)
        shown = coordinates_text(key, twice.head(5).rows())
        raise DataError(f'{owner} holds {twice.height} key(s) more than once: {shown}. Each takes one row at most.')
    return rows


def parameter_table(
    name: str, p: Parameter, obj: ReadSource, labels: Mapping[str, pl.Series], kind: str = 'parameter'
) -> pl.LazyFrame:
    """One parameter's source, as [`as_sources`][] left it, as a lazy table.

    One number keeps its Python type, so an int attaches to an ``int`` entry
    and a bool stays boolean: a condition's truthiness is read off the column
    type.
    """
    table = as_table(obj)
    return table if table is not None else _spread(name, obj, p.dims, labels, kind)


def _spread(
    name: str, obj: ReadSource, dims: Sequence[str], labels: Mapping[str, pl.Series], kind: str
) -> pl.LazyFrame:
    """A parameter written as plain Python, spread over *dims*: one number, a ``{label: value}`` map, or a column."""
    if isinstance(obj, (bool, int, float)):
        return _broadcast(name, obj, dims, labels, kind)
    if isinstance(obj, Mapping):
        return pl.LazyFrame({dims[0]: list(obj), PublicColumn.VALUE: list(obj.values())})
    values = cast('pl.Series', obj)
    listed = _labels(name, dims[0], labels, kind)
    if len(values) != len(listed):
        raise DataError(
            f"{kind} '{name}': {len(values)} values against {len(listed)} "
            f"'{dims[0]}' labels. A sequence is positional, so it must have "
            f'one value per label, in label order.'
        )
    return pl.DataFrame([listed, values.alias(PublicColumn.VALUE)]).lazy()


def _broadcast(
    name: str, value: bool | float, dims: Sequence[str], labels: Mapping[str, pl.Series], kind: str
) -> pl.LazyFrame:
    """One number over every coordinate of *dims*, in the column type of its Python type."""
    dtype = pl.Boolean if isinstance(value, bool) else pl.Int64 if isinstance(value, int) else pl.Float64
    spread = pl.LazyFrame({InternalColumn.UNIT: [0]})
    for dim in dims:
        spread = spread.join(_labels(name, dim, labels, kind).to_frame().lazy(), how='cross')
    return spread.drop(InternalColumn.UNIT).with_columns(pl.lit(value, dtype=dtype).alias(PublicColumn.VALUE))


def _labels(name: str, dim: str, labels: Mapping[str, pl.Series], kind: str) -> pl.Series:
    """*dim*'s labels, in label order, for a shape that has none of its own."""
    listed = labels.get(dim)
    if listed is None:
        raise DataError(
            f"{kind} '{name}' is written positionally over '{dim}', so it says what the "
            f'values are but not what they are labelled — and nothing else supplies the labels '
            f"of '{dim}'. Pass '{dim}': [...] in sources, or pass '{name}' as a table "
            f"carrying its own '{dim}' column."
        )
    return listed


def least_value(program: Program, sources: Mapping[str, ReadSource], name: str) -> int:
    """The least value parameter *name*'s source holds, read without any labels; ``0`` where it holds no rows."""
    if name not in sources:
        raise DataError(f"no data provided for parameter '{name}'")
    obj = sources[name]
    if isinstance(obj, (bool, int, float)):
        least = float(obj)
    elif isinstance(obj, pl.Series):
        least = cast('float | None', obj.min())
    else:
        least = (
            parameter_table(name, program.parameters[name], obj, {})
            .select(pl.col(PublicColumn.VALUE).min())
            .pipe(collected)
            .item()
        )
    return 0 if least is None else int(least)


def checked_parameter(
    name: str,
    p: Parameter,
    table: pl.LazyFrame,
    labels_by_dimension: Mapping[str, pl.Series],
    kind: str = 'parameter',
) -> pl.DataFrame:
    """*table* shaped to what its entry claims, collected once: the one model-sized materialisation on the way in.

    Its value type is asked after its gaps, so a column of nothing but nulls,
    which polars types ``Null``, is told it has no values rather than the
    wrong kind.
    """
    wanted = [*p.dims, PublicColumn.VALUE]
    available = table.collect_schema().names()
    if missing := set(wanted) - set(available):
        raise DataError(
            f"source for {kind} '{name}' is missing columns {sorted(missing)} "
            f'(need dimensions {list(p.dims)} plus {PublicColumn.VALUE!r}; has {available}). Rename them to '
            f'the declared dimensions, or drop the index names to attach positionally.'
            + _members_hint(sorted(missing), labels_by_dimension)
        )
    owner = f"{kind} '{name}'"
    checked = _members_typed(owner, table.select(wanted).pipe(collected), p.dims, labels_by_dimension)
    checked = _as_labels(owner, checked, [(d, d) for d in p.dims], labels_by_dimension)
    _refuse_rows_over_no_dimension(name, p, checked, kind)
    _refuse_absent_values(name, p, checked, kind)
    _refuse_infinite_values(name, p, checked, kind)
    _refuse_another_value_dtype(name, p, checked, kind)
    return checked


def _members_hint(missing: Sequence[str], labels_by_dimension: Mapping[str, pl.Series]) -> str:
    """What a table short of a column over a dimension with members may carry in its place."""
    for dim in missing:
        listed = labels_by_dimension.get(dim)
        if listed is not None and isinstance(listed.dtype, pl.Struct):
            members = [field.name for field in listed.dtype.fields]
            return f" '{dim}' is a dimension with members {members}. " + member_shapes_message(f"A label of '{dim}'")
    return ''


def _members_typed(
    owner: str, table: pl.DataFrame, dims: Sequence[str], labels_by_dimension: Mapping[str, pl.Series]
) -> pl.DataFrame:
    """*table* with each column over a dimension with members in the type of that dimension's labels.

    Such a column is a struct of the members. Each field is typed as a column
    over its member would be, and the fields come back in the labels' order,
    so the column compares with the labels whichever order it was written in.

    Raises:
        DataError: A column that is no struct of exactly the dimension's
            members, or a field [`_as_labels`][] refuses.
    """
    for dim in dims:
        listed = labels_by_dimension.get(dim)
        given = table.schema[dim]
        if listed is None or not isinstance(listed.dtype, pl.Struct) or given == listed.dtype:
            continue
        if table.height == 0 or given == pl.Null:
            table = table.with_columns(pl.col(dim).cast(listed.dtype))
            continue
        members = [field.name for field in listed.dtype.fields]
        if not isinstance(given, pl.Struct) or sorted(field.name for field in given.fields) != sorted(members):
            raise DataError(
                f"{owner} holds '{dim}' as {given}, and a label of '{dim}' is one label of each of its members "
                f'{members}. ' + member_shapes_message('It')
            )
        pairs = [(m, m) for m in members]
        fields = _as_labels(
            f"{owner}, in '{dim}',", table.select(pl.col(dim).struct.unnest()), pairs, labels_by_dimension
        )
        packed = pl.struct(pl.col(m).cast(labels_by_dimension[m].dtype) for m in members).alias(dim)
        table = table.with_columns(fields.select(packed).to_series())
    return table


def _refuse_rows_over_no_dimension(name: str, p: Parameter, table: pl.DataFrame, kind: str) -> None:
    """Refuse a parameter over no dimension that holds more than its one value, or none where it refuses that."""
    if not p.dims and (table.height > 1 or (table.height == 0 and p.missing == 'refused')):
        raise DataError(
            f"{kind} '{name}' is declared with no dimensions, which means one value "
            f'broadcast everywhere — but its source has {table.height} rows. '
            f'Declare the dimensions it is indexed by, reduce the source to a single row, or declare '
            f'`missing:` to say what no row means.'
        )


def _refuse_absent_values(name: str, p: Parameter, table: pl.DataFrame, kind: str) -> None:
    """Refuse a row with a null or NaN value: the absence of a value is the absence of its row."""
    values = table.get_column(PublicColumn.VALUE)
    if not (gaps := values.null_count() + (int(values.is_nan().sum()) if values.dtype.is_float() else 0)):
        return
    value = pl.col(PublicColumn.VALUE)
    gap = value.is_null() | value.is_nan() if values.dtype.is_float() else value.is_null()
    shown = coordinates_text(p.dims, table.filter(gap).select(p.dims).head(3).rows()) if p.dims else ''
    at = f': {shown}' if shown else ''
    raise DataError(
        f"{kind} '{name}' carries {gaps} row(s) with no value — null or NaN{at}. "
        f'In long form the absence of a value is the absence of the row, and such a row '
        f'says the coordinate exists and denies it in the same breath.\n'
        f'  Drop them     polars .drop_nulls({PublicColumn.VALUE!r}).drop_nans({PublicColumn.VALUE!r}), pandas .dropna(subset=[{PublicColumn.VALUE!r}])\n'
        f'  Supply them   if a number was what was meant'
    )


#: The column each declared parameter dtype *is*, in polars types.
_COLUMNS: Mapping[str, tuple[type[pl.DataType], ...]] = {
    'float': (pl.Float32, pl.Float64),
    'int': (pl.Int8, pl.Int16, pl.Int32, pl.Int64, pl.UInt8, pl.UInt16, pl.UInt32, pl.UInt64),
    'bool': (pl.Boolean,),
    'str': (pl.String, pl.Categorical, pl.Enum),
}

#: What each declared parameter dtype accepts. ``int`` serving ``float`` is the one widening.
ACCEPTED_VALUE_TYPES: Mapping[str, tuple[type[pl.DataType], ...]] = {
    **_COLUMNS,
    'float': _COLUMNS['float'] + _COLUMNS['int'],
}


def _refuse_infinite_values(name: str, p: Parameter, table: pl.DataFrame, kind: str) -> None:
    """Every value is finite: the language has no infinite value, and a row that would be one is a missing row."""
    values = table.get_column(PublicColumn.VALUE)
    if not values.dtype.is_float() or not (count := int(values.is_infinite().sum())):
        return
    shown = coordinates_text(
        p.dims, table.filter(pl.col(PublicColumn.VALUE).is_infinite()).select(p.dims).head(3).rows()
    )
    at = f' at {shown}' if p.dims else ''
    raise DataError(
        f"{kind} '{name}' carries {count} infinite value(s){at}, and a model has no infinite value. Drop those rows "
        f"and declare missing: absent on '{name}': a missing row then leaves a bound side open and drops a constraint row."
    )


def declared_dtype_of(column: pl.DataType) -> str | None:
    """The declared parameter dtype a polars column is, or ``None`` for a column no parameter dtype names."""
    return next((name for name, types in _COLUMNS.items() if column in types), None)


def _refuse_another_value_dtype(name: str, p: Parameter, table: pl.DataFrame, kind: str) -> None:
    """Refuse values of another type than the entry declares; an ``int`` serving a ``float`` is the one widening."""
    column = table.schema[PublicColumn.VALUE]
    if column in ACCEPTED_VALUE_TYPES[p.dtype]:
        return
    arrived = declared_dtype_of(column) or str(column)
    raise DataError(
        f"{kind} '{name}' is declared '{p.dtype}' and its values arrived as '{arrived}'. "
        f'A declared dtype is a claim about the values, and it is checked here — the file '
        f'says what the column is, or the column is not attached.\n'
        f'  Cast the column to {p.dtype}, if the declared dtype is what you meant\n'
        f'  Or declare what the data has: {{dtype: {arrived}}}'
    )
