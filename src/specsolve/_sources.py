"""Each source read into its tidy table: [`tidy_sources`][], the one function both lanes read data through.

It checks a source's shape: the labels of each dimension, the columns of each
parameter and relation, and the dtype each declares. Its content is checked by
[`encoded`][specsolve._encoding.encoded], once each label is in its dimension's
own type.
"""

from __future__ import annotations

from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, cast

import numpy as np
import polars as pl
import polars.selectors as cs
from mathspec.errors import did_you_mean

from specsolve._clock import untimed
from specsolve._collect import collected, collected_all, in_memory
from specsolve._inputs import as_table, is_dense_array, is_multi_indexed
from specsolve._messages import coordinates_text
from specsolve._names import InternalColumn, PublicColumn
from specsolve.errors import DataError

if TYPE_CHECKING:
    from mathspec.program import Parameter, Program, Relation

    from specsolve._clock import Lap
    from specsolve._inputs import Label, Source


def refuse_unknown_sources(program: Program, data: Mapping[str, object]) -> None:
    """Refuse a key of *data* that names nothing *program* declares data for."""
    known = {**program.parameters, **program.dimensions, **program.relations}
    if not (unknown := sorted(set(data) - set(known))):
        return
    lead = f'source key {unknown[0]!r} names' if len(unknown) == 1 else f'source keys {unknown} name'
    raise DataError(
        f'{lead} neither a parameter, a dimension nor a relation this spec declares. '
        f'{did_you_mean(unknown[0], known, label="Declared")} Pass only what the '
        f'spec takes — a table carrying more than that is filtered here, not attached.'
    )


@in_memory()
def tidy_sources(
    program: Program,
    data: Mapping[str, Source],
    lap: Lap = untimed,
    last: Mapping[str, pl.DataFrame] | None = None,
    kept: Collection[str] = (),
) -> dict[str, pl.DataFrame]:
    """Read the caller's ``sources`` into the tables both lanes build against, as [`tidy`][specsolve._api.tidy] returns them.

    Every read holds one table whole, so it runs on polars' in-memory engine.
    A parameter in *kept* is taken from *last* unread, with no lap. The
    parameters' lazy shaping runs before the first parameter's check, and is in
    its lap.
    """
    refuse_unknown_sources(program, data)
    _refuse_unsupplied_or_misplaced_relations(program, data)
    data = _read_paths_at_once(program, {name: source for name, source in data.items() if name not in kept})
    lap('tidy', 'read', None)
    sources: dict[str, pl.DataFrame] = {}
    labels_by_dimension: dict[str, pl.Series] = {}
    for dim, declared in program.dimensions.items():
        if dim in data:
            sources[dim] = _labels_table(data[dim], dim, declared.dtype)
            labels_by_dimension[dim] = sources[dim][dim]
            lap('tidy', 'shape', dim)
    for name, relation in program.relations.items():
        sources[name] = _read_relation(data[name], name, relation, labels_by_dimension)
        lap('tidy', 'shape', name)
    _refuse_relations_without_labels(program, sources)
    shaped = _shaped_parameters(program, data, sources, kept)
    for name, p in program.parameters.items():
        if name in kept:
            sources[name] = (last or {})[name]
            continue
        sources[name] = checked_parameter(name, p, shaped[name], labels_by_dimension)
        lap('tidy', 'shape', name)

    _refuse_a_dimension_without_labels(program, sources)
    lap('tidy', 'shape', None)
    return sources


def _read_paths_at_once(program: Program, data: Mapping[str, Source]) -> dict[str, Source]:
    """*data* with every parquet path read in one concurrent pass, since a file costs a fixed time however small.

    A file short of a column its entry reads stays a path, so the reader that
    names the missing column refuses it.
    """
    wanted = (
        {name: [name] for name in program.dimensions}
        | {name: list(relation.roles) for name, relation in program.relations.items()}
        | {name: [*p.dims, PublicColumn.VALUE] for name, p in program.parameters.items()}
    )
    scans: dict[str, pl.LazyFrame] = {}
    for name, source in data.items():
        if (
            isinstance(source, (str, Path))
            and (table := as_table(source)) is not None
            and set(wanted[name]) <= set(table.collect_schema().names())
        ):
            scans[name] = table.select(wanted[name])
    return {**data, **dict(zip(scans, collected_all(scans.values()), strict=True))}


def _refuse_unsupplied_or_misplaced_relations(program: Program, data: Mapping[str, Source]) -> None:
    """Refuse a relation nothing supplies, and a relation column carried beside a dimension's labels."""
    for name, relation in program.relations.items():
        if name not in data:
            rows = f'one row per {list(relation.key)} it maps' if relation.values else 'one row per tuple it relates'
            raise DataError(
                f"no data provided for relation '{name}'. Pass it under key '{name}' as a table with "
                f'columns {list(relation.roles)} — {rows}, and no row for one it does not.'
            )
    for dim in program.dimensions:
        if dim in data:
            _refuse_a_relation_on_the_labels(program, dim, data[dim])


def _refuse_relations_without_labels(program: Program, sources: Mapping[str, pl.DataFrame]) -> None:
    """Refuse a dimension that has relations over it and no labels: a relation may omit labels, so it lists none."""
    for dim in program.dimensions:
        if dim not in sources and (authors := sorted(f'sources[{name!r}]' for name in _relations_over(program, dim))):
            raise DataError(
                f"dimension '{dim}' has its maps ({', '.join(authors)}) but no labels of its own, so nothing says "
                f'which of its labels exist. A relation is a table over the dimension, not the dimension '
                f"itself — it may omit labels, and its row order is arbitrary. Pass the labels of '{dim}' "
                f"under key '{dim}': every relation column over it is checked against them, and a label no "
                f'row mentions is unmapped.'
            )


def _shaped_parameters(
    program: Program, data: Mapping[str, Source], sources: Mapping[str, pl.DataFrame], kept: Collection[str]
) -> dict[str, pl.LazyFrame]:
    """Every parameter not in *kept* as its lazy table, so a parameter with no source is refused before any is checked."""
    shaped: dict[str, pl.LazyFrame] = {}
    for name, p in program.parameters.items():
        if name in kept:
            continue
        if name not in data:
            raise DataError(f"no data provided for parameter '{name}'")
        shaped[name] = parameter_table(name, p, data[name], sources)
    return shaped


def _refuse_a_dimension_without_labels(program: Program, sources: Mapping[str, pl.DataFrame]) -> None:
    """Refuse a dimension with no labels once every source is read, so a source's own refusal is raised first."""
    for dim in program.dimensions:
        if dim not in sources:
            raise DataError(_no_labels_message(dim))


def _no_labels_message(dim: str) -> str:
    return (
        f"dimension '{dim}' has no labels: pass them under key '{dim}' — a table "
        f'carrying that column, a parquet path, or a bare sequence of them. Its labels are what '
        f'say which coordinates exist, and without them a mistyped label is indistinguishable from '
        f'a new one.'
    )


#: Whether a label column's type is one the declared dimension dtype holds: any width of integer or float,
#: any encoding of string, any unit or time zone of datetime. A date under ``datetime`` arrives here as a
#: datetime already, [`in_microseconds`][] having read it as the microsecond its day starts on.
_HOLDS: dict[str, Callable[[pl.DataType], bool]] = {
    'int': lambda t: t.is_integer(),
    'float': lambda t: t.is_float(),
    'str': lambda t: t == pl.String or isinstance(t, (pl.Categorical, pl.Enum)),
    'datetime': lambda t: isinstance(t, pl.Datetime),
}

_DECLARED: dict[str, pl.DataType] = {
    'int': pl.Int64(),
    'float': pl.Float64(),
    'str': pl.String(),
    'datetime': pl.Datetime('us'),
}


def _dtype_holding(column: pl.DataType) -> str | None:
    """The declared dimension dtype whose labels are of type *column*, if one is ([`_HOLDS`][])."""
    return next((name for name, holds in _HOLDS.items() if holds(column)), None)


def _labels_table(source: Source, dim: str, dtype: str) -> pl.DataFrame:
    """One dimension as ``(dim)``: its labels in the order they arrived, a label's row its position."""
    given = as_table(source, (dim,))
    table = given if given is not None else _labels_from_sequence(dim, source, dtype)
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


def _labels_from_sequence(dim: str, source: Source, dtype: str) -> pl.LazyFrame:
    """A one-column labels table from a plain sequence of labels; no labels take *dtype*, since a ``Null`` key joins nothing."""
    try:
        labels = _column(cast('Iterable[Label]', source))
        return pl.LazyFrame({dim: labels}) if len(labels) else pl.LazyFrame(schema={dim: _DECLARED[dtype]})
    except (TypeError, pl.exceptions.PolarsError) as exc:
        raise DataError(
            f"dimension '{dim}': cannot read labels out of "
            f'{type(source).__name__} — pass a sequence of labels, a table '
            f'polars can read with a {dim!r} column, or a parquet path'
        ) from exc


#: The numpy kinds polars reads straight off the buffer: integers, floats, booleans and strings.
_NUMPY_COLUMN_KINDS = frozenset('iufbU')


def _column(values: Iterable[object]) -> pl.Series | list[object]:
    """*values* as one column: a flat numpy array of a kind polars reads off its buffer as it is, anything else as a list.

    A list costs one Python object per value, which on a few million labels is
    most of the build. Every other kind of array, a datetime or an object one,
    still goes through the list, so it is read as it always was.
    """
    if isinstance(values, np.ndarray) and values.ndim == 1 and values.dtype.kind in _NUMPY_COLUMN_KINDS:
        return pl.Series(values)
    return list(values)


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
    """Refuse labels that hold one twice: a label's position is the row it is on.

    Counting distinct labels settles the common case without a mask over every
    label; the repeats are found only once there are some.
    """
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


def dimension_labels(program: Program, data: Mapping[str, Source], dim: str) -> pl.Series:
    """*dim*'s labels as [`tidy_sources`][] reads them out of *data*, in label order."""
    if dim not in data:
        raise DataError(_no_labels_message(dim))
    _refuse_a_relation_on_the_labels(program, dim, data[dim])
    return _labels_table(data[dim], dim, program.dimensions[dim].dtype)[dim]


def _refuse_a_relation_on_the_labels(program: Program, dim: str, source: Source) -> None:
    """Refuse labels of *dim* that carry a column named for a relation over *dim*."""
    table = as_table(source, (dim,))
    carried = frozenset(table.collect_schema().names()) if table is not None else frozenset()
    for name in _relations_over(program, dim):
        if name in carried:
            raise DataError(
                f"the labels table of dimension '{dim}' carries a '{name}' column, and '{name}' "
                f"is a relation with a column over '{dim}'. A relation is supplied under its own key, not "
                f'beside the labels of a dimension it runs over: pass it as sources[{name!r}], a table of '
                f'the rows it holds.'
            )


def _relations_over(program: Program, dim: str) -> tuple[str, ...]:
    """The relations with a column over *dim*, in entry order."""
    return tuple(name for name, lk in program.relations.items() if any(over == dim for _, over in lk.columns))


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


def _read_relation(
    source: Source, name: str, relation: Relation, labels_by_dimension: Mapping[str, pl.Series]
) -> pl.DataFrame:
    """One supplied relation as the table both lanes read: one column per declared column, under its own name."""
    roles = list(relation.roles)
    table = as_table(source, tuple(roles))
    if table is None:
        raise DataError(
            f"relation '{name}': cannot adapt {type(source).__name__} to a table — pass any "
            f'table polars can read with columns {roles} (polars, pyarrow, pandas), or a parquet '
            f'path.'
        )
    available = table.collect_schema().names()
    if any(c not in available for c in roles):
        keyed = (
            f'{list(relation.key)} is the key it is single-valued per'
            if relation.values
            else 'it is a bare relation, every column in its key'
        )
        raise DataError(
            f"relation '{name}' must carry a column per column it declares, {roles} (has "
            f'{list(available)}). {keyed}, and every column is over a dimension of its own.'
        )
    rows = _as_labels(f"relation '{name}'", table.select(*roles).pipe(collected), relation.columns, labels_by_dimension)
    nulls = rows.filter(pl.any_horizontal(pl.col(c).is_null() for c in roles))
    if nulls.height:
        columns = [c for c in roles if nulls[c].null_count()]
        where = repr(columns[0]) if len(columns) == 1 else str(columns)
        shown = coordinates_text(roles, nulls.head(5).rows())
        raise DataError(
            f"relation '{name}' carries {nulls.height} row(s) with a null in {where}: {shown}. A relation "
            f'is partial by leaving a row out, not by relating a label to nothing — drop the row and '
            f'the label is unmapped, which is what every operator reading the relation already '
            f'means by it.'
        )
    return rows


def parameter_table(
    name: str, p: Parameter, obj: Source, sources: Mapping[str, pl.DataFrame], kind: str = 'parameter'
) -> pl.LazyFrame:
    """The caller's object for one parameter as a lazy table, whatever shape it took.

    One number keeps its Python type, so an int attaches to an ``int`` entry
    and a bool stays boolean: a condition's truthiness is read off the column
    type.
    """
    if is_dense_array(obj):
        raise DataError(
            f"{kind} '{name}': an xarray.DataArray is not a source. specsolve reads tables — "
            f'rows under named columns — and hands arrays back rather than taking them. Pass '
            f'array.to_series().reset_index() for a tidy table, whose columns attach by name. '
            f'Result.to_dataarray() is the way back out.'
        )
    if is_multi_indexed(obj):
        raise DataError(
            f"{kind} '{name}': a pandas Series with a MultiIndex is not a source. An index is "
            f'a pandas idea with no counterpart in the tables a build reads, and its depth is a '
            f"second claim about what '{name}' is over. Pass a tidy table carrying {[*p.dims, PublicColumn.VALUE]} — "
            f'series.reset_index() is the whole change.'
        )
    table = as_table(obj, p.dims)
    return table if table is not None else _spread(name, obj, p.dims, sources, kind)


def _spread(
    name: str, obj: Source, dims: Sequence[str], sources: Mapping[str, pl.DataFrame], kind: str
) -> pl.LazyFrame:
    """A parameter written as plain Python, spread over *dims*: a ``{label: value}`` map, a sequence, or one number."""
    if isinstance(obj, (bool, int, float)):
        return _broadcast(name, obj, dims, sources, kind)
    if isinstance(obj, Collection) and not isinstance(obj, (str, bytes)):
        if len(dims) != 1:
            said = (
                'a dict maps one label to one value'
                if isinstance(obj, Mapping)
                else 'a sequence runs along one dimension'
            )
            raise DataError(
                f"{kind} '{name}': {said}, and '{name}' is over {dims}. Pass a table with columns {[*dims, PublicColumn.VALUE]} instead."
            )
        if isinstance(obj, Mapping):
            return pl.LazyFrame({dims[0]: list(obj.keys()), PublicColumn.VALUE: list(obj.values())})
        labels, values = _labels(name, dims[0], sources, kind), _column(obj)
        if len(values) != len(labels):
            raise DataError(
                f"{kind} '{name}': {len(values)} values against {len(labels)} "
                f"'{dims[0]}' labels. A sequence is positional, so it must have "
                f'one value per label, in label order.'
            )
        return pl.LazyFrame({dims[0]: labels, PublicColumn.VALUE: values})
    raise DataError(
        f"{kind} '{name}': cannot adapt {type(obj).__name__} to a tidy "
        f'table — pass any table polars can read with columns '
        f'{[*dims, PublicColumn.VALUE]} (polars, pyarrow, pandas), a parquet path, or the '
        f'plain-Python shapes: a dict, a sequence, or one number.'
    )


def _broadcast(
    name: str, value: bool | float, dims: Sequence[str], sources: Mapping[str, pl.DataFrame], kind: str
) -> pl.LazyFrame:
    """One number over every coordinate of *dims*, in the column type of its Python type."""
    dtype = pl.Boolean if isinstance(value, bool) else pl.Int64 if isinstance(value, int) else pl.Float64
    spread = pl.LazyFrame({InternalColumn.UNIT: [0]})
    for dim in dims:
        spread = spread.join(_labels(name, dim, sources, kind).to_frame().lazy(), how='cross')
    return spread.drop(InternalColumn.UNIT).with_columns(pl.lit(value, dtype=dtype).alias(PublicColumn.VALUE))


def _labels(name: str, dim: str, sources: Mapping[str, pl.DataFrame], kind: str) -> pl.Series:
    """*dim*'s labels, in label order, for a shape that has none of its own."""
    source = sources.get(dim)
    if source is None:
        raise DataError(
            f"{kind} '{name}' is written positionally over '{dim}', so it says what the "
            f'values are but not what they are labelled — and nothing else supplies the labels '
            f"of '{dim}'. Pass '{dim}': [...] in sources, or pass '{name}' as a table "
            f"carrying its own '{dim}' column."
        )
    return source[dim]


def least_value(program: Program, sources: Mapping[str, Source], name: str) -> int:
    """The least value parameter *name*'s source holds, read without any labels; ``0`` where it holds no rows."""
    if name not in sources:
        raise DataError(f"no data provided for parameter '{name}'")
    obj = sources[name]
    if isinstance(obj, (bool, int, float)):
        least = float(obj)
    elif isinstance(obj, Sequence) and not isinstance(obj, (str, bytes)):
        least = min(map(float, obj), default=None)  # pyrefly: ignore[bad-argument-type]  — a parameter's sequence holds numbers; a label sequence is a dimension's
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
        )
    over = [(d, d) for d in p.dims]
    checked = _as_labels(f"{kind} '{name}'", table.select(wanted).pipe(collected), over, labels_by_dimension)
    _refuse_rows_over_no_dimension(name, p, checked, kind)
    _refuse_absent_values(name, p, checked, kind)
    _refuse_another_value_dtype(name, p, checked, kind)
    return checked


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
