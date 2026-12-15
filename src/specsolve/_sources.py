"""Read runtime data for a compiled program: [`tidy_sources`][], the one function both lanes read data through.

Parquet paths, any table exposing the Arrow PyCapsule protocol, or a
plain-Python shape become the tidy tables both lanes read by name. Every check
on whether a source is a table its entry can read is made here, once. Whether
its labels and coordinates fit the dimensions is
[`encoded`][specsolve._encoding.encoded]'s, and what the model makes of the
data [`attach`][specsolve._engine.attaching.attach]'s.
"""

from __future__ import annotations

from collections.abc import Collection, Iterable, Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING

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
    from collections.abc import Callable

    from mathspec.program import Parameter, Program

    from specsolve._clock import Lap
    from specsolve._inputs import Label, Source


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
        (subject, f'{subject}.{mapping}', mapping)
        for subject in program.dimension_tables
        for mapping in program.mappings_of(subject)
    )


def subject_key(program: Program, subject: str) -> tuple[str, ...]:
    """The columns a row of *subject*'s data is identified by: its members, or the dimension itself."""
    return program.dimensions[subject].over or (subject,)


def mapping_columns(program: Program, subject: str, mapping: str) -> tuple[tuple[str, str], ...]:
    """The columns of the source of *subject*'s *mapping*, ``(column, dimension)``: the subject's key, then the mapping."""
    return (*((c, c) for c in subject_key(program, subject)), (mapping, program.dimension_tables[subject].dim(mapping)))


def table_sources(program: Program) -> dict[str, tuple[tuple[str, str], ...]]:
    """Each source of rows over labels, by name: a dimension's tuples and each mapping, as ``(column, dimension)``."""
    return {name: tuple((m, m) for m in d.over) for name, d in program.dimensions.items() if d.over} | {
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
    """Refuse a key of *data* that names no parameter, dimension or mapping *program* declares.

    Raises:
        DataError: A key naming nothing the spec declares.
    """
    known = attachable(program)
    if unknown := set(data) - set(known):
        raise DataError(_unknown_source_keys_message(unknown, known))


@in_memory()
def tidy_sources(
    program: Program,
    data: Mapping[str, Source],
    lap: Lap = untimed,
    last: Mapping[str, pl.DataFrame] | None = None,
    kept: Collection[str] = (),
) -> dict[str, pl.DataFrame]:
    """Read the caller's ``sources`` into the tables both lanes build against.

    Every source comes back as a table in memory: a parameter as tidy
    ``(dims…, value)``, a dimension as ``(dim)``, its labels in the order they
    arrived, which is the order ``shift`` counts, a dimension with members as
    one column per member and one row per tuple, and a mapping as the key of
    its subject and one column named after the mapping. An alias has no
    table. They
    are the tables [`tidy`][specsolve._api.tidy] returns and an archive holds
    under ``sources/``. A dimension's labels are of its declared ``dtype``,
    ``str`` unless declared, and so is every column over it. Two types are
    converted: a ``str`` dimension's labels are stored as ``String`` whatever
    encoding they arrived in, and a datetime is stored in microseconds, a date
    under ``datetime`` as the microsecond its day starts on. A table with no
    rows reads each column over a dimension in that dimension's label type.

    Every read holds one table whole, so it runs on polars' in-memory engine.
    Each table is shaped here: its columns, their types, no null.
    Whether its labels are its dimensions' and its coordinates each have one
    row is [`encoded`][specsolve._encoding.encoded]'s to ask, and whether the
    data holds the spec's ``assumptions:`` is
    [`attach`][specsolve._engine.attaching.attach]'s.

    Args:
        program: The compiled spec.
        data: The caller's sources, by the name each is declared under.
        lap: Ends a lap of ``tidy`` after each step: ``read``, every path read
            at once, and ``shape``, one per dimension, mapping and parameter
            and a last one for the refusal that needs every source read. The
            parameters' lazy shaping runs before the first parameter's check,
            and is in its row.
        last: What an earlier call returned.
        kept: Parameters taken from *last* as they are: a kept parameter's
            source is neither read nor shaped, and it has no lap.

    Raises:
        DataError: A key naming nothing the spec declares; a declared
            dimension, mapping or parameter with no data; a source no reader
            accepts or short of the columns its entry needs; a dimension's
            labels of another type than its ``dtype``, or holding one twice; a
            parameter with a null or NaN value, or a column of another type
            than it declares; a mapping or a tuple with a null, or a key
            twice; a column over a dimension holding another kind of label
            than its labels; or a
            datetime label finer than a microsecond, or in another time zone
            than its dimension's labels.
    """
    earlier = last or {}
    refuse_unknown_sources(program, data)
    _refuse_unsupplied_or_misplaced_mappings(program, data)
    data = _read_paths_at_once(program, {name: source for name, source in data.items() if name not in kept})
    lap('tidy', 'read', None)
    sources: dict[str, pl.DataFrame] = {}
    labels_by_dimension: dict[str, pl.Series] = {}
    for dname, declared in program.dimensions.items():
        if dname in data and not declared.over:
            sources[dname] = _labels_table(data[dname], dname, declared.dtype)
            labels_by_dimension[dname] = sources[dname][dname]
            lap('tidy', 'shape', dname)
    for dname, declared in program.dimensions.items():
        if declared.alias is not None and declared.alias in labels_by_dimension:
            labels_by_dimension[dname] = labels_of(program, sources, dname)
    for dname, declared in program.dimensions.items():
        if dname in data and declared.over:
            columns = tuple((m, m) for m in declared.over)
            sources[dname] = _read_rows(
                data[dname], f"dimension '{dname}'", columns, declared.over, labels_by_dimension
            )
            if set(declared.over) <= labels_by_dimension.keys():
                labels_by_dimension[dname] = labels_of(program, sources, dname)
            lap('tidy', 'shape', dname)
    for subject, source, mapping in mapping_sources(program):
        columns = mapping_columns(program, subject, mapping)
        key = subject_key(program, subject)
        sources[source] = _read_rows(data[source], f"mapping '{source}'", columns, key, labels_by_dimension)
        lap('tidy', 'shape', source)

    shaped: dict[str, pl.LazyFrame] = {}
    for pname, pdef in program.parameters.items():
        if pname in kept:
            continue
        if pname not in data:
            raise DataError(_no_parameter_source_message(pname))
        shaped[pname] = parameter_table(pname, pdef, data[pname], labels_by_dimension)
    for pname, pdef in program.parameters.items():
        if pname in kept:
            sources[pname] = earlier[pname]
            continue
        sources[pname] = checked_parameter(pname, pdef, shaped[pname], labels_by_dimension)
        lap('tidy', 'shape', pname)

    for dname, declared in program.dimensions.items():
        if dname not in sources and declared.alias is None:
            raise DataError(_no_labels_source_message(dname))
    lap('tidy', 'shape', None)

    return sources


def _read_paths_at_once(program: Program, data: Mapping[str, Source]) -> dict[str, Source]:
    """*data* with every parquet path read into memory, the files in one concurrent pass.

    Reading a file costs a fixed time however few rows it holds, and files read
    one after the other add those times up. Each file is read for the columns
    its entry reads. A file short of one stays a path, so the reader that
    names the missing column refuses it.
    """
    wanted = (
        {name: list(subject_key(program, name)) for name in program.dimensions}
        | {
            source: [c for c, _ in mapping_columns(program, subject, m)]
            for subject, source, m in mapping_sources(program)
        }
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


def _unknown_source_keys_message(keys: Iterable[str], known: Iterable[str]) -> str:
    """A source key naming nothing the file declares."""
    unknown = sorted(keys)
    lead = f'source key {unknown[0]!r} names' if len(unknown) == 1 else f'source keys {unknown} name'
    return (
        f'{lead} neither a parameter, a dimension nor a mapping this spec declares. '
        f'{did_you_mean(unknown[0], known, label="Declared")} Pass only what the '
        f'spec takes — a table carrying more than that is filtered here, not attached.'
    )


def _no_parameter_source_message(name: str) -> str:
    """A declared parameter with no source."""
    return f"no data provided for parameter '{name}'"


def _no_labels_source_message(dim: str) -> str:
    """A dimension with no labels."""
    return (
        f"dimension '{dim}' has no labels: pass them under key '{dim}' — a table "
        f'carrying that column, a parquet path, or a bare sequence of them. Its labels are what '
        f'say which coordinates exist, and without them a mistyped label is indistinguishable from '
        f'a new one.'
    )


# ---------------------------------------------------------------------------
# dimensions and mappings
# ---------------------------------------------------------------------------


def _labels_table(source: Source, dim: str, dtype: str) -> pl.DataFrame:
    """One dimension as ``(dim)``: its labels in the order they arrived, a label's row its position.

    Raises:
        DataError: A table with no column named after the dimension, labels
            no table can be made of, a null label, labels of another type than
            the dimension declares, or a label given twice.
    """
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


def dimension_labels(program: Program, data: Mapping[str, Source], dim: str) -> pl.Series:
    """*dim*'s labels as [`tidy_sources`][] reads them out of *data*, in label order.

    Raises:
        DataError: No labels for *dim*, or labels [`tidy_sources`][] refuses.
    """
    if dim not in data:
        raise DataError(_no_labels_source_message(dim))
    _refuse_a_mapping_on_the_labels(program, dim, data[dim])
    return _labels_table(data[dim], dim, program.dimensions[dim].dtype)[dim]


def _refuse_null_labels(dim: str, labels: pl.Series) -> None:
    """Refuse labels holding a null: a coordinate is a label, and a null names none."""
    if not (nulls := labels.null_count()):
        return
    raise DataError(
        f"the labels of dimension '{dim}' hold a null ({nulls} row(s)). A coordinate is a label, and a "
        'null names none. Drop it: polars .drop_nulls(), pandas .dropna().'
    )


def _refuse_repeated_labels(dim: str, labels: pl.Series, *, given_as_table: bool) -> None:
    """Refuse labels that hold one twice: a label's position is the row it is on."""
    twice = labels.filter(labels.is_duplicated()).unique(maintain_order=True).to_list()
    if not twice:
        return
    shown = ', '.join(repr(label) for label in twice[:5]) + (' …' if len(twice) > 5 else '')
    rewrite = (
        f'Pass the label column alone, each label once: table.select({dim!r}).unique(maintain_order=True)'
        if given_as_table
        else 'Pass each label once: list(dict.fromkeys(labels))'
    )
    raise DataError(
        f"the labels of dimension '{dim}' hold {len(twice)} label(s) more than once: {shown}. A dimension's "
        f"labels list each label once, and a label's row is the position `shift` counts. {rewrite} keeps the first "
        f'occurrence of each.'
    )


#: The declared dimension dtypes as the column an empty labels table becomes.
_DECLARED: dict[str, pl.DataType] = {
    'int': pl.Int64(),
    'float': pl.Float64(),
    'str': pl.String(),
    'datetime': pl.Datetime('us'),
}


#: Whether a label column's type is one the declared dimension dtype holds: any width of integer or float,
#: any encoding of string, any unit or time zone of datetime. A date under ``datetime`` arrives here as a
#: datetime already, [`in_microseconds`][] having read it as the microsecond its day starts on.
_HOLDS: dict[str, Callable[[pl.DataType], bool]] = {
    'int': lambda t: t.is_integer(),
    'float': lambda t: t.is_float(),
    'str': lambda t: t == pl.String or isinstance(t, (pl.Categorical, pl.Enum)),
    'datetime': lambda t: isinstance(t, pl.Datetime),
}


def _dtype_holding(column: pl.DataType) -> str | None:
    """The declared dimension dtype whose labels are of type *column*, if one is ([`_HOLDS`][])."""
    return next((name for name, holds in _HOLDS.items() if holds(column)), None)


def _of_declared_dtype(dim: str, labels: pl.DataFrame, dtype: str) -> pl.DataFrame:
    """*labels* if their type is one *dtype* holds; an empty table, holding no label to misread, takes it.

    Strings come back as plain ``String``: a ``Categorical`` or an ``Enum``
    holds them in a dictionary of the caller's, which neither joins nor
    compares with another encoding, and a dimension is encoded in its own.

    Raises:
        DataError: Labels of another type than the one declared.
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


def _labels_from_sequence(dim: str, values: Source, dtype: str) -> pl.LazyFrame:
    """A one-column labels table from a plain sequence of labels.

    An empty table takes the dimension's declared dtype: polars infers
    ``Null`` from no labels, and a ``Null`` key joins against nothing.
    """
    if not isinstance(values, Iterable):
        raise DataError(_not_labels(dim, values))
    try:
        labels = list(values)
        if not labels:
            return pl.LazyFrame(schema={dim: _DECLARED[dtype]})
        return pl.LazyFrame({dim: labels})
    except (TypeError, pl.exceptions.PolarsError) as exc:
        raise DataError(_not_labels(dim, values)) from exc


def _not_labels(dim: str, values: object) -> str:
    """One wording for a labels key nothing can read labels out of."""
    return (
        f"dimension '{dim}': cannot read labels out of "
        f'{type(values).__name__} — pass a sequence of labels, a table '
        f'polars can read with a {dim!r} column, or a parquet path'
    )


def _refuse_unsupplied_or_misplaced_mappings(program: Program, data: Mapping[str, Source]) -> None:
    """Refuse a mapping nothing supplies, a source for an alias, and a mapping carried beside its subject's labels."""
    for subject, source, mapping in mapping_sources(program):
        if source not in data:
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


def _refuse_a_mapping_on_the_labels(program: Program, dim: str, source: Source) -> None:
    """Refuse the labels *source* of *dim* where it carries a column named for a mapping of *dim*."""
    carried = _column_names(source, dim)
    for mapping in program.mappings_of(dim):
        if mapping in carried:
            raise DataError(
                f"the labels table of dimension '{dim}' carries a '{mapping}' column, and '{mapping}' is a "
                f"mapping of '{dim}'. A mapping is supplied under its own key, not beside the labels of its "
                f"subject: pass sources['{dim}.{mapping}'], a table of '{dim}' and '{mapping}'."
            )


def in_microseconds(table: pl.DataFrame, owner: str, midnight: Collection[str] = ()) -> pl.DataFrame:
    """*table* with its datetime columns in microseconds, so a join or a membership test never meets two units.

    Args:
        table: The table whose datetime columns are cast.
        owner: What carried *table*, as a refusal names it.
        midnight: The columns whose dates are labels of a datetime dimension.
            A date there becomes the microsecond its day starts on, the same
            instant.

    Raises:
        DataError: A label with a part below one microsecond, which the cast would drop.
    """
    for column, dtype in table.schema.items():
        if isinstance(dtype, pl.Datetime) and dtype.time_unit == 'ns':
            finer = table[column].filter(table[column].to_physical() % 1000 != 0)
            if finer.len():
                raise DataError(
                    f"{owner} holds '{column}' label(s) finer than a microsecond, such as {finer.cast(pl.String)[0]}. "
                    f"Round them before attaching: polars .dt.round('1us'), pandas .dt.round('us')."
                )
    if not any(_needs_microseconds(column, dtype, midnight) for column, dtype in table.schema.items()):
        return table
    return table.with_columns(
        cs.datetime().dt.cast_time_unit('us'), (cs.by_name(midnight) & cs.date()).cast(pl.Datetime('us'))
    )


def _needs_microseconds(column: str, dtype: pl.DataType, midnight: Collection[str]) -> bool:
    """Whether [`in_microseconds`][] casts *column*: a datetime in another unit, or a date among *midnight*.

    A table with no such column is returned as it came, with no query run.
    """
    return (isinstance(dtype, pl.Datetime) and dtype.time_unit != 'us') or (column in midnight and dtype == pl.Date)


def _over_datetimes(columns: Iterable[tuple[str, str]], labels_by_dimension: Mapping[str, pl.Series]) -> list[str]:
    """The columns of *columns*, ``(column, dimension)`` pairs, whose dimension's labels are datetimes.

    The labels are read first and follow their entry, so a column follows
    the labels rather than the entry: a date beside labels that are dates
    stays a date.
    """
    return [
        c
        for c, dim in columns
        if dim in labels_by_dimension and isinstance(labels_by_dimension[dim].dtype, pl.Datetime)
    ]


def _typed_as_labels(
    owner: str, table: pl.DataFrame, columns: Iterable[tuple[str, str]], labels_by_dimension: Mapping[str, pl.Series]
) -> pl.DataFrame:
    """*table* with each label column, ``(column, dimension)`` in *columns*, of a type its dimension's labels compare with.

    A column is shaped to the dtype its labels are declared ([`_HOLDS`][]), so
    every later check and join meets one type on both sides. An empty column
    holds no label to misread, and takes the labels' type. A dimension whose
    labels are not read yet is checked when they are.

    Raises:
        DataError: A column of a type its dimension's dtype does not hold, or
            datetimes in another time zone than the labels.
    """
    casts = []
    for column, dim in columns:
        if dim not in labels_by_dimension:
            continue
        given, listed = table.schema[column], labels_by_dimension[dim].dtype
        if table.height == 0 or given == pl.Null:
            if given != listed:
                casts.append(pl.col(column).cast(listed))
            continue
        if _dtype_holding(given) != _dtype_holding(listed):
            raise DataError(
                f"{owner} holds '{column}' as {given}, and the labels of dimension '{dim}' are {listed}. "
                f'A label compares only with labels of its own type, so a row of another would match '
                f'none of them. Convert the column to theirs before attaching it.'
            )
        _refuse_another_clock(owner, column, dim, given, listed)
    return table.with_columns(casts) if casts else table


def _refuse_another_clock(owner: str, column: str, dim: str, given: pl.DataType, listed: pl.DataType) -> None:
    """Refuse a datetime column in another time zone than its dimension's labels: the two compare on one clock only."""
    if isinstance(given, pl.Datetime) and isinstance(listed, pl.Datetime) and given.time_zone != listed.time_zone:
        raise DataError(
            f"{owner} holds '{column}' in {given.time_zone or 'no time zone'}, and the labels of dimension "
            f"'{dim}' are in {listed.time_zone or 'no time zone'}. Put it on theirs first: polars "
            f'.dt.convert_time_zone, or .dt.replace_time_zone for a column without one.'
        )


def _column_names(source: Source, dim: str) -> frozenset[str]:
    """What a supplied labels table carries, or nothing where it is a bare label sequence."""
    table = as_table(source, (dim,))
    return frozenset(table.collect_schema().names()) if table is not None else frozenset()


def _read_rows(
    source: Source,
    owner: str,
    columns: tuple[tuple[str, str], ...],
    key: tuple[str, ...],
    labels_by_dimension: Mapping[str, pl.Series],
) -> pl.DataFrame:
    """The tuples of a dimension with members, or a mapping, as the table both lanes read: one column per label column.

    *columns* are ``(column, dimension)``, and *key* the columns a row is
    identified by. A column is read in its dimension's label type, from
    *labels_by_dimension*.

    Raises:
        DataError: A source no reader accepts, a table short of a column, one
            carrying a null, or one holding a key twice.
    """
    names = [c for c, _ in columns]
    table = as_table(source, tuple(names))
    if table is None:
        raise DataError(
            f'{owner}: cannot adapt {type(source).__name__} to a table — pass any table polars can read with '
            f'columns {names} (polars, pyarrow, pandas), or a parquet path.'
        )
    available = table.collect_schema().names()
    if any(c not in available for c in names):
        raise DataError(f'{owner} must carry the columns {names} (has {list(available)}).')
    rows = in_microseconds(table.select(*names).pipe(collected), owner, _over_datetimes(columns, labels_by_dimension))
    rows = _typed_as_labels(owner, rows, columns, labels_by_dimension)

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


# ---------------------------------------------------------------------------
# parameters
# ---------------------------------------------------------------------------


def parameter_table(
    name: str, p: Parameter, obj: Source, labels: Mapping[str, pl.Series], kind: str = 'parameter'
) -> pl.LazyFrame:
    """The caller's object for one parameter as a lazy table, whatever shape it took.

    Raises:
        DataError: A shape neither a table reader nor [`_spread`][] accepts.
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
    return table if table is not None else _spread(name, obj, p.dims, labels, kind)


def least_value(program: Program, sources: Mapping[str, Source], name: str) -> int:
    """The least value parameter *name*'s source holds, read without any labels; ``0`` where it holds no rows.

    Raises:
        DataError: No source for *name*, or a shape no reader accepts.
    """
    if name not in sources:
        raise DataError(_no_parameter_source_message(name))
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


def _spread(
    name: str, obj: Source, dims: Sequence[str], labels: Mapping[str, pl.Series], kind: str = 'parameter'
) -> pl.LazyFrame:
    """A parameter written as plain Python, spread over the dimensions it declares.

    A ``{label: value}`` map, a sequence in the dimension's own label order,
    or one number standing for every coordinate. One number keeps its Python
    type, so an int attaches to an ``int`` entry and a bool stays
    boolean: a condition's truthiness is read off the column type.

    Raises:
        DataError: A shape that does not fit the declared dimensions, a sequence of
            the wrong length, or a dimension whose labels nothing supplies.
    """
    if isinstance(obj, Mapping):
        if len(dims) != 1:
            raise DataError(_wrong_rank(name, 'a dict maps one label to one value', dims, kind))
        return pl.LazyFrame(
            {dims[0]: _keys(name, list(obj), labels.get(dims[0]), kind), PublicColumn.VALUE: list(obj.values())}
        )

    if isinstance(obj, bool):
        return _broadcast(name, pl.lit(obj, dtype=pl.Boolean), dims, labels, kind)
    if isinstance(obj, int):
        return _broadcast(name, pl.lit(obj, dtype=pl.Int64), dims, labels, kind)
    if isinstance(obj, float):
        return _broadcast(name, pl.lit(obj, dtype=pl.Float64), dims, labels, kind)

    if isinstance(obj, Collection) and not isinstance(obj, (str, bytes)):
        if len(dims) != 1:
            raise DataError(_wrong_rank(name, 'a sequence runs along one dimension', dims, kind))
        listed = _labels(name, dims[0], labels, kind)
        values = list(obj)
        if len(values) != len(listed):
            raise DataError(
                f"{kind} '{name}': {len(values)} values against {len(listed)} "
                f"'{dims[0]}' labels. A sequence is positional, so it must have "
                f'one value per label, in label order.'
            )
        return pl.LazyFrame({dims[0]: listed, PublicColumn.VALUE: values})

    raise DataError(
        f"{kind} '{name}': cannot adapt {type(obj).__name__} to a tidy "
        f'table — pass any table polars can read with columns '
        f'{[*dims, PublicColumn.VALUE]} (polars, pyarrow, pandas), a parquet path, or the '
        f'plain-Python shapes: a dict, a sequence, or one number.'
    )


def _wrong_rank(name: str, said: str, dims: Sequence[str], kind: str) -> str:
    """One wording for a plain-Python shape against the dimensions it cannot cover."""
    return f"{kind} '{name}': {said}, and '{name}' is over {dims}. Pass a table with columns {[*dims, PublicColumn.VALUE]} instead."


def _broadcast(
    name: str, value: pl.Expr, dims: Sequence[str], labels: Mapping[str, pl.Series], kind: str
) -> pl.LazyFrame:
    """One number over every coordinate of *dims*."""
    table = pl.LazyFrame({InternalColumn.UNIT: [0]})
    for dim in dims:
        table = table.join(pl.LazyFrame({dim: _labels(name, dim, labels, kind)}), how='cross')
    return table.drop(InternalColumn.UNIT).with_columns(value.alias(PublicColumn.VALUE))


def _labels(name: str, dim: str, labels: Mapping[str, pl.Series], kind: str) -> list[Label]:
    """*dim*'s labels, in label order, for a shape that has none of its own.

    Raises:
        DataError: Nothing supplies the labels.
    """
    listed = labels.get(dim)
    if listed is None:
        raise DataError(
            f"{kind} '{name}' is written positionally over '{dim}', so it says what the "
            f'values are but not what they are labelled — and nothing else supplies the labels '
            f"of '{dim}'. Pass '{dim}': [...] in sources, or pass '{name}' as a table "
            f"carrying its own '{dim}' column."
        )
    return listed.to_list()


def _keys(name: str, keys: Sequence[object], listed: pl.Series | None, kind: str) -> list[object]:
    """The keys of a ``{label: value}`` map, a tuple turned into the struct of a dimension with members.

    A tuple names the members in the order of the struct's fields, the order
    [`tidy_to_pandas`][specsolve._answer.result.tidy_to_pandas] gives them back in.

    Raises:
        DataError: A key of a dimension with members that is no tuple of one label per member.
    """
    if listed is None or not isinstance(listed.dtype, pl.Struct):
        return list(keys)
    fields = [field.name for field in listed.dtype.fields]
    structs: list[object] = []
    for key in keys:
        if not isinstance(key, tuple) or len(key) != len(fields):
            raise DataError(
                f"{kind} '{name}' has the key {key!r}, and a label of '{listed.name}' is one label of each of "
                f'its members {fields}. Key it by a tuple of them, in that order.'
            )
        structs.append(dict(zip(fields, key, strict=True)))
    return structs


def checked_parameter(
    name: str,
    p: Parameter,
    table: pl.LazyFrame,
    labels_by_dimension: Mapping[str, pl.Series],
    kind: str = 'parameter',
) -> pl.DataFrame:
    """*table* shaped to what its entry claims, collected once.

    *labels_by_dimension* holds the labels of each dimension read so far,
    read once for every table checked against them.

    The collect is the one model-sized materialisation on the way in.

    Raises:
        DataError: The table lacks a declared dimension or ``value``, carries
            a null, NaN or infinite value, types a column differently from the entry or
            from its dimension's labels, or holds more than one row over no
            dimension.
    """
    wanted = [*p.dims, PublicColumn.VALUE]
    available = table.collect_schema().names()
    if missing := set(wanted) - set(available):
        raise DataError(
            f"source for {kind} '{name}' is missing columns {sorted(missing)} "
            f'(need dimensions {list(p.dims)} plus {PublicColumn.VALUE!r}; has {available}). Rename them to '
            f'the declared dimensions, or drop the index names to attach positionally.'
            + _struct_hint(sorted(missing), labels_by_dimension)
        )
    owner = f"{kind} '{name}'"
    checked = _members_typed(owner, table.select(wanted).pipe(collected), p.dims, labels_by_dimension)
    checked = in_microseconds(checked, owner, _over_datetimes(((d, d) for d in p.dims), labels_by_dimension))
    checked = _typed_as_labels(owner, checked, ((d, d) for d in p.dims), labels_by_dimension)
    _refuse_rows_over_no_dimension(name, p, checked, kind)
    _refuse_absent_values(name, p, checked, kind)
    _refuse_infinite_values(name, p, checked, kind)
    _refuse_another_value_dtype(name, p, checked, kind)
    return checked


def _struct_hint(missing: Sequence[str], labels_by_dimension: Mapping[str, pl.Series]) -> str:
    """The rewrite that packs a missing column over a dimension with members out of its member columns."""
    for dim in missing:
        listed = labels_by_dimension.get(dim)
        if listed is not None and isinstance(listed.dtype, pl.Struct):
            members = ', '.join(repr(field.name) for field in listed.dtype.fields)
            return f" A label of '{dim}' is a struct of its members: pl.struct({members}).alias('{dim}') packs them."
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
            members, or a field [`_typed_as_labels`][] refuses.
    """
    for dim in dims:
        listed = labels_by_dimension.get(dim)
        if listed is None or not isinstance(listed.dtype, pl.Struct):
            continue
        given = table.schema[dim]
        if table.height == 0 or given == pl.Null:
            table = table.with_columns(pl.col(dim).cast(listed.dtype))
            continue
        members = [field.name for field in listed.dtype.fields]
        if not isinstance(given, pl.Struct) or sorted(field.name for field in given.fields) != sorted(members):
            raise DataError(
                f"{owner} holds '{dim}' as {given}, and a label of '{dim}' is a struct of its members {members}. "
                f"Pack them into one column: pl.struct({', '.join(map(repr, members))}).alias('{dim}')."
            )
        within = f"{owner}, in '{dim}',"
        pairs = [(m, m) for m in members]
        fields = in_microseconds(
            table.select(pl.col(dim).struct.unnest()), within, _over_datetimes(pairs, labels_by_dimension)
        )
        fields = _typed_as_labels(within, fields, pairs, labels_by_dimension)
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
    """Every row carries a value: a null or a NaN is refused rather than read."""
    values = table.get_column(PublicColumn.VALUE)
    gaps = values.null_count() + (int(values.is_nan().sum()) if values.dtype.is_float() else 0)
    if not gaps:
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


#: The column each declared dtype *is*, in polars types.
_COLUMNS: Mapping[str, tuple[type[pl.DataType], ...]] = {
    'float': (pl.Float32, pl.Float64),
    'int': (pl.Int8, pl.Int16, pl.Int32, pl.Int64, pl.UInt8, pl.UInt16, pl.UInt32, pl.UInt64),
    'bool': (pl.Boolean,),
    'str': (pl.String, pl.Categorical, pl.Enum),
}

#: What each declared dtype accepts. ``int`` serving ``float`` is the one
#: widening.
ACCEPTED_VALUE_TYPES: Mapping[str, tuple[type[pl.DataType], ...]] = {
    **_COLUMNS,
    'float': _COLUMNS['float'] + _COLUMNS['int'],
}


def declared_dtype_of(column: pl.DataType) -> str | None:
    """The declared dtype a polars column is, or ``None`` for a column no declaration names."""
    return next((name for name, types in _COLUMNS.items() if column in types), None)


def _refuse_another_value_dtype(name: str, p: Parameter, table: pl.DataFrame, kind: str) -> None:
    """The attached column is the type the entry claims.

    Asked after the gaps, so a column of nothing but nulls — which polars
    types ``Null`` — is told it has no values rather than the wrong kind.
    """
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
