"""The tidy tables encoded against their dimensions, and checked for what the labels' positions show.

[`tidy_sources`][specsolve._sources.tidy_sources] has read every source and
shaped each. [`encoded`][] turns each label into its dimension's
own type, once, and asks of the result what is cheap to ask there: that every
label is one its dimension has, that no coordinate has two rows, and that no
coordinate lacks one where the spec refuses that. What the model makes of the
data after that is [`attach`][specsolve._engine.attaching.attach]'s.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import polars as pl
from mathspec.program import Parameter

from specsolve._attached import AttachedSources, Dimension, Positions, label_product
from specsolve._clock import untimed
from specsolve._collect import collected
from specsolve._messages import coordinate_text, coordinates_text, missing_row_message
from specsolve._names import InternalColumn, PublicColumn
from specsolve._sources import checked_parameter, mapping_columns, parameter_table, subject_key
from specsolve.errors import DataError

if TYPE_CHECKING:
    from collections.abc import Collection, Mapping, Sequence

    from mathspec.program import Program

    from specsolve._clock import Lap
    from specsolve._inputs import Source

#: The fewest rows at which a table's coordinates are counted by position rather than hashed.
POSITIONS_FROM = 50_000


def encoded(
    program: Program,
    tidy: Mapping[str, pl.DataFrame],
    lap: Lap = untimed,
    last: AttachedSources | None = None,
    kept: Collection[str] = (),
) -> AttachedSources:
    """The tidy tables of *program* in its dimensions' own types, refused where they do not fit what it declares.

    A dimension's labels become its [`Dimension`][specsolve._attached.Dimension],
    and every column over it is cast to that dimension's type. A ``float``
    parameter's value becomes a ``Float64``.

    Args:
        program: The compiled spec.
        tidy: Its sources, as [`tidy_sources`][specsolve._sources.tidy_sources] returns them.
        lap: Ends a lap of ``attach`` after each step: ``encode`` and
            ``content``, one of each per table and per parameter.
        last: What an earlier [`attach`][specsolve._engine.attaching.attach] returned.
        kept: Parameters taken from *last* as it left them, filled and with
            the coordinates the data gave: a kept parameter is neither encoded
            nor checked again, and has no lap. Every one of its dimensions is
            to hold the labels it had in *last*.

    Raises:
        DataError: A mapping, a dimension's tuples or a parameter holding a
            label its dimension lacks or one coordinate twice, or lacking a
            row where it declares ``missing: refused``.
    """
    dimensions = {d: Dimension.of(d, labels_of(program, tidy, d)) for d in program.dimensions}
    tables: dict[str, pl.DataFrame] = {}
    for name in program.dimension_tables:
        tables[name] = _table(program, name, tidy, dimensions)
        lap('attach', 'encode', name)
        lap('attach', 'content', name)
    parameters: dict[str, pl.LazyFrame] = {}
    rows: dict[str, int] = {}
    given: dict[str, pl.LazyFrame] = {}
    for name, p in program.parameters.items():
        if last is not None and name in kept:
            parameters[name], rows[name] = last.parameters[name], last.parameter_rows[name]
            if name in last.given:
                given[name] = last.given[name]
            continue
        table = _in_dimension_types(tidy[name], [(d, d) for d in p.dims], dimensions)
        table = table.with_columns(pl.col(PublicColumn.VALUE).cast(pl.Float64)) if p.dtype == 'float' else table
        lap('attach', 'encode', name)
        _refuse_unknown_or_repeated_coordinates(name, 'parameter', p.dims, tidy[name], table, dimensions)
        if p.missing == 'refused':
            _refuse_a_missing_row('parameter', name, table, {d: dimensions[d] for d in p.dims})
        lap('attach', 'content', name)
        parameters[name], rows[name] = table.lazy(), table.height
    return AttachedSources(
        parameters=parameters,
        dimensions=dimensions,
        tables={name: table.lazy() for name, table in tables.items()},
        parameter_rows=rows,
        program=program,
        given=given,
    )


def read_values(
    kind: str,
    name: str,
    dims: Sequence[str],
    obj: Source,
    tidy: Mapping[str, pl.DataFrame],
    dimensions: Mapping[str, Dimension],
    dtype: str,
) -> pl.DataFrame:
    """*obj*, ``(dims…, value)`` of *dtype* over *dims*, read and checked as a parameter's source is.

    For values that are no parameter's, such as a start's. The table comes
    back as it was read, in the caller's types.

    Args:
        kind: Whose values they are, as a refusal names them.
        name: The entry they are for.
        dims: The dimensions they are over.
        obj: The caller's object, in any shape a parameter's source takes.
        tidy: The tidy tables, for each dimension's labels as they arrived.
        dimensions: The same dimensions as a build holds them.
        dtype: The declared dtype of the values.

    Raises:
        DataError: A table a parameter over the same dimensions would be refused for.
    """
    declared = Parameter(dims=tuple(dims), dtype=dtype)  # pyrefly: ignore[bad-argument-type] — the two dtypes a start reads
    shaped = parameter_table(name, declared, obj, tidy, kind)
    table = checked_parameter(name, declared, shaped, {d: tidy[d][d] for d in dims if d in tidy}, kind)
    _refuse_unknown_or_repeated_coordinates(
        name, kind, declared.dims, table, _in_dimension_types(table, [(d, d) for d in dims], dimensions), dimensions
    )
    return table


def _in_dimension_types(
    table: pl.DataFrame, columns: Sequence[tuple[str, str]], dimensions: Mapping[str, Dimension]
) -> pl.DataFrame:
    """*table* with each of *columns*, ``(column, dimension)``, cast to its dimension's type; null where a label is none of its."""
    casts = [cast for column, dim in columns if (cast := dimensions[dim].encoded(column)) is not None]
    return table.with_columns(casts) if casts else table


def labels_of(program: Program, tidy: Mapping[str, pl.DataFrame], dim: str) -> pl.Series:
    """The labels of *dim* as they arrived: its own, its aliased dimension's, or one per tuple of its members.

    The label of a tuple is its member labels in the order of the members,
    written ``(out, u1)``.
    """
    declared = program.dimensions[dim]
    if declared.alias is not None:
        return labels_of(program, tidy, declared.alias).rename(dim)
    if not declared.over:
        return tidy[dim][dim]
    members = [pl.col(m).cast(pl.String) for m in declared.over]
    return tidy[dim].select(pl.format(f'({", ".join("{}" for _ in members)})', *members).alias(dim)).to_series()


def _table(
    program: Program, name: str, tidy: Mapping[str, pl.DataFrame], dimensions: Mapping[str, Dimension]
) -> pl.DataFrame:
    """The table of dimension *name*, one row per label and one column per column of it, in the dimensions' types.

    A mapping that gives a label no label holds a null in that row, which a
    read of the column drops.

    Raises:
        DataError: A tuple or a mapping row given twice, a label its column's
            dimension lacks, a mapping row for a tuple the dimension does not
            list, or a label left out where ``missing: refused`` forbids it.
    """
    declared = program.dimensions[name]
    labels = labels_of(program, tidy, name)
    own = ((name, name),) if declared.alias is None else ((name, name), (declared.alias, declared.alias))
    rows = _in_dimension_types(pl.DataFrame({column: labels for column, _ in own}), own, dimensions)
    if declared.over:
        members = tuple((m, m) for m in declared.over)
        tuples = _checked_rows(f"dimension '{name}'", declared.over, members, tidy[name], dimensions)
        rows = pl.concat([rows, tuples], how='horizontal')
        if declared.missing == 'refused':
            _refuse_a_missing_row('dimension', name, tuples, {m: dimensions[m] for m in declared.over})
    key = list(subject_key(program, name))
    for mapping in program.mappings_of(name):
        source = f'{name}.{mapping}'
        columns = mapping_columns(program, name, mapping)
        mapped = _checked_rows(f"mapping '{source}'", tuple(key), columns, tidy[source], dimensions)
        if declared.over and (stray := mapped.join(rows.select(key), on=key, how='anti')).height:
            shown = coordinates_text(key, stray.select(key).head(5).cast(pl.String).rows())
            raise DataError(
                f"mapping '{source}' has {stray.height} row(s) for a tuple '{name}' does not list: {shown}. A "
                f'mapping gives a label to the tuples of its subject, so list the tuple under {name!r} or drop the row.'
            )
        rows = rows.join(mapped, on=key, how='left', maintain_order='left')
        if (
            mapping not in program.dimension_tables[name].partial
            and (gaps := rows.filter(pl.col(mapping).is_null())).height
        ):
            first = gaps.select(key).cast(pl.String).row(0, named=True)
            raise DataError(missing_row_message('mapping', source, coordinate_text(first), gaps.height))
    return rows


def _checked_rows(
    owner: str,
    key: tuple[str, ...],
    columns: tuple[tuple[str, str], ...],
    tidy: pl.DataFrame,
    dimensions: Mapping[str, Dimension],
) -> pl.DataFrame:
    """*tidy* encoded, refused where it holds *key* twice or a value its column's dimension lacks.

    *tidy* holds the rows as they arrived, which is how a refusal shows them
    and how a key is told from another.
    """
    rows = _in_dimension_types(tidy, columns, dimensions)
    if tidy.select(key).is_duplicated().any():
        twice = (
            tidy.group_by(key).len(name=InternalColumn.ROW_COUNT).filter(pl.col(InternalColumn.ROW_COUNT) > 1).sort(key)
        )
        shown = coordinates_text(key, twice.select(key).head(5).rows())
        raise DataError(f'{owner} holds {twice.height} key(s) more than once: {shown}. Each takes one row at most.')
    for column, dim in columns:
        strays = tidy.filter(~rows.select(dimensions[dim].holds(pl.col(column))).to_series())
        if strays.height:
            _raise_unknown_table_labels(owner, column, dim, strays[column], dimensions[dim])
    return rows


def _raise_unknown_table_labels(owner: str, column: str, dim: str, strays: pl.Series, dimension: Dimension) -> None:
    """The refusal of a column of a dimension's tuples or a mapping holding values that are no label of its dimension.

    Offenders keep their own type — a python native off polars, never a numpy
    scalar — because the message reprs them.
    """
    unknown = list(dict.fromkeys(strays.to_list()))
    shown = ', '.join(repr(v) for v in unknown[:5]) + (' …' if len(unknown) > 5 else '')
    spelled = [str(x) for x in dimension.labels.to_list()]
    raise DataError(
        f"{owner} has value(s) in '{column}' that are not '{dim}' labels: {shown}. '{dim}' takes "
        f'its labels from the data here, and they are {spelled[:8]}{" …" if len(spelled) > 8 else ""}. A '
        f'value matching none of them would place its terms nowhere, so it is a typo on one side or a '
        f'label missing from the other.'
    )


def _refuse_unknown_or_repeated_coordinates(
    name: str,
    kind: str,
    dims: tuple[str, ...],
    tidy: pl.DataFrame,
    table: pl.DataFrame,
    dimensions: Mapping[str, Dimension],
) -> None:
    """A table of values is a function of its dimensions: one row per coordinate, every label a real one.

    *tidy* holds the rows as they arrived, which is how a refusal shows them,
    and *table* the same rows encoded. A table with no row, or over no
    dimension, has neither to check, and is not queried.
    """
    if not dims or not table.height:
        return
    for d in dims:
        dimension = dimensions[d]
        known = table.select(dimension.holds(pl.col(d))).to_series()
        if not known.all():
            _raise_unknown_labels(name, kind, d, tidy.filter(~known)[d], dimension)
    positions = _coordinate_positions(dims, table, dimensions)
    repeated = table.select(dims).is_duplicated().any() if positions is None else positions.n_unique() < table.height
    if not repeated:
        return
    duplicated = (
        tidy.group_by(dims)
        .agg(pl.len().alias(InternalColumn.ROW_COUNT))
        .filter(pl.col(InternalColumn.ROW_COUNT) > 1)
        .head(3)
    )
    shown = '; '.join(
        f'{coordinate_text({d: row[d] for d in dims})} ({row[InternalColumn.ROW_COUNT]} rows)'
        for row in duplicated.iter_rows(named=True)
    )
    raise DataError(
        f"{kind} '{name}' has more than one row for a coordinate: {shown}. "
        f'It holds one value per coordinate, so which value applies is undefined — '
        f'aggregate the source to one row per {list(dims)} before attaching it.'
    )


def _raise_unknown_labels(name: str, kind: str, dim: str, strays: pl.Series, dimension: Dimension) -> None:
    """The refusal of a table of values holding labels its dimension *dim* does not have."""
    unknown = strays.unique().to_list()
    shown = ', '.join(repr(s) for s in unknown[:5])
    more = f' (and {len(unknown) - 5} more)' if len(unknown) > 5 else ''
    raise DataError(
        f"{kind} '{name}' has label(s) in dimension '{dim}' that are not labels "
        f'of it: {shown}{more}.\n'
        f'  {dim} has: {sorted(str(k) for k in dimension.labels.to_list())[:10]}\n'
        f'A missing row means no value there, but a label the dimension does not have is a '
        f'typo: its row joins nothing, so the coordinate it was meant for silently reads '
        f'as absent. Fix the label, or add it to the labels of {dim}.'
    )


def _coordinate_positions(
    dims: tuple[str, ...], table: pl.DataFrame, dimensions: Mapping[str, Dimension]
) -> pl.Series | None:
    """Each row's coordinate position: where its coordinate sits in the product of its dimensions' labels.

    A coordinate's position is built from its labels' positions, row-major, so
    two rows share one exactly when they share a coordinate. Counting distinct
    positions replaces hashing every key column, which is the check's cost on a
    large dense table. ``None`` asks the caller to hash instead: for one key
    column, which hashes once either way, for a table under
    [`POSITIONS_FROM`][] rows, and where a position cannot be formed — a
    column of another type than its dimension's, a product past 63 bits.
    Every label is one its dimension has by the time this is asked.
    """
    if len(dims) < 2 or table.height < POSITIONS_FROM:
        return None
    if any(table.schema[d] != dimensions[d].dtype for d in dims):
        return None
    positions = Positions(dims, tuple(dimensions[d].size for d in dims))
    if positions.size >= 2**63:
        return None
    return table.select(positions.of(lambda d: dimensions[d].position(pl.col(d)))).to_series()


def _refuse_a_missing_row(kind: str, name: str, rows: pl.DataFrame, columns: Mapping[str, Dimension]) -> None:
    """Refuse *rows* that hold no row at some combination of *columns*' labels, naming the first.

    No coordinate has two rows by now, so a height short of the product is a
    gap, and only a short table pays for the anti-join that names one.
    """
    if not columns:
        return
    missing = math.prod(dimension.size for dimension in columns.values()) - rows.height
    if missing <= 0:
        return
    gaps = label_product(columns).join(rows.lazy().select(*columns), on=list(columns), how='anti')
    first = gaps.head(1).pipe(collected).row(0, named=True)
    raise DataError(missing_row_message(kind, name, coordinate_text(first), missing))
