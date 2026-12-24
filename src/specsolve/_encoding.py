"""The tidy tables encoded against their dimensions, and checked for what the labels' positions show.

[`tidy_sources`][specsolve._sources.tidy_sources] has read every source and
shaped each. [`encoded`][] turns each label into its dimension's own type, once,
and asks of the result what is cheap to ask there: that every label is one its
dimension has, that no coordinate has two rows, and that no coordinate lacks one
where the spec refuses that. [`read_start`][] reads a start's values the same way.
"""

from __future__ import annotations

import math
from types import MappingProxyType
from typing import TYPE_CHECKING

import polars as pl
from mathspec.program import MissingBy, Parameter, Program

from specsolve._answer import ENTRIES
from specsolve._attached import AttachedSources, Dimension, Positions, label_product
from specsolve._clock import untimed
from specsolve._collect import collected, in_memory
from specsolve._inputs import mapping_source
from specsolve._messages import coordinate_text, coordinates_text, missing_row_message
from specsolve._names import InternalColumn, PublicColumn
from specsolve._sinks.solver import BASIS_STATUSES
from specsolve._sources import (
    as_parameter_source,
    checked_parameter,
    in_own_memory,
    labels_of,
    mapping_columns,
    member_columns,
    parameter_table,
    subject_key,
)
from specsolve.errors import DataError, SpecsolveError

if TYPE_CHECKING:
    from collections.abc import Collection, Mapping, Sequence

    from specsolve._clock import Lap
    from specsolve._inputs import Source


@in_memory()
def encoded(
    program: Program,
    tidy: Mapping[str, pl.DataFrame],
    lap: Lap = untimed,
    last: AttachedSources | None = None,
    kept: Collection[str] = (),
    was: Mapping[str, pl.DataFrame] = MappingProxyType({}),
) -> AttachedSources:
    """The tidy tables of *program* in its dimensions' own types, refused where they do not fit what it declares.

    A parameter in *kept* is taken from *last* as it left it, filled, and is
    neither encoded nor checked again; its dimensions must hold the labels
    they had in *last*. A dimension with the labels it had in *was*, the tidy
    tables behind *last*, is taken from *last*, and a parameter that lists the
    coordinates it had there takes them from there, checked. Every table it
    collects is whole in memory already, so it runs on polars' in-memory engine.
    """
    dimensions = {
        d: last.dimensions[d]
        if last is not None and ((declared.alias or d) in kept or _same_labels(program, tidy, was, d))
        else Dimension.of(d, labels_of(program, tidy, d))
        for d, declared in program.dimensions.items()
    }
    tables: dict[str, pl.LazyFrame] = {}
    for name in program.dimension_tables:
        subject = program.dimensions[name].alias or name
        if last is not None and {subject, *(mapping_source(subject, m) for m in program.mappings_of(subject))} <= {
            *kept
        }:
            tables[name] = last.tables[name]
            continue
        tables[name] = in_own_memory(_table(program, name, tidy, dimensions)).lazy()
        lap('attach', 'encode', name)
        lap('attach', 'content', name)
    parameters: dict[str, pl.LazyFrame] = {}
    rows_of: dict[str, int] = {}
    given: dict[str, pl.LazyFrame] = {}
    in_place = set[str]()
    for name, p in program.parameters.items():
        if last is not None and name in kept:
            parameters[name], rows_of[name] = last.parameters[name], last.parameter_rows[name]
            if name in last.given:
                given[name] = last.given[name]
            continue
        filled_by = p.missing.by if isinstance(p.missing, MissingBy) else None
        if (
            last is not None
            and (filled_by is None or tables[filled_by] is last.tables[filled_by])
            and _lists_the_same(p, tidy[name], was[name], dimensions, last)
        ):
            in_place.add(name)
        if last is not None and name in in_place and name not in last.given:
            table = _at_values(last, name, tidy[name])
            lap('attach', 'encode', name)
        else:
            table = _encoded_parameter(name, p, tidy[name], dimensions, lap)
        parameters[name], rows_of[name] = table.lazy(), table.height
    return AttachedSources(
        parameters=parameters,
        dimensions=dimensions,
        tables=tables,
        parameter_rows=rows_of,
        program=program,
        given=given,
        in_place=frozenset(in_place),
    )


def _at_values(last: AttachedSources, name: str, tidy: pl.DataFrame) -> pl.DataFrame:
    """Parameter *name* as *last* has it, at the values in *tidy*, which lists the same coordinates in the same order."""
    table = last.parameters[name].pipe(collected)
    values = tidy.get_column(PublicColumn.VALUE).cast(table.schema[PublicColumn.VALUE])
    return table.clone().replace_column(table.width - 1, values)


def _same_labels(program: Program, tidy: Mapping[str, pl.DataFrame], was: Mapping[str, pl.DataFrame], dim: str) -> bool:
    """Whether *dim* has the labels in *tidy* that it has in *was*, in the same order and type."""
    now, before = labels_of(program, tidy, dim), labels_of(program, was, dim)
    return now.dtype == before.dtype and now.equals(before)


def _lists_the_same(
    p: Parameter, tidy: pl.DataFrame, was: pl.DataFrame, dimensions: Mapping[str, Dimension], last: AttachedSources
) -> bool:
    """Whether *tidy*, a table for *p*, lists the coordinates *was* does in the same order, over dimensions as they are in *last*."""
    return (
        all(dimensions[d] is last.dimensions[d] for d in p.dims)
        and tidy.schema == was.schema
        and all(tidy.get_column(d).equals(was.get_column(d)) for d in p.dims)
        and tidy.height == was.height
    )


def _encoded_parameter(
    name: str, p: Parameter, tidy: pl.DataFrame, dimensions: Mapping[str, Dimension], lap: Lap
) -> pl.DataFrame:
    """One parameter's tidy table in its dimensions' types, a ``float``'s values as ``Float64``, refused where it does not fit."""
    table = _in_dimension_types(tidy, [(d, d) for d in p.dims], dimensions)
    table = table.with_columns(pl.col(PublicColumn.VALUE).cast(pl.Float64)) if p.dtype == 'float' else table
    lap('attach', 'encode', name)
    _refuse_unknown_or_repeated_coordinates(name, 'parameter', p.dims, tidy, table, dimensions)
    if p.missing == 'refused':
        _refuse_a_missing_row('parameter', name, table, {d: dimensions[d] for d in p.dims})
    lap('attach', 'content', name)
    return table


def start_parameter(program: Program, reader: str, name: str) -> tuple[Parameter, str]:
    """The parameter a ``start=`` table of *name* under *reader* is read as, and what a refusal calls it."""
    per = ENTRIES[reader]
    declared = program.constraints if per == 'constraint' else program.variables
    values = Parameter(dims=declared[name].dims, dtype='float' if reader == 'primal' else 'str')
    return values, f'start= under {reader!r} for {per}'


def read_start(
    start: Mapping[str, Mapping[str, Source]],
    program: Program,
    tidy: Mapping[str, pl.DataFrame],
    dimensions: Mapping[str, Dimension],
) -> dict[str, dict[str, pl.LazyFrame]]:
    """A ``start=``'s tables, each read and checked as a parameter's source is, over its entry's dimensions.

    The tables come back in the caller's types, not the dimensions'.
    """
    read: dict[str, dict[str, pl.LazyFrame]] = {}
    labels = {d: labels_of(program, tidy, d) for d in program.dimensions}
    for reader, tables in start.items():
        read[reader] = {}
        for name, obj in tables.items():
            values, kind = start_parameter(program, reader, name)
            shaped = parameter_table(
                name, values, as_parameter_source(program, name, values.dims, obj, kind), labels, kind
            )
            table = checked_parameter(name, values, shaped, labels, kind)
            encoded = _in_dimension_types(table, [(d, d) for d in values.dims], dimensions)
            _refuse_unknown_or_repeated_coordinates(name, kind, values.dims, table, encoded, dimensions)
            if reader != 'primal':
                refuse_unknown_statuses(kind, name, table)
            read[reader][name] = table.lazy()
    return read


def refuse_unknown_statuses(kind: str, name: str, table: pl.DataFrame | pl.LazyFrame) -> None:
    """Refuse a basis status outside [`BASIS_STATUSES`][]."""
    statuses = (
        table.lazy().select(pl.col(PublicColumn.VALUE).cast(pl.String).unique()).pipe(collected)[PublicColumn.VALUE]
    )
    if unknown := sorted(set(statuses.drop_nulls()) - set(BASIS_STATUSES.categories)):
        raise SpecsolveError(
            f"{kind} '{name}' gives the basis status {', '.join(map(repr, unknown))}, and a status is one of "
            f'{", ".join(map(repr, BASIS_STATUSES.categories))}.'
        )


def _in_dimension_types(
    table: pl.DataFrame, columns: Sequence[tuple[str, str]], dimensions: Mapping[str, Dimension]
) -> pl.DataFrame:
    """*table* with each of *columns*, ``(column, dimension)``, cast to its dimension's type; null where a label is none of its."""
    for column, dim in columns:
        table = dimensions[dim].with_positions(table, column)
    casts = [cast for column, dim in columns if (cast := dimensions[dim].encoded(column)) is not None]
    return table.with_columns(casts) if casts else table


def _table(
    program: Program, name: str, tidy: Mapping[str, pl.DataFrame], dimensions: Mapping[str, Dimension]
) -> pl.DataFrame:
    """The table of dimension *name*, one row per label and one column per column of it, in the dimensions' types.

    A mapping that gives a label no label holds a null in that row, which a
    read of the column drops. An alias reads the mappings of its dimension
    from their sources, and its column in that dimension's table is each label
    sent to itself.

    Raises:
        DataError: A label its column's dimension lacks, a mapping row for a
            tuple the dimension does not list, or a label left out where
            ``missing: refused`` forbids it.
    """
    declared = program.dimensions[name]
    subject = declared.alias or name
    mappings = program.mappings_of(subject)
    labels = labels_of(program, tidy, name)
    own = tuple(
        (column, dim)
        for column, dim in program.dimension_tables[name].columns
        if column not in {*declared.over, *mappings}
    )
    rows = _in_dimension_types(pl.DataFrame({column: labels for column, _ in own}), own, dimensions)
    if declared.over:
        tuples = _checked_rows(f"dimension '{name}'", member_columns(program, name), tidy[name], dimensions)
        rows = pl.concat([rows, tuples], how='horizontal')
        if declared.missing == 'refused':
            _refuse_a_missing_row('dimension', name, tuples, {m: dimensions[m] for m in declared.over})
    key = list(subject_key(program, subject))
    for mapping in mappings:
        source = mapping_source(subject, mapping)
        columns = mapping_columns(program, subject, mapping)
        mapped = _checked_rows(f"mapping '{source}'", columns, tidy[source], dimensions)
        if declared.over and (stray := mapped.join(rows.select(key), on=key, how='anti')).height:
            shown = coordinates_text(key, stray.select(key).head(5).cast(pl.String).rows())
            raise DataError(
                f"mapping '{source}' has {stray.height} row(s) for a tuple '{name}' does not list: {shown}. A "
                f'mapping gives a label to the tuples of its subject, so list the tuple under {name!r} or drop the row.'
            )
        rows = rows.join(mapped, on=key, how='left', maintain_order='left')
        if (
            mapping not in program.dimension_tables[subject].partial
            and (gaps := rows.filter(pl.col(mapping).is_null())).height
        ):
            first = gaps.select(key).cast(pl.String).row(0, named=True)
            raise DataError(missing_row_message('mapping', source, coordinate_text(first), gaps.height))
    return rows


def _checked_rows(
    owner: str, columns: tuple[tuple[str, str], ...], tidy: pl.DataFrame, dimensions: Mapping[str, Dimension]
) -> pl.DataFrame:
    """*tidy* encoded, refused where a column holds a value its dimension lacks."""
    rows = _in_dimension_types(tidy, columns, dimensions)
    _refuse_unknown_labels(owner, columns, tidy, rows, dimensions)
    return rows


def _refuse_unknown_labels(
    owner: str,
    columns: Sequence[tuple[str, str]],
    tidy: pl.DataFrame,
    rows: pl.DataFrame,
    dimensions: Mapping[str, Dimension],
) -> None:
    """Refuse a value in one of *columns*, ``(column, dimension)``, that is no label of its dimension.

    *tidy* holds the rows as they arrived, which is how the refusal shows
    them, and *rows* the same rows encoded. Offenders keep their own type — a
    python native off polars, never a numpy scalar — because the message
    reprs them.
    """
    for column, dim in columns:
        known = rows.select(dimensions[dim].holds(pl.col(column))).to_series()
        if known.all():
            continue
        unknown = tidy.filter(~known)[column].unique(maintain_order=True).to_list()
        shown = ', '.join(repr(v) for v in unknown[:5]) + (' …' if len(unknown) > 5 else '')
        tuples, labels = dimensions[dim].tuples, dimensions[dim].labels
        spelled = [str(x) for x in (labels if tuples is None else tuples).to_list()]
        raise DataError(
            f"{owner} has value(s) in '{column}' that are not '{dim}' labels: {shown}. '{dim}' has "
            f'{spelled[:8]}{" …" if len(spelled) > 8 else ""}. A value no label matches is a typo: its row joins nothing, '
            f'so the coordinate it was meant for silently reads as absent. Fix the value, or add it to the labels of '
            f"'{dim}'."
        )


def _refuse_unknown_or_repeated_coordinates(
    name: str,
    kind: str,
    dims: tuple[str, ...],
    tidy: pl.DataFrame,
    table: pl.DataFrame,
    dimensions: Mapping[str, Dimension],
) -> None:
    """Refuse a table of values that is no function of its dimensions: a label they lack, or a coordinate twice.

    *tidy* holds the rows as they arrived, as a refusal shows them, and *table*
    the same rows encoded.
    """
    if not dims or not table.height:
        return
    _refuse_unknown_labels(f"{kind} '{name}'", [(d, d) for d in dims], tidy, table, dimensions)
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


def _coordinate_positions(
    dims: tuple[str, ...], table: pl.DataFrame, dimensions: Mapping[str, Dimension]
) -> pl.Series | None:
    """Each row's coordinate position, row-major, so counting distinct ones replaces hashing every key column.

    ``None`` asks the caller to hash instead: for one key column, which hashes
    once either way, for a table under 50,000 rows, and where a position cannot
    be formed — a column of another type than its dimension's, a product past
    63 bits.
    """
    if len(dims) < 2 or table.height < 50_000:
        return None
    if any(table.schema[d] != dimensions[d].labels.dtype for d in dims):
        return None
    positions = Positions(dims, tuple(dimensions[d].size for d in dims))
    if positions.size >= 2**63:
        return None
    return table.select(positions.of(lambda d: dimensions[d].position(pl.col(d)))).to_series()


def _refuse_a_missing_row(kind: str, name: str, rows: pl.DataFrame, columns: Mapping[str, Dimension]) -> None:
    """Refuse *rows* that hold no row at some combination of *columns*' labels, naming the first.

    No coordinate has two rows by now, so only a table short of the product
    pays for the anti-join that names a gap.
    """
    if not columns:
        return
    missing = math.prod(dimension.size for dimension in columns.values()) - rows.height
    if missing <= 0:
        return
    gaps = label_product(columns).join(rows.lazy().select(*columns), on=list(columns), how='anti')
    first = gaps.head(1).pipe(collected).row(0, named=True)
    raise DataError(missing_row_message(kind, name, coordinate_text(first), missing))
