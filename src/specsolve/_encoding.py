"""The tidy tables encoded against their dimensions, and checked for what the labels' positions show.

[`tidy_sources`][specsolve._sources.tidy_sources] has read every source and
shaped each. [`encoded`][] turns each label into its dimension's own type, once,
and asks of the result what is cheap to ask there: that every label is one its
dimension has, that no coordinate has two rows, and that no coordinate lacks one
where the spec refuses that. [`read_start`][] reads a start's values the same way.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import polars as pl
from mathspec.program import Parameter, Program

from specsolve._answer import ENTRIES
from specsolve._attached import AttachedSources, Dimension, Positions, label_product
from specsolve._clock import untimed
from specsolve._collect import collected
from specsolve._messages import coordinate_text, coordinates_text, missing_row_message
from specsolve._names import InternalColumn, PublicColumn
from specsolve._sinks.solver import BASIS_STATUSES
from specsolve._sources import checked_parameter, parameter_table
from specsolve.errors import DataError, SpecsolveError

if TYPE_CHECKING:
    from collections.abc import Collection, Mapping, Sequence

    from mathspec.program import Relation

    from specsolve._clock import Lap
    from specsolve._inputs import Source


def encoded(
    program: Program,
    tidy: Mapping[str, pl.DataFrame],
    lap: Lap = untimed,
    last: AttachedSources | None = None,
    kept: Collection[str] = (),
) -> AttachedSources:
    """The tidy tables of *program* in its dimensions' own types, refused where they do not fit what it declares.

    A parameter in *kept* is taken from *last* as it left it, filled, and is
    neither encoded nor checked again; its dimensions must hold the labels
    they had in *last*.
    """
    dimensions = {d: Dimension.of(d, tidy[d][d]) for d in program.dimensions}
    relations: dict[str, pl.LazyFrame] = {}
    for name, relation in program.relations.items():
        rows = _in_dimension_types(tidy[name], relation.columns, dimensions)
        lap('attach', 'encode', name)
        _refuse_a_relation_that_does_not_fit(name, relation, tidy[name], rows, dimensions)
        lap('attach', 'content', name)
        relations[name] = rows.lazy()
    parameters: dict[str, pl.LazyFrame] = {}
    rows_of: dict[str, int] = {}
    given: dict[str, pl.LazyFrame] = {}
    for name, p in program.parameters.items():
        if last is not None and name in kept:
            parameters[name], rows_of[name] = last.parameters[name], last.parameter_rows[name]
            if name in last.given:
                given[name] = last.given[name]
            continue
        table = _encoded_parameter(name, p, tidy[name], dimensions, lap)
        parameters[name], rows_of[name] = table.lazy(), table.height
    return AttachedSources(
        parameters=parameters,
        dimensions=dimensions,
        relations=relations,
        parameter_rows=rows_of,
        program=program,
        given=given,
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
    for reader, tables in start.items():
        per = ENTRIES[reader]
        declared = program.constraints if per == 'constraint' else program.variables
        kind = f'start= under {reader!r} for {per}'
        read[reader] = {}
        for name, obj in tables.items():
            values = Parameter(dims=declared[name].dims, dtype='float' if reader == 'primal' else 'str')
            shaped = parameter_table(name, values, obj, tidy, kind)
            table = checked_parameter(name, values, shaped, {d: tidy[d][d] for d in values.dims if d in tidy}, kind)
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
    casts = [cast for column, dim in columns if (cast := dimensions[dim].encoded(column)) is not None]
    return table.with_columns(casts) if casts else table


def _refuse_a_relation_that_does_not_fit(
    name: str, relation: Relation, tidy: pl.DataFrame, rows: pl.DataFrame, dimensions: Mapping[str, Dimension]
) -> None:
    """Refuse a relation holding a key twice, a label its column's dimension lacks, or no row where it refuses that.

    *tidy* holds the rows as they arrived, as a refusal shows them, and *rows*
    the same rows encoded.
    """
    key = list(relation.key)
    if tidy.select(key).is_duplicated().any():
        twice = (
            tidy.group_by(key).len(name=InternalColumn.ROW_COUNT).filter(pl.col(InternalColumn.ROW_COUNT) > 1).sort(key)
        )
        shown = coordinates_text(key, twice.select(key).head(5).rows())
        if relation.values:
            raise DataError(
                f"relation '{name}' maps {twice.height} key(s) more than once: {shown}. "
                f'{key} is the declared key, so each key it maps takes exactly one row.'
            )
        raise DataError(
            f"relation '{name}' relates {twice.height} tuple(s) more than once: {shown}. "
            f'A relation holds each row at most once, so drop the repeats.'
        )
    for role, dim in relation.columns:
        strays = tidy.filter(~rows.select(dimensions[dim].holds(pl.col(role))).to_series())
        if strays.height:
            _refuse_unknown_relation_labels(name, role, dim, strays[role], dimensions[dim])
    if relation.missing == 'refused':
        wanted = relation.key or relation.roles
        columns = {column: dimensions[relation.dim(column)] for column in wanted}
        _refuse_a_missing_row('relation', name, rows.select(*wanted).unique(), columns)


def _refuse_unknown_relation_labels(name: str, role: str, dim: str, strays: pl.Series, dimension: Dimension) -> None:
    """Refuse a relation column holding values that are no label of its dimension.

    Offenders are python natives, never numpy scalars, because the message
    reprs them.
    """
    unknown = list(dict.fromkeys(strays.to_list()))
    shown = ', '.join(repr(v) for v in unknown[:5]) + (' …' if len(unknown) > 5 else '')
    spelled = [str(x) for x in dimension.labels.to_list()]
    raise DataError(
        f"relation '{name}' has value(s) in '{role}' that are not '{dim}' labels: {shown}. '{dim}' takes "
        f'its labels from the data here, and they are {spelled[:8]}{" …" if len(spelled) > 8 else ""}. A '
        f'relation relates the labels that exist — a value matching none of them would place its terms '
        f'nowhere, so it is a typo on one side or a label missing from the other.'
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
    for d in dims:
        known = table.select(dimensions[d].holds(pl.col(d))).to_series()
        if not known.all():
            _refuse_unknown_labels(name, kind, d, tidy.filter(~known)[d], dimensions[d])
    if not _repeats_a_coordinate(dims, table, dimensions):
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


def _refuse_unknown_labels(name: str, kind: str, dim: str, strays: pl.Series, dimension: Dimension) -> None:
    """Refuse a table of values holding labels its dimension *dim* does not have."""
    unknown = strays.unique().to_list()
    more = f' (and {len(unknown) - 5} more)' if len(unknown) > 5 else ''
    raise DataError(
        f"{kind} '{name}' has label(s) in dimension '{dim}' that are not labels "
        f'of it: {", ".join(repr(s) for s in unknown[:5])}{more}.\n'
        f'  {dim} has: {sorted(str(k) for k in dimension.labels.to_list())[:10]}\n'
        f'A missing row means no value there, but a label the dimension does not have is a '
        f'typo: its row joins nothing, so the coordinate it was meant for silently reads '
        f'as absent. Fix the label, or add it to the labels of {dim}.'
    )


def _repeats_a_coordinate(dims: tuple[str, ...], table: pl.DataFrame, dimensions: Mapping[str, Dimension]) -> bool:
    """Whether two rows of *table* share a coordinate, by counting distinct keys rather than masking every row.

    One key column is counted as it is; several are counted as one position
    each where [`_coordinate_positions`][] can form it, and hashed as rows
    where it cannot, which on two columns is the faster of the two.
    """
    if len(dims) == 1:
        return table[dims[0]].n_unique() < table.height
    positions = _coordinate_positions(dims, table, dimensions)
    return table.select(dims).is_duplicated().any() if positions is None else positions.n_unique() < table.height


def _coordinate_positions(
    dims: tuple[str, ...], table: pl.DataFrame, dimensions: Mapping[str, Dimension]
) -> pl.Series | None:
    """Each row's coordinate position, row-major, so counting distinct ones replaces hashing every key column.

    ``None`` asks the caller to hash instead: for a table under 50,000 rows,
    and where a position cannot be formed — a column of another type than its
    dimension's, a product past 63 bits.
    """
    if table.height < 50_000:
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
