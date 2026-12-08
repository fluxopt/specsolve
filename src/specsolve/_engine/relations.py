"""A relation's table as a walk reads it, and the shifts along a dimension's own order.

A `JoinColumns` names roles and an operand carries dimension names: this
module is the one place a role becomes a column.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from functools import partial
from typing import TYPE_CHECKING

import polars as pl
from mathspec import program

from specsolve._collect import collected
from specsolve._engine.scope import UNIT, join_on
from specsolve._engine.terms import Presence, Term, refuse_a_term_without_the_dims
from specsolve._names import CONSTANT, LABEL, POSITION, VALUE

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence

    from specsolve._attached import AttachedSources
    from specsolve._engine.scope import Scope

#: A coordinate's rank inside its [`Grouping`][] group, and the group's size.
GROUP_RANK = '__pos in group__'
GROUP_SIZE = '__group size__'


def landing(dim: str) -> str:
    """The column a dimension a walk adds waits under until the one it drops is gone, as a self-map needs."""
    return f'__landing {dim}__'


def mapping(relations: Mapping[str, pl.LazyFrame], columns: program.JoinColumns) -> pl.LazyFrame:
    """The relation as *columns* reads it: joined columns under their dimensions, added ones under [`landing`][]."""
    return relations[columns.name].select(
        *(pl.col(role).alias(columns.dim(role)) for role in columns.joined),
        *(pl.col(role).alias(landing(columns.dim(role))) for role in columns.added),
    )


def walk_join(
    table: pl.LazyFrame,
    mapping: pl.LazyFrame,
    columns: program.JoinColumns,
    have: Sequence[str],
    carried: Sequence[str] = (),
) -> tuple[pl.LazyFrame, tuple[str, ...]]:
    """*table* traded through *mapping* in one inner join, and the dimensions out: *have* less the dropped, plus the added."""
    gained = columns.added_dims
    keep = [d for d in have if d not in columns.dropped_dims]
    traded = table.join(mapping, on=list(columns.joined_dims), how='inner').select(
        *keep, *(pl.col(landing(d)).alias(d) for d in gained), *carried
    )
    return traded, (*keep, *gained)


@dataclass(frozen=True)
class Grouping:
    """A dimension ranked inside the groups a partition makes — what ``shift``, ``sum_back`` and ``position`` count along.

    Attributes:
        dimension: The dimension stepped along.
        joined: The partition's other key dimensions, which the operand carries.
        groups: The group-making columns.
        grouped: The dimension each group column is over.
        table: ``(LABEL, POSITION, joined…, groups…, GROUP_RANK, GROUP_SIZE)``,
            with no row for a coordinate in no group.
    """

    dimension: str
    joined: tuple[str, ...]
    groups: tuple[str, ...]
    grouped: tuple[str, ...]
    table: pl.LazyFrame

    @classmethod
    def of(cls, attached: AttachedSources, dimension: str, partition: program.Partition | None) -> Grouping:
        """Rank *dimension* inside *partition*'s groups, or as one group without one.

        A group column is named for its role: two may be over one dimension,
        and the operand may carry that dimension itself.
        """
        labels = attached.dimensions[dimension]
        if partition is None:
            table = labels.table.with_columns(
                pl.col(POSITION).alias(GROUP_RANK), pl.lit(labels.size, dtype=pl.Int64).alias(GROUP_SIZE)
            )
            return cls(dimension, (), (), (), table)
        joined = partition.joined_dims
        groups = tuple(f'__group {role}__' for role in partition.grouped)
        rows = attached.relations[partition.name].select(
            pl.col(partition.along).alias(LABEL),
            *(pl.col(role).alias(dim) for role, dim in zip(partition.joined, joined, strict=True)),
            *(pl.col(role).alias(column) for role, column in zip(partition.grouped, groups, strict=True)),
        )
        key = [*joined, *groups]
        table = labels.table.join(rows, on=LABEL, how='inner').with_columns(
            (pl.col(POSITION).rank('ordinal').over(key) - 1).cast(pl.Int64).alias(GROUP_RANK),
            pl.len().over(key).cast(pl.Int64).alias(GROUP_SIZE),
        )
        return cls(dimension, joined, groups, tuple(partition.dim(role) for role in partition.grouped), table)

    @property
    def key(self) -> tuple[str, ...]:
        """What identifies a group."""
        return (*self.joined, *self.groups)

    @property
    def keys(self) -> tuple[str, ...]:
        """What identifies a coordinate of the dimension stepped along."""
        return (self.dimension, *self.joined)

    def placed(self) -> tuple[Presence, ...]:
        """The coordinates the partition places in some group, as a presence; none where every coordinate is placed."""
        if not self.groups:
            return ()
        return (Presence(self.table.select(pl.col(LABEL).alias(self.dimension), *self.joined).unique(), self.keys),)

    def column_of(self, dim: str) -> str | None:
        """The first group column over *dim*, or ``None``."""
        return next((column for column, over in zip(self.groups, self.grouped, strict=True) if over == dim), None)

    def remap(
        self,
        source: pl.LazyFrame,
        carried: Sequence[str],
        dims: tuple[str, ...],
        *,
        moved: pl.Expr,
        prepared: Callable[[pl.LazyFrame], pl.LazyFrame] = lambda table: table,
    ) -> pl.LazyFrame:
        """*source* with the dimension stepped along moved to rank *moved* inside its group, its columns ordered by *dims*.

        *prepared* adds the operator's own join between the two keyed sides.
        """
        dimension = self.dimension
        incoming = self.table.select(pl.col(LABEL).alias(dimension), GROUP_RANK, *self.key, pl.col(GROUP_SIZE))
        outgoing = self.table.select(pl.col(LABEL).alias(dimension), pl.col(GROUP_RANK).alias('#rank out'), *self.key)
        ranked = prepared(source.join(incoming, on=list(self.keys), how='inner').drop(dimension))
        return (
            ranked.with_columns(moved.alias('#rank out'))
            .join(outgoing, on=['#rank out', *self.key], how='inner')
            .select(*(d for d in dims if d != dimension), dimension, *carried)
        )


def shift_keys(scope: Scope, s: program.Translate | program.WindowSum) -> tuple[str, ...]:
    """The dimensions a shift or a window keys its operand by; a grouped one is read under its group column."""
    amount = s.offset if isinstance(s, program.Translate) else s.width
    named = scope.program.parameters[amount].dims if isinstance(amount, str) else ()
    partition = s.partition
    joined = partition.joined_dims if partition is not None else ()
    grouped = {partition.dim(role) for role in partition.grouped} if partition is not None else set()
    return tuple(dict.fromkeys((s.along, *joined, *(d for d in named if d not in grouped))))


def window_term(scope: Scope, p: Term, s: program.WindowSum, context: str) -> Term:
    """A one-to-many remap: a row at *o* contributes at every ``o + lag`` inside the window.

    A window is a sum, so the operand's presence does not travel: an absent
    coordinate is one term fewer. The absence reported is a coordinate with no
    window at all: in no group, or without a row of a ``missing: absent`` width.
    """
    if s.along not in p.dims:
        refuse_a_term_without_the_dims(p, [s.along], context, f'sum_back(along={s.along!r})')
    grouping = Grouping.of(scope.attached, s.along, s.partition)
    width = s.width if isinstance(s.width, str) else None
    widths, keys = _named_amount(scope, grouping, width) if width is not None else (None, list[str]())
    if width is not None:
        widest = int(scope.attached.parameters[width].select(pl.col(VALUE).max()).pipe(collected).item() or 0)
    else:
        assert not isinstance(s.width, str)
        widest = s.width
    lags = pl.LazyFrame(
        {'#lag': pl.Series(range(min(widest, scope.attached.dimensions[s.along].size)), dtype=pl.Int64)}
    )

    moved = pl.col(GROUP_RANK) + pl.col('#lag')
    if s.wrap:
        moved = moved % pl.col(GROUP_SIZE)

    def lagged(table: pl.LazyFrame) -> pl.LazyFrame:
        table = table.join(lags, how='cross')
        if widths is None:
            return table
        return join_on(table, widths, keys, 'inner').filter(pl.col('#lag') < pl.col('#amount'))

    table = grouping.remap(p.table, p.carried, p.dims, moved=moved, prepared=lagged)
    if width is None or widths is None or not scope.absent(width):
        return replace(p, table=table, presences=grouping.placed())
    own = [key for key in keys if key not in grouping.key]
    defined = join_on(grouping.table, widths, [key for key in keys if key in grouping.key], 'inner')
    coordinates = defined.select(pl.col(LABEL).alias(grouping.dimension), *grouping.joined, *own).unique()
    return replace(p, table=table, presences=(Presence(coordinates, (*grouping.keys, *own)),))


def translate_term(scope: Scope, p: Term, s: program.Translate, context: str, *, over_a_variable: bool) -> Term:
    """A pointwise remap: a row at *o* contributes at ``o + offset``.

    A fill over a constant is written, ``0`` included, so the vacated
    coordinate has a value; over a linear term it writes nothing, as the
    program admits only a zero there. *over_a_variable* decides where a fill
    stands ([`_Edge.vacated`][]).
    """
    if s.along not in p.dims:
        refuse_a_term_without_the_dims(p, [s.along], context, f'shift(along={s.along!r})')
    grouping = Grouping.of(scope.attached, s.along, s.partition)
    if isinstance(s.offset, str):
        named = scope.program.parameters[s.offset].dims
        offset_dims = tuple(d for d in named if grouping.column_of(d) is None)
        edge = _Edge(grouping, s, offset_dims, _named_amount(scope, grouping, s.offset))
        moved = pl.col(GROUP_RANK) + pl.col('#amount')
    else:
        edge = _Edge(grouping, s, (), None)
        moved = pl.col(GROUP_RANK) + s.offset
    if s.wrap:
        moved = (moved % pl.col(GROUP_SIZE) + pl.col(GROUP_SIZE)) % pl.col(GROUP_SIZE)

    def offsetted(table: pl.LazyFrame) -> pl.LazyFrame:
        return table if edge.offsets is None else join_on(table, *edge.offsets, 'inner')

    remap = partial(grouping.remap, moved=moved, prepared=offsetted)

    def travelled(presence: Presence) -> Presence:
        presence = presence.written_out(scope)
        source, keys = presence.table, presence.keys
        if not set(edge.keys).issubset(keys):
            source, keys = scope.widen(source, keys, p.dims), p.dims
        moved_presence = remap(source, [], keys)
        if s.wrap or s.fill is None:
            return Presence(moved_presence, keys)
        vacated = edge.vacated(scope, keys, beside=source if over_a_variable else None)
        return Presence(pl.concat([moved_presence, vacated], how='vertical_relaxed').unique(), keys)

    if p.presences:
        presences = tuple(travelled(x) for x in p.presences)
    elif edge.offsets is not None:
        presences = (Presence(edge.coordinates(vacated=None), edge.keys),)
    elif s.wrap or s.fill is not None:
        presences = grouping.placed()
    else:
        presences = (Presence(edge.coordinates(vacated=False), edge.keys),)
    table = remap(p.table, p.carried, p.dims)
    if not s.wrap and s.fill is not None and p.kind == 'constant':
        others = tuple(d for d in p.dims if d != s.along)
        filled = edge.vacated(scope, (*others, s.along), beside=None)
        table = pl.concat(
            [table, filled.with_columns(pl.lit(s.fill, dtype=pl.Float64).alias(CONSTANT))], how='vertical_relaxed'
        )
    return replace(p, table=table, presences=presences)


@dataclass(frozen=True)
class _Edge:
    """The edge of an acyclic shift: which coordinates it vacates, and what keys them.

    An operand with no presence gets one at the edge, or its row would survive
    with the term quietly gone.

    Attributes:
        grouping: The groups the shift stays inside.
        shift: The shift.
        offset_dims: The ungrouped dimensions a named offset varies over.
        offsets: A named offset's values and their keys ([`_named_amount`][]),
            or ``None`` for a number.
    """

    grouping: Grouping
    shift: program.Translate
    offset_dims: tuple[str, ...]
    offsets: tuple[pl.LazyFrame, list[str]] | None

    @property
    def keys(self) -> tuple[str, ...]:
        """The dimensions whether a coordinate is the edge depends on."""
        return tuple(dict.fromkeys((self.grouping.dimension, *self.offset_dims, *self.grouping.joined)))

    def coordinates(self, *, vacated: bool | None) -> pl.LazyFrame:
        """The coordinates the shift vacates, keeps, or under ``None`` both, under [`keys`][].

        Exact complements, so a fill and the presence it implies agree on the edge.
        """
        s = self.shift
        table, position, span = self.grouping.table, pl.col(GROUP_RANK), pl.col(GROUP_SIZE)
        if self.offsets is not None:
            offsets, keys = self.offsets
            table = join_on(table, offsets, [key for key in keys if key in self.grouping.key], 'inner')
            offset = pl.col('#amount')
        else:
            assert not isinstance(s.offset, str)
            offset = pl.lit(s.offset, dtype=pl.Int64)
        source = position - offset
        reaches = (source % span + span) % span if s.wrap else source
        outside = (reaches < 0) | (reaches >= span)
        if vacated is not None:
            table = table.filter(outside if vacated else ~outside)
        return table.select(pl.col(LABEL).alias(s.along), *(d for d in self.keys if d != s.along))

    def vacated(self, scope: Scope, keys: tuple[str, ...], *, beside: pl.LazyFrame | None) -> pl.LazyFrame:
        """The coordinates the shift leaves with nothing to move in, under *keys* in [`Grouping.remap`][]'s order.

        Back in a presence, the row survives with no term. *beside*, a presence
        over *keys*, keeps the lines along the dimension it has a row on, so an
        operand with no row has no edge; ``None`` keeps every one.
        """
        along = self.shift.along
        others = [d for d in keys if d != along]
        edge = self.coordinates(vacated=True)
        if beside is None:
            return scope.widen(edge, self.keys, (*others, along))
        lines = beside.select(*others).unique() if others else beside.select(pl.col(along).alias(UNIT)).head(1)
        return join_on(lines, edge, [d for d in self.keys if d in others], 'inner').select(*others, along)


def _named_amount(scope: Scope, grouping: Grouping, name: str) -> tuple[pl.LazyFrame, list[str]]:
    """A named offset's or width's values as ``#amount``, and their keys: a grouped dimension under its group column."""
    dims = scope.program.parameters[name].dims
    keys = [grouping.column_of(d) or d for d in dims]
    table = scope.attached.parameters[name].select(
        *(pl.col(d).alias(key) for d, key in zip(dims, keys, strict=True)),
        pl.col(VALUE).cast(pl.Int64).alias('#amount'),
    )
    return table, keys
