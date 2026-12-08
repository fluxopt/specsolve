"""A relation's table as a walk reads it, and the shifts along a dimension's own order.

A `JoinColumns` names roles; an operand carries its coordinates under
dimension names, and this module is the one place a role becomes a column.
``shift`` is a pointwise remap of a dimension through its positions, and
``sum_back`` a one-to-many one; both step inside the groups a partition makes.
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

#: What a [`Grouping`][] adds to a dimension table: a coordinate's rank
#: inside its group, and the group's size.
GROUP_RANK = '__pos in group__'
GROUP_SIZE = '__group size__'

#: Scratch columns of a shift: a named offset's or width's value, a window's
#: lag, and a coordinate's rank after the move.
_AMOUNT = '__amount'
_LAG = '__lag'
_POSITION_OUT = '__position out__'


def landing(dim: str) -> str:
    """The column a dimension a walk adds waits under until the one it drops is gone.

    A self-map adds the dimension it drops. The spaces make the name
    unrepresentable as a declared one.
    """
    return f'__landing {dim}__'


def mapping(relations: Mapping[str, pl.LazyFrame], columns: program.JoinColumns) -> pl.LazyFrame:
    """The relation as *columns* reads it: joined columns under their dimensions, added ones under [`landing`][].

    A key the relation has no row for has no row.
    """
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
    """*table* traded through *mapping*: one inner equi-join, and the dimensions the result is over.

    The result keeps *have* less the dropped dimensions, gains the added ones,
    and keeps *carried*. A self-map drops and adds one dimension, so the two
    are traded in a single select.
    """
    gained = columns.added_dims
    keep = [d for d in have if d not in columns.dropped_dims]
    traded = table.join(mapping, on=list(columns.joined_dims), how='inner').select(
        *keep, *(pl.col(landing(d)).alias(d) for d in gained), *carried
    )
    return traded, (*keep, *gained)


@dataclass(frozen=True)
class Grouping:
    """A dimension ranked inside the groups a partition makes — what ``shift``, ``sum_back`` and ``position`` count along.

    A coordinate in no group has no row in [`table`][], so a partitioned call
    reads only grouped coordinates.

    Attributes:
        dimension: The dimension stepped along.
        joined: The partition's other key dimensions, which the operand carries.
        groups: The group-making columns, one per group column.
        grouped: The dimension each group column is over, in the same order.
        table: ``(LABEL, POSITION, joined…, groups…, GROUP_RANK, GROUP_SIZE)``, one
            row per coordinate the partition places in a group.
    """

    dimension: str
    joined: tuple[str, ...]
    groups: tuple[str, ...]
    grouped: tuple[str, ...]
    table: pl.LazyFrame

    @classmethod
    def of(cls, attached: AttachedSources, dimension: str, partition: program.Partition | None) -> Grouping:
        """Rank *dimension* inside the groups *partition*'s ``within=`` columns make, or as one group without one.

        A group column is named for its role, not its dimension: a group may
        hold two columns over one dimension, and the operand may carry that
        dimension itself.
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
        """What one group is identified by: its joined coordinates and its group columns."""
        return (*self.joined, *self.groups)

    @property
    def keys(self) -> tuple[str, ...]:
        """What a coordinate of the dimension stepped along is identified by: the dimension, and the joined ones."""
        return (self.dimension, *self.joined)

    def placed(self) -> tuple[Presence, ...]:
        """The coordinates the partition places in some group, as a presence; none where every coordinate is placed."""
        if not self.groups:
            return ()
        return (Presence(self.table.select(pl.col(LABEL).alias(self.dimension), *self.joined).unique(), self.keys),)

    def column_of(self, dim: str) -> str | None:
        """The group column carrying *dim*'s labels, or ``None`` where the partition does not group into it.

        Where two group columns are over one dimension, the first declared carries it.
        """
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
        """*source* with the dimension stepped along moved to rank *moved*, an expression of ``GROUP_RANK``, inside its group.

        *dims* is the caller's, since a presence table need not carry the
        term's. *prepared* adds the operator's extra join between the two
        keyed sides.
        """
        dimension = self.dimension
        incoming = self.table.select(pl.col(LABEL).alias(dimension), GROUP_RANK, *self.key, pl.col(GROUP_SIZE))
        outgoing = self.table.select(pl.col(LABEL).alias(dimension), pl.col(GROUP_RANK).alias(_POSITION_OUT), *self.key)
        ranked = prepared(source.join(incoming, on=list(self.keys), how='inner').drop(dimension))
        return (
            ranked.with_columns(moved.alias(_POSITION_OUT))
            .join(outgoing, on=[_POSITION_OUT, *self.key], how='inner')
            .select(*(d for d in dims if d != dimension), dimension, *carried)
        )


def shift_keys(scope: Scope, s: program.Translate | program.WindowSum) -> tuple[str, ...]:
    """The dimensions a shift or a window keys each row of its operand by.

    The dimension stepped along, a partition's joined dimensions, and a named
    offset's or width's own dimensions, less the ones a partition groups into,
    which it reads under the group column ([`_named_amount`][]).
    """
    amount = s.offset if isinstance(s, program.Translate) else s.width
    named = scope.program.parameters[amount].dims if isinstance(amount, str) else ()
    partition = s.partition
    joined = partition.joined_dims if partition is not None else ()
    grouped = {partition.dim(role) for role in partition.grouped} if partition is not None else set()
    return tuple(dict.fromkeys((s.along, *joined, *(d for d in named if d not in grouped))))


def window_term(scope: Scope, p: Term, s: program.WindowSum, context: str) -> Term:
    """A one-to-many remap of the dimension: a row at *o* contributes at every ``o + lag`` inside the window.

    The lag table is built to the widest window the data asks for. A window is
    a sum, so the operand's presence does not travel: an absent coordinate
    leaves the sum one term fewer, and a window of only absent coordinates is
    an empty sum whose row stands. The absence it reports is a coordinate with
    no window at all: one a partition places in no group, or one a
    ``missing: absent`` width has no row for.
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
    lags = pl.LazyFrame({_LAG: pl.Series(range(min(widest, scope.attached.dimensions[s.along].size)), dtype=pl.Int64)})

    moved = pl.col(GROUP_RANK) + pl.col(_LAG)
    if s.wrap:
        moved = moved % pl.col(GROUP_SIZE)

    def lagged(table: pl.LazyFrame) -> pl.LazyFrame:
        table = table.join(lags, how='cross')
        if widths is None:
            return table
        return join_on(table, widths, keys, 'inner').filter(pl.col(_LAG) < pl.col(_AMOUNT))

    table = grouping.remap(p.table, p.carried, p.dims, moved=moved, prepared=lagged)
    if width is None or widths is None or not scope.absent(width):
        return replace(p, table=table, presences=grouping.placed())
    own = [key for key in keys if key not in grouping.key]
    defined = join_on(grouping.table, widths, [key for key in keys if key in grouping.key], 'inner')
    coordinates = defined.select(pl.col(LABEL).alias(grouping.dimension), *grouping.joined, *own).unique()
    return replace(p, table=table, presences=(Presence(coordinates, (*grouping.keys, *own)),))


def translate_term(scope: Scope, p: Term, s: program.Translate, context: str, *, over_a_variable: bool) -> Term:
    """A pointwise remap of the dimension: a row at *o* contributes at ``o + offset``.

    Every fill over a constant is written, ``0`` included, so the coordinate
    has a value. Over a linear term a fill writes nothing: the vacated
    coordinate contributes no term, and the program admits no nonzero fill
    over a variable. *over_a_variable* says whether the whole operand carries
    a variable, which decides where a fill stands ([`_Edge.vacated`][]).
    """
    if s.along not in p.dims:
        refuse_a_term_without_the_dims(p, [s.along], context, f'shift(along={s.along!r})')
    grouping = Grouping.of(scope.attached, s.along, s.partition)
    if isinstance(s.offset, str):
        named = scope.program.parameters[s.offset].dims
        offset_dims = tuple(d for d in named if grouping.column_of(d) is None)
        edge = _Edge(grouping, s, offset_dims, _named_amount(scope, grouping, s.offset))
        moved = pl.col(GROUP_RANK) + pl.col(_AMOUNT)
    else:
        edge = _Edge(grouping, s, (), None)
        moved = pl.col(GROUP_RANK) + s.offset
    if s.wrap:
        moved = (moved % pl.col(GROUP_SIZE) + pl.col(GROUP_SIZE)) % pl.col(GROUP_SIZE)

    def offsetted(table: pl.LazyFrame) -> pl.LazyFrame:
        return table if edge.offsets is None else join_on(table, *edge.offsets, 'inner')

    remap = partial(grouping.remap, moved=moved, prepared=offsetted)

    def travelled(presence: Presence) -> Presence:
        """*presence* through the same map as the rows, the vacated positions going back in under a fill."""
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

    An operand with no presence gets one under an acyclic edge, or else its
    row would survive with the term quietly gone; under a wrap or a fill only
    a coordinate in no group is absent, and one a named offset has no row for.

    Attributes:
        grouping: The groups the shift stays inside.
        shift: The shift.
        offset_dims: The dimensions a named offset varies over, less the ones
            a partition groups into; empty where it is a number.
        offsets: A named offset's values and the keys a grouping's table reads
            them by ([`_named_amount`][]), or ``None`` for a number.
    """

    grouping: Grouping
    shift: program.Translate
    offset_dims: tuple[str, ...]
    offsets: tuple[pl.LazyFrame, list[str]] | None

    @property
    def keys(self) -> tuple[str, ...]:
        """The translated dimension, a named offset's own dimensions and the partition's joined ones, each once.

        Under either, whether a coordinate is the edge depends on the rest of
        the key. A grouped dimension is not a key.
        """
        return tuple(dict.fromkeys((self.grouping.dimension, *self.offset_dims, *self.grouping.joined)))

    def coordinates(self, *, vacated: bool | None) -> pl.LazyFrame:
        """The coordinates the shift vacates, keeps, or, under ``None``, both, under [`keys`][].

        Exact complements, so a fill and the presence it implies agree on the
        edge. Under a partition the edge is each group's; a coordinate in no
        group is in neither, and nor is one a named offset has no row for.
        """
        s = self.shift
        table, position, span = self.grouping.table, pl.col(GROUP_RANK), pl.col(GROUP_SIZE)
        if self.offsets is not None:
            offsets, keys = self.offsets
            table = join_on(table, offsets, [key for key in keys if key in self.grouping.key], 'inner')
            offset = pl.col(_AMOUNT)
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
        """The coordinates the shift leaves with nothing to move in, under *keys*.

        Back in a presence they are present with no term, so the row survives.
        *beside*, a presence over *keys*, keeps only the combinations of the
        other keys it has rows for, so a line along the dimension that the
        operand's variable lacks whole stays absent. With no other keys the
        one line is the whole operand, so an operand with no row has no edge.
        ``None`` keeps every one, as an operand with no variable reads. The
        columns come in the order [`Grouping.remap`][] writes them.
        """
        along = self.shift.along
        others = [d for d in keys if d != along]
        edge = self.coordinates(vacated=True)
        if beside is not None:
            lines = beside.select(*others).unique() if others else beside.select(pl.col(along).alias(UNIT)).head(1)
            edge = join_on(lines, edge, [d for d in self.keys if d in others], 'inner')
        else:
            edge = scope.spread(edge, [d for d in others if d not in self.keys])
        return edge.select(*others, along)


def _named_amount(scope: Scope, grouping: Grouping, name: str) -> tuple[pl.LazyFrame, list[str]]:
    """A named offset's or width's values as ``_AMOUNT``, and the keys a grouping's table reads them by.

    A per-group amount is read under the group column, since no table carries
    the grouped dimension.
    """
    dims = scope.program.parameters[name].dims
    keys = [grouping.column_of(d) or d for d in dims]
    table = scope.attached.parameters[name].select(
        *(pl.col(d).alias(key) for d, key in zip(dims, keys, strict=True)),
        pl.col(VALUE).cast(pl.Int64).alias(_AMOUNT),
    )
    return table, keys
