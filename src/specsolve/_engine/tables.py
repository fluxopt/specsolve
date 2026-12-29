"""A dimension table as a join reads it, and the shifts along a dimension's own order.

A `JoinColumns` names roles and an operand carries dimension names: this
module is the one place a role becomes a column.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

import polars as pl
from mathspec import program

from specsolve._collect import collected
from specsolve._engine.scope import join_on
from specsolve._engine.terms import Presence, Term, refuse_a_term_without_the_dims
from specsolve._names import InternalColumn, PublicColumn

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence

    from specsolve._attached import AttachedSources
    from specsolve._engine.scope import Scope


def read(tables: Mapping[str, pl.LazyFrame], name: str, roles: Sequence[str]) -> pl.LazyFrame:
    """Table *name* at *roles*, each once: a row where each holds a label, so a mapping that gives none drops its row.

    A read of the flat view of a dimension with members has one row per tuple,
    as the table has one per label.
    """
    return tables[name].select(*dict.fromkeys(roles)).drop_nulls()


def mapping(tables: Mapping[str, pl.LazyFrame], columns: program.JoinColumns) -> pl.LazyFrame:
    """The table a join matches against, read as *columns* names it.

    The columns joined on arrive under their dimensions, the columns it adds
    under [`InternalColumn.ADDED`][]. A key the table has no row for, or no
    label in a column read, has no row.
    """
    table = read(tables, columns.name, [*columns.joined, *columns.added])
    return table.select(
        *(pl.col(role).alias(columns.dim(role)) for role in columns.joined),
        *(pl.col(role).alias(InternalColumn.ADDED.of(columns.dim(role))) for role in columns.added),
    )


def table_join(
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
        *keep, *(pl.col(InternalColumn.ADDED.of(d)).alias(d) for d in gained), *carried
    )
    return traded, (*keep, *gained)


@dataclass(frozen=True)
class Grouping:
    """A dimension ranked inside the groups a partition makes — what ``shift``, ``sum_back`` and ``position`` count along.

    Attributes:
        dimension: The dimension stepped along.
        joined: The partition's other key dimensions, which the operand carries.
        key: What identifies a group: *joined*, then the group-making columns.
        keys: What identifies a coordinate of *dimension*: it, then *joined*.
        columns: The first group column over each dimension a group is over.
        table: ``(InternalColumn.LABEL, InternalColumn.POSITION, joined…, groups…, InternalColumn.GROUP_RANK, InternalColumn.GROUP_SIZE)``,
            with no row for a coordinate in no group.
    """

    dimension: str
    joined: tuple[str, ...]
    key: tuple[str, ...]
    keys: tuple[str, ...]
    columns: Mapping[str, str]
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
                pl.col(InternalColumn.POSITION).alias(InternalColumn.GROUP_RANK),
                pl.lit(labels.size, dtype=pl.Int64).alias(InternalColumn.GROUP_SIZE),
            )
            return cls(dimension, (), (), (dimension,), {}, table)
        joined = partition.joined_dims
        groups = {InternalColumn.GROUP.of(role): role for role in partition.grouped}
        rows = read(attached.tables, partition.name, [partition.along, *partition.joined, *partition.grouped]).select(
            pl.col(partition.along).alias(InternalColumn.LABEL),
            *(pl.col(role).alias(dim) for role, dim in zip(partition.joined, joined, strict=True)),
            *(pl.col(role).alias(column) for column, role in groups.items()),
        )
        key = (*joined, *groups)
        table = labels.table.join(rows, on=InternalColumn.LABEL, how='inner').with_columns(
            (pl.col(InternalColumn.POSITION).rank('ordinal').over(key) - 1)
            .cast(pl.Int64)
            .alias(InternalColumn.GROUP_RANK),
            pl.len().over(key).cast(pl.Int64).alias(InternalColumn.GROUP_SIZE),
        )
        columns: dict[str, str] = {}
        for column, role in groups.items():
            columns.setdefault(partition.dim(role), column)
        return cls(dimension, joined, key, (dimension, *joined), columns, table)

    def placed(self) -> tuple[Presence, ...]:
        """The coordinates the partition places in some group, as a presence; none where every coordinate is placed."""
        if self.key == self.joined:
            return ()
        return (
            Presence(
                self.table.select(pl.col(InternalColumn.LABEL).alias(self.dimension), *self.joined).unique(), self.keys
            ),
        )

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
        incoming = self.table.select(
            pl.col(InternalColumn.LABEL).alias(dimension),
            InternalColumn.GROUP_RANK,
            *self.key,
            pl.col(InternalColumn.GROUP_SIZE),
        )
        outgoing = self.table.select(
            pl.col(InternalColumn.LABEL).alias(dimension),
            pl.col(InternalColumn.GROUP_RANK).alias(InternalColumn.RANK_TO),
            *self.key,
        )
        ranked = prepared(source.join(incoming, on=list(self.keys), how='inner').drop(dimension))
        return (
            ranked.with_columns(moved.alias(InternalColumn.RANK_TO))
            .join(outgoing, on=[InternalColumn.RANK_TO, *self.key], how='inner')
            .select(*(d for d in dims if d != dimension), dimension, *carried)
        )


def shift_keys(scope: Scope, s: program.Translate | program.WindowSum) -> tuple[str, ...]:
    """The dimensions a shift or a window keys each row of its operand by.

    The dimension stepped along, a partition's joined dimensions, and a named
    offset's or width's own dimensions, less the ones a partition groups into,
    which it reads under the group column ([`_Amount`][]).
    """
    amount = s.offset if isinstance(s, program.Translate) else s.width
    named = scope.program.parameters[amount].dims if isinstance(amount, str) else ()
    partition = s.partition
    joined = () if partition is None else partition.joined_dims
    grouped = set() if partition is None else {partition.dim(role) for role in partition.grouped}
    return tuple(dict.fromkeys((s.along, *joined, *(d for d in named if d not in grouped))))


def window_term(scope: Scope, p: Term, s: program.WindowSum, context: str) -> Term:
    """A one-to-many remap: a row at *o* contributes at every ``o + lag`` inside the window.

    A window is a sum, so the operand's presence does not travel: an absent
    coordinate is one term fewer. The absence reported is a coordinate with no
    window at all: in no group, or without a row of a ``missing: absent`` width
    ([`_widths_defined`][]).
    """
    refuse_a_term_without_the_dims(p, [s.along], context, f'sum_back(along={s.along!r})')
    grouping = Grouping.of(scope.attached, s.along, s.partition)
    width = s.width if isinstance(s.width, str) else None
    widths = _Amount.of(scope, grouping, width, InternalColumn.WINDOW) if width is not None else None
    lags = _lags(scope, s)
    moved = pl.col(InternalColumn.GROUP_RANK) + pl.col(InternalColumn.LAG)
    if s.wrap:
        moved = moved % pl.col(InternalColumn.GROUP_SIZE)

    def lagged(table: pl.LazyFrame) -> pl.LazyFrame:
        table = table.join(lags, how='cross')
        if widths is None:
            return table
        return join_on(table, widths.table, widths.keys, 'inner').filter(
            pl.col(InternalColumn.LAG) < pl.col(InternalColumn.WINDOW)
        )

    table = grouping.remap(p.table, p.carried, p.dims, moved=moved, prepared=lagged)
    if width is None or not scope.absent(width):
        return replace(p, table=table, presences=grouping.placed())
    return replace(p, table=table, presences=(_widths_defined(scope, grouping, width),))


def _lags(scope: Scope, s: program.WindowSum) -> pl.LazyFrame:
    """[`InternalColumn.LAG`][], every lag up to the widest window the data asks for, and no more than the dimension has positions."""
    if isinstance(s.width, str):
        widest = int(
            scope.attached.parameters[s.width].select(pl.col(PublicColumn.VALUE).max()).pipe(collected).item() or 0
        )
    else:
        widest = s.width
    return pl.LazyFrame(
        {InternalColumn.LAG: pl.Series(range(min(widest, scope.attached.dimensions[s.along].size)), dtype=pl.Int64)}
    )


def _widths_defined(scope: Scope, grouping: Grouping, name: str) -> Presence:
    """The coordinates width *name* has a value for, as a presence: a window elsewhere is undefined, so absent.

    Read off the grouping's table, which holds only the coordinates a
    partition places, and through the group column for a per-group width.
    """
    widths = _Amount.of(scope, grouping, name, InternalColumn.WINDOW)
    own = [key for key in widths.keys if key not in grouping.key]
    defined = join_on(grouping.table, widths.table, [key for key in widths.keys if key in grouping.key], 'inner')
    coordinates = defined.select(
        pl.col(InternalColumn.LABEL).alias(grouping.dimension), *grouping.joined, *own
    ).unique()
    return Presence(coordinates, (*grouping.keys, *own))


def translate_term(scope: Scope, p: Term, s: program.Translate, context: str, *, over_a_variable: bool) -> Term:
    """A pointwise remap: a row at *o* contributes at ``o + offset``.

    A fill over a constant is written, ``0`` included, so the vacated
    coordinate has a value; over a linear term it writes nothing, as the
    program admits only a zero there. *over_a_variable* says whether the whole
    operand carries a variable, which decides where a fill stands
    ([`_Edge.travelled`][]). A region takes in every vacated coordinate under
    a fill, since the fill is written there.
    """
    refuse_a_term_without_the_dims(p, [s.along], context, f'shift(along={s.along!r})')
    edge = _Edge.of(scope, s)
    writes_a_fill = not s.wrap and s.fill is not None and p.kind == 'constant'
    table = edge.remap(p.table, p.carried if writes_a_fill else p.kept, p.dims)
    if writes_a_fill:
        filled = edge.vacated((*(d for d in p.dims if d != s.along), s.along), None)
        table = pl.concat(
            [table, filled.with_columns(pl.lit(s.fill, dtype=pl.Float64).alias(InternalColumn.CONSTANT_TERM))],
            how='vertical_relaxed',
        )
    translated = replace(
        p,
        table=table,
        presences=edge.presences(p, over_a_variable=over_a_variable),
        regions=tuple(edge.travelled(x, p.dims, over_a_variable=False) for x in p.regions),
    )
    return translated if writes_a_fill else translated.with_factors(p.factors)


@dataclass(frozen=True)
class _Edge:
    """One shift along its [`Grouping`][], and its edge: the coordinates an acyclic shift vacates.

    The edge is keyed by *keys*: the dimension stepped along, a named offset's
    own dimensions and the partition's joined dimensions, each once, since
    whether a coordinate is the edge depends on them.
    """

    scope: Scope
    shift: program.Translate
    grouping: Grouping
    #: ``None`` for an offset that is a number.
    offsets: _Amount | None
    keys: tuple[str, ...]

    @classmethod
    def of(cls, scope: Scope, s: program.Translate) -> _Edge:
        """*s*'s grouping, its named offsets read through the group column, and the keys of its edge."""
        grouping = Grouping.of(scope.attached, s.along, s.partition)
        if not isinstance(s.offset, str):
            return cls(scope, s, grouping, None, tuple(dict.fromkeys((s.along, *grouping.joined))))
        offset_dims = tuple(d for d in scope.program.parameters[s.offset].dims if d not in grouping.columns)
        keys = tuple(dict.fromkeys((s.along, *offset_dims, *grouping.joined)))
        return cls(scope, s, grouping, _Amount.of(scope, grouping, s.offset, InternalColumn.OFFSET), keys)

    def remap(self, source: pl.LazyFrame, carried: Sequence[str], dims: tuple[str, ...]) -> pl.LazyFrame:
        """*source* moved by the offset inside its group; a named offset is one more join, on keys *source* carries."""
        s, offsets = self.shift, self.offsets
        moved = pl.col(InternalColumn.GROUP_RANK) + (
            pl.col(InternalColumn.OFFSET) if isinstance(s.offset, str) else s.offset
        )
        if s.wrap:
            moved = (moved % pl.col(InternalColumn.GROUP_SIZE) + pl.col(InternalColumn.GROUP_SIZE)) % pl.col(
                InternalColumn.GROUP_SIZE
            )

        def offsetted(table: pl.LazyFrame) -> pl.LazyFrame:
            return table if offsets is None else join_on(table, offsets.table, offsets.keys, 'inner')

        return self.grouping.remap(source, carried, dims, moved=moved, prepared=offsetted)

    def presences(self, p: Term, *, over_a_variable: bool) -> tuple[Presence, ...]:
        """Where *p*'s variable exists after the shift.

        An existing presence travels with the rows ([`travelled`][]). An
        operand with no presence gets one at an acyclic edge, or its row would
        survive with the term quietly gone; under a wrap or a fill only a
        coordinate in no group is absent, and one a named offset has no row for.
        """
        s = self.shift
        if p.presences:
            return tuple(self.travelled(x, p.dims, over_a_variable=over_a_variable) for x in p.presences)
        if self.offsets is not None:
            return (Presence(self.coordinates(vacated=None), self.keys),)
        if s.wrap or s.fill is not None:
            return self.grouping.placed()
        return (Presence(self.coordinates(vacated=False), self.keys),)

    def travelled(self, presence: Presence, dims: tuple[str, ...], *, over_a_variable: bool) -> Presence:
        """*presence* moved as the rows are, widened to *dims* where it lacks a key of the edge; under a fill the vacated coordinates go back in."""
        s, scope = self.shift, self.scope
        presence = presence.written_out(scope)
        source, keys = presence.table, presence.keys
        if not set(self.keys).issubset(keys):
            source, keys = scope.widen(source, keys, dims), dims
        moved = self.remap(source, [], keys)
        if s.wrap or s.fill is None:
            return Presence(moved, keys)
        left = self.vacated(keys, source if over_a_variable else None)
        return Presence(pl.concat([moved, left], how='vertical_relaxed').unique(), keys)

    def vacated(self, keys: tuple[str, ...], beside: pl.LazyFrame | None) -> pl.LazyFrame:
        """The edge under *keys* in [`Grouping.remap`][]'s order; *beside*, a presence over *keys*, keeps the lines it has a row on."""
        along = self.shift.along
        others = [d for d in keys if d != along]
        edge = self.coordinates(vacated=True)
        if beside is None:
            return self.scope.widen(edge, self.keys, (*others, along))
        lines = (
            beside.select(*others).unique()
            if others
            else beside.select(pl.col(along).alias(InternalColumn.UNIT)).head(1)
        )
        return join_on(lines, edge, [d for d in self.keys if d in others], 'inner').select(*others, along)

    def coordinates(self, *, vacated: bool | None) -> pl.LazyFrame:
        """The coordinates the shift vacates, keeps, or under ``None`` both, under [`keys`][].

        Exact complements, so a fill and the presence it implies agree on the edge.
        """
        s, grouping = self.shift, self.grouping
        table, position, span = grouping.table, pl.col(InternalColumn.GROUP_RANK), pl.col(InternalColumn.GROUP_SIZE)
        if self.offsets is not None:
            on = [key for key in self.offsets.keys if key in grouping.key]
            table = join_on(table, self.offsets.table, on, 'inner')
            offset = pl.col(InternalColumn.OFFSET)
        else:
            assert not isinstance(s.offset, str)
            offset = pl.lit(s.offset, dtype=pl.Int64)
        source = position - offset
        reaches = (source % span + span) % span if s.wrap else source
        outside = (reaches < 0) | (reaches >= span)
        if vacated is not None:
            table = table.filter(outside if vacated else ~outside)
        return table.select(pl.col(InternalColumn.LABEL).alias(s.along), *(d for d in self.keys if d != s.along))


@dataclass(frozen=True)
class _Amount:
    """A named offset's or width's values under *column*, and the keys a [`Grouping`][]'s table reads them by.

    A grouped dimension is read under its group column, since no table
    carries it.
    """

    table: pl.LazyFrame
    keys: list[str]

    @classmethod
    def of(cls, scope: Scope, grouping: Grouping, name: str, column: InternalColumn) -> _Amount:
        dims = scope.program.parameters[name].dims
        keys = [grouping.columns.get(d, d) for d in dims]
        table = scope.attached.parameters[name].select(
            *(pl.col(d).alias(key) for d, key in zip(dims, keys, strict=True)),
            pl.col(PublicColumn.VALUE).cast(pl.Int64).alias(column),
        )
        return cls(table, keys)
