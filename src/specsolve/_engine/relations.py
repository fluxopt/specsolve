"""A relation's table as a walk reads it — the one place a role becomes a column.

A `JoinColumns` names roles; an operand carries its coordinates under dimension
names. Nothing here reads data or holds state.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import polars as pl

from specsolve._names import LABEL, POSITION

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from mathspec import program

    from specsolve._attached import AttachedSources

#: What a [`Grouping`][] adds to a dimension table: a coordinate's rank
#: inside its group, and the group's size.
GROUP_RANK = '__pos in group__'
GROUP_SIZE = '__group size__'


def landing(dim: str) -> str:
    """The column a dimension a walk adds waits under until the one it drops is gone.

    A self-map adds the dimension it drops. The spaces make the name
    unrepresentable as a declared one.
    """
    return f'__landing {dim}__'


def group_column(role: str) -> str:
    """The column a [`Grouping`][] carries one group-making value column of the relation under.

    Named for the role, not the dimension: a group may hold two columns over
    one dimension, and the operand may carry that dimension itself.
    """
    return f'__group {role}__'


# ---------------------------------------------------------------------------
# a join
# ---------------------------------------------------------------------------


def mapping(relations: Mapping[str, pl.LazyFrame], columns: program.JoinColumns) -> pl.LazyFrame:
    """The table a join matches against — the relation, read as *columns* names it.

    The columns joined on arrive under their dimensions, the columns it adds
    under [`landing`][]. A key the relation has no row for has no row.
    """
    table = relations[columns.name]
    return table.select(
        *(pl.col(role).alias(columns.dim(role)) for role in columns.joined),
        *(pl.col(role).alias(landing(columns.dim(role))) for role in columns.added),
    )


def landed(mapping: pl.LazyFrame, columns: program.JoinColumns) -> pl.LazyFrame:
    """*mapping* at the coordinates it lands on: the kept dimensions and the added ones, under their names."""
    kept = tuple(columns.dim(role) for role in columns.kept)
    return mapping.select(*kept, *(pl.col(landing(d)).alias(d) for d in columns.added_dims))


def walk_join(
    table: pl.LazyFrame,
    mapping: pl.LazyFrame,
    columns: program.JoinColumns,
    have: Sequence[str],
    carried: Sequence[str] = (),
) -> tuple[pl.LazyFrame, tuple[str, ...]]:
    """*table* traded through *mapping*: one inner equi-join, and the dimensions the result is over.

    The result keeps *have* less the dropped dimensions, gains the added ones, and
    keeps *carried*. A self-map drops and adds one dimension, so the two are
    traded in a single select.
    """
    gained = columns.added_dims
    keep = [d for d in have if d not in columns.dropped_dims]
    traded = table.join(mapping, on=list(columns.joined_dims), how='inner').select(
        *keep, *(pl.col(landing(d)).alias(d) for d in gained), *carried
    )
    return traded, (*keep, *gained)


# ---------------------------------------------------------------------------
# a partition
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Grouping:
    """A dimension ranked inside the groups a partition makes — what ``shift``, ``sum_back`` and ``position`` count along.

    A coordinate in no group has no row in [`table`][], so a partitioned call
    reads only grouped coordinates.

    Attributes:
        dimension: The dimension stepped along.
        joined: The partition's other key dimensions, which the operand carries.
        groups: The group-making columns, one per group column, under
            [`group_column`][].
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
    def whole(cls, attached: AttachedSources, dimension: str) -> Grouping:
        """*dimension* as one group, so an unpartitioned call reads the same table shape."""
        table = attached.dimensions[dimension].table.with_columns(
            pl.col(POSITION).alias(GROUP_RANK),
            pl.lit(attached.dimensions[dimension].size, dtype=pl.Int64).alias(GROUP_SIZE),
        )
        return cls(dimension, (), (), (), table)

    @classmethod
    def of(cls, attached: AttachedSources, partition: program.Partition) -> Grouping:
        """Rank the dimension *partition* steps along inside the groups its ``within=`` columns make."""
        dimension = partition.along_dim
        joined = partition.joined_dims
        groups = tuple(group_column(role) for role in partition.grouped)
        rows = attached.relations[partition.name].select(
            pl.col(partition.along).alias(LABEL),
            *(pl.col(role).alias(dim) for role, dim in zip(partition.joined, joined, strict=True)),
            *(pl.col(role).alias(column) for role, column in zip(partition.grouped, groups, strict=True)),
        )
        key = [*joined, *groups]
        table = (
            attached.dimensions[dimension]
            .table.join(rows, on=LABEL, how='inner')
            .with_columns(
                (pl.col(POSITION).rank('ordinal').over(key) - 1).cast(pl.Int64).alias(GROUP_RANK),
                pl.len().over(key).cast(pl.Int64).alias(GROUP_SIZE),
            )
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

    @property
    def partial(self) -> bool:
        """Whether a coordinate can be in no group."""
        return bool(self.groups)

    def placed(self) -> pl.LazyFrame:
        """The coordinates the partition places in some group, under [`keys`][]; the rest build no row."""
        return self.table.select(pl.col(LABEL).alias(self.dimension), *self.joined).unique()

    def column_of(self, dim: str) -> str | None:
        """The group column carrying *dim*'s labels, or ``None`` where the partition does not group into it.

        Where two group columns are over one dimension, the first declared carries it.
        """
        return next((column for column, over in zip(self.groups, self.grouped, strict=True) if over == dim), None)
