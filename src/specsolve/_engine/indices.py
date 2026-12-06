"""Contiguous solver indices for a coordinate product narrowed by a condition.

``COL`` is the solver's column index and ``ROW`` its row index, so two
builds of one model must agree on every solver index
(docs/development/architecture.md, "The relational lane").
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

import polars as pl

from specsolve._collect import collected
from specsolve._engine.conditions import narrowed
from specsolve._engine.scope import UNIT, join_on, position_column

if TYPE_CHECKING:
    from collections.abc import Sequence

    from mathspec import program

    from specsolve._engine.scope import Scope
    from specsolve._engine.terms import Presence


@dataclass(frozen=True)
class Indexed:
    """One entry's indexed table, and the contiguous run of solver indices it owns."""

    table: pl.LazyFrame
    start: int
    height: int

    def share(self, values: pl.Series) -> pl.Series:
        """This entry's share of a solver vector — a slice, never a join."""
        return values.slice(self.start, self.height)

    def valued(self, dims: tuple[str, ...], values: pl.Series) -> pl.LazyFrame:
        """``(dims…, values.name)``: each coordinate beside its [`share`][] of *values*, in index order.

        Projected after the share is attached, never ``select(*dims)`` first:
        with no dimensions that keeps no column, and polars gives a table with
        no columns no rows, so a scalar's one value would be lost. A share of the
        wrong length raises rather than padding with nulls.
        """
        return self.table.with_columns(self.share(values)).select(*dims, values.name)


def table(
    scope: Scope,
    dims: tuple[str, ...],
    where: program.Mask | None,
    index: str,
    start: int,
    presences: Sequence[Presence] = (),
) -> pl.DataFrame:
    """The coordinate product of *dims* narrowed by *where*, with a contiguous *index* from *start*.

    The index is row-major over the dimensions' positions, so it is the
    solver's own index with no remapping. *presences* are the
    variable presences that narrow a constraint's rows; which
    rows they remove is unknown until data is read, so they take the counted
    path.

    Returns:
        ``(dims…, index)`` in that column order and in index order; the next
        free index is ``start`` plus its height, each column in one chunk, so
        a table laid out against it is written as one parquet row group
        rather than one per chunk the cross join left. With no dimensions it is
        ``([`UNIT`][], index)``, the column a reader keys a scalar on, since selecting
        nothing drops the empty product's one row.
    """
    if where is not None and not presences:
        read = tuple(d for d in dims if d in where.dims)
        if read and len(read) < len(dims):
            factored = _factored(scope, dims, read, where, index, start)
            if factored is not None:
                return factored

    surviving = _survivors(scope, dims, where)
    for presence in presences:
        surviving = presence.narrow(surviving, presence.joined_on or ())

    dropped = where is not None or bool(presences)
    numbering = _row_major(scope, dims)
    if not dropped:
        numbering = pl.lit(start, dtype=pl.Int64) + numbering
    position = '#position' if dropped else index
    materialised = in_position_order(
        surviving.select(*(dims or (UNIT,)), numbering.alias(position)).pipe(collected),
        position,
    )
    if not dropped and dims:
        materialised.replace_column(materialised.get_column_index(index), materialised.get_column(index).set_sorted())
        return materialised.rechunk()
    if dropped:
        materialised = materialised.with_row_index(index, offset=start).with_columns(pl.col(index).cast(pl.Int64))
    return materialised.select(*(dims or (UNIT,)), pl.col(index).set_sorted()).rechunk()


def _survivors(scope: Scope, dims: tuple[str, ...], where: program.Mask | None) -> pl.LazyFrame:
    """The coordinates of *dims* the condition keeps, built from the dimensions it reads crossed with the ones it leaves free.

    A condition over some of the dimensions is evaluated on their product only,
    so the full product is never built where the condition leaves a dimension
    free in the middle of the order; dimensions sorted by name put one there,
    as ``snapshot`` in ``(node, snapshot, tech)`` under a condition over
    ``(node, tech)``. The rows come out of order, which the caller's numbering
    sorts.
    """
    free = tuple(d for d in dims if where is not None and d not in where.dims)
    if not free or len(free) == len(dims):
        return narrowed(scope, dims, where)
    read = tuple(d for d in dims if d not in free)
    return narrowed(scope, read, where).join(scope.product(free), how='cross')


def renumbered(kept: pl.DataFrame, dims: tuple[str, ...], index: str, start: int) -> pl.DataFrame:
    """*kept*, some rows of an indexed table still in index order, numbered again from *start*."""
    return (
        kept.drop(index)
        .with_row_index(index, offset=start)
        .select(*(dims or (UNIT,)), pl.col(index).cast(pl.Int64).set_sorted())
    )


def from_positions(scope: Scope, dims: tuple[str, ...], positions: pl.Series, index: str, start: int) -> pl.DataFrame:
    """[`table`][]'s answer for the coordinates at *positions* in the product of *dims*, ascending, numbered from *start*.

    Each label is read off its dimension at the coordinate's position, so the
    product the coordinates lie in is never formed: a constraint that a
    variable narrowed by its ``where:`` cuts to half its coordinates holds half
    the table, not the whole of it first. Over no dimensions [`table`][] keys
    the one row itself.
    """
    assert dims, 'an entry over no dimensions is one row, which table() indexes'
    columns: list[pl.Series] = []
    stride = scope.data.size(dims)
    for d in dims:
        held = scope.data.dimensions[d]
        stride //= held.size
        columns.append(held.labels.gather((positions // stride) % held.size).alias(d))
    numbered = pl.int_range(start, start + positions.len(), dtype=pl.Int64, eager=True).alias(index)
    return pl.DataFrame([*columns, numbered.set_sorted()])


def narrowed_by(
    indexed: pl.DataFrame, dims: tuple[str, ...], index: str, start: int, presences: Sequence[Presence]
) -> pl.DataFrame:
    """*indexed*, as [`table`][] indexed a ``where`` without *presences*, narrowed by them and numbered again from *start*.

    The table [`table`][] gives with the presences, without reading the
    ``where`` a second time: both number the survivors in position order, and
    *indexed*'s index already runs in it.
    """
    surviving = indexed.lazy()
    for presence in presences:
        surviving = presence.narrow(surviving, presence.joined_on or ())
    return renumbered(in_position_order(surviving.pipe(collected), index), dims, index, start)


def nothing(scope: Scope, dims: tuple[str, ...], index: str) -> pl.DataFrame:
    """[`table`][]'s answer for an entry that holds no row, read without a query: no row, in its columns and dtypes.

    With no dimensions that is ``([`UNIT`][], index)``, as [`table`][] keys a scalar.
    """
    schema = {d: scope.data.dimensions[d].dtype for d in dims} if dims else {UNIT: pl.Int64}
    return pl.DataFrame(schema=schema | {index: pl.Int64})


def _factored(
    scope: Scope,
    dims: tuple[str, ...],
    read: tuple[str, ...],
    where: program.Mask,
    index: str,
    start: int,
) -> pl.DataFrame | None:
    """Solver indices for a condition that reads the *read* dimensions and leaves the rest of *dims* free.

    The survivors are the full product of the free dimensions against one set
    of surviving coordinates of the read ones, wherever each stands in *dims*.
    So the index is counted on that set alone ([`_offsets`][]) and the rows are
    laid out in index order by joins that keep it ([`_in_index_order`][]): no
    order of the dimensions' names costs a sort of the full product.
    [`in_position_order`][] verifies the order. ``None`` when nothing survives,
    for the counted path to answer.
    """
    rank = '#rank'
    survivors = (
        narrowed(scope, read, where)
        .sort([position_column(d) for d in read])
        .select(*read)
        .with_row_index(rank)
        .pipe(collected)
    )
    if survivors.height == 0:
        return None
    offsets = _offsets(scope, dims, read, survivors, rank, start)
    free = [d for d in dims if d not in read]
    numbered = pl.col(_BASE) + pl.sum_horizontal(
        pl.col(position_column(d)).cast(pl.Int64) * pl.col(_multiplier(d)) for d in free
    )
    indexed = _in_index_order(scope, dims, read, offsets).select(*dims, numbered.alias(index)).pipe(collected)
    return in_position_order(indexed, index).with_columns(pl.col(index).set_sorted()).rechunk()


_BASE = '#base'


def _multiplier(dim: str) -> str:
    """The column of [`_offsets`][] that a free *dim*'s position is multiplied by."""
    return f'#multiplier {dim}'


def _offsets(
    scope: Scope, dims: tuple[str, ...], read: tuple[str, ...], survivors: pl.DataFrame, rank: str, start: int
) -> pl.DataFrame:
    """Each surviving coordinate of the *read* dimensions, beside what the indices of its rows are counted from.

    *survivors* is distinct and in row-major order, *rank* numbering it. A
    row's index is *start* plus how many rows precede it, counted one
    dimension at a time along *dims*. A read dimension adds the survivors that
    agree on the read dimensions before it and come earlier in its own; a free
    dimension adds its position times the survivors that agree on the read
    dimensions before it. Each count is scaled by the size of the free
    dimensions after it. ``_BASE`` holds what the read dimensions add, and
    [`_multiplier`][] a free dimension's factor, so the full product needs no
    count of its own.
    """
    ranked = pl.col(rank).cast(pl.Int64)
    seen: tuple[str, ...] = ()
    base = pl.lit(start, dtype=pl.Int64)
    multipliers = []
    for i, d in enumerate(dims):
        after = math.prod(scope.data.dimensions[f].size for f in dims[i + 1 :] if f not in read)
        if d in read:
            earlier = ranked.min().over(seen) if seen else pl.lit(0, dtype=pl.Int64)
            seen = (*seen, d)
            base = base + (ranked.min().over(seen) - earlier) * after
        else:
            agreeing = pl.len().over(seen) if seen else pl.len()
            multipliers.append((agreeing.cast(pl.Int64) * after).alias(_multiplier(d)))
    return survivors.select(*read, base.alias(_BASE), *multipliers)


def _in_index_order(scope: Scope, dims: tuple[str, ...], read: tuple[str, ...], offsets: pl.DataFrame) -> pl.LazyFrame:
    """Every surviving row of *dims*, with its positions and *offsets*, in row-major order.

    Built one run of consecutive read or free dimensions at a time: a free run
    is crossed with its product, and a read run joined with the survivors'
    distinct coordinates up to it, on the read dimensions before it. Each join
    keeps its left side's order, then its right's; left to polars, a cross
    join loops over its larger side outermost, so the order would follow the
    sizes.
    """
    out: pl.LazyFrame | None = None
    seen: tuple[str, ...] = ()
    for is_read, run in itertools.groupby(dims, key=lambda d: d in read):
        on = seen if is_read else ()
        if is_read:
            seen = (*seen, *run)
            part = offsets.lazy() if seen == read else offsets.lazy().select(*seen).unique(maintain_order=True)
        else:
            part = scope.product(tuple(run))
        out = part if out is None else join_on(out, part, on, 'inner', maintain_order='left_right')
    assert out is not None, 'a factored table has a read and a free dimension'
    return out


def _row_major(scope: Scope, dims: tuple[str, ...]) -> pl.Expr:
    """[`Scope.row_major`][] over a product table, which carries its positions."""
    return scope.row_major(dims, lambda d: pl.col(position_column(d)))


def in_position_order(materialised: pl.DataFrame, position: str) -> pl.DataFrame:
    """The table ordered by *position*, sorted only when the engine emitted another order."""
    if materialised.get_column(position).is_sorted():
        return materialised
    return materialised.sort(position)
