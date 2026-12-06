"""Contiguous solver indices for a coordinate product narrowed by a condition.

``COL`` is the solver's column index and ``ROW`` its row index, so two
builds of one model must agree on every solver index
(docs/development/architecture.md, "The relational lane").
"""

from __future__ import annotations

import itertools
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
    solver's own index with no remapping. The rows are built in that order
    ([`_kept`][]), so a row's index is its number: [`in_position_order`][]
    verifies the order on each row's position in the full product, the one
    rule every row has whatever narrowed it, and with nothing to narrow the
    full product that position is the index. *presences* are the variable
    presences that narrow a constraint's rows; which rows they remove is
    unknown until data is read.

    Returns:
        ``(dims…, index)`` in that column order and in index order; the next
        free index is ``start`` plus its height, each column in one chunk, so
        a table laid out against it is written as one parquet row group
        rather than one per chunk the cross join left. With no dimensions it is
        ``([`UNIT`][], index)``, the column a reader keys a scalar on, since selecting
        nothing drops the empty product's one row.
    """
    kept = _kept(scope, dims, where)
    for presence in presences:
        kept = presence.narrow(kept, presence.joined_on or ())
    whole = where is None and not presences
    position = index if whole else '#position'
    offset = pl.lit(start if whole else 0, dtype=pl.Int64)
    ordered = in_position_order(
        kept.select(*(dims or (UNIT,)), (offset + _row_major(scope, dims)).alias(position)).pipe(collected), position
    )
    if whole:
        return ordered.with_columns(pl.col(index).set_sorted()).rechunk()
    return numbered(ordered, dims, index, start)


def _kept(scope: Scope, dims: tuple[str, ...], where: program.Mask | None) -> pl.LazyFrame:
    """The coordinates of *dims* the condition keeps, with their positions, in row-major order.

    A condition that leaves some of the dimensions free is evaluated on the
    product of the ones it reads alone, and its survivors crossed with the
    free ones in order ([`_in_index_order`][]): the full product is never
    built to be filtered, wherever the free dimensions stand.
    """
    if where is None:
        return scope.product(dims)
    read = tuple(d for d in dims if d in where.dims)
    if not read or len(read) == len(dims):
        return narrowed(scope, dims, where)
    positions = [position_column(d) for d in read]
    survivors = narrowed(scope, read, where).select(*read, *positions).sort(positions).pipe(collected)
    return _in_index_order(scope, dims, read, survivors)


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
    return numbered(in_position_order(surviving.pipe(collected), index), dims, index, start)


def numbered(ordered: pl.DataFrame, dims: tuple[str, ...], index: str, start: int) -> pl.DataFrame:
    """*ordered*'s coordinates with *index* numbering its rows from *start*, each column in one chunk."""
    numbers = pl.int_range(start, start + pl.len(), dtype=pl.Int64).set_sorted().alias(index)
    return ordered.select(*(dims or (UNIT,)), numbers).rechunk()


def nothing(scope: Scope, dims: tuple[str, ...], index: str) -> pl.DataFrame:
    """[`table`][]'s answer for an entry that holds no row, read without a query: no row, in its columns and dtypes.

    With no dimensions that is ``([`UNIT`][], index)``, as [`table`][] keys a scalar.
    """
    schema = {d: scope.data.dimensions[d].dtype for d in dims} if dims else {UNIT: pl.Int64}
    return pl.DataFrame(schema=schema | {index: pl.Int64})


def _in_index_order(
    scope: Scope, dims: tuple[str, ...], read: tuple[str, ...], survivors: pl.DataFrame
) -> pl.LazyFrame:
    """Every row of *dims* whose *read* coordinates are among *survivors*, with its positions, in row-major order.

    *survivors* is distinct and in row-major order. Built one run of
    consecutive read or free dimensions at a time: a free run is crossed with
    its product, and a read run joined with the survivors' distinct
    coordinates up to it, on the read dimensions before it. Each join keeps
    its left side's order, then its right's; left to polars, a cross join
    loops over its larger side outermost, so the order would follow the sizes.
    """
    out: pl.LazyFrame | None = None
    seen: tuple[str, ...] = ()
    for is_read, dimensions in itertools.groupby(dims, key=lambda d: d in read):
        run = tuple(dimensions)
        on = seen if is_read else ()
        if is_read:
            seen = (*seen, *run)
            part = survivors.lazy().select(*seen, *(position_column(d) for d in run))
            if seen != read:
                part = part.unique(maintain_order=True)
        else:
            part = scope.product(run)
        out = part if out is None else join_on(out, part, on, 'inner', maintain_order='left_right')
    assert out is not None, 'a table with a read and a free dimension has a run of each'
    return out


def _row_major(scope: Scope, dims: tuple[str, ...]) -> pl.Expr:
    """[`Scope.row_major`][] over a product table, which carries its positions."""
    return scope.row_major(dims, lambda d: pl.col(position_column(d)))


def in_position_order(materialised: pl.DataFrame, position: str) -> pl.DataFrame:
    """The table ordered by *position*, sorted only when the engine emitted another order."""
    if materialised.get_column(position).is_sorted():
        return materialised
    return materialised.sort(position)
