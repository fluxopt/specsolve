"""The coordinates a condition admits, and contiguous solver indices for them.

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
from specsolve._engine.scope import join_on
from specsolve._engine.terms import Presence, where_present
from specsolve._names import InternalColumn

if TYPE_CHECKING:
    from collections.abc import Sequence

    from mathspec import program

    from specsolve._engine.scope import Scope


@dataclass(frozen=True)
class Placement:
    """Where one entry sits in the solver's vector: its index table, and the contiguous run of solver indices it owns.

    Attributes:
        dims: The entry's dimensions, in the order it declares them.
        table: ``(dims…, index)`` in index order, one row per coordinate the
            entry is built at; ``([`InternalColumn.UNIT`][], index)`` for an entry over no
            dimensions.
        start: The first solver index of the run.
        height: How many indices the run holds.
        present: Where the entry is built, or ``None`` at every coordinate of
            its dimensions. Keyed by as few dimensions as say it, the
            coordinates in row-major order: the entry holds each of them at
            every coordinate of its other dimensions.
    """

    dims: tuple[str, ...]
    table: pl.LazyFrame
    start: int
    height: int
    present: Presence | None

    @property
    def dense(self) -> bool:
        """Whether the entry is built at every coordinate, so a coordinate's index is ``start`` plus its row-major position."""
        return self.present is None

    def share(self, values: pl.Series) -> pl.Series:
        """This entry's share of a solver vector — a slice, never a join."""
        return values.slice(self.start, self.height)

    def by_coordinate(self, values: pl.Series) -> pl.LazyFrame:
        """``(dims…, values.name)``: each coordinate beside its [`share`][] of *values*, in index order.

        Projected after the share is attached, never ``select(*dims)`` first:
        with no dimensions that keeps no column, and polars gives a table with
        no columns no rows, so a scalar's one value would be lost. A share of the
        wrong length raises rather than padding with nulls.
        """
        return self.table.with_columns(self.share(values)).select(*self.dims, values.name)


def admitted(scope: Scope, dims: tuple[str, ...], condition: program.Mask) -> pl.DataFrame:
    """The coordinates of *dims* that *condition* admits, in row-major order, read once per scope.

    Every reader of one condition over one tuple of dimensions is handed the
    same table: an entry's index, a variable's presence and a ``cases:``
    region's claim. A condition that leaves some of the dimensions free is
    read over the ones it reads alone, and its survivors crossed with the
    free ones in order ([`_in_index_order`][]): the full product is never
    built to be filtered, wherever the free dimensions stand.

    Returns:
        ``(dims…)``, or ``([`InternalColumn.UNIT`][])`` over no dimensions, each column in
        one chunk.
    """
    key = (condition, dims)
    if key not in scope.admitted:
        condition_dims = _condition_dims(dims, condition)
        if condition_dims and len(condition_dims) < len(dims):
            scope.admitted[key] = _spread(scope, dims, condition_dims, admitted(scope, condition_dims, condition))
        else:
            keys, position = dims or (InternalColumn.UNIT,), InternalColumn.ENTRY_POSITION
            kept = narrowed(scope, dims, condition).select(*keys, _position(scope, dims).alias(position))
            scope.admitted[key] = in_position_order(kept.pipe(collected), position).select(*keys).rechunk()
    return scope.admitted[key]


def table(
    scope: Scope,
    dims: tuple[str, ...],
    condition: program.Mask | None,
    index: str,
    start: int,
    presences: Sequence[Presence] = (),
) -> pl.DataFrame:
    """The coordinates of *dims* that *condition* admits and every one of *presences* holds, with a contiguous *index* from *start*.

    The index is row-major over the dimensions' positions, so it is the
    solver's own index with no remapping. The rows are numbered in that order:
    [`admitted`][] hands them over in it, and with no *condition* the product is
    built in it and [`in_position_order`][] verifies it on each row's
    position, which with nothing to narrow the product is the index.
    *presences* are the variable presences that narrow a constraint's rows;
    which rows they remove is unknown until data is read, so the survivors
    are put back in order by the number they had before. Where *condition*
    and *presences* together read only some of the dimensions, the survivors
    are found over those and crossed with the others in order: the full
    product is never built to be narrowed.

    Returns:
        ``(dims…, index)`` in that column order and in index order; the next
        free index is ``start`` plus its height, each column in one chunk, so
        a table of values by coordinate on it is written as one parquet row group
        rather than one per chunk the cross join left. With no dimensions it is
        ``([`InternalColumn.UNIT`][], index)``, the column a reader keys a scalar on, since selecting
        nothing drops the empty product's one row.
    """
    keys, position = dims or (InternalColumn.UNIT,), InternalColumn.ENTRY_POSITION
    condition_dims = _condition_dims(dims, condition, presences)
    if presences and condition_dims and len(condition_dims) < len(dims):
        kept = table(scope, condition_dims, condition, position, 0, presences).select(*condition_dims)
        return _numbered(_spread(scope, dims, condition_dims, kept), dims, index, start)
    if condition is None and not presences:
        numbers = pl.lit(start, dtype=pl.Int64) + _position(scope, dims)
        numbered = scope.product(dims).select(*keys, numbers.alias(index)).pipe(collected)
        return in_position_order(numbered, index).with_columns(pl.col(index).set_sorted()).rechunk()
    if condition is None:
        placed = scope.product(dims).select(*keys, _position(scope, dims).alias(position))
    else:
        kept = admitted(scope, dims, condition)
        if not presences:
            return _numbered(kept, dims, index, start)
        placed = kept.lazy().with_columns(pl.int_range(pl.len(), dtype=pl.Int64).alias(position))
    surviving = where_present(placed, presences).pipe(collected)
    return _numbered(in_position_order(surviving, position), dims, index, start)


def placement(
    scope: Scope,
    of: tuple[str, object],
    dims: tuple[str, ...],
    condition: program.Mask | None,
    table: pl.DataFrame,
    start: int,
) -> Placement:
    """Entry *of*'s [`Placement`][] over *table*, which [`table`][] built for it from *start* under *condition*, or [`nothing`][].

    Its presence is the coordinates *condition* admits over the dimensions it
    reads ([`admitted`][], read already), where those crossed with the other
    dimensions are all the entry holds. An entry that a presence narrowed
    further, or whose condition reads every dimension, is keyed by them all.
    A scalar's marker is its [`InternalColumn.UNIT`][] column renamed, never a ``pl.lit()``:
    a select of literals alone is length 1, so an absent scalar would come
    back present.
    """
    height = table.height
    if height == scope.attached.product_size(dims):
        return Placement(dims, table.lazy(), start, height, None)
    condition_dims = _condition_dims(dims, condition)
    if condition_dims and len(condition_dims) < len(dims):
        assert condition is not None
        kept = admitted(scope, condition_dims, condition)
        if kept.height * scope.attached.product_size(tuple(d for d in dims if d not in condition_dims)) == height:
            return Placement(dims, table.lazy(), start, height, Presence(kept.lazy(), condition_dims, of=of))
    coordinates = (
        table.select(*dims) if dims else table.select(pl.col(InternalColumn.UNIT).alias(InternalColumn.PRESENT))
    )
    return Placement(dims, table.lazy(), start, height, Presence(coordinates.lazy(), dims, of=of))


def _numbered(ordered: pl.DataFrame, dims: tuple[str, ...], index: str, start: int) -> pl.DataFrame:
    """*ordered*'s coordinates with *index* numbering its rows from *start*, each column in one chunk."""
    numbers = pl.int_range(start, start + pl.len(), dtype=pl.Int64).set_sorted().alias(index)
    return ordered.select(*(dims or (InternalColumn.UNIT,)), numbers).rechunk()


def nothing(scope: Scope, dims: tuple[str, ...], index: str) -> pl.DataFrame:
    """[`table`][]'s answer for an entry that holds no row, read without a query: no row, in its columns and dtypes.

    With no dimensions that is ``([`InternalColumn.UNIT`][], index)``, as [`table`][] keys a scalar.
    """
    schema = {d: scope.attached.dimensions[d].dtype for d in dims} if dims else {InternalColumn.UNIT: pl.Int64}
    return pl.DataFrame(schema=schema | {index: pl.Int64})


def _condition_dims(
    dims: tuple[str, ...], condition: program.Mask | None, presences: Sequence[Presence] = ()
) -> tuple[str, ...]:
    """The dimensions of *dims* that *condition* or one of *presences* reads: an entry's rows differ along no other."""
    reads = {d for x in presences for d in x.join_columns} | set(condition.dims if condition is not None else ())
    return tuple(d for d in dims if d in reads)


def _spread(
    scope: Scope, dims: tuple[str, ...], condition_dims: tuple[str, ...], survivors: pl.DataFrame
) -> pl.DataFrame:
    """Every coordinate of *dims* whose *condition_dims* coordinates are among *survivors*, in row-major order, each column in one chunk."""
    position = InternalColumn.ENTRY_POSITION
    placed = _in_index_order(scope, dims, condition_dims, survivors).select(
        *dims, _position(scope, dims).alias(position)
    )
    return in_position_order(placed.pipe(collected), position).select(*dims).rechunk()


def _in_index_order(
    scope: Scope, dims: tuple[str, ...], condition_dims: tuple[str, ...], survivors: pl.DataFrame
) -> pl.LazyFrame:
    """Every row of *dims* whose *condition_dims* coordinates are among *survivors*, with its positions, in row-major order.

    *survivors* is distinct and in row-major order. Built one run of
    consecutive condition or free dimensions at a time: a free run is crossed
    with its product, and a condition run joined with the survivors' distinct
    coordinates up to it, on the condition dimensions before it. Each join keeps
    its left side's order, then its right's; left to polars, a cross join
    loops over its larger side outermost, so the order would follow the sizes.
    """
    out: pl.LazyFrame | None = None
    seen: tuple[str, ...] = ()
    for in_condition, dimensions in itertools.groupby(dims, key=lambda d: d in condition_dims):
        run = tuple(dimensions)
        on = seen if in_condition else ()
        if in_condition:
            seen = (*seen, *run)
            part = survivors.lazy().select(
                *seen, *(scope.position_of(d).alias(InternalColumn.POSITION_OF.of(d)) for d in run)
            )
            if seen != condition_dims:
                part = part.unique(maintain_order=True)
        else:
            part = scope.product(run)
        out = part if out is None else join_on(out, part, on, 'inner', maintain_order='left_right')
    assert out is not None, 'a table with a condition and a free dimension has a run of each'
    return out


def _position(scope: Scope, dims: tuple[str, ...]) -> pl.Expr:
    """Each coordinate's [position][specsolve._attached.Positions] over a product table, which carries its dimensions' positions."""
    return scope.attached.positions(dims).of(lambda d: pl.col(InternalColumn.POSITION_OF.of(d)))


def in_position_order(materialised: pl.DataFrame, position: str) -> pl.DataFrame:
    """The table ordered by *position*, sorted only when the engine emitted another order."""
    if materialised.get_column(position).is_sorted():
        return materialised
    return materialised.sort(position)
