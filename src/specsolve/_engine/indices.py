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

from specsolve._attached import row_major
from specsolve._collect import collected
from specsolve._engine.conditions import narrowed
from specsolve._engine.scope import UNIT, join_on, position_column
from specsolve._engine.terms import PRESENT, Presence, where_present

if TYPE_CHECKING:
    from collections.abc import Sequence

    from mathspec import program

    from specsolve._engine.scope import Scope


#: The fewest indices an entry holds for [`placed`][] to find a row by its
#: rank. Under it, a join against the index table costs no more and is a
#: smaller query to plan (#2339).
_RANKED_FROM = 10_000


@dataclass(frozen=True)
class Indexed:
    """One entry's index table, and the contiguous run of solver indices it owns.

    Attributes:
        dims: The entry's dimensions, in the order it declares them.
        table: ``(dims…, index)`` in index order, one row per coordinate the
            entry is built at; ``([`UNIT`][], index)`` for an entry over no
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

    def valued(self, values: pl.Series) -> pl.LazyFrame:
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
        ``(dims…)``, or ``([`UNIT`][])`` over no dimensions, each column in
        one chunk.
    """
    key = (condition, dims)
    if key not in scope.admitted:
        read = tuple(d for d in dims if d in condition.dims)
        if read and len(read) < len(dims):
            kept = _in_index_order(scope, dims, read, admitted(scope, read, condition))
        else:
            kept = narrowed(scope, dims, condition)
        keys, position = dims or (UNIT,), '#position'
        placed = kept.select(*keys, _row_major(scope, dims).alias(position)).pipe(collected)
        scope.admitted[key] = in_position_order(placed, position).select(*keys).rechunk()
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
    are put back in order by the number they had before.

    Returns:
        ``(dims…, index)`` in that column order and in index order; the next
        free index is ``start`` plus its height, each column in one chunk, so
        a table laid out against it is written as one parquet row group
        rather than one per chunk the cross join left. With no dimensions it is
        ``([`UNIT`][], index)``, the column a reader keys a scalar on, since selecting
        nothing drops the empty product's one row.
    """
    keys, position = dims or (UNIT,), '#position'
    if condition is None and not presences:
        numbers = pl.lit(start, dtype=pl.Int64) + _row_major(scope, dims)
        numbered = scope.product(dims).select(*keys, numbers.alias(index)).pipe(collected)
        return in_position_order(numbered, index).with_columns(pl.col(index).set_sorted()).rechunk()
    if condition is None:
        placed = scope.product(dims).select(*keys, _row_major(scope, dims).alias(position))
    else:
        kept = admitted(scope, dims, condition)
        if not presences:
            return _numbered(kept, dims, index, start)
        placed = kept.lazy().with_columns(pl.int_range(pl.len(), dtype=pl.Int64).alias(position))
    surviving = where_present(placed, presences).pipe(collected)
    return _numbered(in_position_order(surviving, position), dims, index, start)


def indexed(
    scope: Scope,
    of: tuple[str, object],
    dims: tuple[str, ...],
    condition: program.Mask | None,
    table: pl.DataFrame,
    start: int,
) -> Indexed:
    """Entry *of*'s [`Indexed`][] over *table*, which [`table`][] built for it from *start* under *condition*, or [`nothing`][].

    Its presence is the coordinates *condition* admits over the dimensions it
    reads ([`admitted`][], read already), where those crossed with the other
    dimensions are all the entry holds. An entry that a presence narrowed
    further, or whose condition reads every dimension, is keyed by them all.
    A scalar's marker is its [`UNIT`][] column renamed, never a ``pl.lit()``:
    a select of literals alone is length 1, so an absent scalar would come
    back present.
    """
    height = table.height
    if height == scope.attached.product_size(dims):
        return Indexed(dims, table.lazy(), start, height, None)
    read = tuple(d for d in dims if condition is not None and d in condition.dims)
    if read and len(read) < len(dims):
        assert condition is not None
        kept = admitted(scope, read, condition)
        if kept.height * scope.attached.product_size(tuple(d for d in dims if d not in read)) == height:
            return Indexed(dims, table.lazy(), start, height, Presence(kept.lazy(), read, of=of))
    coordinates = table.select(*dims) if dims else table.select(pl.col(UNIT).alias(PRESENT))
    return Indexed(dims, table.lazy(), start, height, Presence(coordinates.lazy(), dims, of=of))


def survivors(scope: Scope, held: Indexed) -> tuple[tuple[str, ...], int] | None:
    """The dimensions *held*'s presence is keyed by and how many of their coordinates it keeps, where they count as one dimension.

    ``((), 1)`` for an entry built at every coordinate. Any other is the
    kept coordinates crossed with every coordinate of its other dimensions,
    in row-major order, so where the key dimensions stand next to each other
    they count as one dimension whose positions are the kept coordinates'
    ranks. ``None`` where they do not, and for an entry over no dimension
    that is not built.
    """
    if held.present is None:
        return (), 1
    keys = held.present.keys
    if not keys or held.dims[held.dims.index(keys[0]) :][: len(keys)] != keys:
        return None
    return keys, held.height // scope.attached.product_size(tuple(d for d in held.dims if d not in keys))


def placed(scope: Scope, held: Indexed, table: pl.LazyFrame, index: str) -> pl.LazyFrame:
    """*table*, which holds every dimension of *held*, beside the *index* each row lands on, without the rows *held* is not built at.

    The index is computed from the row's own coordinate where it can be. At
    every coordinate it is the row-major position. Under a presence keyed by
    dimensions next to each other, those count as one dimension
    ([`survivors`][]), and a row's position in it is its rank among the kept
    coordinates: a join against those few rows, not against the index table,
    which holds each of them once per coordinate of the other dimensions. Any
    other entry joins its index table, and so does one that holds fewer than
    [`_RANKED_FROM`][] indices.
    [`tidy_sources`][specsolve._sources.tidy_sources] admits no label outside
    its dimension, so every coordinate *table* carries is one the entry's
    dimensions hold, as the join would find.
    """
    run = survivors(scope, held)
    if run is None or (run[0] and held.height < _RANKED_FROM):
        return join_on(held.table, table, held.dims, 'inner')
    keys, kept = run
    start = pl.lit(held.start, dtype=pl.Int64)
    if not keys:
        return table.with_columns((start + scope.row_major(held.dims, scope.position_of)).alias(index))
    assert held.present is not None
    rank = '#rank'
    ranked = held.present.table.select(*keys).with_row_index(rank)
    first = held.dims.index(keys[0])
    before, after = held.dims[:first], held.dims[first + len(keys) :]
    size = {d: scope.attached.dimensions[d].size for d in (*before, *after)}
    sizes = [*(size[d] for d in before), kept, *(size[d] for d in after)]
    positions = [*map(scope.position_of, before), pl.col(rank).cast(pl.Int64), *map(scope.position_of, after)]
    numbered = join_on(table, ranked, keys, 'inner').with_columns((start + row_major(sizes, positions)).alias(index))
    return numbered.drop(rank)


def _numbered(ordered: pl.DataFrame, dims: tuple[str, ...], index: str, start: int) -> pl.DataFrame:
    """*ordered*'s coordinates with *index* numbering its rows from *start*, each column in one chunk."""
    numbers = pl.int_range(start, start + pl.len(), dtype=pl.Int64).set_sorted().alias(index)
    return ordered.select(*(dims or (UNIT,)), numbers).rechunk()


def nothing(scope: Scope, dims: tuple[str, ...], index: str) -> pl.DataFrame:
    """[`table`][]'s answer for an entry that holds no row, read without a query: no row, in its columns and dtypes.

    With no dimensions that is ``([`UNIT`][], index)``, as [`table`][] keys a scalar.
    """
    schema = {d: scope.attached.dimensions[d].dtype for d in dims} if dims else {UNIT: pl.Int64}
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
            part = survivors.lazy().select(*seen, *(scope.position_of(d).alias(position_column(d)) for d in run))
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
