"""How a loaded model becomes one with other rows and columns: which go, which come, and where each one is after. Imports no solver."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any

import numpy as np
import polars as pl

from specsolve._names import InternalColumn

if TYPE_CHECKING:
    from specsolve._sinks.tables import Floats, Ints, SinkTables


@dataclass(frozen=True)
class Order:
    """Where the solver has the tables' columns, or their rows: it adds a new one last, and the tables have it with its entry.

    Both are ``None`` where each index is the same in the two.
    """

    #: The tables' index at each of the solver's.
    in_tables: Ints | None = None
    #: The solver's index at each of the tables'.
    in_solver: Ints | None = None

    @classmethod
    def of(cls, in_tables: Ints) -> Order:
        """The order with *in_tables*."""
        if np.array_equal(in_tables, np.arange(in_tables.size)):
            return cls()
        return cls(in_tables, _found(in_tables, in_tables.size))


def taken(values: Any, at: Ints | None) -> Any:  # pyrefly: ignore[explicit-any] — a solver hands back its own array type
    """*values* at each of *at*, and as they are where either is ``None``."""
    return values if values is None or at is None else np.asarray(values)[at]


def renamed(indices: Ints, names: Ints | None) -> Ints:
    """What *names* calls each of *indices*, which keep their own where it is ``None``."""
    return indices if names is None else names[indices]


@dataclass(frozen=True)
class Reshape:
    """What a loaded model loses and gains to become another, and what the solver holds after.

    The rows go first and then the columns, and the solver closes the gaps.
    The new columns then come after its last column, and the new rows after
    its last row. Every index is the solver's, as it is at that step.
    """

    #: Ascending.
    gone_rows: Ints
    #: Ascending.
    gone_columns: Ints
    #: Where each new column's coefficients in the rows that stay start, and their rows and values.
    column_starts: Ints
    column_rows: Ints
    column_values: Floats
    #: Where each new row's coefficients start, and their columns and values.
    row_starts: Ints
    row_columns: Ints
    row_values: Floats
    #: The columns' and the rows' order after.
    column_order: Order
    row_order: Order
    #: The new model, with the loaded value of each coefficient both have.
    tables: SinkTables


def reshape_to(
    tables: SinkTables, columns: Ints, rows: Ints, loaded: SinkTables, column_order: Order, row_order: Order
) -> Reshape | None:
    """How a solver that holds *loaded* in these orders comes to hold *tables*, or ``None`` where no row stays or two change places.

    *columns* and *rows* give each index of *tables* the index in *loaded* of
    the same coordinate, or ``-1``. A row that has a coefficient at another of
    the columns that stay goes and comes again: HiGHS takes a coefficient at a
    new place one at a time, 0.3 ms each on a model of 400,000 (#2497).
    """
    stay = rows[rows >= 0]
    if not stay.size or (np.diff(stay) <= 0).any():
        return None
    now = _found(columns, loaded.column_count)
    rows, both, loaded_both = _shared(tables, columns, rows, loaded, now)
    gone_columns, column_order = _moves(columns, now, column_order)
    gone_rows, row_order = _moves(rows, _found(rows, loaded.row_count), row_order)

    column, value = _matrix(tables)
    of_new_rows, row_starts = tables.positions(np.flatnonzero(rows < 0))
    entering = ~both
    entering[of_new_rows] = False
    entering = np.flatnonzero(entering)
    entering = entering[np.argsort(column[entering], kind='stable')]
    entering_rows, entering_columns = tables.coordinates(entering)
    values = value.copy()
    values[both] = _matrix(loaded)[1][loaded_both]
    return Reshape(
        gone_rows=gone_rows,
        gone_columns=gone_columns,
        column_starts=np.append(np.searchsorted(entering_columns, np.flatnonzero(columns < 0)), entering.size),
        column_rows=renamed(entering_rows, row_order.in_solver),
        column_values=value[entering],
        row_starts=row_starts,
        row_columns=renamed(column[of_new_rows], column_order.in_solver),
        row_values=value[of_new_rows],
        column_order=column_order,
        row_order=row_order,
        tables=replace(tables, matrix=tables.matrix.with_columns(pl.Series(InternalColumn.COEFFICIENT, values))),
    )


def in_solver_order(tables: SinkTables, column_order: Order, row_order: Order) -> SinkTables:
    """Linear *tables*, every index the solver's; the costs, which carry their own, keep the tables'."""
    if (rows := row_order.in_tables) is not None:
        at, starts = tables.positions(rows)
        tables = replace(tables, rows=tables.rows[rows], matrix=tables.matrix[at], row_starts=starts)
    if (columns := column_order.in_tables) is not None:
        column = renamed(_matrix(tables)[0], column_order.in_solver).astype(np.int32)
        matrix = tables.matrix.with_columns(pl.Series(InternalColumn.COL, column))
        tables = replace(tables, cols=tables.cols[columns], matrix=matrix)
    return tables


def _shared(
    tables: SinkTables, columns: Ints, rows: Ints, loaded: SinkTables, now: Ints
) -> tuple[Ints, np.ndarray, np.ndarray]:
    """*rows* with ``-1`` at each that has a coefficient at another column than it had, and a mask over each matrix of the coefficients both have, in one order."""
    column, was_column = _matrix(tables)[0], now[_matrix(loaded)[0]]
    stays, stayed = columns[column] >= 0, was_column >= 0
    rows = np.where(_per_row(tables, stays) == _per_row(loaded, stayed)[rows], rows, -1)
    while True:
        both, loaded_both = stays.copy(), stayed.copy()
        both[tables.positions(np.flatnonzero(rows < 0))[0]] = False
        loaded_both[loaded.positions(np.flatnonzero(_found(rows, loaded.row_count) < 0))[0]] = False
        elsewhere = np.flatnonzero(column[both] != was_column[loaded_both])
        if not elsewhere.size:
            return rows, both, loaded_both
        rows[tables.coordinates(np.flatnonzero(both)[elsewhere])[0]] = -1


def _per_row(tables: SinkTables, of: np.ndarray) -> Ints:
    """How many of the coefficients *of* marks each row has, counted by the few it does not."""
    return np.diff(tables.row_starts) - np.bincount(
        tables.coordinates(np.flatnonzero(~of))[0], minlength=tables.row_count
    )


def _moves(was: Ints, now: Ints, order: Order) -> tuple[Ints, Order]:
    """The solver's indices that go, and the order after, where *was* gives each index its loaded one, *now* is its inverse, and ``-1`` is none."""
    at = taken(now, order.in_tables)
    return np.flatnonzero(at < 0), Order.of(np.concatenate([at[at >= 0], np.flatnonzero(was < 0)]))


def _found(was: Ints, count: int) -> Ints:
    """The inverse of *was*: where each of *count* indices is in it, or ``-1``."""
    at = np.full(count, -1, dtype=np.int64)
    stays = np.flatnonzero(was >= 0)
    at[was[stays]] = stays
    return at


def _matrix(tables: SinkTables) -> tuple[Ints, Floats]:
    """The column and the value of each coefficient."""
    return tables.matrix[InternalColumn.COL].to_numpy(), tables.matrix[InternalColumn.COEFFICIENT].to_numpy()
