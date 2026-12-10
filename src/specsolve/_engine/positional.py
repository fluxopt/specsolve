"""Data read by position instead of joined, where it has a row at every coordinate of its dimensions.

A read by join keys a table by its dimension columns, so every alignment hashes
them. Where a parameter has a row at every coordinate
([`is_dense`][specsolve._attached.AttachedSources.is_dense]), a coordinate's
row-major position ([`Positions`][specsolve._attached.Positions]) is the
key, and an alignment is an index.

[`bound`][] decides when a variable's bound is read so, and
[`parameter_values`][] reads it. Everything else is read by join.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import polars as pl

from specsolve._collect import collected
from specsolve._names import InternalColumn, PublicColumn
from specsolve.errors import SpecsolveError

if TYPE_CHECKING:
    from specsolve._engine.indices import Placement
    from specsolve._engine.scope import Scope


def bound(scope: Scope, parameter: str, placement: Placement) -> pl.Series | None:
    """Bound *parameter* row for row with the index table of the variable placed at *placement*, or ``None`` to join.

    A variable built at every coordinate lists them in position order, so a
    parameter with a row at each, over the same dimensions in the same order,
    lines up with it row for row.
    """
    dims = tuple(scope.program.parameters[parameter].dims)
    if not placement.dense or dims != placement.dims or not scope.attached.is_dense(parameter):
        return None
    return parameter_values(scope, parameter)


def parameter_values(scope: Scope, name: str) -> pl.Series:
    """Parameter *name*'s values as numbers, one per position of its dimensions, in position order.

    *name* has a row at every coordinate. A table whose rows already stand in
    position order is read as it is; any other order is moved into one, each
    value written at its row's position.
    [`tidy_sources`][specsolve._sources.tidy_sources] refuses a null value, so
    a null left after that is a coordinate with no row.

    Raises:
        SpecsolveError: The table is as tall as the product and still misses
            a coordinate, which [`encoded`][specsolve._encoding.encoded]'s
            refusal of a repeated coordinate rules out.
    """
    dims = tuple(scope.program.parameters[name].dims)
    size = scope.attached.product_size(dims)
    table = (
        scope.attached.parameters[name]
        .select(
            scope.attached.positions(dims).of(scope.position_of).alias(InternalColumn.POSITION),
            pl.col(PublicColumn.VALUE).cast(pl.Float64),
        )
        .pipe(collected)
    )
    position, values = table.get_column(InternalColumn.POSITION), table.get_column(PublicColumn.VALUE)
    if position.len() == size and (position == pl.int_range(size, dtype=pl.Int64, eager=True)).all():
        return values
    placed = pl.repeat(None, size, dtype=pl.Float64, eager=True).scatter(position, values)
    if placed.null_count():
        msg = f"parameter '{name}' is as tall as the product of its dimensions and does not cover it"
        raise SpecsolveError(msg)
    return placed
