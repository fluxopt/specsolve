"""Data read by position instead of joined, where it has a row at every coordinate of its dimensions.

A read by join keys a table by its dimension columns, so every alignment hashes
them. Where the data has a row at every coordinate
([`is_dense`][specsolve._attached.AttachedSources.is_dense]), a coordinate's
position, its row-major index in the product of its dimensions
([`Positions`][specsolve._attached.Positions]), is the key, and an alignment
is an index.

Everything read by position is decided and read here. The data is a
[`ByPosition`][], kept on the [`Scope`][specsolve._engine.scope.Scope] once per
build. Each reader answers ``None`` where the data does not allow it, and the
caller joins: [`bound`][] for a variable's bound, [`parameter_on`][] for a
parameter a ``where`` reads, [`parameter_at`][] and [`columns_at`][] for the
leaves of a term, and [`every`][] for the terms of a constraint.

A term read by position still carries the table a read by join takes
([`Term.positional`][specsolve._engine.terms.Term.positional]), so an operator
without a by-position arm takes the table and nothing is written twice to be
right. A read by position is a polars expression over a table of positions, so
it runs in the query that places it, on the engine and the memory every other
table of the build uses.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import polars as pl

from specsolve._collect import collected
from specsolve._names import COEFF, COL, POSITION, ROW, VALUE
from specsolve.errors import SpecsolveError

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from polars._typing import JoinStrategy

    from specsolve._attached import Positions
    from specsolve._engine.indices import Placement
    from specsolve._engine.scope import Scope
    from specsolve._engine.terms import Term

    #: A term read on a table of [`Positions`][]: its values, or the columns under
    #: it, ``-1`` where its variable has none.
    type ReadAt = Callable[[Positions], pl.Expr]

#: The fewest coordinates a parameter spans for a ``where`` to read it by
#: position. The read is a query of its own, where a join rides in one that
#: runs anyway, and under this many rows it costs more than the join.
READ_BY_POSITION_FROM = 100_000

#: The most positions a variable's columns may span per column to be read by
#: position, where the variable's ``where:`` narrows it.
POSITIONS_PER_ENTRY = 16


@dataclass(frozen=True)
class ByPosition:
    """What a build reads by position, each read once: one value per position of the dimensions it is over.

    ``parameters`` holds a parameter's values as they were attached, and
    ``columns`` a variable's solver column, ``-1`` where it has none.
    """

    parameters: dict[str, pl.Series] = field(default_factory=dict)
    columns: dict[str, pl.Series] = field(default_factory=dict)


@dataclass(frozen=True)
class Positional:
    """A term read by position: a value at every coordinate of its dimensions.

    ``value_at`` reads it on a table of [`Positions`][] over dimensions that
    include its own, and ``columns_at`` reads the column under it, ``None`` for
    a constant term. ``last_column`` is the last column its variable can hold.
    """

    value_at: ReadAt
    columns_at: ReadAt | None = None
    last_column: int = -1


# ---------------------------------------------------------------------------
# when: each answers None where the caller joins
# ---------------------------------------------------------------------------


def bound(scope: Scope, parameter: str, placement: Placement) -> pl.Series | None:
    """Bound *parameter* row for row with the index table of the variable placed at *placement*, or ``None`` to join.

    A variable built at every coordinate lists them in position order, so a
    parameter with a row at each, over the same dimensions in the same order,
    lines up with it row for row.
    """
    dims = tuple(scope.program.parameters[parameter].dims)
    if not placement.dense or not dims or dims != placement.dims or not scope.attached.is_dense(parameter):
        return None
    return parameter_values(scope, parameter)


def parameter_on(
    scope: Scope, table: pl.LazyFrame, parameter: str, alias: str, how: JoinStrategy
) -> pl.LazyFrame | None:
    """*table* with *parameter* read at each row's position as *alias*, or ``None`` to join it *how*.

    A parameter with a row at every coordinate has a value at each row, which
    is what a left or an inner join of it finds. It is read so from
    [`READ_BY_POSITION_FROM`][] coordinates up, and where each of its
    dimensions' labels is its own position, as an ``Enum``'s code or a run of
    consecutive integers: any other label's position is a lookup per row,
    which is the join this stands in for.
    """
    dims = tuple(scope.program.parameters[parameter].dims)
    if how not in ('left', 'inner') or not scope.attached.is_dense(parameter):
        return None
    if scope.attached.product_size(dims) < READ_BY_POSITION_FROM:
        return None
    if not all(scope.attached.dimensions[d].positioned for d in dims):
        return None
    position = scope.attached.positions(dims).of(scope.position_of)
    return table.with_columns(_gathered(parameter_values(scope, parameter), dims, position).alias(alias))


def parameter_at(scope: Scope, name: str) -> ReadAt | None:
    """Parameter *name* by position, as the number a term reads, or ``None`` where it is short of a row."""
    if not scope.attached.is_dense(name):
        return None
    dims = tuple(scope.program.parameters[name].dims)
    return lambda positions: _gathered(parameter_values(scope, name), dims, positions.within(dims)).cast(pl.Float64)


def columns_at(scope: Scope, name: str) -> ReadAt | None:
    """Variable *name*'s columns by position, or ``None`` where position is not worth keeping.

    A variable built at every coordinate has its start plus its position as
    its column, so nothing is kept. Any other keeps an integer per coordinate
    of its dimensions, which is refused past [`POSITIONS_PER_ENTRY`][] per
    column it has; one with no column has none anywhere.
    """
    placement = scope.variables[name]
    dims = placement.dims
    if placement.dense:
        return lambda positions: pl.lit(placement.start, dtype=pl.Int64) + positions.within(dims)
    if not placement.height:
        return lambda positions: pl.lit(-1, dtype=pl.Int32)
    if scope.attached.product_size(dims) > POSITIONS_PER_ENTRY * placement.height:
        return None
    return lambda positions: _gathered(_variable_columns(scope, name), dims, positions.within(dims))


def every(terms: Sequence[Term]) -> list[Positional] | None:
    """*terms* as a constraint reads them at its rows' positions, or ``None`` where one of them is read by join."""
    by_position = [t.positional for t in terms if t.positional is not None]
    return by_position if len(by_position) == len(terms) else None


# ---------------------------------------------------------------------------
# a term's arms
# ---------------------------------------------------------------------------


def constant_at(value: float) -> ReadAt:
    """A literal number at every coordinate."""
    return lambda positions: pl.lit(value, dtype=pl.Float64)


def one(positions: Positions) -> pl.Expr:
    """The coefficient a variable stands at before anything multiplies it."""
    return pl.lit(1.0, dtype=pl.Float64)


def negated(p: Positional) -> Positional:
    """``-p``."""
    return Positional(lambda positions: -p.value_at(positions), p.columns_at, p.last_column)


def product(a: Positional, c: Positional) -> Positional:
    """``a * c`` where *c* is a constant term.

    Each factor reads the coordinate along its own dimensions, which is the
    broadcast a join makes by matching the dimensions the two share.
    """
    return Positional(lambda positions: a.value_at(positions) * c.value_at(positions), a.columns_at, a.last_column)


def coefficients(terms: Sequence[Positional], coordinates: pl.LazyFrame, positions: Positions) -> pl.LazyFrame:
    """The coefficients of *terms* on the rows *coordinates* lists as ``(ROW, POSITION)``.

    Returns:
        ``(ROW, COL, COEFF)`` as a query, in ``(ROW, COL)`` order where
        *coordinates* is in ``ROW`` order. *positions* describes them. A
        term whose variable has no column at a coordinate holds no
        coefficient there. Within a row the terms are laid out by
        ``last_column``, which is column order for terms over different
        variables: each row's coefficients are a list, one entry per term,
        exploded in place, so no sort runs and no tie is left to a merge.
    """
    laid_out = sorted(terms, key=lambda p: p.last_column)
    columns = [_columns_of(p, positions).cast(pl.Int32) for p in laid_out]
    values = [p.value_at(positions).cast(pl.Float64) for p in laid_out]
    if len(laid_out) == 1:
        placed = coordinates.select(ROW, columns[0].alias(COL), values[0].alias(COEFF))
    else:
        placed = coordinates.select(
            ROW, pl.concat_list(columns).alias(COL), pl.concat_list(values).alias(COEFF)
        ).explode(COL, COEFF)
    return placed.filter(pl.col(COL) >= 0)


def constant_sum(terms: Sequence[Positional], positions: Positions) -> pl.Expr:
    """The sum of *terms*, each a constant, on a table of the coordinates *positions* describes.

    Every term has a value at every coordinate, so the sum is owed nothing: no
    coordinate is a gap for a coverage check to find.
    """
    total: pl.Expr = pl.lit(0.0, dtype=pl.Float64)
    for p in terms:
        total = total + p.value_at(positions)
    return total


def _columns_of(p: Positional, positions: Positions) -> pl.Expr:
    assert p.columns_at is not None, 'a term placed on a row carries a variable'
    return p.columns_at(positions)


# ---------------------------------------------------------------------------
# the data, read once per build
# ---------------------------------------------------------------------------


def parameter_values(scope: Scope, name: str) -> pl.Series:
    """Parameter *name*'s values as they were attached, one per position of its dimensions, in position order.

    *name* has a row at every coordinate. It is read once per build and kept in
    the scope's [`ByPosition`][]. A table whose rows already stand in position
    order is read as it is, with no copy beside it; any other order is moved
    into one, each value written at its row's position.
    [`tidy_sources`][specsolve._sources.tidy_sources] refuses a null value, so a
    null left after that is a coordinate with no row.

    Raises:
        SpecsolveError: The table is as tall as the product and still misses
            a coordinate, which [`encoded`][specsolve._encoding.encoded]'s
            refusal of a repeated coordinate rules out.
    """
    kept = scope.by_position.parameters
    if name in kept:
        return kept[name]
    dims = tuple(scope.program.parameters[name].dims)
    size = scope.attached.product_size(dims)
    position = scope.attached.positions(dims).of(scope.position_of).alias(POSITION)
    table = scope.attached.parameters[name].select(position, VALUE).pipe(collected)
    at, values = table.get_column(POSITION), table.get_column(VALUE)
    if at.len() == size and (at == pl.int_range(size, dtype=pl.Int64, eager=True)).all():
        kept[name] = values
        return values
    placed = _scattered(size, at, values)
    if at.len() != size or placed.null_count():
        msg = f"parameter '{name}' is as tall as the product of its dimensions and does not cover it"
        raise SpecsolveError(msg)
    kept[name] = placed
    return placed


def _variable_columns(scope: Scope, name: str) -> pl.Series:
    """Variable *name*'s column at each position of its dimensions, ``-1`` where it has none, read once per build."""
    kept = scope.by_position.columns
    if name not in kept:
        dims = scope.program.variables[name].dims
        position = scope.attached.positions(dims).of(scope.position_of).alias(POSITION)
        table = scope.variables[name].table.select(position, pl.col(COL).cast(pl.Int32)).pipe(collected)
        size = scope.attached.product_size(dims)
        kept[name] = _scattered(size, table.get_column(POSITION), table.get_column(COL), fill=-1)
    return kept[name]


def _scattered(size: int, positions: pl.Series, values: pl.Series, fill: int | None = None) -> pl.Series:
    """*values* at *positions* of *size* positions, *fill* everywhere else.

    polars 1.33, the floor `pyproject.toml` declares, scatters into a Boolean
    or a String column only at sorted positions, so for a column that is not of
    numbers the positions are sorted first, unless they already are.
    """
    if not values.dtype.is_numeric() and not positions.is_sorted():
        order = positions.arg_sort()
        positions, values = positions.gather(order), values.gather(order)
    return pl.repeat(fill, size, dtype=values.dtype, eager=True).scatter(positions, values).alias(values.name)


def _gathered(values: pl.Series, dims: tuple[str, ...], position: pl.Expr) -> pl.Expr:
    """The value at each *position* of the product of *dims*.

    Over no dimensions it is the one value, said as a scalar: a gather of one
    row is a column of one row, which no table taller than that takes.
    """
    return pl.lit(values).gather(position) if dims else pl.lit(values).first()
