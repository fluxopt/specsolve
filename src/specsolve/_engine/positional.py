"""Data read by position instead of joined, where it has a value at every coordinate of its dimensions.

A read by join keys a term by its dimension columns, so every alignment hashes
them. Where the data has a row at every coordinate, a coordinate's position,
its row-major index in the product of its dimensions
([`Positions`][specsolve._attached.Positions]), is the key,
and an alignment is an index. A [`PositionMap`][] holds a value at every
position, and a [`Positional`][] reads a term through such maps. A term
read by position still carries the table a read by join takes
([`Term.positional`][specsolve._engine.terms.Term.positional]), so an
operator without a by-position arm takes the table and nothing is written
twice to be right.

A read by position is a polars expression over a table of positions, so it
runs in the query that places it, on the engine and the memory every other
table of the build uses.

Only a leaf decides: [`parameter_at`][] and [`columns_at`][] answer ``None``
where the data is short of a coordinate, and a term over one such leaf is
read by join from there on.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import polars as pl

from specsolve._collect import collected
from specsolve._names import COEFF, COL, POSITION, ROW, VALUE
from specsolve.errors import SpecsolveError

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from specsolve._attached import Positions
    from specsolve._engine.scope import Scope

    #: A term read on a table of [`Positions`][]: its values, or the columns under
    #: it, ``-1`` where its variable has none.
    type ReadAt = Callable[[Positions], pl.Expr]

#: The fewest coordinates a parameter spans for a ``where`` or a bound to read
#: it by position. The read is a query of its own, where a join rides in one
#: that runs anyway, and under this many rows it costs more than the join.
READ_BY_POSITION_FROM = 100_000

#: The most positions a [`PositionMap`][] that holds a variable's columns may
#: span per column, where the variable's ``where:`` narrows it.
POSITIONS_PER_ENTRY = 16


class PositionMap:
    """A value at every position of the product of *dims*.

    Either a numbering, ``start`` plus the position, which holds nothing, or a
    column one value per position long, read by [`at`][PositionMap.at].
    """

    def __init__(self, dims: tuple[str, ...], values: pl.Series | None = None, start: int = 0) -> None:
        self.dims = dims
        self.values = values
        self._start = start

    @classmethod
    def numbering(cls, dims: tuple[str, ...], start: int) -> PositionMap:
        """Each position numbered from *start*, as an entry over the whole product of *dims* numbers its rows."""
        return cls(dims, start=start)

    @classmethod
    def scattered(
        cls, dims: tuple[str, ...], size: int, positions: pl.Series, values: pl.Series, fill: int | None = None
    ) -> PositionMap:
        """*values* at *positions* of the *size* positions of *dims*, *fill* everywhere else.

        polars 1.33, the floor `pyproject.toml` declares, scatters into a Boolean
        or a String column only at sorted positions, so for a column that is
        not of numbers the positions are sorted first, unless they already are.
        """
        if not values.dtype.is_numeric() and not positions.is_sorted():
            order = positions.arg_sort()
            positions, values = positions.gather(order), values.gather(order)
        column = pl.repeat(fill, size, dtype=values.dtype, eager=True).scatter(positions, values)
        return cls(dims, column.alias(values.name))

    def at(self, position: pl.Expr) -> pl.Expr:
        """The value at each *position*, an expression of positions in the product of *dims*.

        Over no dimensions it is the one value, said as a scalar: a gather of one
        row is a column of one row, which no table taller than that takes.
        """
        if self.values is None:
            return pl.lit(self._start, dtype=pl.Int64) + position
        return pl.lit(self.values).gather(position) if self.dims else pl.lit(self.values).first()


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


def constant_at(value: float) -> ReadAt:
    """A literal number at every coordinate."""
    return lambda positions: pl.lit(value, dtype=pl.Float64)


def reads_by_position(scope: Scope, name: str) -> bool:
    """Whether parameter *name* [is dense][specsolve._attached.AttachedSources.is_dense] and spans [`READ_BY_POSITION_FROM`][] coordinates or more."""
    dims = scope.program.parameters[name].dims
    return scope.attached.is_dense(name) and scope.attached.product_size(dims) >= READ_BY_POSITION_FROM


def parameter_map(scope: Scope, name: str) -> PositionMap:
    """Parameter *name*'s values as they were attached, at each position; it [is dense][specsolve._attached.AttachedSources.is_dense]."""
    return _cached(scope, ('column', name), _parameter_map)


def parameter_values(scope: Scope, name: str) -> PositionMap:
    """[`parameter_map`][] as the numbers a term reads, kept once per build."""
    return _cached(scope, ('values', name), lambda scope, name: _as_float(parameter_map(scope, name)))


def parameter_at(scope: Scope, name: str) -> ReadAt | None:
    """Parameter *name* by position, or ``None`` where it is short of a row."""
    if not scope.attached.is_dense(name):
        return None
    dims = scope.program.parameters[name].dims
    return lambda positions: parameter_values(scope, name).at(positions.within(dims))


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
        numbering = PositionMap.numbering(dims, placement.start)
        return lambda positions: numbering.at(positions.within(dims))
    if not placement.height:
        return lambda positions: pl.lit(-1, dtype=pl.Int32)
    if scope.attached.product_size(dims) > POSITIONS_PER_ENTRY * placement.height:
        return None
    return lambda positions: _cached(scope, ('variable', name), _variable_columns).at(positions.within(dims))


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


def _as_float(column: PositionMap) -> PositionMap:
    assert column.values is not None, 'a parameter map carries values, never a numbering'
    return PositionMap(column.dims, column.values.cast(pl.Float64))


def _cached(scope: Scope, key: tuple[str, str], read: Callable[[Scope, str], PositionMap]) -> PositionMap:
    """What *read* gives for *key*'s name, read once per build and kept on the scope."""
    if key not in scope.positional_cache:
        scope.positional_cache[key] = read(scope, key[1])
    return scope.positional_cache[key]


def _parameter_map(scope: Scope, name: str) -> PositionMap:
    """Parameter *name*'s value column at each position, the table having a row at every coordinate.

    A table whose rows already stand in position order is read as it is, with
    no copy beside it; any other order is moved into one in a single pass, each
    value written at its row's position. [`tidy_sources`][specsolve._sources.tidy_sources]
    refuses a null value, so a null left after it is a coordinate with no row.

    Raises:
        SpecsolveError: The table is as tall as the product and still misses
            a coordinate, which [`encoded`][specsolve._encoding.encoded]'s refusal of a repeated coordinate rules out.
    """
    dims = scope.program.parameters[name].dims
    size = scope.attached.product_size(dims)
    position = scope.attached.positions(dims).of(scope.position_of).alias(POSITION)
    table = scope.attached.parameters[name].select(position, VALUE).pipe(collected)
    at, column = table.get_column(POSITION), table.get_column(VALUE)
    if at.len() == size and (at == pl.int_range(size, dtype=pl.Int64, eager=True)).all():
        return PositionMap(dims, column)
    placed = PositionMap.scattered(dims, size, at, column)
    assert placed.values is not None, 'a scattered map carries values'
    if at.len() != size or placed.values.null_count():
        msg = f"parameter '{name}' is as tall as the product of its dimensions and does not cover it"
        raise SpecsolveError(msg)
    return placed


def _variable_columns(scope: Scope, name: str) -> PositionMap:
    """Variable *name*'s column at each position of its dimensions, ``-1`` where it has none."""
    dims = scope.program.variables[name].dims
    position = scope.attached.positions(dims).of(scope.position_of)
    table = scope.variables[name].table.select(position.alias(POSITION), pl.col(COL).cast(pl.Int32)).pipe(collected)
    return PositionMap.scattered(
        dims, scope.attached.product_size(dims), table.get_column(POSITION), table.get_column(COL), fill=-1
    )
