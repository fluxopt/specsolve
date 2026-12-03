"""Data read by position instead of joined, where it has a value at every coordinate of its dimensions.

The join path keys a term by its dimension columns, so every alignment hashes
them. Where the data has a row at every coordinate, a coordinate's position,
its row-major index in the product of its dimensions
([`Scope.row_major`][specsolve._engine.scope.Scope.row_major]), is the key,
and an alignment is an index. A [`PositionMap`][] holds a value at every
position, and a [`PositionalTerm`][] is a term read through such maps. It
always carries the table the join path would read, so an operator without a
positional arm takes the table and nothing is written twice to be right.

A read by position is a polars expression over a table of positions, so it
runs in the query that places it, on the engine and the memory every other
table of the build uses.

Only a leaf decides: [`parameter_term`][], [`variable_term`][] and
[`constant_term`][] answer ``None`` where the data is short of a coordinate,
and a term over one such leaf is a table from there on.
"""

from __future__ import annotations

import math
from functools import cached_property, reduce
from typing import TYPE_CHECKING

import polars as pl

from specsolve._collect import collected
from specsolve._names import COEFF, COL, POSITION, VALUE
from specsolve.errors import SpecsolveError

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence

    from specsolve._attached import Dimension
    from specsolve._engine.scope import Scope
    from specsolve._engine.terms import Presence

    #: A term's columns at each of the [`Positions`][], ``-1`` where its variable has none.
    type ColumnsAt = Callable[[Positions], pl.Expr]
    #: A term's values at each of the [`Positions`][].
    type ValuesAt = Callable[[Positions], pl.Expr]

#: The fewest coordinates a parameter spans for a ``where`` or a bound to read
#: it by position. The read is a query of its own, where a join rides in one
#: that runs anyway, and under this many rows it costs more than the join.
READ_BY_POSITION_FROM = 100_000

#: The most positions a [`PositionMap`][] that holds what an entry's rows say
#: may span per row: a variable's columns where its ``where:`` narrows it, a
#: constraint's rows where its ``where`` does.
POSITIONS_PER_ENTRY = 16


class Positions:
    """A table of coordinates of the product of *dims*, each given as its ``POSITION`` there.

    It holds no row: it is how such a table is read. A term over some of the
    dimensions reads them through [`of`][Positions.of].
    """

    def __init__(self, dims: tuple[str, ...], dimensions: Mapping[str, Dimension]) -> None:
        self.dims = dims
        self._dimensions = dimensions

    def of(self, dims: tuple[str, ...]) -> pl.Expr:
        """Each coordinate's position in the product of *dims*, which are among this one's, in the order given."""
        if dims == self.dims:
            return pl.col(POSITION)
        position: pl.Expr = pl.lit(0, dtype=pl.Int64)
        for d in dims:
            position = position * self._dimensions[d].size + self.along(d)
        return position

    def along(self, dim: str) -> pl.Expr:
        """Each coordinate's position along *dim*, one of this one's dimensions."""
        after = self.dims[self.dims.index(dim) + 1 :]
        stride = math.prod(self._dimensions[d].size for d in after)
        return (pl.col(POSITION) // stride) % self._dimensions[dim].size


class PositionMap:
    """A value at every position of the product of *dims*.

    Either a numbering, ``start`` plus the position, which holds nothing, or a
    column one value per position long, read by [`at`][PositionMap.at].
    """

    def __init__(self, dims: tuple[str, ...], held: pl.Series | None = None, start: int = 0) -> None:
        self.dims = dims
        self.held = held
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
        or a String column only at sorted positions, so the positions are sorted
        first, whatever the dtype, unless they already are.
        """
        if not positions.is_sorted():
            order = positions.arg_sort()
            positions, values = positions.gather(order), values.gather(order)
        held = pl.repeat(fill, size, dtype=values.dtype, eager=True).scatter(positions, values)
        return cls(dims, held.alias(values.name))

    def at(self, position: pl.Expr) -> pl.Expr:
        """The value at each *position*, an expression of positions in the product of *dims*.

        Over no dimensions it is the one value, said as a scalar: a gather of one
        row is a column of one row, which no table taller than that takes.
        """
        if self.held is None:
            return pl.lit(self._start, dtype=pl.Int64) + position
        return pl.lit(self.held).gather(position) if self.dims else pl.lit(self.held).first()


class PositionalTerm:
    """A term held by position: a value at every coordinate of its dimensions.

    ``values`` is the expression that reads it on a table of [`Positions`][]
    over dimensions that include its own, and ``columns`` the one that reads
    the column under it, ``None`` for a constant term. ``last_column`` is the
    last column its variable can hold. ``table`` is the same term as the join
    path reads it, formed the first time something asks. ``presence`` is the
    presence a coordinate without a column stands for, where the term's
    variable is narrowed by its ``where:`` and removes the row it is missing
    from; ``None`` where a missing column is a zero.
    """

    def __init__(
        self,
        values: ValuesAt,
        as_table: Callable[[], pl.LazyFrame],
        columns: ColumnsAt | None = None,
        last_column: int = -1,
        presence: Presence | None = None,
    ) -> None:
        self.values = values
        self.columns = columns
        self.last_column = last_column
        self.presence = presence
        self._as_table = as_table

    @cached_property
    def table(self) -> pl.LazyFrame:
        """The term as ``(dims…, column-index columns, value)``, one row per coordinate it holds."""
        return self._as_table()

    def matches(self, presences: Sequence[Presence]) -> bool:
        """Whether *presences*, a term's, are exactly what this body's missing columns say.

        An operator that gives a term another presence leaves the body
        saying less than the term does, and the term is then read as a table.
        """
        own = () if self.presence is None else (self.presence,)
        return len(presences) == len(own) and all(theirs is mine for theirs, mine in zip(presences, own, strict=True))


def constant_term(value: float) -> ValuesAt | None:
    """A literal number at every coordinate."""
    return lambda at: pl.lit(value, dtype=pl.Float64)


def is_complete(scope: Scope, name: str) -> bool:
    """Whether parameter *name* has a row at every position: it [covers][specsolve._attached.AttachedSources.covers] its dimensions."""
    return scope.data.covers(name, scope.program.parameters[name].dims)


def reads_by_position(scope: Scope, name: str) -> bool:
    """Whether parameter *name* [`is_complete`][] and spans [`READ_BY_POSITION_FROM`][] coordinates or more."""
    dims = scope.program.parameters[name].dims
    return is_complete(scope, name) and scope.data.size(dims) >= READ_BY_POSITION_FROM


def parameter_column(scope: Scope, name: str) -> PositionMap:
    """Parameter *name*'s values as they were attached, at each position; it [`is_complete`][]."""
    return _cached(scope, ('column', name), _parameter_column)


def parameter_values(scope: Scope, name: str) -> PositionMap:
    """[`parameter_column`][] as the numbers a term reads, held once per build."""
    return _cached(scope, ('values', name), lambda scope, name: _as_float(parameter_column(scope, name)))


def parameter_term(scope: Scope, name: str) -> ValuesAt | None:
    """Parameter *name* by position, or ``None`` where it is short of a row."""
    if not is_complete(scope, name):
        return None
    dims = scope.program.parameters[name].dims
    return lambda at: parameter_values(scope, name).at(at.of(dims))


def variable_term(scope: Scope, name: str) -> ColumnsAt | None:
    """Variable *name*'s columns by position, or ``None`` where position is not worth holding.

    A variable with no condition has its start plus its position as its
    column, so nothing is held. One narrowed by its ``where:`` holds an
    integer per coordinate of its dimensions, which is refused past
    [`POSITIONS_PER_ENTRY`][] per column it has; one it narrows to nothing
    has no column anywhere.
    """
    entry, held = scope.program.variables[name], scope.variables[name]
    dims = entry.dims
    if entry.where is None:
        numbering = PositionMap.numbering(dims, held.start)
        return lambda at: numbering.at(at.of(dims))
    if not held.height:
        return lambda at: pl.lit(-1, dtype=pl.Int32)
    if scope.data.size(dims) > POSITIONS_PER_ENTRY * held.height:
        return None
    return lambda at: _cached(scope, ('variable', name), _variable_columns).at(at.of(dims))


def one(at: Positions) -> pl.Expr:
    """The coefficient a variable stands at before anything multiplies it."""
    return pl.lit(1.0, dtype=pl.Float64)


def negated(body: PositionalTerm, as_table: Callable[[], pl.LazyFrame]) -> PositionalTerm:
    """``-body``, *as_table* being the same on the join path."""
    return PositionalTerm(lambda at: -body.values(at), as_table, body.columns, body.last_column, body.presence)


def product(a: PositionalTerm, c: PositionalTerm, as_table: Callable[[], pl.LazyFrame]) -> PositionalTerm:
    """``a * c`` where *c* is a constant term, *as_table* being the same on the join path.

    Each factor reads the coordinate along its own dimensions, which is the
    broadcast the join makes by matching the dimensions the two share.
    """
    return PositionalTerm(lambda at: a.values(at) * c.values(at), as_table, a.columns, a.last_column, a.presence)


def coefficients(
    terms: Sequence[tuple[PositionalTerm, float]], positions: pl.Series, at: Positions
) -> tuple[pl.Series, pl.Series | None, pl.DataFrame]:
    """The coefficients of *terms*, each a body and its sign, at the coordinates *positions* gives and *at* describes.

    A coordinate where a term has a ``presence`` and no column keeps no row,
    and which those are is read first, so every term is read only where a row
    stands.

    Returns:
        The positions that keep a row, and which of *positions* they are,
        ``None`` for all of them. Then the coefficients as ``(index, COL, COEFF)``
        in *index* order, *index* counting the positions kept. A term whose
        variable has no column at a coordinate holds no coefficient there. Within
        a coordinate the terms are laid out by ``last_column``, which is column
        order for terms over different variables, so their share is not
        sorted: each term's coefficients are read as one run in coordinate
        order, and the runs are merged on the coordinate, one that ties
        leaving in the order of the runs.
    """
    kept = None
    there = [_columns_of(body, at) >= 0 for body, _ in terms if body.presence is not None]
    if there:
        standing = pl.DataFrame({POSITION: positions}).select(pl.all_horizontal(there).alias('#kept')).to_series()
        if not standing.all():
            kept, positions = standing, positions.filter(standing)

    index = pl.int_range(positions.len(), dtype=pl.Int64, eager=True).set_sorted()
    coordinates = pl.LazyFrame({'index': index, POSITION: positions})
    runs = [
        coordinates.select(
            'index',
            _columns_of(body, at).cast(pl.Int32).alias(COL),
            (body.values(at) * sign).cast(pl.Float64).alias(COEFF),
        )
        for body, sign in sorted(terms, key=lambda term: term[0].last_column)
    ]
    merged = reduce(lambda merged, run: merged.merge_sorted(run, key='index'), runs).pipe(collected)
    if merged.height and merged.get_column(COL).min() < 0:  # pyrefly: ignore[unsupported-operation] -- an Int32 column of rows has a minimum
        merged = merged.filter(pl.col(COL) >= 0)
    return positions, kept, merged


def constant_sum(terms: Sequence[tuple[PositionalTerm, float]], at: Positions) -> pl.Expr:
    """The sum of *terms*, each a constant body and its sign, on a table of the coordinates *at* describes.

    Every term has a value at every coordinate, so the sum is owed nothing: no
    coordinate is a gap for a coverage check to find.
    """
    total: pl.Expr = pl.lit(0.0, dtype=pl.Float64)
    for body, sign in terms:
        total = total + body.values(at) * sign
    return total


def _columns_of(body: PositionalTerm, at: Positions) -> pl.Expr:
    assert body.columns is not None, 'a term placed on a row carries a variable'
    return body.columns(at)


def _as_float(column: PositionMap) -> PositionMap:
    assert column.held is not None, 'a parameter is held, never numbered'
    return PositionMap(column.dims, column.held.cast(pl.Float64))


def _cached(scope: Scope, key: tuple[str, str], read: Callable[[Scope, str], PositionMap]) -> PositionMap:
    """What *read* gives for *key*'s name, read once per build and kept on the scope."""
    if key not in scope.positional_cache:
        scope.positional_cache[key] = read(scope, key[1])
    return scope.positional_cache[key]


def _parameter_column(scope: Scope, name: str) -> PositionMap:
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
    size = scope.data.size(dims)
    position = scope.row_major(dims, scope.position_of).alias(POSITION)
    held = scope.data.parameters[name].select(position, VALUE).pipe(collected)
    at, column = held.get_column(POSITION), held.get_column(VALUE)
    if at.len() == size and (at == pl.int_range(size, dtype=pl.Int64, eager=True)).all():
        return PositionMap(dims, column)
    placed = PositionMap.scattered(dims, size, at, column)
    assert placed.held is not None, 'a scattered map is held'
    if at.len() != size or placed.held.null_count():
        msg = f"parameter '{name}' is as tall as the product of its dimensions and does not cover it"
        raise SpecsolveError(msg)
    return placed


def _variable_columns(scope: Scope, name: str) -> PositionMap:
    """Variable *name*'s column at each position of its dimensions, ``-1`` where it has none."""
    dims = scope.program.variables[name].dims
    position = scope.row_major(dims, scope.position_of)
    held = scope.variables[name].table.select(position.alias(POSITION), pl.col(COL).cast(pl.Int32)).pipe(collected)
    return PositionMap.scattered(dims, scope.data.size(dims), held.get_column(POSITION), held.get_column(COL), fill=-1)
