"""The data a program is built against, as the engine reads it: each dimension's labels and positions, and the tables encoded against them.

A label's position is its row among its dimension's labels, and a coordinate's
is its row in the product of its dimensions, row-major ([`Positions`][]). A
solver index, a bound's position, a set's position and the check that no
coordinate has two rows all read that one rule, so two builds of one model
agree on every index.

[`encoded`][specsolve._encoding.encoded] makes an [`AttachedSources`][] out of
the tidy tables, and [`attach`][specsolve._engine.attaching.attach] completes
it with what the model makes of the data.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from functools import cached_property
from typing import TYPE_CHECKING

import numpy as np
import polars as pl

from specsolve._collect import collected
from specsolve._names import LABEL, POSITION, VALUE
from specsolve.errors import SpecsolveError

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Mapping

    from mathspec import program


@dataclass(frozen=True)
class Positions:
    """The product of *dims*, each coordinate at its row-major position.

    The positions are contiguous over the full product, the last dimension
    running fastest. *sizes* say how many positions each dimension takes, in
    the order of *dims*: [`AttachedSources.positions`][specsolve._attached.AttachedSources.positions]
    gives each its label count.
    """

    dims: tuple[str, ...]
    sizes: tuple[int, ...]

    @property
    def size(self) -> int:
        """How many coordinates the product holds."""
        return math.prod(self.sizes)

    def of(self, position: Callable[[str], pl.Expr]) -> pl.Expr:
        """Each coordinate's position, from *position*, which reads a dimension's own position off the table in hand."""
        combined: pl.Expr = pl.lit(0, dtype=pl.Int64)
        for dim, size in zip(self.dims, self.sizes, strict=True):
            combined = combined * size + position(dim)
        return combined.cast(pl.Int64)

    def grid(self, order: tuple[str, ...]) -> np.ndarray:
        """Every coordinate's position, the coordinates listed row-major over *order*, the same dimensions.

        An outer sum of one range per dimension, in 32-bit integers as a column
        index is: a position computed from a coordinate's number divides once per
        dimension, which costs several times the sum.
        """
        stride: dict[str, int] = {}
        product = 1
        for dim, size in zip(reversed(self.dims), reversed(self.sizes), strict=True):
            stride[dim], product = product, product * size
        sizes = dict(zip(self.dims, self.sizes, strict=True))
        grid = np.zeros((), dtype=np.int32)
        for dim in order:
            grid = grid[..., None] + np.arange(sizes[dim], dtype=np.int32) * stride[dim]
        return grid.ravel()


@dataclass(frozen=True, eq=False)
class Dimension:
    """One dimension's labels, collected once for everything that reads them."""

    name: str
    #: The labels in the order they arrived, as the engine holds them:
    #: ``String`` labels as an ``Enum`` in that order, so its physical code is
    #: a label's position, and any other in the type they arrived in.
    labels: pl.Series
    #: The cast of a column called [`name`][] into [`dtype`][], null where a
    #: value is none of the labels, or ``None`` where the labels are stored as
    #: they arrived. Built once and shared by every table that carries the
    #: dimension, since building a cast to an ``Enum`` of many labels costs a
    #: fixed time per expression.
    encoding: pl.Expr | None

    @classmethod
    def of(cls, name: str, labels: pl.Series) -> Dimension:
        """The dimension *name* over *labels*, as [`tidy_sources`][specsolve._sources.tidy_sources] read them."""
        if labels.dtype != pl.String:
            return cls(name, labels, None)
        ordered = pl.Enum(labels)
        return cls(name, labels.cast(ordered), pl.col(name).cast(ordered, strict=False))

    @property
    def size(self) -> int:
        """How many labels the dimension has."""
        return self.labels.len()

    @property
    def dtype(self) -> pl.DataType:
        """The type a column over this dimension holds once it is encoded."""
        return self.labels.dtype

    @cached_property
    def first(self) -> int | None:
        """The first label where the labels are consecutive ascending integers, so a label less it is its position."""
        if not self.labels.dtype.is_integer() or self.labels.is_empty():
            return None
        first = int(self.labels[0])
        return first if np.array_equal(self.labels.to_numpy(), np.arange(first, first + self.size)) else None

    @cached_property
    def table(self) -> pl.LazyFrame:
        """The dimension as ``(LABEL, POSITION)``, a label beside its position."""
        return pl.LazyFrame({LABEL: self.labels, POSITION: pl.int_range(self.size, dtype=pl.Int64, eager=True)})

    def encoded(self, column: str) -> pl.Expr | None:
        """The cast of the column called *column* into [`dtype`][], or ``None`` where it arrives in it."""
        if self.encoding is None:
            return None
        return self.encoding if column == self.name else pl.col(column).cast(self.labels.dtype, strict=False)

    def holds(self, column: pl.Expr) -> pl.Expr:
        """Whether each value of an encoded *column* is one of this dimension's labels; a null is none."""
        if self.encoding is not None:
            return column.is_not_null()
        if self.first is not None:
            return column.is_between(self.first, self.first + self.size - 1).fill_null(False)
        return column.is_in(self.labels.implode()).fill_null(False)

    def position(self, column: pl.Expr) -> pl.Expr:
        """An encoded *column* of this dimension's labels as each label's position."""
        if self.labels.dtype == pl.Enum:
            return column.to_physical().cast(pl.Int64)
        if self.first is not None:
            return column.cast(pl.Int64) - self.first
        return column.replace_strict(
            self.labels, pl.int_range(self.size, dtype=pl.Int64, eager=True), return_dtype=pl.Int64
        )


def label_product(columns: Mapping[str, Dimension]) -> pl.LazyFrame:
    """Every combination of the labels of each of *columns*' dimensions, one column per name, in row-major order."""
    tables = [dimension.table.select(pl.col(LABEL).alias(column)) for column, dimension in columns.items()]
    product = tables[0]
    for table in tables[1:]:
        product = product.join(table, how='cross', maintain_order='left_right')
    return product


@dataclass(frozen=True)
class AttachedSources:
    """The data a program is built against.

    ``parameters`` are tidy ``(dims…, value)``, a ``float`` parameter's value
    a ``Float64`` whatever column it arrived in, and a parameter that declares
    a value for a missing row filled with it; ``dimensions`` hold each
    dimension's labels and what turns one into its position;
    ``relations`` hold no row for a key that maps nowhere. Every column over a
    dimension is in that dimension's [`dtype`][specsolve._attached.Dimension.dtype].
    ``given`` holds the
    coordinates the data gave for each filled parameter, which a bare name in
    a ``where`` still asks about. ``parameter_rows`` are cached table heights.
    ``settled`` is each atom of a ``where`` that the
    data settles: ``True`` where it holds everywhere, ``False`` where
    nowhere ([`settle`][specsolve._engine.conditions.settle]). ``program`` is
    the program the data is attached to: as compiled until
    [`attach`][specsolve._engine.attaching.attach] has run, and from then on
    [`specialized`][specsolve._engine.attaching.specialized] to what the data
    settled, which is the one a build reads.
    """

    parameters: Mapping[str, pl.LazyFrame]
    dimensions: Mapping[str, Dimension]
    relations: Mapping[str, pl.LazyFrame]
    parameter_rows: Mapping[str, int]
    program: program.Program
    given: Mapping[str, pl.LazyFrame] = field(default_factory=dict)
    settled: Mapping[program.Condition, bool] = field(default_factory=dict)

    def positions(self, dims: tuple[str, ...]) -> Positions:
        """The product of *dims*, each coordinate at its row-major position."""
        return Positions(dims, tuple(self.dimensions[d].size for d in dims))

    def product_size(self, dims: Iterable[str]) -> int:
        """How many coordinates the product of *dims* holds: one for each combination of their labels."""
        return self.positions(tuple(dims)).size

    def is_dense(self, parameter: str) -> bool:
        """Whether *parameter* has a row at every coordinate of the dimensions it declares.

        [`encoded`][specsolve._encoding.encoded] refuses a repeated coordinate
        and a label its dimension lacks, so a table as tall as the product of
        its dimensions has one row at each.
        """
        return self.parameter_rows[parameter] == self.product_size(self.program.parameters[parameter].dims)

    def dense_values(self, name: str) -> pl.Series:
        """Parameter *name*'s values as numbers, one per position of its dimensions, in position order.

        Read by position: *name* has a row at every coordinate
        ([`is_dense`][]), so a coordinate's position is its key. A table
        already in position order is read as it is; any other order is
        scattered into one.

        Raises:
            SpecsolveError: The table is as tall as the product and still misses
                a coordinate, which [`encoded`][specsolve._encoding.encoded]'s
                refusal of a repeated coordinate rules out.
        """
        dims = tuple(self.program.parameters[name].dims)
        size = self.product_size(dims)
        position = self.positions(dims).of(lambda d: self.dimensions[d].position(pl.col(d)))
        table = self.parameters[name].select(position.alias(POSITION), pl.col(VALUE).cast(pl.Float64)).pipe(collected)
        at, values = table.get_column(POSITION), table.get_column(VALUE)
        if at.len() == size and (at == pl.int_range(size, dtype=pl.Int64, eager=True)).all():
            return values
        placed = pl.repeat(None, size, dtype=pl.Float64, eager=True).scatter(at, values)
        if placed.null_count():
            msg = f"parameter '{name}' is as tall as the product of its dimensions and does not cover it"
            raise SpecsolveError(msg)
        return placed
