"""The data a program is built against, as the engine reads it: each dimension's labels and positions, and the tables encoded against them.

A label's position is its row among its dimension's labels, and a
coordinate's is its row in the row-major product ([`Positions`][]). Every
index and every check of a repeated coordinate reads that one rule, so two
builds of one model agree on every index.
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass, field, is_dataclass
from functools import cached_property
from typing import TYPE_CHECKING

import numpy as np
import polars as pl
from mathspec import program

from specsolve._collect import collected
from specsolve._names import InternalColumn, PublicColumn
from specsolve.errors import SpecsolveError

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Iterator


@dataclass(frozen=True)
class AttachPlan:
    """What attaching data to the program *compiled*, as written, and building it take: each worked out once, when first asked for, as no data changes it."""

    compiled: program.Program

    @cached_property
    def conditions(self) -> list[tuple[program.Mask, frozenset[str]]]:
        """Each condition with every name in it, which only an update asks for."""
        return [(c, _names_in(c)) for c in conditions_of(self.compiled)]

    @cached_property
    def assumptions(self) -> list[tuple[str, frozenset[str]]]:
        """The name of each assumption with every name in it, which only an update asks for."""
        return [(name, _names_in(a)) for name, a in self.compiled.assumptions.items()]

    @cached_property
    def filled(self) -> frozenset[str]:
        """The parameters read under a divisor or a power, where a missing 0 is a number: ``x / (1 + d)``, ``g ** d``."""
        named = tuple(e.expression for e in self.compiled.expressions.values())
        nodes = program.walk(*self.compiled.roots, *named)
        under = [
            n.divisor if isinstance(n, program.Divide) else n
            for n in nodes
            if isinstance(n, program.Divide | program.Power)
        ]
        return program.parameters_of(*under)

    @cached_property
    def compared(self) -> frozenset[str]:
        """The dimensions whose labels a comparison reads, each alias as the dimension it stands for; only an update asks for them.

        Everything else reads a label's position, so other labels in their
        places give the same model.
        """
        compared = set[str]()
        for node in nodes_in(self.compiled):
            if isinstance(node, program.DimensionComparison):
                compared.add(node.name)
            elif isinstance(node, program.DimensionTableComparison | program.DimensionTablePairComparison):
                compared.add(dict(self.compiled.dimension_tables[node.name].columns)[node.column])
        return frozenset(self.compiled.dimensions[d].alias or d for d in compared)

    @cached_property
    def shared(self) -> frozenset[str]:
        """The named expressions the math reads more than once."""
        nodes = program.walk(*self.compiled.roots)
        reads = Counter(n.name for n in nodes if isinstance(n, program.ExpressionReference))
        return frozenset(name for name, count in reads.items() if count > 1)

    @cached_property
    def variable_order(self) -> list[str]:
        """The variables, each after those its ``where:`` reads and in the program's order otherwise.

        A ``where:`` that names a variable reads the coordinates it was built
        at, so it cannot build first. A name is placed once, so a cycle ends the ordering.
        """
        variables, seen, order = self.compiled.variables, set[str](), list[str]()

        def place(name: str) -> None:
            if name not in seen:
                seen.add(name)
                where = variables[name].where
                reads = frozenset[str]() if where is None else where.names_read
                for read in [n for n in variables if n in reads]:
                    place(read)
                order.append(name)

        for name in variables:
            place(name)
        return order

    @cached_property
    def constraint_order(self) -> list[str]:
        """The constraints, the quadratic ones last."""
        constraints = self.compiled.constraints
        return sorted(constraints, key=lambda name: declares_quadratic(constraints[name]))


def declares_quadratic(c: program.Constraint) -> bool:
    """Whether constraint *c* multiplies two variable-carrying operands, either side."""
    return program.is_quadratic(c.lhs) or program.is_quadratic(c.rhs)


def conditions_of(compiled: program.Program) -> list[program.Mask]:
    """Every ``where``, and every ``cases:`` region the rows and bounds read."""
    entries = [*compiled.variables.values(), *compiled.constraints.values(), *compiled.assumptions.values()]
    bounds = [b for v in compiled.variables.values() for b in (v.lower, v.upper) if b is not None]
    regions = [
        r.when
        for node in program.walk(*compiled.roots, *bounds)
        if isinstance(node, program.Cases)
        for r in node.regions
    ]
    return [*(e.where for e in entries if e.where is not None), *regions]


def _names_in(node: object) -> frozenset[str]:
    """Every string anywhere in *node*, so no name it reads is missed."""
    return frozenset(part for part in nodes_in(node) if isinstance(part, str))


def nodes_in(node: object) -> Iterator[object]:
    """*node*, a part of a program, and every part of it, in no order.

    A program shares its parts: a named expression is one object wherever its
    name stands. Such an object is given once, with what it holds, so the time
    this takes grows with the size of the program and not with the number of
    ways to a part.
    """
    seen, parts = set[int](), [node]
    while parts:
        part = parts.pop()
        if isinstance(part, Mapping):
            parts.extend(part.values())
        elif isinstance(part, tuple):
            parts.extend(part)
        elif is_dataclass(part):
            if id(part) in seen:
                continue
            seen.add(id(part))
            parts.extend(vars(part).values())
        yield part


@dataclass(frozen=True)
class Positions:
    """The product of *dims*, of *sizes* labels each, each coordinate at its row-major position, the last running fastest."""

    dims: tuple[str, ...]
    sizes: tuple[int, ...]

    @property
    def size(self) -> int:
        """How many coordinates the product holds."""
        return math.prod(self.sizes)

    def of(self, position: Callable[[str], pl.Expr]) -> pl.Expr:
        """Each coordinate's position, *position* reading each dimension's off the table in hand."""
        combined: pl.Expr = pl.lit(0, dtype=pl.Int64)
        for dim, size in zip(self.dims, self.sizes, strict=True):
            combined = combined * size + position(dim)
        return combined.cast(pl.Int64)

    def grid(self, order: tuple[str, ...]) -> np.ndarray:
        """Every coordinate's position, listed row-major over *order*, the same dimensions reordered.

        An outer sum of one 32-bit range per dimension: dividing a coordinate's
        number once per dimension costs several times as much.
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
    #: The labels in arrival order; ``String`` ones as an ``Enum``, so a physical code is a position, and the
    #: tuples of a dimension with members as their positions.
    labels: pl.Series
    #: The cast of column [`name`][] into the labels' type, null off the labels, or ``None`` where
    #: none is needed. Shared, as a cast to an ``Enum`` of many labels costs a fixed time per expression.
    encoding: pl.Expr | None
    #: A dimension with members' labels as they arrived, one struct per tuple, row for row with
    #: [`labels`][]; ``None`` for any other dimension.
    tuples: pl.Series | None = None

    @classmethod
    def of(cls, name: str, labels: pl.Series) -> Dimension:
        """The dimension *name* over *labels*."""
        if isinstance(labels.dtype, pl.Struct):
            return cls(name, pl.int_range(labels.len(), dtype=pl.Int64, eager=True).alias(name), None, labels)
        if labels.dtype != pl.String:
            return cls(name, labels, None)
        ordered = pl.Enum(labels)
        return cls(name, labels.cast(ordered), pl.col(name).cast(ordered, strict=False))

    @property
    def size(self) -> int:
        """How many labels the dimension has."""
        return self.labels.len()

    def has_labels_of(self, other: Dimension) -> bool:
        """Whether *other* has the same labels in the same order and type."""
        same = self.labels.dtype == other.labels.dtype and self.labels.equals(other.labels)
        if self.tuples is None or other.tuples is None:
            return same and self.tuples is other.tuples
        return same and self.tuples.dtype == other.tuples.dtype and self.tuples.equals(other.tuples)

    @cached_property
    def first(self) -> int | None:
        """The first label of consecutive ascending integers, so a label less it is its position, else ``None``."""
        if not self.labels.dtype.is_integer() or self.labels.is_empty():
            return None
        first = int(self.labels[0])
        return first if np.array_equal(self.labels.to_numpy(), np.arange(first, first + self.size)) else None

    @cached_property
    def table(self) -> pl.LazyFrame:
        """The dimension as ``(InternalColumn.LABEL, InternalColumn.POSITION)``."""
        return pl.LazyFrame(
            {
                InternalColumn.LABEL: self.labels,
                InternalColumn.POSITION: pl.int_range(self.size, dtype=pl.Int64, eager=True),
            }
        )

    def encoded(self, column: str) -> pl.Expr | None:
        """The cast of the column called *column* into the labels' type, or ``None`` where it arrives in it."""
        if self.encoding is None:
            return None
        return self.encoding if column == self.name else pl.col(column).cast(self.labels.dtype, strict=False)

    def with_positions(self, table: pl.DataFrame, column: str) -> pl.DataFrame:
        """*table* with the structs in *column* as the positions of their tuples, null off them; as it is for a dimension without members.

        A join on the struct hashes each struct once where a ``replace_strict``
        costs several times that.
        """
        if self.tuples is None:
            return table
        positions = pl.DataFrame({column: self.tuples, InternalColumn.POSITION: self.labels})
        matched = table.select(column).join(positions, on=column, how='left', maintain_order='left')
        return table.with_columns(matched.get_column(InternalColumn.POSITION).alias(column))

    def decoded(self, column: str) -> pl.Expr | None:
        """An encoded *column* back in the type a caller joins against, or ``None`` where it already is.

        An ``Enum`` label becomes its ``String``, and a tuple's position its struct.
        """
        if self.tuples is not None:
            return pl.lit(self.tuples).gather(pl.col(column)).alias(column)
        if self.labels.dtype == pl.Enum:
            return pl.col(column).cast(pl.String)
        return None

    def holds(self, column: pl.Expr) -> pl.Expr:
        """Whether each value of an encoded *column* is one of the labels; a null is not."""
        if self.encoding is not None:
            return column.is_not_null()
        if self.first is not None:
            return column.is_between(self.first, self.first + self.size - 1).fill_null(False)
        return column.is_in(self.labels.implode()).fill_null(False)

    def position(self, column: pl.Expr) -> pl.Expr:
        """An encoded *column* as each label's position."""
        if self.labels.dtype == pl.Enum:
            return column.to_physical().cast(pl.Int64)
        if self.first is not None:
            return column.cast(pl.Int64) - self.first
        return column.replace_strict(
            self.labels, pl.int_range(self.size, dtype=pl.Int64, eager=True), return_dtype=pl.Int64
        )


def lists_the_coordinates_of(table: pl.DataFrame, other: pl.DataFrame, dims: Iterable[str]) -> bool:
    """Whether *table* lists the coordinates over *dims* that *other* does, in the same order."""
    return table.height == other.height and all(
        table.schema[d] == other.schema[d] and table.get_column(d).equals(other.get_column(d)) for d in dims
    )


@dataclass(frozen=True, eq=False)
class Relabelling:
    """The labels a dimension had, and as many it has now, each in the place of its own."""

    was: pl.Series
    now: pl.Series

    @cached_property
    def _distance(self) -> int | None:
        """How far each label moved, where all moved alike, as a time window's do, else ``None``."""
        dtypes = (self.was.dtype, self.now.dtype)
        if pl.UInt64 in dtypes or not (self.was.dtype.is_integer() or self.was.dtype.is_temporal()):
            return None
        moved = self.now.cast(pl.Int64) - self.was.cast(pl.Int64)
        return int(moved[0]) if moved.min() == moved.max() else None

    def of(self, column: pl.Series) -> pl.Series:
        """*column*, all of whose values are labels a dimension had, with each as the one in its place now.

        Labels that all moved by one distance are added to: a join costs ten
        times that. A ``UInt64`` may not fit the ``Int64`` they are added in,
        so its labels are joined.
        """
        if self.was.dtype == pl.Enum:
            return self.now.gather(column.to_physical()).alias(column.name)
        if self._distance is not None:
            return (column.cast(pl.Int64) + self._distance).cast(self.now.dtype).alias(column.name)
        places = pl.DataFrame({InternalColumn.LABEL: self.was, column.name: self.now})
        listed = column.alias(InternalColumn.LABEL).to_frame()
        found = listed.join(places, on=InternalColumn.LABEL, how='left', maintain_order='left')
        return found.get_column(column.name)


def at_labels(table: pl.DataFrame, changes: Mapping[str, Relabelling]) -> pl.DataFrame:
    """*table* with each column in *changes*, by the relabelling of its dimension, at the labels that has now."""
    table = table.clone()
    for column, relabelling in changes.items():
        if column in table.columns:
            table.replace_column(table.get_column_index(column), relabelling.of(table.get_column(column)))
    return table


def label_product(columns: Mapping[str, Dimension]) -> pl.LazyFrame:
    """The row-major product of *columns*' labels, one column per name."""
    tables = [
        dimension.table.select(pl.col(InternalColumn.LABEL).alias(column)) for column, dimension in columns.items()
    ]
    product = tables[0]
    for table in tables[1:]:
        product = product.join(table, how='cross', maintain_order='left_right')
    return product


@dataclass(frozen=True)
class Change:
    """What the data of an update changes of the data in the standing build, by the name of each dimension, mapping and parameter."""

    #: Every one read otherwise than it was.
    names: frozenset[str]
    #: Those of them with other labels, or with rows at other coordinates or in another order. The rest have new values alone.
    at_other_coordinates: frozenset[str]


@dataclass(frozen=True)
class AttachedSources:
    """The data a program is built against, every column over a dimension in the type of its [`labels`][specsolve._attached.Dimension.labels].

    ``parameters`` are tidy ``(dims…, value)``, a ``float`` one in ``Float64``;
    ``tables`` hold each dimension's table, one row per label and one column
    per column, a null where a mapping gives the label none. ``given`` holds the
    coordinates the data gave a filled parameter, which a bare name in a
    ``where`` asks about, and ``settled`` the atoms the data settles
    ([`settle`][specsolve._engine.conditions.settle]). ``program`` is as
    compiled until [`attach`][specsolve._engine.attaching.attach] has run,
    and specialized to the data from then on.
    """

    parameters: Mapping[str, pl.LazyFrame]
    dimensions: Mapping[str, Dimension]
    tables: Mapping[str, pl.LazyFrame]
    parameter_rows: Mapping[str, int]
    program: program.Program
    plan: AttachPlan
    given: Mapping[str, pl.LazyFrame] = field(default_factory=dict)
    settled: Mapping[program.Condition, bool] = field(default_factory=dict)
    #: What an update changes; `None` in a first build.
    change: Change | None = None
    #: The parameters an update holds as the standing build's table at other values, so with its coordinates row for row.
    swapped: frozenset[str] = frozenset()

    def positions(self, dims: tuple[str, ...]) -> Positions:
        """The product of *dims*, each coordinate at its row-major position."""
        return Positions(dims, tuple(self.dimensions[d].size for d in dims))

    def product_size(self, dims: Iterable[str]) -> int:
        """How many coordinates the product of *dims* holds."""
        return self.positions(tuple(dims)).size

    def is_dense(self, parameter: str) -> bool:
        """Whether *parameter* has a row at every coordinate: as tall as its product, as no coordinate repeats."""
        return self.parameter_rows[parameter] == self.product_size(self.program.parameters[parameter].dims)

    def dense_values(self, name: str) -> pl.Series:
        """Dense parameter *name*'s values as numbers in position order, scattered into it where they arrive in another.

        Raises:
            SpecsolveError: The table misses a coordinate, which the refusal of
                a repeated one rules out.
        """
        dims = tuple(self.program.parameters[name].dims)
        size = self.product_size(dims)
        position = self.positions(dims).of(lambda d: self.dimensions[d].position(pl.col(d)))
        table = (
            self.parameters[name]
            .select(position.alias(InternalColumn.POSITION), pl.col(PublicColumn.VALUE).cast(pl.Float64))
            .pipe(collected)
        )
        at, values = table.get_column(InternalColumn.POSITION), table.get_column(PublicColumn.VALUE)
        if at.len() == size and (at == pl.int_range(size, dtype=pl.Int64, eager=True)).all():
            return values
        placed = pl.repeat(None, size, dtype=pl.Float64, eager=True).scatter(at, values)
        if placed.null_count():
            msg = f"parameter '{name}' is as tall as the product of its dimensions and does not cover it"
            raise SpecsolveError(msg)
        return placed
