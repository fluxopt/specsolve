"""Where each value of a parameter lands in the numbers of an entry, read off the entry's own queries.

An entry that is linear in a parameter reads it as it reads a variable. So the
queries that build an entry, run once with the parameter standing in as a
variable of one column per value, give the map from its values to the entry's
numbers as coefficients, sums and lookups and all. A later update of that
parameter alone follows the map and runs no query.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

import numpy as np
import polars as pl
from mathspec import program

from specsolve._collect import collected
from specsolve._engine.queries import QueryBuilder
from specsolve._names import InternalColumn, PublicColumn

if TYPE_CHECKING:
    from specsolve._engine.terms import Term
    from specsolve._sinks.tables import Floats, Ints


@dataclass(frozen=True)
class LinearMap:
    """The numbers at *at*, each *offset* plus every value at *source* that lands there times its *scale*."""

    at: Ints | slice
    source: Ints | slice
    scale: Floats | float
    #: Where the values of each number start in *source*, or ``None`` where each number has one.
    starts: Ints | None
    offset: Floats | None = None

    def of(self, values: Floats) -> Floats:
        """The numbers *values* give, one per place in *at*."""
        landed = values[self.source] * self.scale
        if self.starts is not None:
            landed = np.add.reduceat(landed, self.starts)
        return landed if self.offset is None else landed + self.offset

    def over(self, values: Floats, was: Floats) -> Floats:
        """*was* with the numbers *values* give."""
        landed = self.of(values)
        if landed.size == was.size:
            return landed
        out = was.copy()
        out[self.at] = landed
        return out

    def beside(self, values: Floats, was: Floats) -> LinearMap:
        """This map with the offsets that give the numbers *was* over *values*: what other terms add, zero up to rounding."""
        landed, now = self.of(values), was[self.at]
        offset = now - landed
        offset[np.abs(offset) <= 1e-12 * (np.abs(now) + np.abs(landed))] = 0.0
        return replace(self, offset=offset if offset.any() else None)


@dataclass(frozen=True)
class Landing:
    """How an entry's numbers follow *parameter*, true for as long as nothing else the entry reads changes."""

    parameter: str
    #: The parameter's table when it was learned, for the order of its rows.
    table: pl.LazyFrame
    #: The entry's constants or constant, and its coefficients or costs; ``None`` where the parameter is in none of them.
    constants: LinearMap | None = None
    coefficients: LinearMap | None = None
    #: The coefficients the entry has no place for, as they were zero; any other value builds it again.
    dropped: LinearMap | None = None
    #: Whether the maps are worked out: an entry not linear in the parameter stays without.
    learned: bool = False


class LandingBuilder(QueryBuilder):
    """The query builder with one parameter standing in as a variable, its columns after the model's own."""

    #: The parameter, and the column its first value stands at.
    standing_in: tuple[str, int]

    @classmethod
    def beside(cls, builder: QueryBuilder, name: str, first: int) -> LandingBuilder:
        """*builder* with parameter *name* at the columns from *first*."""
        made = cls(builder.scope, builds=True, shared=builder.shared)
        object.__setattr__(made, 'standing_in', (name, first))
        return made

    def _parameter_term(self, name: str) -> Term:
        term = super()._parameter_term(name)
        parameter, first = self.standing_in
        if name != parameter:
            return term
        table = collected(term.table).select(
            *term.dims,
            pl.int_range(first, first + pl.len(), dtype=pl.Int64).alias(InternalColumn.COL),
            pl.lit(1.0, dtype=pl.Float64).alias(InternalColumn.COEFFICIENT),
        )
        return replace(term, table=table.lazy(), kind='linear', parameters=frozenset())


def is_linear_in(e: program.Expression, name: str) -> bool:
    """Whether *e* is linear in parameter *name*, of degree two at most with it as a variable, and fills no gap of it with a number."""

    def reads(node: program.Expression) -> bool:
        return name in program.parameters_of(node)

    for node in program.walk(e):
        if isinstance(node, program.Power) and reads(node):
            return False
        if isinstance(node, program.Divide) and reads(node.divisor):
            return False
        if isinstance(node, program.Join | program.Translate) and node.fill and reads(node.operand):
            return False
        if isinstance(node, program.Multiply):
            for side, other in ((node.left, node.right), (node.right, node.left)):
                if reads(side) and (
                    reads(other)
                    or program.is_quadratic(other)
                    or (program.carries_variable(side) and program.carries_variable(other))
                ):
                    return False
    return True


def values_of(table: pl.LazyFrame) -> Floats | None:
    """The values in *table*, or ``None`` where one is missing or not finite."""
    column = collected(table).get_column(PublicColumn.VALUE)
    if not column.dtype.is_numeric() or column.null_count():
        return None
    values = column.cast(pl.Float64).to_numpy()
    return values if np.isfinite(values).all() else None


def same_order(before: pl.LazyFrame, now: pl.LazyFrame) -> bool:
    """Whether two tables of one parameter list the same coordinates in the same order."""
    was, new = collected(before).drop(PublicColumn.VALUE), collected(now).drop(PublicColumn.VALUE)
    return was.schema == new.schema and all(a.equals(b) for a, b in zip(was, new, strict=True))


def linear_map(at: Ints, source: Ints, scale: Floats) -> LinearMap | None:
    """The map of each value at *source*, times *scale*, onto the number *at* it, or ``None`` without a value."""
    if not at.size:
        return None
    if (np.diff(at) < 0).any():
        order = np.argsort(at, kind='stable')
        at, source, scale = at[order], source[order], scale[order]
    first = np.diff(at, prepend=at[0] - 1) != 0
    starts = None if first.all() else np.flatnonzero(first)
    one = float(scale[0]) if (scale == scale[0]).all() else scale
    return LinearMap(_as_run(at if starts is None else at[starts]), _as_run(source), one, starts)


def _as_run(indices: Ints) -> Ints | slice:
    """*indices* as a slice where they are consecutive, which numpy reads and writes without a copy."""
    return slice(int(indices[0]), int(indices[-1]) + 1) if (np.diff(indices) == 1).all() else indices
