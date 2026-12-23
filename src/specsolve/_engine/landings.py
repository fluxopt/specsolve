"""Where each value of a parameter lands in the numbers of an entry, read off the entry's own queries.

An entry that is linear in a parameter reads it as it reads a variable. So an
update reads the entry with the changed parameter standing in as a variable of
one column per value: its coefficients are the map from the values to the
entry's numbers, sums and lookups and all, and the map gives the numbers. A
later update of that parameter alone follows the map and runs no query.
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
from specsolve._sinks.tables import as_run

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

    def beside(self, at: Ints, numbers: Floats) -> LinearMap:
        """This map where each of *numbers* adds to the number at its place in *at*, if a value lands there."""
        places = np.arange(self.at.start, self.at.stop) if isinstance(self.at, slice) else self.at
        place, there = found_among(places, at)
        return replace(self, offset=np.bincount(place[there], numbers[there], places.size)) if there.any() else self


@dataclass(frozen=True)
class Landing:
    """How an entry's numbers follow *parameter*, true for as long as nothing else the entry reads changes."""

    parameter: str
    #: The entry's constants or constant, and its coefficients or costs; ``None`` where the parameter is in none of them.
    constants: LinearMap | None = None
    coefficients: LinearMap | None = None
    #: The coefficients the entry has no place for, as they were zero; any other value builds it again.
    dropped: LinearMap | None = None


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
    """The values in *table*, attached and so finite, or ``None`` where they are no numbers."""
    column = collected(table).get_column(PublicColumn.VALUE)
    return column.cast(pl.Float64).to_numpy() if column.dtype.is_numeric() else None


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
    return LinearMap(as_run(at if starts is None else at[starts]), as_run(source), one, starts)


def found_among(places: Ints, at: Ints) -> tuple[Ints, np.ndarray[tuple[int], np.dtype[np.bool_]]]:
    """Where each of *at* stands among the ascending *places*, at least one, and whether it is one of them."""
    place = np.minimum(np.searchsorted(places, at), places.size - 1)
    return place, places[place] == at
