"""The numbers of an entry as a linear map of the values of parameters, read off the entry's own queries.

An entry that is linear in a parameter reads it as it reads a variable. So an
update reads the entry once with each changed parameter as a variable of one
column per value: its coefficients are then the map from the values to the
entry's numbers, sums and lookups and all. A product of two such variables is
the product of two values, which the map takes as one value more. A later
update of those parameters alone applies the map and runs no query.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from itertools import accumulate
from typing import TYPE_CHECKING

import numpy as np
import polars as pl
from mathspec import program

from specsolve._collect import collected
from specsolve._engine.queries import QueryBuilder
from specsolve._names import InternalColumn, PublicColumn

if TYPE_CHECKING:
    from collections.abc import Callable, Collection, Mapping, Sequence

    from specsolve._engine.terms import Term
    from specsolve._sinks.tables import Floats, Ints


@dataclass(frozen=True)
class LinearMap:
    """Numbers as sums of scaled values: a sparse matrix by row, and an offset."""

    #: The position of each number, ascending, in the vector that holds it.
    at: Ints
    #: Where the values of each number start in ``value_at`` and ``scale``.
    starts: Ints
    #: The position of each value a number adds up, and what it is multiplied by.
    value_at: Ints
    scale: Floats
    #: What each number has beside those values.
    offset: Floats | float

    @classmethod
    def read(cls, scaled: pl.LazyFrame | None, beside: pl.LazyFrame | None) -> LinearMap | None:
        """The map of *scaled*, ``(at, value_at, scale)``, with *beside*, ``(at, number)``, as its offset; ``None`` without a value."""
        if scaled is None or not (table := scaled.pipe(collected)).height:
            return None
        at, value_at, scale = (table.to_series(i).to_numpy() for i in range(3))
        if (np.diff(at) < 0).any():
            order = np.argsort(at, kind='stable')
            at, value_at, scale = at[order], value_at[order], scale[order]
        starts = np.flatnonzero(np.diff(at, prepend=at[0] - 1))
        at = at[starts]
        offset: Floats | float = 0.0
        if beside is not None:
            others, numbers = (beside.pipe(collected).to_series(i).to_numpy() for i in range(2))
            position, there = positions_among(at, others)
            offset = np.bincount(position[there], numbers[there], at.size)
        return cls(at, starts, value_at, scale, offset)

    def apply(self, values: Floats) -> Floats:
        """The number at each of ``at`` that *values* give, not finite where one overflows."""
        with np.errstate(over='ignore', invalid='ignore'):
            return np.add.reduceat(values[self.value_at] * self.scale, self.starts) + self.offset


@dataclass(frozen=True)
class EntryMap:
    """An entry's numbers as linear maps of the [`values`][] of *parameters*; true for as long as nothing else the entry reads changes."""

    parameters: tuple[str, ...]
    #: The map of the numbers in each column of the sink tables that a parameter is in, each number at a position in the entry's share.
    maps: Mapping[InternalColumn, LinearMap]
    #: Which coefficients the map gives are in the model, as a constraint has none for a zero; ``None`` where all are.
    nonzero: Ints | None = None
    #: The row in the share and the column of each coefficient the map gives, a zero one too; ``None`` where ``nonzero`` is.
    cells: tuple[Ints, Ints] | None = None
    #: The positions of the two values in each product the maps take as a value.
    products: tuple[Ints, Ints] | None = None

    def values(self, tables: Mapping[str, pl.LazyFrame]) -> Floats:
        """What the maps read: the values of ``parameters`` in *tables*, attached and so finite, one's after the other's, and then each of ``products``."""
        columns = [collected(tables[name]).get_column(PublicColumn.VALUE) for name in self.parameters]
        values = np.concatenate([column.cast(pl.Float64).to_numpy() for column in columns])
        if self.products is None:
            return values
        one, other = self.products
        with np.errstate(over='ignore'):
            return np.concatenate([values, values[one] * values[other]])

    def at_columns(self, renumbered: Callable[[Ints], Ints]) -> EntryMap:
        """This map once each column has the index *renumbered* gives it."""
        return self if self.cells is None else replace(self, cells=(self.cells[0], renumbered(self.cells[1])))


class ParametersAsVariables(QueryBuilder):
    """The query builder that reads some parameters as variables, with one column per value after the model's own."""

    #: The column of each one's first value.
    first_columns: Mapping[str, int]

    @classmethod
    def of(cls, builder: QueryBuilder, names: Sequence[str], first: int) -> ParametersAsVariables:
        """*builder* with the parameters *names* as variables at the columns from *first*, one after the other."""
        rows = builder.scope.attached.parameter_rows
        starts = accumulate((rows[name] for name in names), initial=first)
        made = cls(builder.scope, builds=True, shared=builder.shared)
        object.__setattr__(made, 'first_columns', dict(zip(names, starts, strict=False)))
        return made

    def _parameter_term(self, name: str) -> Term:
        term = super()._parameter_term(name)
        if (first := self.first_columns.get(name)) is None:
            return term
        table = collected(term.table).select(
            *term.dims,
            pl.int_range(first, first + pl.len(), dtype=pl.Int64).alias(InternalColumn.COL),
            pl.lit(1.0, dtype=pl.Float64).alias(InternalColumn.COEFFICIENT),
        )
        return replace(term, table=table.lazy(), kind='linear', parameters=frozenset())


def degree_in(names: Collection[str], expression: program.Expression) -> int:
    """The highest degree of a term of *expression* in its variables and the parameters *names* together; three, which no map gives, where one of *names* is under a divisor or a power, or has a gap filled with a number."""
    closed: tuple[program.Expression, ...] = ()
    match expression:
        case program.VariableReference():
            return 1
        case program.ParameterReference():
            return int(expression.name in names)
        case program.Multiply():
            return degree_in(names, expression.left) + degree_in(names, expression.right)
        case program.Divide():
            closed = (expression.divisor,)
        case program.Power():
            closed = program.children(expression)
        case program.Join() | program.Translate() if expression.fill:
            closed = (expression.operand,)
    if not program.parameters_of(*closed).isdisjoint(names):
        return 3
    return max((degree_in(names, child) for child in program.children(expression)), default=0)


def positions_among(places: Ints, at: Ints) -> tuple[Ints, np.ndarray[tuple[int], np.dtype[np.bool_]]]:
    """The position of each of *at* among the ascending *places*, and whether it is one of them."""
    if not places.size:
        return np.zeros(at.size, dtype=np.int64), np.zeros(at.size, dtype=np.bool_)
    position = np.minimum(np.searchsorted(places, at), places.size - 1)
    return position, places[position] == at
