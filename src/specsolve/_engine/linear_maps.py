"""The numbers of an entry as a linear map of the values of parameters, read off the entry's own queries.

An entry that is linear in a parameter reads it as it reads a variable. So an
update reads the entry once with each changed parameter as a variable of one
column per value: its coefficients are then the map from the values to the
entry's numbers, sums and lookups and all. A later update of those parameters
alone applies the map and runs no query.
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
    from collections.abc import Callable, Collection, Iterable, Mapping, Sequence

    from specsolve._engine.terms import Term
    from specsolve._sinks.tables import Floats, Ints


@dataclass(frozen=True)
class LinearMap:
    """Numbers as sums of scaled values: a sparse matrix by row, and an offset."""

    #: The position of each number, ascending, in the vector that holds it.
    at: Ints
    #: Where the values of each number start in ``source`` and ``scale``.
    starts: Ints
    #: The position of each value a number adds up, and what it is multiplied by.
    source: Ints
    scale: Floats
    #: What each number has beside those values.
    offset: Floats | float

    @classmethod
    def read(cls, scaled: pl.LazyFrame | None, beside: pl.LazyFrame | None) -> LinearMap | None:
        """The map of *scaled*, ``(at, source, scale)``, with *beside*, ``(at, number)``, as its offset; ``None`` without a value."""
        if scaled is None or not (table := scaled.pipe(collected)).height:
            return None
        at, source, scale = (table.to_series(i).to_numpy() for i in range(3))
        if (np.diff(at) < 0).any():
            order = np.argsort(at, kind='stable')
            at, source, scale = at[order], source[order], scale[order]
        starts = np.flatnonzero(np.diff(at, prepend=at[0] - 1))
        at = at[starts]
        offset: Floats | float = 0.0
        if beside is not None:
            others, numbers = (beside.pipe(collected).to_series(i).to_numpy() for i in range(2))
            position, there = positions_among(at, others)
            offset = np.bincount(position[there], numbers[there], at.size)
        return cls(at, starts, source, scale, offset)

    def apply(self, values: Floats) -> Floats:
        """The number at each of ``at`` that *values* give, not finite where one overflows."""
        with np.errstate(over='ignore', invalid='ignore'):
            return np.add.reduceat(values[self.source] * self.scale, self.starts) + self.offset


@dataclass(frozen=True)
class EntryMap:
    """An entry's numbers as linear maps of the values of *parameters*, one's after the other's; true for as long as nothing else the entry reads changes."""

    parameters: tuple[str, ...]
    #: The map of the numbers in each column of the sink tables that a parameter is in, each number at a position in the entry's share.
    maps: Mapping[InternalColumn, LinearMap]
    #: Which coefficients the map gives are in the model, as a constraint has none for a zero; ``None`` where all are.
    nonzero: Ints | None = None
    #: The row in the share and the column of each coefficient the map gives, a zero one too; ``None`` where ``nonzero`` is.
    cells: tuple[Ints, Ints] | None = None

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


def is_linear_in(names: Collection[str], *expressions: program.Expression) -> bool:
    """Whether each of *expressions* is linear in the parameters *names* together, of degree two at most with them as variables, and fills no gap of them with a number."""

    def reads(node: program.Expression) -> bool:
        return not program.parameters_of(node).isdisjoint(names)

    for node in program.walk(*expressions):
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


def values_of(tables: Iterable[pl.LazyFrame]) -> Floats:
    """The values in *tables*, attached and so finite, one table's after the other's."""
    values = [collected(table).get_column(PublicColumn.VALUE).cast(pl.Float64).to_numpy() for table in tables]
    return values[0] if len(values) == 1 else np.concatenate(values)


def positions_among(places: Ints, at: Ints) -> tuple[Ints, np.ndarray[tuple[int], np.dtype[np.bool_]]]:
    """The position of each of *at* among the ascending *places*, and whether it is one of them."""
    if not places.size:
        return np.zeros(at.size, dtype=np.int64), np.zeros(at.size, dtype=np.bool_)
    position = np.minimum(np.searchsorted(places, at), places.size - 1)
    return position, places[position] == at
