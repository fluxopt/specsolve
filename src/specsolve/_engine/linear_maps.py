"""The numbers of an entry as a linear map of the values of parameters, read off the entry's own queries.

An entry that is linear in a parameter reads it as it reads a variable. So an
update reads the entry once with each changed parameter as a variable of one
column per value: its coefficients are then the map from the values to the
entry's numbers, sums and lookups and all, and a product of two such variables
is the product of two values. A later update of those parameters alone applies
the map and runs no query.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from itertools import accumulate
from typing import TYPE_CHECKING, Any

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


#: An entry's part of columns of the sink tables, each a vector: numbers, and the row and the column of each coefficient.
type NumberColumns = dict[InternalColumn, Any]  # pyrefly: ignore[explicit-any] — an index or a number


@dataclass(frozen=True)
class LinearMap:
    """Numbers that are each a sum of products and an offset, a product being one value times another times a scale."""

    #: The number each product is added to, by its position.
    at: Ints
    #: The positions of the two values in each product.
    one: Ints
    other: Ints
    scale: Floats
    #: What each number has beside its products.
    offset: Floats
    #: What a number is rounded to, for the bounds of an integer variable.
    rounded: Callable[[Floats], Floats] | None = None

    @classmethod
    def read(cls, at: Ints, one: Ints, other: Ints, scale: Floats, offset: Floats, values: int) -> LinearMap | None:
        """The map of the products given, beside *offset*, each factor one of so many *values* or the one after them; ``None`` where none reads a value."""
        reads = np.minimum(one, other) < values
        if not reads.any():
            return None
        offset = offset + np.bincount(at[~reads], scale[~reads], offset.size)
        return cls(at[reads], one[reads], other[reads], scale[reads], offset)

    def apply(self, values: Floats) -> Floats | None:
        """Every number at *values*, or ``None`` where one a value gives is not finite."""
        with np.errstate(over='ignore', invalid='ignore'):
            products = values[self.one] * values[self.other] * self.scale
            numbers = np.bincount(self.at, products, self.offset.size) + self.offset
        if not np.isfinite(numbers[self.at]).all():
            return None
        return numbers if self.rounded is None else self.rounded(numbers)


@dataclass(frozen=True)
class EntryMap:
    """An entry's numbers as linear maps of the values of *parameters*; true for as long as nothing else the entry reads changes.

    The maps read the values attached, and so finite, one parameter's after the
    other's, and after them a one, for a product of a single value.
    """

    parameters: tuple[str, ...]
    #: The map of the numbers in each column of the sink tables that a parameter is in.
    maps: Mapping[InternalColumn, LinearMap]
    #: The row in the entry and the column of each coefficient, in that order, a zero one too; ``None`` where no parameter is in one.
    cells: tuple[Ints, Ints] | None = None

    def apply(self, tables: Mapping[str, pl.LazyFrame]) -> NumberColumns | None:
        """The entry's part of each column of the sink tables a parameter is in, at the values in *tables*, or ``None`` where a number is not finite.

        Coefficients come with the row and the column of each, and none for a zero.
        """
        values = [collected(tables[name]).get_column(PublicColumn.VALUE) for name in self.parameters]
        numbers = self.numbers_at([v.cast(pl.Float64).to_numpy() for v in values])
        return None if numbers is None else self.placed(numbers)

    def numbers_at(self, values: Sequence[Floats]) -> dict[InternalColumn, Floats] | None:
        """The entry's numbers at the *values* of each parameter, a zero coefficient among them, or ``None`` where one is not finite."""
        together = np.concatenate([*values, np.ones(1)])
        columns: dict[InternalColumn, Floats] = {}
        for column, m in self.maps.items():
            if (numbers := m.apply(together)) is None:
                return None
            columns[column] = numbers
        return columns

    def placed(self, numbers: Mapping[InternalColumn, Floats]) -> NumberColumns:
        """*numbers* with the row and the column of each coefficient, and none for a zero."""
        if self.cells is None:
            return {**numbers}
        coefficients, (row, column) = numbers[InternalColumn.COEFFICIENT], self.cells
        at = slice(None) if coefficients.all() else np.flatnonzero(coefficients)
        return {
            **numbers,
            InternalColumn.ROW: row[at],
            InternalColumn.COL: column[at],
            InternalColumn.COEFFICIENT: coefficients[at],
        }

    def gives(self, had: NumberColumns, tables: Mapping[str, pl.LazyFrame]) -> bool:
        """Whether the values in *tables* give the numbers an entry *had*, but for rounding."""
        numbers = self.apply(tables)
        return numbers is not None and all(_are_close(given, had[column]) for column, given in numbers.items())

    def at_columns(self, moves: Ints) -> EntryMap:
        """This map once each column's index is as much higher as *moves* says at it, which keeps their order."""
        if self.cells is None:
            return self
        row, column = self.cells
        return replace(self, cells=(row, column + moves[column]))


def _are_close(given: Floats | Ints, had: Floats | Ints) -> bool:
    """Whether two vectors have the same whole numbers, or the same numbers to 1e-9 of each and of the largest."""
    if given.shape != had.shape or np.issubdtype(had.dtype, np.integer):
        return np.array_equal(given, had)
    largest = np.abs(had[np.isfinite(had)]).max(initial=0.0)
    return np.allclose(given, had, rtol=1e-9, atol=1e-9 * largest)


class ParametersAsVariables(QueryBuilder):
    """The query builder that reads some parameters as variables, with one column per value after the model's own."""

    #: The column of each one's first value.
    first_columns: Mapping[str, int]
    #: The column after them all, which stands for the number one.
    one: int

    @classmethod
    def of(cls, builder: QueryBuilder, names: Sequence[str], first: int) -> ParametersAsVariables:
        """*builder* with the parameters *names* as variables at the columns from *first*, one after the other."""
        rows = builder.scope.attached.parameter_rows
        *starts, one = accumulate((rows[name] for name in names), initial=first)
        made = cls(builder.scope, builds=True, shared=builder.shared)
        object.__setattr__(made, 'first_columns', dict(zip(names, starts, strict=True)))
        object.__setattr__(made, 'one', one)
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
