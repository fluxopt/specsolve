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
from functools import cached_property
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
    """An entry's numbers, some of them sums of scaled values and an offset: a sparse matrix by row."""

    #: Every number as it was when the map was read.
    numbers: Floats
    #: The positions in ``numbers`` of those a value gives, ascending.
    at: Ints
    #: Where the values of each of them start in ``value_at`` and ``scale``.
    starts: Ints
    #: The position of each value a number adds up, and what it is multiplied by.
    value_at: Ints
    scale: Floats
    #: What each has beside those values.
    offset: Floats
    #: What a number is rounded to, for the bounds of an integer variable.
    rounded: Callable[[Floats], Floats] | None = None

    @classmethod
    def read(
        cls, scaled: pl.LazyFrame | None, beside: pl.LazyFrame | None, places: Ints, numbers: Floats
    ) -> tuple[LinearMap, Ints] | None:
        """The map of *scaled*, ``(place, value_at, scale)``, with *beside*, ``(place, number)``, as its offset, and the place of each of its numbers; ``None`` without a value.

        They are the *numbers* the entry has, each at its one of the ascending
        *places*, and a zero at each place *scaled* gives one it has none at.
        """
        if scaled is None or not (table := scaled.pipe(collected)).height:
            return None
        place, value_at, scale = (table.to_series(i).to_numpy() for i in range(3))
        if (np.diff(place) < 0).any():
            order = np.argsort(place, kind='stable')
            place, value_at, scale = place[order], value_at[order], scale[order]
        starts = np.flatnonzero(np.diff(place, prepend=place[0] - 1))
        given = place[starts]
        offset = np.zeros(given.size)
        if beside is not None:
            others, amounts = (beside.pipe(collected).to_series(i).to_numpy() for i in range(2))
            position, there = positions_among(given, others)
            offset = np.bincount(position[there], amounts[there], given.size)
        at, there = positions_among(places, given)
        if not there.all():
            every = np.sort(np.concatenate([places, given[~there]]), kind='stable')
            had = np.zeros(every.size)
            had[np.searchsorted(every, places)] = numbers
            places, numbers, at = every, had, np.searchsorted(every, given)
        return cls(numbers, at, starts, value_at, scale, offset), places

    def apply(self, values: Floats) -> Floats | None:
        """Every number, those the map gives at *values*, or ``None`` where one of these is not finite."""
        given = self._given(values)
        if not np.isfinite(given).all():
            return None
        if self._is_every and self.rounded is None:
            return given
        numbers = self.numbers.copy()
        numbers[self.at] = given if self.rounded is None else self.rounded(given)
        return numbers

    @cached_property
    def _is_every(self) -> bool:
        """Whether a value gives each of ``numbers``."""
        return self.at.size == self.numbers.size

    @cached_property
    def _steps(self) -> tuple[bool, bool, bool, bool]:
        """What [`_given`][] has to do: gather, scale, sum, offset."""
        n = self.value_at.size
        gathers = not np.array_equal(self.value_at, np.arange(n))
        return gathers, bool((self.scale != 1).any()), self.starts.size != n, bool(self.offset.any())

    def _given(self, values: Floats) -> Floats:
        """What *values* give, an array no one writes into: it may be *values*."""
        gathers, scales, sums, offsets = self._steps
        with np.errstate(over='ignore', invalid='ignore'):
            given = values[self.value_at] if gathers else values[: self.value_at.size]
            if scales:
                given = given * self.scale
            if sums:
                given = np.add.reduceat(given, self.starts)
            if offsets:
                given = given + self.offset
        return given

    def holds_at(self, values: Floats) -> bool:
        """Whether *values* give the numbers there were when the map was read."""
        if (numbers := self.apply(values)) is None:
            return False
        was = self.numbers[self.at]
        return np.allclose(numbers[self.at], was, rtol=1e-9, atol=1e-9 * np.abs(was).max())


@dataclass(frozen=True)
class EntryMap:
    """An entry's numbers as linear maps of the [`values`][] of *parameters*; true for as long as nothing else the entry reads changes."""

    parameters: tuple[str, ...]
    #: The map of the numbers in each column of the sink tables that a parameter is in.
    maps: Mapping[InternalColumn, LinearMap]
    #: The row in the entry and the column of each coefficient, in that order, a zero one too; ``None`` where no parameter is in one.
    cells: tuple[Ints, Ints] | None = None
    #: The positions of the two values in each product the maps take as a value.
    products: tuple[Ints, Ints] | None = None

    def values(self, tables: Mapping[str, pl.LazyFrame]) -> Floats:
        """What the maps read: the values of ``parameters`` in *tables*, attached and so finite, one's after the other's, and then each of ``products``."""
        columns = [collected(tables[name]).get_column(PublicColumn.VALUE) for name in self.parameters]
        return self._with_products([column.cast(pl.Float64).to_numpy() for column in columns])

    def _with_products(self, columns: Sequence[Floats]) -> Floats:
        values = columns[0] if len(columns) == 1 else np.concatenate(columns)
        if self.products is None:
            return values
        one, other = self.products
        with np.errstate(over='ignore'):
            return np.concatenate([values, values[one] * values[other]])

    def apply(self, tables: Mapping[str, pl.LazyFrame]) -> NumberColumns | None:
        """The entry's part of each column of the sink tables a parameter is in, at the values in *tables*, or ``None`` where a number is not finite.

        Coefficients come with the row and the column of each, and none for a zero.
        """
        numbers = self.numbers_in(tables)
        return None if numbers is None else self.placed(numbers)

    def numbers_in(self, tables: Mapping[str, pl.LazyFrame]) -> dict[InternalColumn, Floats] | None:
        """[`numbers_at`][] the values in *tables*."""
        return self._numbers(self.values(tables))

    def numbers_at(self, columns: Sequence[Floats]) -> dict[InternalColumn, Floats] | None:
        """The entry's numbers at the values in *columns*, one per parameter, a zero coefficient among them, or ``None`` where one is not finite."""
        return self._numbers(self._with_products(columns))

    def _numbers(self, values: Floats) -> dict[InternalColumn, Floats] | None:
        columns: dict[InternalColumn, Floats] = {}
        for column, m in self.maps.items():
            if (numbers := m.apply(values)) is None:
                return None
            columns[column] = numbers
        return columns

    def placed(self, columns: Mapping[InternalColumn, Floats]) -> NumberColumns:
        """*columns* with the row and the column of each coefficient, and none for a zero."""
        if self.cells is None:
            return {**columns}
        numbers, (row, column) = columns[InternalColumn.COEFFICIENT], self.cells
        at = slice(None) if numbers.all() else np.flatnonzero(numbers)
        return {
            **columns,
            InternalColumn.ROW: row[at],
            InternalColumn.COL: column[at],
            InternalColumn.COEFFICIENT: numbers[at],
        }

    def holds_at(self, tables: Mapping[str, pl.LazyFrame]) -> bool:
        """Whether the values in *tables* give the numbers the entry had when the map was read."""
        values = self.values(tables)
        return all(m.holds_at(values) for m in self.maps.values())

    def at_columns(self, renumbered: Callable[[Ints], Ints]) -> EntryMap:
        """This map once each column has the index *renumbered* gives it, in the order they have."""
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
