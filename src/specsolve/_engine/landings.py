"""Where each value of a parameter lands in the numbers of an entry, read off the entry's own queries.

An entry that is linear in a parameter reads it as it reads a variable. So an
update reads the entry with each changed parameter standing in as a variable of
one column per value: the coefficients are the map from the values to the
entry's numbers, sums and lookups and all, and the map gives the numbers. A
later update of those parameters alone follows the map and runs no query.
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
    from collections.abc import Collection, Iterable, Mapping, Sequence

    from specsolve._engine.terms import Term
    from specsolve._sinks.tables import Floats, Ints

#: A yes or no per number.
type Bools = np.ndarray[tuple[int, ...], np.dtype[np.bool_]]


@dataclass(frozen=True)
class LinearMap:
    """The numbers at *at*, ascending, each *offset* plus every value at *source* that lands there times its *scale*."""

    at: Ints
    source: Ints
    scale: Floats
    #: Where the values of each number start in *source*.
    starts: Ints
    offset: Floats | float

    @classmethod
    def read(cls, landed: pl.LazyFrame | None, beside: pl.LazyFrame | None) -> LinearMap | None:
        """The map of each value in *landed*, ``(at, source, scale)``, with *beside*, ``(at, number)``, what else adds there; ``None`` without a value."""
        if landed is None or not (table := landed.pipe(collected)).height:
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
            place, there = found_among(at, others)
            offset = np.bincount(place[there], numbers[there], at.size)
        return cls(at, source, scale, starts, offset)

    def of(self, values: Floats) -> Floats:
        """The numbers *values* give, one per place in *at*, not finite where one overflows."""
        with np.errstate(over='ignore', invalid='ignore'):
            return np.add.reduceat(values[self.source] * self.scale, self.starts) + self.offset


@dataclass(frozen=True)
class Landing:
    """How an entry's numbers follow *parameters*, one's values after the other's, true for as long as nothing else the entry reads changes."""

    parameters: tuple[str, ...]
    #: The entry's constants or constant, and its coefficients or costs, a zero one too; ``None`` where the parameter is in none of them.
    constants: LinearMap | None
    coefficients: LinearMap | None
    #: The ascending places the entry has a coefficient at, as it has none for a zero.
    places: Ints
    #: Which numbers of ``coefficients`` the entry has one for, and where among ``places`` each of those stands.
    built: Bools
    into: Ints

    @classmethod
    def among(
        cls, parameters: tuple[str, ...], constants: LinearMap | None, coefficients: LinearMap | None, places: Ints
    ) -> Landing:
        """The landing of *parameters* in an entry that has its coefficients at the ascending *places*."""
        at = np.empty(0, dtype=np.int64) if coefficients is None else coefficients.at
        place, built = found_among(places, at)
        return cls(parameters, constants, coefficients, places, built, place[built])

    def over(
        self, values: Floats, constants: Floats, coefficients: Floats
    ) -> tuple[Landing, Floats | None, Floats | None] | None:
        """*constants* and *coefficients* with the numbers *values* give, each ``None`` where none lands, after the landing that knows where the coefficients are now; ``None`` for all where a number overflows, so that the entry is built and refuses it."""
        landing, moved, new = self, None, None
        if self.constants is not None:
            numbers = self.constants.of(values)
            if not np.isfinite(numbers).all():
                return None
            moved = _written(constants, self.constants.at, numbers)
        if self.coefficients is not None:
            numbers = self.coefficients.of(values)
            if not np.isfinite(numbers).all():
                return None
            if np.array_equal(built := numbers != 0, self.built):
                new = _written(coefficients, self.into, numbers[built])
            else:
                landing, new = self._at_other_places(coefficients, numbers, built)
        return landing, moved, new

    def _at_other_places(self, coefficients: Floats, numbers: Floats, built: Bools) -> tuple[Landing, Floats]:
        """The landing and the coefficients where *numbers* has its zeros elsewhere, as *built* says: every coefficient no value lands in stays."""
        assert self.coefficients is not None, 'only a coefficient has a place to gain or lose'
        stay = np.ones(self.places.size, dtype=np.bool_)
        stay[self.into] = False
        places = np.concatenate([self.places[stay], self.coefficients.at[built]])
        order = np.argsort(places, kind='stable')
        landing = Landing.among(self.parameters, self.constants, self.coefficients, places[order])
        return landing, np.concatenate([coefficients[stay], numbers[built]])[order]


class LandingBuilder(QueryBuilder):
    """The query builder with parameters standing in as variables, their columns after the model's own."""

    #: The column the first value of each stands at.
    standing_in: Mapping[str, int]

    @classmethod
    def beside(cls, builder: QueryBuilder, names: Sequence[str], first: int) -> LandingBuilder:
        """*builder* with the parameters *names* at the columns from *first*, one after the other."""
        rows = builder.scope.attached.parameter_rows
        starts = accumulate((rows[name] for name in names), initial=first)
        made = cls(builder.scope, builds=True, shared=builder.shared)
        object.__setattr__(made, 'standing_in', dict(zip(names, starts, strict=False)))
        return made

    def _parameter_term(self, name: str) -> Term:
        term = super()._parameter_term(name)
        if (first := self.standing_in.get(name)) is None:
            return term
        table = collected(term.table).select(
            *term.dims,
            pl.int_range(first, first + pl.len(), dtype=pl.Int64).alias(InternalColumn.COL),
            pl.lit(1.0, dtype=pl.Float64).alias(InternalColumn.COEFFICIENT),
        )
        return replace(term, table=table.lazy(), kind='linear', parameters=frozenset())


def is_linear_in(e: program.Expression, names: Collection[str]) -> bool:
    """Whether *e* is linear in the parameters *names* together, of degree two at most with them as variables, and fills no gap of them with a number."""

    def reads(node: program.Expression) -> bool:
        return not program.parameters_of(node).isdisjoint(names)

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


def values_of(tables: Iterable[pl.LazyFrame]) -> Floats:
    """The values in *tables*, attached and so finite, one table's after the other's."""
    values = [collected(table).get_column(PublicColumn.VALUE).cast(pl.Float64).to_numpy() for table in tables]
    return values[0] if len(values) == 1 else np.concatenate(values)


def found_among(places: Ints, at: Ints) -> tuple[Ints, Bools]:
    """Where each of *at* stands among the ascending *places*, and whether it is one of them."""
    if not places.size:
        return np.zeros(at.size, dtype=np.int64), np.zeros(at.size, dtype=np.bool_)
    place = np.minimum(np.searchsorted(places, at), places.size - 1)
    return place, places[place] == at


def _written(numbers: Floats, at: Ints, new: Floats) -> Floats:
    """*numbers* with *new* at the places *at*."""
    written = numbers.copy()
    written[at] = new
    return written
