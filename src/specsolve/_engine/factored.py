"""The coefficients of an entry whose terms hold factors, as places that stand and values that change.

A build collects such an entry's coefficients once, each beside the places of
the values it is multiplied and divided by. Its numbers are those places read
at the values the factors hold, in the build and in every update after it, and
an update that gives the factors other values runs no query of the entry.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any

import numpy as np
import polars as pl

from specsolve._collect import collected
from specsolve._names import InternalColumn

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from specsolve._engine.terms import Factor, Term
    from specsolve._sinks.tables import Floats, Ints


#: An entry's part of columns of the sink tables, each a vector: numbers, and the row and the column of each coefficient.
type NumberColumns = dict[InternalColumn, Any]  # pyrefly: ignore[explicit-any] — an index or a number


def factors_of(terms: Sequence[Term]) -> tuple[Factor, ...]:
    """The factors the *terms* of a share hold, each table of values once, in the order the terms name them."""
    held: dict[int, Factor] = {}
    for p in terms:
        for factor in p.factors:
            held.setdefault(id(factor.values), factor)
    return tuple(held.values())


def _values(factors: Sequence[Factor]) -> pl.Series:
    """The values of *factors* as one vector: the number one, then each factor's."""
    value = InternalColumn.CONSTANT_TERM
    return pl.concat([pl.Series(value, [1.0]), *(factor.values.get_column(value).cast(pl.Float64) for factor in factors)])


def _coefficient(factors: Sequence[Factor], columns: Sequence[str]) -> pl.Expr:
    """A coefficient at the values *factors* hold: its own number, times each value *columns* names a place of, then over each."""
    values = pl.lit(_values(factors))
    number = pl.col(InternalColumn.SCALE)
    for column in columns:
        value = values.gather(pl.col(column))
        number = number / value if column.startswith(InternalColumn.OVER) else number * value
    return number.alias(InternalColumn.COEFFICIENT)


def coefficient_columns(terms: Sequence[Term]) -> list[list[pl.Expr]]:
    """What each of *terms* gives a share beside its keys: its coefficients, and in a share that holds factors what [`Factored`][] reads them off.

    The values of the share's factors are one vector ([`factors_of`][]). A
    term names, in as many columns as the most factors one term holds, the
    place in it of each value its coefficients are multiplied by and of each
    they are divided by, and the place of the number one where it has a factor
    fewer. So every coefficient of the share is read the same way, whichever
    term gave it.
    """
    factors = factors_of(terms)
    if not factors:
        return [[pl.col(InternalColumn.COEFFICIENT).cast(pl.Float64)] for _ in terms]
    first, starts = 1, dict[int, int]()
    for factor in factors:
        starts[id(factor.values)] = first
        first += factor.values.height
    widths = [max(sum(f.divides is divides for f in p.factors) for p in terms) for divides in (False, True)]
    kinds = tuple(zip((False, True), widths, (InternalColumn.TIMES, InternalColumn.OVER), strict=True))
    names = [column.of(i) for _, width, column in kinds for i in range(width)]
    columns = []
    for p in terms:
        places = []
        for divides, width, _ in kinds:
            named = [pl.col(f.column) + starts[id(f.values)] for f in p.factors if f.divides is divides]
            places += named + [pl.lit(0)] * (width - len(named))
        read = {name: place.cast(pl.UInt32) for name, place in zip(names, places, strict=True)}
        scale = pl.col(InternalColumn.COEFFICIENT).cast(pl.Float64)
        number = scale
        for name, place in read.items():
            value = pl.lit(_values(factors)).gather(place)
            number = number / value if name.startswith(InternalColumn.OVER) else number * value
        columns.append(
            [
                number.alias(InternalColumn.COEFFICIENT),
                scale.alias(InternalColumn.SCALE),
                *(place.alias(name) for name, place in read.items()),
            ]
        )
    return columns


@dataclass(frozen=True)
class Factored:
    """One share of an entry, the coefficients its terms gave, each a number times and over the values of factors.

    Attributes:
        keys: The keys of each coefficient its terms gave: its row and its
            column, or what the share is keyed by. They are in key order, a
            run of tied keys being one coefficient, or in no order where the
            one key is a column.
        starts: Where each run of tied keys starts; ``None`` where no two
            tie, or where the keys are in no order.
        columns: Over how many columns the keys of a share in no order range, else ``None``.
        places: Beside each of *keys*, its ``SCALE``, the coefficient as its
            term gave it before its factors, and the place in the values of
            *factors* of each value it is multiplied by and divided by.
        factors: The factors whose values, one after the other behind the
            number one, those places are in.
    """

    keys: pl.DataFrame
    starts: Ints | None
    columns: int | None
    places: pl.DataFrame
    factors: tuple[Factor, ...]

    @classmethod
    def read(cls, share: pl.DataFrame, keys: tuple[str, ...], terms: Sequence[Term], columns: int | None) -> Factored:
        """The factored share *share* holds: the [`coefficient_columns`][] of *terms* beside *keys*, in their order unless they range over *columns*."""
        starts = None
        if columns is None:
            tied = share.select(pl.all_horizontal([pl.col(k) == pl.col(k).shift(1) for k in keys]).fill_null(value=False))
            if (tied := tied.to_series()).any():
                starts = np.flatnonzero(~tied.to_numpy())
        return cls(share.select(*keys), starts, columns, share.drop(*keys, InternalColumn.COEFFICIENT), factors_of(terms))

    def coefficients(self) -> pl.Series:
        """Each coefficient the terms gave at the values the factors hold now, null where a divisor has no value."""
        columns = [c for c in self.places.columns if c != InternalColumn.SCALE]
        return self.places.lazy().select(_coefficient(self.factors, columns)).pipe(collected).to_series()

    def collapsed(self, coefficients: Floats) -> pl.DataFrame:
        """The share at the *coefficients* its terms gave: the tied ones summed, the zeros dropped, in key order."""
        if self.columns is not None:
            at = self.keys.to_series().to_numpy()
            numbers = np.bincount(at, weights=coefficients, minlength=self.columns)
            keys = pl.DataFrame([pl.Series(self.keys.columns[0], np.flatnonzero(numbers), self.keys.dtypes[0])])
            return keys.with_columns(pl.Series(InternalColumn.COEFFICIENT, numbers[numbers != 0], dtype=pl.Float64))
        keys, numbers = self.keys, coefficients
        if self.starts is not None:
            keys, numbers = keys[self.starts], np.add.reduceat(coefficients, self.starts)
        kept = numbers != 0
        if not kept.all():
            keys, numbers = keys.filter(pl.Series(kept)), numbers[kept]
        return keys.with_columns(pl.Series(InternalColumn.COEFFICIENT, numbers, dtype=pl.Float64))

    def with_each_factor(self, rewrite: Callable[[Factor], Factor]) -> Factored:
        """This share with *rewrite* of each factor, which has its values at the same places."""
        return replace(self, factors=tuple(rewrite(factor) for factor in self.factors))

    def with_factors(self, now: Sequence[Factor], known: dict[tuple[int, int], Factor | None]) -> Factored | None:
        """This share at the factors its terms hold *now*, itself where every value stands, or ``None`` where they are not the factors it has at other values.

        *known* holds what each pair of values already compared came to, as the
        entries of a model share their factors.
        """
        if len(now) != len(self.factors):
            return None
        factors = []
        for had, factor in zip(self.factors, now, strict=True):
            pair = id(factor.values), id(had.values)
            if pair not in known:
                ordered = factor.at_the_rows_of(had)
                if ordered is not None:
                    ordered = had if ordered.has_the_values_of(had) else replace(had, values=ordered.values)
                known[pair] = ordered
            if (ordered := known[pair]) is None:
                return None
            factors.append(ordered)
        if all(factor is had for factor, had in zip(factors, self.factors, strict=True)):
            return self
        return replace(self, factors=tuple(factors))
