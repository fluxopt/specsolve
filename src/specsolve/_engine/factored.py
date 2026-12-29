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

    from specsolve._engine.terms import Term, Values
    from specsolve._sinks.tables import Floats, Ints


#: An entry's part of columns of the sink tables, each a vector: numbers, and the row and the column of each coefficient.
type NumberColumns = dict[InternalColumn, Any]  # pyrefly: ignore[explicit-any] — an index or a number


def values_of(terms: Sequence[Term]) -> tuple[Values, ...]:
    """The values the factors of *terms* read, each once, in the order the terms name them."""
    held: dict[int, Values] = {}
    for p in terms:
        for factor in p.factors:
            held.setdefault(id(factor.values), factor.values)
    return tuple(held.values())


def _as_one(values: Sequence[Values]) -> pl.Series:
    """*values* as one vector: the number one, then each of them in turn, in one piece, as a read by row of many is slow."""
    value = InternalColumn.CONSTANT_TERM
    return pl.concat([pl.Series(value, [1.0]), *(v.frame.get_column(value).cast(pl.Float64) for v in values)]).rechunk()


def coefficient_columns(terms: Sequence[Term]) -> list[list[pl.Expr]]:
    """What each of *terms* gives a share beside its keys: its coefficients, or in a share that holds factors what [`Factored`][] reads them off.

    The values the share's factors read are one vector ([`values_of`][]). A
    term names, in as many columns as the most factors one term holds, the
    place in it of each value its coefficients are multiplied by and of each
    they are divided by, and the place of the number one where it has a factor
    fewer. So every coefficient of the share is read the same way, whichever
    term gave it, and by [`Factored.coefficients`][specsolve._engine.factored.Factored.coefficients]
    alone: the query of a build reads no value, which it does slowly beside
    its joins.
    """
    values = values_of(terms)
    if not values:
        return [[pl.col(InternalColumn.COEFFICIENT).cast(pl.Float64)] for _ in terms]
    first, starts = 1, dict[int, int]()
    for v in values:
        starts[id(v)] = first
        first += v.frame.height
    widths = [max(sum(f.divides is divides for f in p.factors) for p in terms) for divides in (False, True)]
    kinds = tuple(zip((False, True), widths, (InternalColumn.TIMES, InternalColumn.OVER), strict=True))
    names = [column.of(i) for _, width, column in kinds for i in range(width)]
    scale = pl.col(InternalColumn.COEFFICIENT).cast(pl.Float64).alias(InternalColumn.SCALE)
    columns = []
    for p in terms:
        places = []
        for divides, width, _ in kinds:
            named = [pl.col(f.column) + starts[id(f.values)] for f in p.factors if f.divides is divides]
            places += named + [pl.lit(0)] * (width - len(named))
        columns.append([scale, *(place.cast(pl.UInt32).alias(name) for name, place in zip(names, places, strict=True))])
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
            term gave it before its factors, and the place in *values* of each
            value it is multiplied by and divided by.
        values: The values its factors read, which those places are in, one
            after the other behind the number one.
    """

    keys: pl.DataFrame
    starts: Ints | None
    columns: int | None
    places: pl.DataFrame
    values: tuple[Values, ...]

    @classmethod
    def read(cls, share: pl.DataFrame, keys: tuple[str, ...], terms: Sequence[Term], columns: int | None) -> Factored:
        """The factored share *share* holds: the [`coefficient_columns`][] of *terms* beside *keys*, in their order unless they range over *columns*."""
        starts = None
        if columns is None:
            tied = share.select(pl.all_horizontal([pl.col(k) == pl.col(k).shift(1) for k in keys]).fill_null(value=False))
            if (tied := tied.to_series()).any():
                starts = np.flatnonzero(~tied.to_numpy())
        return cls(share.select(*keys), starts, columns, share.drop(*keys), values_of(terms))

    def coefficients(self) -> pl.Series:
        """Each coefficient the terms gave at the values held now, null where a divisor has no value."""
        values, number = pl.lit(_as_one(self.values)), pl.col(InternalColumn.SCALE)
        for column in self.places.columns[1:]:
            value = values.gather(pl.col(column))
            number = number / value if column.startswith(InternalColumn.OVER) else number * value
        return self.places.lazy().select(number.alias(InternalColumn.COEFFICIENT)).pipe(collected).to_series()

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

    def with_each(self, rewrite: Callable[[Values], Values]) -> Factored:
        """This share with *rewrite* of each of its values, which has them at the same rows."""
        return replace(self, values=tuple(rewrite(v) for v in self.values))

    def at(self, now: Sequence[Values], known: dict[tuple[int, int], Values | None]) -> Factored | None:
        """This share at the values its terms read *now*, itself where every one stands, or ``None`` where they are not the ones it holds at other numbers.

        *known* holds what each pair already compared came to, as the entries
        of a model read the same values.
        """
        if len(now) != len(self.values):
            return None
        values = []
        for had, new in zip(self.values, now, strict=True):
            pair = id(new), id(had)
            if pair not in known:
                ordered = new.at_the_rows_of(had)
                known[pair] = had if ordered is not None and ordered.are_those_of(had) else ordered
            if (ordered := known[pair]) is None:
                return None
            values.append(ordered)
        if all(new is had for new, had in zip(values, self.values, strict=True)):
            return self
        return replace(self, values=tuple(values))
