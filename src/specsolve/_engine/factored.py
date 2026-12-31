"""The numbers of an entry whose terms hold factors, as places that stand and values that change.

The first update that gives an entry other numbers collects such a share of it
once: of each number its terms give, the number the model wrote and the place
of every value of the data it is multiplied or divided by. The numbers are
those places read at the values it has, in that update and in every one after
it, so an update that gives the data other values at the same coordinates runs
no query of the entry.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from itertools import zip_longest
from typing import TYPE_CHECKING, Any

import polars as pl

from specsolve._collect import collected
from specsolve._engine.terms import magnitude_of
from specsolve._names import InternalColumn

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from specsolve._engine.terms import Term, Values


#: An entry's part of columns of the sink tables, each a vector: numbers, and the row and the column of each coefficient.
type NumberColumns = dict[InternalColumn, Any]  # pyrefly: ignore[explicit-any] — an index or a number


#: The power of ten a product of numbers is kept short of, up and down, well inside what a float holds.
_FLOAT_DIGITS = 300


def holds_factors(terms: Sequence[Term]) -> bool:
    """Whether one of *terms* holds a factor, so the share they give is a factored one."""
    return any(p.factors for p in terms)


def values_of(terms: Sequence[Term]) -> tuple[Values, ...]:
    """The values the factors of *terms* read, each once, in the order the terms name them."""
    read: dict[int, Values] = {}
    for p in terms:
        for factor in p.factors:
            read.setdefault(id(factor.values), factor.values)
    return tuple(read.values())


def _as_one(values: Sequence[Values]) -> pl.Series:
    """*values* as one vector: the [`vector`][specsolve._engine.terms.Values.vector] of each in turn, in one piece, as a read by row of many is slow; the number one alone of none."""
    if len(values) == 1:
        return values[0].vector
    return pl.concat([v.vector for v in values] or [pl.Series(InternalColumn.CONSTANT_TERM, [1.0])]).rechunk()


def places_of(terms: Sequence[Term]) -> list[list[pl.Expr]]:
    """What each of *terms* gives a factored share beside its keys: ``SCALE``, then the place of each value its numbers read.

    The values the share's factors read are one vector ([`values_of`][]). A
    term names, in as many columns as the most factors one term holds, the
    place in it of each value its numbers are multiplied by and of each they
    are divided by, and the place of the number one where it has a factor
    fewer. So every number of the share is read the same way, whichever term
    gave it, and by [`Factored.numbers`][specsolve._engine.factored.Factored.numbers]
    alone: the query that collects the places reads no value, which it does
    slowly beside its joins.
    """
    first, starts = 0, dict[int, int]()
    for v in values_of(terms):
        starts[id(v)] = first
        first += v.vector.len()
    widths = [
        max((sum(f.divides is divides for f in p.factors) for p in terms), default=0) for divides in (False, True)
    ]
    kinds = tuple(zip((False, True), widths, (InternalColumn.TIMES, InternalColumn.OVER), strict=True))
    names = [column.of(i) for _, width, column in kinds for i in range(width)]
    columns = list[list[pl.Expr]]()
    for p in terms:
        places = list[pl.Expr]()
        for divides, width, _ in kinds:
            named = [
                pl.col(f.column) + pl.lit(starts[id(f.values)], dtype=pl.UInt32)
                for f in p.factors
                if f.divides is divides
            ]
            places += named + [pl.lit(0)] * (width - len(named))
        scale = pl.col(p.scale_column).cast(pl.Float64).alias(InternalColumn.SCALE)
        columns.append([scale, *(place.cast(pl.UInt32).alias(name) for name, place in zip(names, places, strict=True))])
    return columns


def _read(places: pl.DataFrame, values: pl.Series) -> pl.Series:
    """The number each row of *places* gives off *values*, as ``COEFFICIENT``: its ``SCALE`` times and over the value at each of its places, null where one is.

    A product and a quotient are taken in turn, so a quotient of two values
    far from one is taken before the next product, which it could carry out
    of the range of a float.
    """
    columns = places.columns[1:]
    over = [c for c in columns if c.startswith(InternalColumn.OVER)]
    vector, number = pl.lit(values), pl.col(InternalColumn.SCALE)
    for multiplied, divided in zip_longest((c for c in columns if c not in over), over):
        if multiplied is not None:
            number = number * vector.gather(pl.col(multiplied))
        if divided is not None:
            number = number / vector.gather(pl.col(divided))
    return places.lazy().select(number.alias(InternalColumn.COEFFICIENT)).pipe(collected).to_series()


@dataclass(frozen=True)
class _Stood:
    """What some numbers of a share came to before the values that changed: the work an update of the same values again is spared.

    Attributes:
        others: The values that stood, in the share's order.
        places: Of each, as ``SCALE``, the number it is before any value that
            changed, then its places in those values alone.
        magnitude: The most ``SCALE`` or one of *others* scales a number by
            ([`magnitude_of`][specsolve._engine.terms.magnitude_of]).
    """

    others: tuple[Values, ...]
    places: pl.DataFrame
    magnitude: float

    def is_of(self, others: Sequence[Values]) -> bool:
        """Whether this is of *others*, the very tables."""
        return all(a is b for a, b in zip(others, self.others, strict=True))


def coefficient_columns(terms: Sequence[Term], *, by_row: bool) -> list[list[pl.Expr]]:
    """What each of *terms* under a variable gives a share beside its keys: its coefficient, or with *by_row* its [`places_of`][]."""
    if by_row:
        return places_of(terms)
    return [[pl.col(InternalColumn.COEFFICIENT).cast(pl.Float64)] for _ in terms]


@dataclass(frozen=True)
class Factored:
    """One share of an entry, each number its terms gave as a number the model wrote times and over values of the data.

    Attributes:
        keys: What the share is keyed by, of each number its terms gave: a
            coefficient's row and column, a constant's row, or no column for
            the one constant of an objective. Two that tie add up.
        places: Beside each of *keys*, its ``SCALE``, the number before any
            value, and the place in *values* of each value it is multiplied
            by and divided by.
        values: The values its factors read, which those places are in, one
            after the other behind the number one.
        start: The row of the model the entry's first row was when *keys*
            were collected, which the rows in *keys* count from.
        _stood: What the numbers came to before the values at the positions
            that changed last, by those positions, and of no other set, so a
            share keeps one such read, which stands with the places, so every
            copy of the share at other values or other columns shares it.
    """

    keys: pl.DataFrame
    places: pl.DataFrame
    values: tuple[Values, ...]
    start: int = 0
    _stood: dict[tuple[int, ...], _Stood] = field(default_factory=dict, compare=False, repr=False)

    @classmethod
    def read(cls, share: pl.DataFrame, keys: tuple[str, ...], terms: Sequence[Term], start: int = 0) -> Factored:
        """The factored share *share* holds: the [`places_of`][] *terms* beside *keys*, its rows counted from *start*."""
        places = [c for c in share.columns if c not in keys]
        return cls(share[list(keys)] if keys else share.select(), share[places], values_of(terms), start)

    def coefficients(self) -> pl.DataFrame:
        """Each of the share's keys beside the number its terms gave there at the values it has now."""
        return self.keys.hstack([self.numbers()])

    def numbers(self, changed: Sequence[int] = ()) -> pl.Series:
        """Each number the terms gave at the values it has now, as ``COEFFICIENT``: null where a value it reads is.

        Args:
            changed: The positions in ``values`` of those that are not the
                ones the share last had. Where some stood, what they bring
                each number to is read once and kept, so the next update of
                the same values reads those alone. The number it then gives
                is the one a read of every value gives, to the rounding of
                one product more or fewer.
        """
        asked = tuple(changed)
        if not asked or len(asked) == len(self.values):
            return _read(self.places, _as_one(self.values))
        others = [v for i, v in enumerate(self.values) if i not in asked]
        stood = self._stood.get(asked)
        if stood is None or not stood.is_of(others):
            self._stood.clear()
            stood = self._stood[asked] = self._before(asked, others)
        magnitude = max(stood.magnitude, *(self.values[i].magnitude for i in asked))
        if len(self.places.columns) * math.log10(magnitude) >= _FLOAT_DIGITS:
            return _read(self.places, _as_one(self.values))
        return _read(stood.places, _as_one([self.values[i] for i in asked]))

    def _before(self, asked: tuple[int, ...], others: Sequence[Values]) -> _Stood:
        """What the numbers come to before the values at the positions *asked*, the *others* standing."""
        places = self.places
        first, here, moved = 0, 0, list[tuple[int, int, int]]()
        for i, v in enumerate(self.values):
            if i in asked:
                moved.append((first + 1, first + v.vector.len(), here - first))
                here += v.vector.len()
            first += v.vector.len()
        elsewhere, kept = list[pl.Expr](), list[pl.Expr]()
        for column in places.columns[1:]:
            place, there = pl.col(column), pl.lit(0, dtype=pl.UInt32)
            for lo, hi, move in moved:
                there = (
                    pl.when(place.is_between(lo, hi, closed='left')).then(place.cast(pl.Int64) + move).otherwise(there)
                )
            kept.append(there.cast(pl.UInt32).alias(column))
            asked_here = pl.any_horizontal(place.is_between(lo, hi, closed='left') for lo, hi, _ in moved)
            elsewhere.append(pl.when(asked_here).then(0).otherwise(place).cast(pl.UInt32).alias(column))
        scale = places.get_column(InternalColumn.SCALE)
        before = _read(places.select(scale, *elsewhere), _as_one(self.values)).alias(InternalColumn.SCALE)
        read = places.select(kept)
        read = read.select(c for c in read.columns if (read.get_column(c) != 0).any())
        magnitude = max(magnitude_of(scale.abs()), *(v.magnitude for v in others))
        return _Stood(tuple(others), pl.DataFrame([before]).hstack(read), magnitude)

    def with_each(self, rewrite: Callable[[Values], Values]) -> Factored:
        """This share with *rewrite* of each of its values, which has them at the same rows."""
        return replace(self, values=tuple(rewrite(v) for v in self.values))

    def at(self, now: Sequence[Values | None]) -> Factored | None:
        """This share with each of its values replaced by the one beside it in *now*, itself where every one is its own, or ``None`` where one is ``None``."""
        if any(v is None for v in now):
            return None
        if all(new is had for new, had in zip(now, self.values, strict=True)):
            return self
        return replace(self, values=tuple(now))
