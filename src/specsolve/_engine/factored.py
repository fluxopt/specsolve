"""The numbers of an entry whose terms hold factors, as places that stand and values that change.

A build collects such a share of an entry once: of each number its terms give,
the number the model wrote and the place of every value of the data it is
multiplied or divided by. The numbers are those places read at the values
it has, in the build and in every update after it, so an update that gives the
data other values at the same coordinates runs no query of the entry.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any

import numpy as np
import polars as pl

from specsolve._collect import collected
from specsolve._names import InternalColumn

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from specsolve._engine.terms import Term, Values
    from specsolve._sinks.tables import Ints


#: An entry's part of columns of the sink tables, each a vector: numbers, and the row and the column of each coefficient.
type NumberColumns = dict[InternalColumn, Any]  # pyrefly: ignore[explicit-any] — an index or a number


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
    """*values* as one vector: the number one, then each of them in turn, in one piece, as a read by row of many is slow."""
    value = InternalColumn.CONSTANT_TERM
    return pl.concat([pl.Series(value, [1.0]), *(v.table.get_column(value).cast(pl.Float64) for v in values)]).rechunk()


def places_of(terms: Sequence[Term]) -> list[list[pl.Expr]]:
    """What each of *terms* gives a factored share beside its keys: ``SCALE``, then the place of each value its numbers read.

    The values the share's factors read are one vector ([`values_of`][]). A
    term names, in as many columns as the most factors one term holds, the
    place in it of each value its numbers are multiplied by and of each they
    are divided by, and the place of the number one where it has a factor
    fewer. So every number of the share is read the same way, whichever term
    gave it, and by [`Factored.numbers`][specsolve._engine.factored.Factored.numbers]
    alone: the query of a build reads no value, which it does slowly beside
    its joins.
    """
    first, starts = 1, dict[int, int]()
    for v in values_of(terms):
        starts[id(v)] = first
        first += v.table.height
    widths = [
        max((sum(f.divides is divides for f in p.factors) for p in terms), default=0) for divides in (False, True)
    ]
    kinds = tuple(zip((False, True), widths, (InternalColumn.TIMES, InternalColumn.OVER), strict=True))
    names = [column.of(i) for _, width, column in kinds for i in range(width)]
    columns = list[list[pl.Expr]]()
    for p in terms:
        places = list[pl.Expr]()
        for divides, width, _ in kinds:
            named = [pl.col(f.column) + starts[id(f.values)] for f in p.factors if f.divides is divides]
            places += named + [pl.lit(0)] * (width - len(named))
        scale = pl.col(p.scale_column).cast(pl.Float64).alias(InternalColumn.SCALE)
        columns.append([scale, *(place.cast(pl.UInt32).alias(name) for name, place in zip(names, places, strict=True))])
    return columns


def coefficient_columns(terms: Sequence[Term]) -> list[list[pl.Expr]]:
    """What each of *terms* under a variable gives a share beside its keys: its coefficients, or its [`places_of`][] where one holds a factor."""
    if holds_factors(terms):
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
        runs: Where each run of tied keys starts in a share that is in key
            order and has two that tie; ``None`` of any other.
        _read_at: What [`reading`][specsolve._engine.factored.Factored.reading]
            answered, which stands with the places, so every copy of the
            share at other values or other columns shares it.
    """

    keys: pl.DataFrame
    places: pl.DataFrame
    values: tuple[Values, ...]
    start: int = 0
    runs: Ints | None = None
    _read_at: dict[tuple[int, ...], Ints] = field(default_factory=dict, compare=False, repr=False)

    @classmethod
    def read(cls, share: pl.DataFrame, keys: tuple[str, ...], terms: Sequence[Term], start: int = 0) -> Factored:
        """The factored share *share* holds: the [`places_of`][] *terms* beside *keys*, its rows counted from *start*."""
        places = [c for c in share.columns if c not in keys]
        return cls(share[list(keys)] if keys else share.select(), share[places], values_of(terms), start)

    def with_runs(self) -> Factored:
        """This share, which is in key order, knowing where each run of tied keys starts."""
        keys = self.keys.columns
        tied = pl.all_horizontal([pl.col(k) == pl.col(k).shift(1) for k in keys]).fill_null(value=False)
        first = self.keys.lazy().select(tied.not_().arg_true()).pipe(collected).to_series()
        return replace(self, runs=first.to_numpy())

    def coefficients(self) -> pl.DataFrame:
        """Each of the share's keys beside the number its terms gave there at the values it has now."""
        return self.keys.hstack([self.numbers()])

    @property
    def size(self) -> int:
        """How many numbers the share is of, a run of tied keys being one."""
        return self.keys.height if self.runs is None else self.runs.size

    def columns(self) -> Ints:
        """The column of each number of a share of coefficients, a run of tied keys being one."""
        columns = self.keys.get_column(InternalColumn.COL).to_numpy()
        return columns if self.runs is None else columns[self.runs]

    def numbers(self, at: Ints | None = None) -> pl.Series:
        """Each number the terms gave at the values it has now, or only those *at* the given indices, as ``COEFFICIENT``: null where a value it reads is."""
        values, number = pl.lit(_as_one(self.values)), pl.col(InternalColumn.SCALE)
        for column in self.places.columns[1:]:
            value = values.gather(pl.col(column))
            number = number / value if column.startswith(InternalColumn.OVER) else number * value
        places = self.places if at is None else self.places[at]
        return places.lazy().select(number.alias(InternalColumn.COEFFICIENT)).pipe(collected).to_series()

    def reading(self, changed: Sequence[int]) -> Ints:
        """The index of each number that reads one of the values at the positions *changed* of ``values``, ascending."""
        if (asked := tuple(changed)) not in self._read_at:
            first, ranges = 1, list[tuple[int, int]]()
            for i, v in enumerate(self.values):
                if i in asked:
                    ranges.append((first, first + v.table.height))
                first += v.table.height
            read = [pl.col(c).is_between(lo, hi, closed='left') for c in self.places.columns[1:] for lo, hi in ranges]
            at = self.places.lazy().select(pl.any_horizontal(read).arg_true()).pipe(collected).to_series()
            self._read_at[asked] = at.to_numpy()
        return self._read_at[asked]

    def runs_with(self, at: Ints) -> tuple[Ints, Ints | None, Ints | None]:
        """The runs of tied keys the numbers *at* the given indices, which ascend, are in.

        Returns:
            Which runs they are, ascending, counted as the share's numbers
            are; the index of every number in them, run after run, ``None``
            where they are every number of the share; and where each run
            starts in those, ``None`` where no two keys of the share tie.
        """
        if at.size == self.keys.height:
            return np.arange(self.size), None, self.runs
        if self.runs is None:
            return at, at, None
        of_each = np.searchsorted(self.runs, at, side='right') - 1
        runs = of_each[np.diff(of_each, append=-1) != 0]
        ends = np.append(self.runs, self.keys.height)
        lengths = ends[runs + 1] - ends[runs]
        firsts = np.cumsum(lengths) - lengths
        return runs, np.repeat(ends[runs] - firsts, lengths) + np.arange(lengths.sum()), firsts

    def with_each(self, rewrite: Callable[[Values], Values]) -> Factored:
        """This share with *rewrite* of each of its values, which has them at the same rows."""
        return replace(self, values=tuple(rewrite(v) for v in self.values))

    def at(self, now: Sequence[Values | None]) -> Factored | None:
        """This share with each of its values replaced by the one beside it in *now*, itself where every one is its own, or ``None`` where one is ``None`` or they are not as many."""
        if len(now) != len(self.values) or any(v is None for v in now):
            return None
        if all(new is had for new, had in zip(now, self.values, strict=True)):
            return self
        return replace(self, values=tuple(now))
