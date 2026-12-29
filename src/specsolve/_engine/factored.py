"""The coefficients of an entry whose terms hold factors, as places that stand and values that change.

A build collects such an entry's coefficients once, each beside the rows of
the factors it reads. Its numbers are then those places read at the values the
factors hold, and an update that gives the factors other values reads the same
places again and runs no query of the entry.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any

import numpy as np
import polars as pl

from specsolve._names import InternalColumn

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from specsolve._engine.terms import Factor, Term
    from specsolve._sinks.tables import Floats, Ints


#: An entry's part of columns of the sink tables, each a vector: numbers, and the row and the column of each coefficient.
type NumberColumns = dict[InternalColumn, Any]  # pyrefly: ignore[explicit-any] — an index or a number


@dataclass(frozen=True)
class _FactoredTerm:
    """The coefficients one term gave a share: where each is in the share, its own number, and the row of each factor it reads."""

    at: pl.Series
    scale: pl.Series
    factors: tuple[tuple[Factor, pl.Series], ...]

    def numbers(self) -> pl.Series:
        """Each coefficient at the values its factors hold, null where one has none."""
        number = self.scale
        for factor, rows in self.factors:
            value = factor.read(rows)
            number = number / value if factor.divides else number * value
        return number


@dataclass(frozen=True)
class Factored:
    """One share of an entry, the coefficients of its terms in key order, some of them times the values of factors.

    Attributes:
        keys: The keys of each coefficient of the share, a run of tied keys
            being one coefficient: its row and its column, or what the share
            is keyed by.
        starts: Where each run of tied keys starts, or ``None`` where no two tie.
        scale: Each coefficient as its term gave it, before its factors.
        terms: The terms that hold a factor.
    """

    keys: pl.DataFrame
    starts: Ints | None
    scale: Floats
    terms: tuple[_FactoredTerm, ...]

    @classmethod
    def read(cls, share: pl.DataFrame, keys: tuple[str, ...], terms: Sequence[Term]) -> Factored:
        """The factored share *share* holds: the coefficients of *terms* in the order of *keys*, each with its term's number and the rows of its factors."""
        tied = share.select(pl.all_horizontal([pl.col(k) == pl.col(k).shift(1) for k in keys]).fill_null(value=False))
        tied = tied.to_series()
        repeats = bool(tied.any())
        number, scale = share.get_column(InternalColumn.TERM), share.get_column(InternalColumn.COEFFICIENT)
        made = []
        for i, p in enumerate(terms):
            if p.factors:
                at = (number == i).arg_true()
                rows = tuple((factor, share.get_column(factor.column).gather(at)) for factor in p.factors)
                made.append(_FactoredTerm(at, scale.gather(at), rows))
        return cls(
            share.select(*keys).filter(~tied) if repeats else share.select(*keys),
            np.flatnonzero(~tied.to_numpy()) if repeats else None,
            scale.to_numpy(),
            tuple(made),
        )

    def numbers(self) -> tuple[Floats, int, int]:
        """Each coefficient at the values the factors hold, then how many a term gave have no value, and how many are not finite."""
        numbers, nulls, non_finite = self.scale.copy(), 0, 0
        for term in self.terms:
            given = term.numbers()
            nulls += given.null_count()
            non_finite += int(given.is_finite().not_().sum())
            numbers[term.at.to_numpy()] = given.to_numpy()
        return (numbers if self.starts is None else np.add.reduceat(numbers, self.starts)), nulls, non_finite

    def with_each_factor(self, rewrite: Callable[[Factor], Factor]) -> Factored:
        """This share with *rewrite* of each factor, which reads the same rows of it."""
        terms = tuple(
            replace(term, factors=tuple((rewrite(factor), rows) for factor, rows in term.factors)) for term in self.terms
        )
        return replace(self, terms=terms)

    def with_factors(self, now: Sequence[Sequence[Factor]]) -> Factored | None:
        """This share at the factors its terms hold *now*, itself where every value stands, or ``None`` where they are not the factors it has at other values."""
        if len(now) != len(self.terms):
            return None
        terms, changed = [], False
        for term, factors in zip(self.terms, now, strict=True):
            if len(factors) != len(term.factors):
                return None
            again = []
            for (had, rows), factor in zip(term.factors, factors, strict=True):
                ordered = factor.at_the_rows_of(had)
                if ordered is None:
                    return None
                same = ordered.has_the_values_of(had)
                changed |= not same
                again.append((had if same else replace(ordered, column=had.column), rows))
            terms.append(replace(term, factors=tuple(again)))
        return replace(self, terms=tuple(terms)) if changed else self
