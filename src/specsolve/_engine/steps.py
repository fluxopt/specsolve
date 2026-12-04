"""A build step that asks for its tables rather than collecting them, so several steps share one collect.

A step is a generator: it yields an [`Ask`][], the plans it needs
materialised, and is sent them back, in order. [`run`][] answers one step on
its own; [`together`][] answers many in lockstep, every plan they ask for in a
round handed to polars in one [`collected_all`][specsolve._collect.collected_all],
which runs them at once on its own thread pool, and a large table collected
on its own.
"""

from __future__ import annotations

from collections.abc import Generator
from dataclasses import dataclass
from time import perf_counter
from typing import TYPE_CHECKING

from specsolve._collect import collected_all, in_memory

if TYPE_CHECKING:
    from collections.abc import Sequence

    import polars as pl


@dataclass(frozen=True)
class Ask:
    """The plans a step needs materialised in one round, and the engine they suit."""

    tables: list[pl.LazyFrame]
    #: ``True`` for the in-memory engine; ``None`` for the engine the build chose.
    in_memory: bool | None = None


@dataclass
class Tally:
    """What [`together`][] measured of its steps, read even when it raises."""

    #: Each step's seconds: its own Python and its large tables exactly, and an
    #: even part of each pass of small tables it shared.
    seconds: list[float]
    #: How many steps, from the first, count: all of them, or up to the one that raised.
    reached: int = 0

    @classmethod
    def of(cls, count: int) -> Tally:
        """A tally for *count* steps, nothing measured yet."""
        return cls([0.0] * count)


#: A step that yields [`Ask`][]s and returns an ``R``.
type Steps[R] = Generator[Ask, list[pl.DataFrame], R]


def ask(table: pl.LazyFrame, *, small: bool | None = None) -> Steps[pl.DataFrame]:
    """*table*, materialised by whoever drives the step; in memory where *small*."""
    (got,) = yield Ask([table], small)
    return got


def ask_all(tables: list[pl.LazyFrame], *, small: bool | None = None) -> Steps[list[pl.DataFrame]]:
    """Every one of *tables*, materialised by whoever drives the step; in memory where *small*."""
    if not tables:
        return []
    return (yield Ask(tables, small))


def _answered(tables: list[pl.LazyFrame], small: bool | None) -> list[pl.DataFrame]:
    """*tables* collected in one pass, on the in-memory engine where *small*."""
    if small:
        with in_memory():
            return collected_all(tables)
    return collected_all(tables)


def run[R](step: Steps[R]) -> R:
    """*step* on its own: each round it asks for collected as it asks."""
    try:
        asked = next(step)
        while True:
            asked = step.send(_answered(asked.tables, asked.in_memory))
    except StopIteration as done:
        return done.value


def together[R](steps: Sequence[Steps[R]], tally: Tally | None = None) -> list[R]:
    """Every one of *steps*, each round's small tables collected in one pass, and each large one alone.

    A small table is one its step asked for in memory: there polars' fixed
    cost per query is most of the work, and many queries share one pass. A
    large one already keeps polars' pool busy, so collecting it beside others
    only holds more of them in memory at once.

    A step that raises stops every step after it, and the one raised is the
    first in *steps*' order, as running them one after another would raise.
    A round that raises in polars is collected again one step at a time, in
    order, so the error reaches the step that asked for it.

    *tally*, where given, is filled as the steps run.
    """
    results: dict[int, R] = {}
    failed: dict[int, BaseException] = {}
    asked: dict[int, Ask] = {}
    tally = tally or Tally.of(len(steps))
    spent = tally.seconds
    tally.reached = len(steps)

    def advance(i: int, sent: list[pl.DataFrame] | None = None, error: BaseException | None = None) -> None:
        if failed and i > min(failed):
            steps[i].close()
            return
        began = perf_counter()
        try:
            asked[i] = steps[i].throw(error) if error is not None else steps[i].send(sent)  # type: ignore[arg-type]
        except StopIteration as done:
            results[i] = done.value
        except Exception as raised:
            failed[i] = raised
        finally:
            spent[i] += perf_counter() - began

    def answered(i: int, ask: Ask) -> list[pl.DataFrame]:
        began = perf_counter()
        try:
            return _answered(ask.tables, ask.in_memory)
        finally:
            spent[i] += perf_counter() - began

    for i in range(len(steps)):
        advance(i)
    while asked:
        round_ = sorted(asked.items())
        asked = {}
        answers: dict[int, list[pl.DataFrame]] = {}
        try:
            for small in {ask.in_memory for _, ask in round_}:
                group = [(i, ask) for i, ask in round_ if ask.in_memory == small]
                if not small:
                    for i, ask in group:
                        answers[i] = [answered(i, Ask([table], small))[0] for table in ask.tables]
                    continue
                began = perf_counter()
                got = _answered([table for _, ask in group for table in ask.tables], small)
                each = (perf_counter() - began) / len(group)
                at = 0
                for i, ask in group:
                    spent[i] += each
                    answers[i] = got[at : at + len(ask.tables)]
                    at += len(ask.tables)
        except Exception:
            for i, ask in round_:
                try:
                    one = answered(i, ask)
                except Exception as error:
                    advance(i, error=error)
                    continue
                advance(i, one)
            continue
        for i, _ in round_:
            advance(i, answers[i])
    if failed:
        tally.reached = min(failed) + 1
        raise failed[min(failed)]
    return [results[i] for i in range(len(steps))]
