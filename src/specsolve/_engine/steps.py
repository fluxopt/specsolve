"""A build step that asks for its tables rather than collecting them, so several steps share one collect.

A step is a generator: it yields the plans it needs materialised and is
sent them back, in order. [`run`][] answers one step on its own;
[`together`][] answers many in lockstep, every plan they ask for in a round
handed to polars in one [`collected_all`][specsolve._collect.collected_all],
which runs them at once on its own thread pool.
"""

from __future__ import annotations

from collections.abc import Generator
from dataclasses import dataclass
from time import perf_counter
from typing import TYPE_CHECKING

from specsolve._collect import collected_all

if TYPE_CHECKING:
    from collections.abc import Sequence

    import polars as pl


@dataclass
class Tally:
    """What [`together`][] measured of its steps, read even when it raises."""

    #: Each step's seconds: its own Python exactly, and an even part of each
    #: pass it shared.
    seconds: list[float]
    #: How many steps, from the first, count: all of them, or up to the one that raised.
    reached: int = 0

    @classmethod
    def of(cls, count: int) -> Tally:
        """A tally for *count* steps, nothing measured yet."""
        return cls([0.0] * count)


#: A step that yields the plans it needs, is sent them materialised, and returns an ``R``.
type Steps[R] = Generator[list[pl.LazyFrame], list[pl.DataFrame], R]


def ask(table: pl.LazyFrame) -> Steps[pl.DataFrame]:
    """*table*, materialised by whoever drives the step."""
    (got,) = yield [table]
    return got


def ask_all(tables: list[pl.LazyFrame]) -> Steps[list[pl.DataFrame]]:
    """Every one of *tables*, materialised by whoever drives the step."""
    if not tables:
        return []
    return (yield tables)


def run[R](step: Steps[R]) -> R:
    """*step* on its own: each round it asks for collected as it asks."""
    try:
        asked = next(step)
        while True:
            asked = step.send(collected_all(asked))
    except StopIteration as done:
        return done.value


def together[R](steps: Sequence[Steps[R]], tally: Tally | None = None) -> list[R]:
    """Every one of *steps*, every table a round asks for collected in one pass.

    A step that raises stops every step after it, and the one raised is the
    first in *steps*' order, as running them one after another would raise.
    A round that raises in polars is collected again one step at a time, in
    order, so the error reaches the step that asked for it.

    *tally*, where given, is filled as the steps run.
    """
    results: dict[int, R] = {}
    failed: dict[int, BaseException] = {}
    asked: dict[int, list[pl.LazyFrame]] = {}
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

    for i in range(len(steps)):
        advance(i)
    while asked:
        round_ = sorted(asked.items())
        asked = {}
        began = perf_counter()
        try:
            got = collected_all([table for _, tables in round_ for table in tables])
        except Exception:
            for i, tables in round_:
                began = perf_counter()
                try:
                    one = collected_all(tables)
                except Exception as error:
                    advance(i, error=error)
                    continue
                finally:
                    spent[i] += perf_counter() - began
                advance(i, one)
            continue
        each = (perf_counter() - began) / len(round_)
        at = 0
        for i, tables in round_:
            spent[i] += each
            advance(i, got[at : at + len(tables)])
            at += len(tables)
    if failed:
        tally.reached = min(failed) + 1
        raise failed[min(failed)]
    return [results[i] for i in range(len(steps))]
