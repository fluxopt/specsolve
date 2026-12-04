"""A build step that asks for its tables rather than collecting them, so several steps share one collect.

A step is a generator: it yields the plans it needs materialised and is sent
them back, in order. [`run`][] answers one step on its own; [`together`][]
answers many in lockstep, every plan they ask for at once handed to polars in
one [`collected_all`][specsolve._collect.collected_all], which runs them at
once on its own thread pool.
"""

from __future__ import annotations

from collections.abc import Generator
from typing import TYPE_CHECKING, TypeVar

from specsolve._collect import collected, collected_all

if TYPE_CHECKING:
    from collections.abc import Sequence

    import polars as pl

_R = TypeVar('_R')

#: A step that yields the plans it needs and returns an ``_R``.
Steps = Generator[list['pl.LazyFrame'], list['pl.DataFrame'], _R]


def collect(table: pl.LazyFrame) -> Steps[pl.DataFrame]:
    """*table*, materialised by whoever drives the step."""
    (got,) = yield [table]
    return got


def collect_all(tables: list[pl.LazyFrame]) -> Steps[list[pl.DataFrame]]:
    """Every one of *tables*, materialised by whoever drives the step."""
    if not tables:
        return []
    return (yield tables)


def run[R](step: Steps[R]) -> R:
    """*step* on its own: each table it asks for collected as it asks."""
    try:
        asked = next(step)
        while True:
            asked = step.send([collected(table) for table in asked] if len(asked) == 1 else collected_all(asked))
    except StopIteration as done:
        return done.value


def together[R](steps: Sequence[Steps[R]]) -> list[R]:
    """Every one of *steps*, each round's tables collected in one pass.

    A step that raises stops every step after it, and the one raised is the
    first in *steps*' order, as running them one after another would raise.
    A round that raises in polars is collected again one table at a time, in
    order, so the error reaches the step that asked for it.
    """
    results: dict[int, R] = {}
    failed: dict[int, BaseException] = {}
    asked: dict[int, list[pl.LazyFrame]] = {}

    def advance(i: int, sent: list[pl.DataFrame] | None) -> None:
        if failed and i > min(failed):
            steps[i].close()
            return
        try:
            asked[i] = steps[i].send(sent)  # type: ignore[arg-type]
        except StopIteration as done:
            results[i] = done.value
        except Exception as error:
            failed[i] = error

    for i in range(len(steps)):
        advance(i, None)
    while asked:
        round_ = sorted(asked.items())
        asked = {}
        plans = [table for _, tables in round_ for table in tables]
        try:
            answers = collected_all(plans)
        except Exception:
            for i, tables in round_:
                try:
                    got = [collected(table) for table in tables]
                except Exception as error:
                    try:
                        asked[i] = steps[i].throw(error)
                    except StopIteration as done:
                        results[i] = done.value
                    except Exception as raised:
                        failed[i] = raised
                    continue
                advance(i, got)
            continue
        at = 0
        for i, tables in round_:
            advance(i, answers[at : at + len(tables)])
            at += len(tables)
    if failed:
        raise failed[min(failed)]
    return [results[i] for i in range(len(steps))]
