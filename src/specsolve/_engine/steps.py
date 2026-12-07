"""A build step that asks for its tables rather than collecting them, so several steps share one collect.

A step is a generator: it yields the plans it needs materialised and is
sent them back, in order. [`run`][] answers one step on its own;
[`together`][] answers many in lockstep, every plan they ask for in a round
handed to polars in one [`collected_all`][specsolve._collect.collected_all],
which runs them at once on its own thread pool.
"""

from __future__ import annotations

from collections.abc import Generator
from typing import TYPE_CHECKING

from specsolve._collect import collected_all

if TYPE_CHECKING:
    from collections.abc import Iterable, Sequence

    import polars as pl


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


def ask_groups(*groups: Iterable[pl.LazyFrame]) -> Steps[list[list[pl.DataFrame]]]:
    """Every table of *groups*, asked for at once and handed back group by group.

    A step that reads several kinds of table off one round names each kind
    where it unpacks, with no position to count.
    """
    asked = [list(group) for group in groups]
    answers = iter((yield from ask_all([table for group in asked for table in group])))
    return [[next(answers) for _ in group] for group in asked]


def run[R](step: Steps[R]) -> R:
    """*step* on its own: each round it asks for collected as it asks."""
    try:
        asked = next(step)
        while True:
            asked = step.send(collected_all(asked))
    except StopIteration as done:
        return done.value


def together[R](steps: Sequence[Steps[R]], then_raise: Exception | None = None) -> list[R]:
    """Every one of *steps*, every table a round asks for collected in one pass.

    A step that raises stops every step after it, and the one raised is the
    first in *steps*' order, as running them one after another would raise.
    *then_raise* is what a stage before this one raised ([`attempted`][]):
    it is raised once every step has returned, so a step that raises here
    is raised in its place.
    """
    results, failed = attempted(steps)
    error = then_raise if failed is None else failed
    if error is not None:
        raise error
    return results


def attempted[R](steps: Sequence[Steps[R]]) -> tuple[list[R], Exception | None]:
    """[`together`][], for a stage another follows: the results before the first step that raised, and what it raised.

    Entries built in two stages raise what building them one after another
    raises only if the entries before the one that failed the first stage
    run the second before it is raised. A round that raises in polars is
    collected again one step at a time, in order, so the error reaches the
    step that asked for it.
    """
    results: dict[int, R] = {}
    failed: dict[int, Exception] = {}
    asked: dict[int, list[pl.LazyFrame]] = {}

    def advance(i: int, sent: list[pl.DataFrame] | None = None, error: BaseException | None = None) -> None:
        if failed and i > min(failed):
            steps[i].close()
            return
        try:
            asked[i] = steps[i].throw(error) if error is not None else steps[i].send(sent)  # type: ignore[arg-type]
        except StopIteration as done:
            results[i] = done.value
        except Exception as raised:
            failed[i] = raised

    for i in range(len(steps)):
        advance(i)
    while asked:
        round_ = sorted(asked.items())
        asked = {}
        try:
            got = collected_all([table for _, tables in round_ for table in tables])
        except Exception:
            for i, tables in round_:
                try:
                    one = collected_all(tables)
                except Exception as error:
                    advance(i, error=error)
                    continue
                advance(i, one)
            continue
        at = 0
        for i, tables in round_:
            advance(i, got[at : at + len(tables)])
            at += len(tables)
    first = min(failed, default=len(steps))
    return [results[i] for i in range(first)], failed.get(first)
