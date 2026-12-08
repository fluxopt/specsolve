"""The one place that decides how polars materialises a table.

A collect names polars' ``auto`` engine, so polars chooses it, except inside
[`in_memory`][], where it names the in-memory engine. A polars
built without the streaming engine — the browser's, for one — panics on a
streaming request rather than falling back, so the question is put once and
such a polars is asked for the in-memory engine by name.

A build asks for its tables rather than collecting them: a [`Collects`][]
generator yields the plans it needs and is sent them back, in order.
[`run`][] answers one on its own, and [`attempted`][] answers many, every plan
they ask for at once handed to polars in one [`collected_all`][], which runs
them on its own thread pool.

Every plan here orders its joins by hand, so polars' own join reordering is
off: it moves a join between two others that share its keys, and the one it
runs first can be keyed on a part of them, which multiplies the rows it holds.
A polars 1.x does not reorder joins, so there is nothing to turn off.
"""

from __future__ import annotations

from collections.abc import Generator
from contextlib import contextmanager
from contextvars import ContextVar
from functools import cache
from typing import TYPE_CHECKING, Literal

import polars as pl

if TYPE_CHECKING:
    from collections.abc import Iterable, Iterator, Sequence

__all__ = [
    'Collects',
    'ask',
    'ask_all',
    'ask_groups',
    'attempted',
    'collect_engine',
    'collected',
    'collected_all',
    'in_memory',
    'run',
]


def _as_written() -> pl.QueryOptFlags:
    """The optimisations with join reordering off, on a polars that has it to turn off.

    The browser's polars is 1.33, the last that builds for WebAssembly, and its
    flags have no ``join_order``.
    """
    try:
        return pl.QueryOptFlags(join_order=False)
    except TypeError:  # a polars 1.x, which takes no `join_order` and never reorders
        return pl.QueryOptFlags()


_AS_WRITTEN = _as_written()

_in_memory: ContextVar[bool] = ContextVar('in_memory', default=False)


@cache
def collect_engine() -> Literal['auto', 'in-memory']:
    """The engine a collect names: polars' choice where this polars has the streaming engine, in-memory otherwise."""
    try:
        pl.LazyFrame({'probe': [0]}).collect(engine='streaming')
    except BaseException:  # a refusal is a pyo3 panic, which is not an Exception
        return 'in-memory'
    return 'auto'


@contextmanager
def in_memory(on: bool = True) -> Iterator[None]:
    """Every collect in the block runs on the in-memory engine where *on*, and on [`collect_engine`][] otherwise.

    The choice is per thread, so each slice of a sweep makes its own, and the
    engine before the block is restored on exit.
    """
    token = _in_memory.set(on)
    try:
        yield
    finally:
        _in_memory.reset(token)


def _engine() -> Literal['auto', 'in-memory']:
    """The engine a collect names: in memory inside [`in_memory`][], else [`collect_engine`][]."""
    return 'in-memory' if _in_memory.get() else collect_engine()


def collected(table: pl.LazyFrame) -> pl.DataFrame:
    """*table* materialised on [`_engine`][], its joins as written."""
    return table.collect(engine=_engine(), optimizations=_AS_WRITTEN)


def collected_all(tables: Iterable[pl.LazyFrame]) -> list[pl.DataFrame]:
    """Every one of *tables*, as [`collected`][] would, in one collect that shares their common work."""
    return pl.collect_all(tables, engine=_engine(), optimizations=_AS_WRITTEN)


#: A generator that yields the plans it needs, is sent them collected, and returns an ``R``.
type Collects[R] = Generator[list[pl.LazyFrame], list[pl.DataFrame], R]


def ask(table: pl.LazyFrame) -> Collects[pl.DataFrame]:
    """*table*, collected by whoever drives the generator."""
    (got,) = yield [table]
    return got


def ask_all(tables: list[pl.LazyFrame]) -> Collects[list[pl.DataFrame]]:
    """Every one of *tables*, collected by whoever drives the generator."""
    if not tables:
        return []
    return (yield tables)


def ask_groups(*groups: Iterable[pl.LazyFrame]) -> Collects[list[list[pl.DataFrame]]]:
    """Every table of *groups*, asked for in one collect and handed back group by group.

    A caller that reads several kinds of table off one collect names each kind
    where it unpacks, with no position to count.
    """
    asked = [list(group) for group in groups]
    answers = iter((yield from ask_all([table for group in asked for table in group])))
    return [[next(answers) for _ in group] for group in asked]


def run[R](generator: Collects[R]) -> R:
    """*generator* on its own: each collect it asks for runs as it asks."""
    try:
        asked = next(generator)
        while True:
            asked = generator.send(collected_all(asked))
    except StopIteration as done:
        return done.value


def attempted[R](generators: Sequence[Collects[R]]) -> tuple[list[R], Exception | None]:
    """Every one of *generators*, every table they ask for at once in one collect: the results before the first that raised, and what it raised.

    One that raises stops every one after it, and the one reported is the
    first in *generators*' order, as running them one after another would
    raise. A collect that raises in polars runs again one generator at a time,
    in order, so the error reaches the one that asked for it, and nothing is
    collected for one after it.
    """
    results: dict[int, R] = {}
    failed: dict[int, Exception] = {}
    asked: dict[int, list[pl.LazyFrame]] = {}

    def stopped(i: int) -> bool:
        if failed and i > min(failed):
            generators[i].close()
            return True
        return False

    def advance(i: int, sent: list[pl.DataFrame] | None = None, error: BaseException | None = None) -> None:
        if stopped(i):
            return
        try:
            asked[i] = generators[i].throw(error) if error is not None else generators[i].send(sent)  # type: ignore[arg-type]
        except StopIteration as done:
            results[i] = done.value
        except Exception as raised:
            failed[i] = raised

    for i in range(len(generators)):
        advance(i)
    while asked:
        collect = list(asked.items())
        asked = {}
        try:
            got = collected_all([table for _, tables in collect for table in tables])
        except Exception:
            for i, tables in collect:
                if stopped(i):
                    continue
                try:
                    one = collected_all(tables)
                except Exception as error:
                    advance(i, error=error)
                    continue
                advance(i, one)
            continue
        at = 0
        for i, tables in collect:
            advance(i, got[at : at + len(tables)])
            at += len(tables)
    first = min(failed, default=len(generators))
    return [results[i] for i in range(first)], failed.get(first)
