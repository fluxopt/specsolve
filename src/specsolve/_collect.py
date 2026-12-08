"""The one place that decides how polars materialises a table.

A collect names polars' ``auto`` engine, so polars chooses it, except inside
[`in_memory`][], where it names the in-memory engine. A polars
built without the streaming engine — the browser's, for one — panics on a
streaming request rather than falling back, so the question is put once and
such a polars is asked for the in-memory engine by name.

A build asks for its tables rather than collecting them: a [`Collects`][]
generator yields the plans it needs and is sent them back, in order.
[`run`][] answers one on its own, and [`run_all`][] answers many in step, every
plan they ask for at once handed to polars in one [`collected_all`][], which
runs them on its own thread pool.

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
    'ask_groups',
    'collect_engine',
    'collected',
    'collected_all',
    'in_memory',
    'run',
    'run_all',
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


def ask_groups(*groups: Iterable[pl.LazyFrame]) -> Collects[list[list[pl.DataFrame]]]:
    """Every table of *groups*, asked for in one collect and handed back group by group.

    A caller that reads several kinds of table off one collect names each kind
    where it unpacks, with no position to count.
    """
    asked = [list(group) for group in groups]
    answers = iter((yield [table for group in asked for table in group]) if any(asked) else [])
    return [[next(answers) for _ in group] for group in asked]


def run[R](generator: Collects[R]) -> R:
    """*generator* on its own: each collect it asks for runs as it asks."""
    (result,) = run_all([generator])
    return result


def run_all[R](generators: Sequence[Collects[R]]) -> list[R]:
    """Every one of *generators* in step, each step's tables collected at once in one [`collected_all`][], and their results in order.

    The first to raise, in *generators*' order within the step it raised at,
    raises out of here, and the rest are closed unfinished.
    """
    results: dict[int, R] = {}
    answers: dict[int, list[pl.DataFrame] | None] = dict.fromkeys(range(len(generators)))
    try:
        while answers:
            asked: dict[int, list[pl.LazyFrame]] = {}
            for i, answer in answers.items():
                try:
                    asked[i] = generators[i].send(answer)  # type: ignore[arg-type]
                except StopIteration as done:
                    results[i] = done.value
            if not asked:
                break
            got = iter(collected_all([table for tables in asked.values() for table in tables]))
            answers = {i: [next(got) for _ in tables] for i, tables in asked.items()}
    finally:
        for generator in generators:
            generator.close()
    return [results[i] for i in range(len(generators))]
