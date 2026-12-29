"""The one place that decides how polars materialises a table.

A collect names polars' ``auto`` engine, so polars chooses it, except inside
[`in_memory`][], where it names the in-memory engine. A block stands only where
a measurement shows it faster, since each polars release may change its own
choice. Measure every block again once polars picks the in-memory engine for
small tables itself, which
[polars issue 31891](https://github.com/pola-rs/polars/issues/31891) asks for.

A polars built without the streaming engine — the browser's, for one — panics
on a streaming request rather than falling back, so the question is put once
and such a polars is asked for the in-memory engine by name.

Every plan here orders its joins by hand, so polars' own join reordering is
off: it moves a join between two others that share its keys, and the one it
runs first can be keyed on a part of them, which multiplies the rows it holds.
A polars 1.x does not reorder joins, so there is nothing to turn off.
"""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from functools import cache
from typing import TYPE_CHECKING, Literal

import polars as pl

if TYPE_CHECKING:
    from collections.abc import Iterable, Iterator

try:
    _AS_WRITTEN = pl.QueryOptFlags(join_order=False)
except TypeError:  # a polars 1.x, the browser's 1.33 among them, takes no `join_order` and never reorders
    _AS_WRITTEN = pl.QueryOptFlags()

#: The most rows a table may have for [`in_memory`][] to collect it in memory.
IN_MEMORY_REACH = 250_000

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
def in_memory(rows: int = 0) -> Iterator[None]:
    """Every collect in the block runs on the in-memory engine where no table has more *rows* than [`IN_MEMORY_REACH`][], and on [`collect_engine`][] otherwise.

    The choice is per thread, so each slice of a sweep makes its own, and the
    engine before the block is restored on exit.
    """
    token = _in_memory.set(rows <= IN_MEMORY_REACH)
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
    asked = list(tables)
    return pl.collect_all(asked, engine=_engine(), optimizations=_AS_WRITTEN) if asked else []


def collected_groups(*groups: Iterable[pl.LazyFrame]) -> list[list[pl.DataFrame]]:
    """Every table of *groups* in the one collect of [`collected_all`][], handed back group by group as asked.

    A caller that reads several kinds of table off one collect names each kind
    where it unpacks, with no position to count.
    """
    asked = [list(group) for group in groups]
    answers = iter(collected_all([table for group in asked for table in group]))
    return [[next(answers) for _ in group] for group in asked]
