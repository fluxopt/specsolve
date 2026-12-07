"""The one place that decides how polars materialises a table.

A collect names polars' ``auto`` engine, so polars chooses it, except inside
[`in_memory`][], where it names the in-memory engine. A polars
built without the streaming engine — the browser's, for one — panics on a
streaming request rather than falling back, so the question is put once and
such a polars is asked for the in-memory engine by name.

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

__all__ = ['collect_engine', 'collected', 'collected_all', 'collected_groups', 'in_memory']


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


def collected_groups(*groups: Iterable[pl.LazyFrame]) -> list[list[pl.DataFrame]]:
    """Every table of *groups* in the one collect of [`collected_all`][], handed back group by group as asked.

    A caller that reads several kinds of table off one collect names each kind
    where it unpacks, with no position to count.
    """
    asked = [list(group) for group in groups]
    answers = iter(collected_all([table for group in asked for table in group]))
    return [[next(answers) for _ in group] for group in asked]
