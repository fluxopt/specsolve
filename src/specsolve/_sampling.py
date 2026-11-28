"""Copies of a caller's data with other values, fewer rows and fewer labels, drawn by Hypothesis.

A copy is described by a [`Plan`][]: per dimension a cut of its labels, per
float parameter a scaling, per table that may lose a row a share of rows
dropped. Every choice's simplest value, the one Hypothesis shrinks towards,
is no change, so a failing copy shrinks to the fewest and smallest changes
to the caller's data that still fail.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import polars as pl

from specsolve._names import VALUE

if TYPE_CHECKING:
    from collections.abc import Mapping

    from hypothesis.strategies import SearchStrategy
    from mathspec import program

#: How far a value is scaled, as the largest power of two: ``1`` scales from ½ to 2.
_OCTAVES = 1.0

#: The largest share of rows a table sets to zero, or loses, and of labels a dimension loses.
_SHARE = 0.5

#: The seeds the row-by-row choices draw from.
_SEEDS = 2**32 - 1


@dataclass(frozen=True)
class Window:
    """An ordered dimension that keeps its labels but the first *head* and the last *tail*."""

    head: int
    tail: int


@dataclass(frozen=True)
class Subset:
    """A dimension that loses each label with probability *share*, drawn from *seed*, and keeps at least one."""

    share: float
    seed: int


@dataclass(frozen=True)
class Scaled:
    """A parameter with every value times ``2 ** exponent``."""

    exponent: float


@dataclass(frozen=True)
class ScaledRows:
    """A parameter with each value times ``2 ** u``, ``u`` within ``±spread``, and a share *zeros* of rows set to 0."""

    spread: float
    zeros: float
    seed: int


@dataclass(frozen=True)
class Dropped:
    """A table that loses each row with probability *share*, drawn from *seed*."""

    share: float
    seed: int


@dataclass(frozen=True)
class Plan:
    """One copy of the data: what changes in which table. A name that is not a key keeps its table as it is."""

    labels: Mapping[str, Window | Subset]
    values: Mapping[str, Scaled | ScaledRows]
    rows: Mapping[str, Dropped]


def plans(program: program.Program, tables: Mapping[str, pl.DataFrame]) -> SearchStrategy[Plan]:
    """The plans Hypothesis draws for *tables*, the tidy data of *program*.

    Each entry is ``None``, no change, first in its ``one_of``, because
    Hypothesis shrinks towards the first branch. A float shrinks towards 0
    and an integer towards its least value, which is no change too.

    Raises:
        ImportError: Hypothesis is not installed.
    """
    from hypothesis import strategies as st

    seed = st.integers(0, _SEEDS)
    share = st.floats(0, _SHARE)
    labels = {}
    for name, dimension in program.dimensions.items():
        count = tables[name].height if name in tables else 0
        if count <= 1:
            continue
        edge = st.integers(0, (count - 1) // 2)
        cut = st.builds(Window, edge, edge) if dimension.ordered else st.builds(Subset, share, seed)
        labels[name] = st.one_of(st.none(), cut)
    exponent = st.floats(-_OCTAVES, _OCTAVES)
    values = {
        name: st.one_of(
            st.none(), st.builds(Scaled, exponent), st.builds(ScaledRows, st.floats(0, _OCTAVES), share, seed)
        )
        for name, parameter in program.parameters.items()
        if parameter.dtype == 'float' and name in tables and tables[name].height
    }
    rows = {name: st.one_of(st.none(), st.builds(Dropped, share, seed)) for name in tables if _optional(program, name)}
    return st.builds(Plan, _changes(labels), _changes(values), _changes(rows))


def _changes[T](choices: Mapping[str, SearchStrategy[T | None]]) -> SearchStrategy[dict[str, T]]:
    """A mapping of the names whose choice is a change, drawn one choice per name."""
    from hypothesis import strategies as st

    return st.fixed_dictionaries(dict(choices)).map(lambda drawn: {k: v for k, v in drawn.items() if v is not None})


def applied(
    plan: Plan, program: program.Program, tables: Mapping[str, pl.DataFrame]
) -> tuple[dict[str, pl.DataFrame], list[tuple[str, str]]]:
    """*tables* changed as *plan* says, and per change the table it changed and a line saying how."""
    said: list[tuple[str, str]] = []
    kept = {}
    for name, cut in sorted(plan.labels.items()):
        labels = tables[name][name]
        kept[name] = _kept(labels, cut)
        said.append((name, _cut_line(name, labels, kept[name])))
    drawn = {}
    for name, table in sorted(tables.items()):
        if name in program.dimensions:
            drawn[name] = (
                table.select(name).filter(pl.col(name).is_in(kept[name].implode()))
                if name in kept
                else table.select(name)
            )
            continue
        cuts = [pl.col(column).is_in(kept[dim].implode()) for column, dim in _columns(program, name) if dim in kept]
        table = table.filter(*cuts) if cuts else table
        if (scaling := plan.values.get(name)) is not None:
            table, line = _scaled(name, table, scaling)
            said.append((name, line))
        if (dropping := plan.rows.get(name)) is not None and table.height:
            survives = np.random.default_rng(dropping.seed).random(table.height) >= dropping.share
            said.append((name, f'{name} loses {table.height - int(survives.sum())} of its {table.height} rows'))
            table = table.filter(pl.Series(survives))
        drawn[name] = table
    return drawn, said


def _kept(labels: pl.Series, cut: Window | Subset) -> pl.Series:
    """The labels a dimension keeps under *cut*: never none."""
    if isinstance(cut, Window):
        return labels.slice(cut.head, labels.len() - cut.head - cut.tail)
    keep = np.random.default_rng(cut.seed).random(labels.len()) >= cut.share
    if not keep.any():
        keep[0] = True
    return labels.filter(pl.Series(keep))


def _cut_line(name: str, labels: pl.Series, kept: pl.Series) -> str:
    """``snapshot keeps 3 of its 6 labels: 1, 2, 3``, at most ten of them spelled out."""
    shown = ', '.join(str(label) for label in kept.head(10).to_list())
    more = f' and {kept.len() - 10} more' if kept.len() > 10 else ''
    return f'{name} keeps {kept.len()} of its {labels.len()} labels: {shown}{more}'


def _scaled(name: str, table: pl.DataFrame, scaling: Scaled | ScaledRows) -> tuple[pl.DataFrame, str]:
    """*table* with its values scaled as *scaling* says, and the line that says how."""
    if isinstance(scaling, Scaled):
        factor = 2.0**scaling.exponent
        return table.with_columns(pl.col(VALUE) * factor), f'{name} is scaled by {factor:.4g}'
    rng = np.random.default_rng(scaling.seed)
    factors = np.exp2(rng.uniform(-scaling.spread, scaling.spread, table.height))
    zeroed = rng.random(table.height) < scaling.zeros
    factors[zeroed] = 0.0
    low, high = 2.0**-scaling.spread, 2.0**scaling.spread
    line = f'{name} is scaled row by row from {low:.4g} to {high:.4g}, with {int(zeroed.sum())} of its {table.height} rows set to 0'
    return table.with_columns(pl.col(VALUE) * pl.Series(factors)), line


def _columns(program: program.Program, name: str) -> list[tuple[str, str]]:
    """``(column, dimension)`` for each column of table *name* that holds labels of a dimension."""
    if name in program.parameters:
        return [(dim, dim) for dim in program.parameters[name].dims]
    if name in program.relations:
        return list(program.relations[name].columns)
    return []


def _optional(program: program.Program, name: str) -> bool:
    """Whether table *name* may lose a row: a parameter or a relation whose ``missing:`` is not ``refused``."""
    entry = program.parameters.get(name) or program.relations.get(name)
    return entry is not None and entry.missing != 'refused' and bool(_columns(program, name))


def describe(said: list[tuple[str, str]], tables: Mapping[str, pl.DataFrame]) -> str:
    """The sample a failure names: each change, then each table that changed, under the names the data uses."""
    if not said:
        return '\nThe sample is the data as given.'
    shown = '\n'.join(f'{name}:\n{tables[name]}' for name in sorted({name for name, _ in said}))
    return '\nThe sample changes the data so:\n' + '\n'.join(f'  {line}' for _, line in said) + '\n' + shown
