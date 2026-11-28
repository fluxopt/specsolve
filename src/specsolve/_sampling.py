"""Copies of a caller's data with other values, fewer rows and fewer labels, for the refactor checks to run on."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np
import polars as pl

from specsolve._api import tidy
from specsolve._inputs import as_program
from specsolve._names import VALUE

if TYPE_CHECKING:
    from collections.abc import Mapping

    from mathspec import program

    from specsolve._inputs import Source, SpecLike

#: The range a value is scaled within, as a factor drawn evenly on a log scale.
_SCALE = (0.5, 2.0)

#: How likely a value scaled row by row is set to zero instead.
_ZERO = 0.1

#: How likely a table with optional rows, and a dimension with several labels, is cut.
_CUT = 0.5

#: How likely one row or one label survives a cut.
_KEEP = 0.75


def sample(spec: SpecLike, sources: Mapping[str, Source], index: int, *, seed: int = 0) -> dict[str, pl.DataFrame]:
    """Sample *index* of *sources*: the data a refactor check with *seed* runs on as its sample *index*.

    A sample is a copy of the tables [`tidy`][specsolve.tidy] reads from
    *sources*, with three kinds of change, each drawn at random:

    - **Values.** A float parameter is left as it is, scaled as a whole by a
      factor from 0.5 to 2, or scaled row by row with some rows set to 0.
    - **Rows.** A parameter or relation whose ``missing:`` allows a missing
      row loses some of its rows.
    - **Labels.** A dimension keeps a random subset of its labels, or an
      ordered dimension a window of them, and every table drops the rows of
      the labels it lost.

    An integer or boolean parameter keeps its values. The same spec, sources,
    index and seed give the same sample.

    Args:
        spec: The spec before the refactor, under the names *sources* uses.
        sources: The data the check was given.
        index: Which sample, from 0.
        seed: The seed the check was given.

    Returns:
        The sample, one table per name, as a check's ``sources`` takes it.

    Raises:
        LanguageError: *spec* does not load.
        DataError: *spec* refuses *sources*.
    """
    program = as_program(spec)
    tables = tidy(spec, sources)
    rng = np.random.default_rng([seed, index])
    kept = {
        name: _kept_labels(rng, tables[name][name], dimension.ordered)
        for name, dimension in program.dimensions.items()
        if name in tables
    }
    drawn = {}
    for name, table in sorted(tables.items()):
        if name in program.dimensions:
            drawn[name] = table.select(name).filter(pl.col(name).is_in(kept[name].implode()))
            continue
        table = table.filter(*(pl.col(column).is_in(kept[dim].implode()) for column, dim in _columns(program, name)))
        if name in program.parameters:
            table = _valued(rng, table, program.parameters[name])
        if _optional(program, name) and rng.random() < _CUT:
            table = table.filter(pl.Series(rng.random(table.height) < _KEEP))
        drawn[name] = table
    return drawn


def _kept_labels(rng: np.random.Generator, labels: pl.Series, ordered: bool) -> pl.Series:
    """The labels a sample keeps of one dimension: all of them, a window if *ordered*, or else a subset; never none."""
    count = labels.len()
    if count <= 1 or rng.random() >= _CUT:
        return labels
    if ordered:
        width = int(rng.integers(math.ceil(count / 2), count + 1))
        return labels.slice(int(rng.integers(0, count - width + 1)), width)
    keep = rng.random(count) < _KEEP
    keep[int(rng.integers(0, count))] = True
    return labels.filter(pl.Series(keep))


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


def _valued(rng: np.random.Generator, table: pl.DataFrame, parameter: program.Parameter) -> pl.DataFrame:
    """*table* with its float values left, scaled as a whole, or scaled row by row with some set to zero."""
    if parameter.dtype != 'float' or not table.height:
        return table
    low, high = math.log(_SCALE[0]), math.log(_SCALE[1])
    how = rng.integers(0, 3)
    if how == 0:
        return table
    if how == 1:
        return table.with_columns(pl.col(VALUE) * math.exp(rng.uniform(low, high)))
    factors = np.exp(rng.uniform(low, high, table.height))
    factors[rng.random(table.height) < _ZERO] = 0.0
    return table.with_columns(pl.col(VALUE) * pl.Series(factors))
