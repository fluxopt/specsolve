"""New numbers for the build before an update, each written where the values of a changed parameter land.

An entry whose coordinates and coefficients stay where they are needs no query
for its new numbers: its [`Landing`][specsolve._engine.landings.Landing] gives
them. What no landing gives is left to an
[`Assembly`][specsolve._engine.assembly.Assembly], which builds it.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any

import numpy as np
import polars as pl

from specsolve._collect import in_memory
from specsolve._engine.assembly import Assembly, changes, magnitude_range, whole_bound
from specsolve._engine.landings import values_of
from specsolve._names import InternalColumn

if TYPE_CHECKING:
    from specsolve._attached import AttachedSources
    from specsolve._clock import Lap
    from specsolve._engine.assembly import BuiltModel, Measured
    from specsolve._engine.conditions import Placement
    from specsolve._engine.landings import Landing
    from specsolve._sinks.tables import Floats, Ints, SinkTables

#: The places in a share, and the number at each, by the column that holds them.
type _Landed = dict[InternalColumn, tuple[Ints, Floats]]


@dataclass(frozen=True)
class Standing:
    """The build before an update, at the numbers the data attached now gives it, and what of it does not stand."""

    build: BuiltModel
    measured: Measured
    #: Every dimension, mapping and parameter that reads otherwise than it did.
    changed: frozenset[str]
    #: Those of them that differ in more than a parameter's values.
    moved: frozenset[str]
    #: The entries at the coordinates they had whose numbers no landing gives.
    to_build: frozenset[tuple[str, str]]
    #: Whether nothing is left to build, so ``build`` is the model of the data attached now.
    is_whole: bool


@in_memory()
def renewed(build: BuiltModel, measured: Measured, attached: AttachedSources, lap: Lap) -> Standing:
    """*build* at the values in *attached*, for each entry whose new numbers a landing gives.

    An entry is read for its landing the first time a parameter in it changes,
    and later changes follow that landing. *measured* takes the ranges of the
    new numbers, and *lap* ends a lap after each entry given them.
    """
    before = build.attached
    changed, moved = changes(before, attached)
    is_whole = attached.program is before.program and not moved
    numbers, landings, to_build = _Numbers(build), dict(build.landings), set[tuple[str, str]]()
    reader: Assembly | None = None
    for key, (_, reads) in build.reads.items():
        if not reads.stands(changed, moved):
            is_whole = False
            continue
        if not (names := reads.arithmetic & changed) or numbers.is_empty(key):
            continue
        landing = landed = None
        if names <= attached.in_place:
            landing = landings.get(key)
            if landing is None or not names <= {*landing.parameters}:
                reader = reader or Assembly.reading(build, attached)
                landing = _read(reader, numbers, key, names, () if landing is None else landing.parameters)
            landed = None if landing is None else numbers.landed(key, landing, attached)
            if landing is not None and landed is None:
                landing = numbers.fitted(key, landing, attached)
                landed = numbers.landed(key, landing, attached)
        if landing is None or landed is None:
            to_build.add(key)
            continue
        landings[key] = landing
        numbers.write(key, landed, measured)
        lap('build', 'renewed', key[1] or key[0])
    is_whole = is_whole and not to_build
    measured.nonzeros = numbers.build.tables.matrix.height
    build = replace(build, attached=attached if is_whole else before, tables=numbers.tables(), landings=landings)
    return Standing(build, measured, frozenset(changed), frozenset(moved), frozenset(to_build), is_whole)


def _read(
    reader: Assembly, numbers: _Numbers, key: tuple[str, str], names: frozenset[str], known: tuple[str, ...]
) -> Landing | None:
    """Where *names* land in the entry *key*, or ``None`` where it is not linear in them.

    Those *known* to land there join them where the entry is linear in all, so
    parameters that take turns share one landing. A landing that does not give
    the numbers that stand from the values behind them is no landing either.
    """
    for together in dict.fromkeys((tuple(sorted(names.union(known))), tuple(sorted(names)))):
        landing = reader.landing(*key, together, numbers.build)
        if landing is not None:
            return landing if numbers.stand_as(key, landing) else None
    return None


class _Numbers:
    """The numbers of *build*'s sink tables, each vector copied the first time a number in it is written."""

    def __init__(self, build: BuiltModel) -> None:
        self.build = build
        self._written: dict[tuple[str, str], Floats] = {}

    def is_empty(self, key: tuple[str, str]) -> bool:
        """Whether the entry *key* was built at no coordinate, and so has no number."""
        kind, name = key
        return kind != 'objective' and not self._placement(kind, name).height

    def _placement(self, kind: str, name: str) -> Placement:
        return self.build.variables[name] if kind == 'variable' else self.build.constraints[name]

    def _vector(self, table: str, column: str) -> Floats:
        """One vector as it stands: a column of a sink table, the costs over the column index, or the objective's constant as one number."""
        if (table, column) in self._written:
            return self._written[table, column]
        tables = self.build.tables
        if table == 'obj':
            return tables.costs if column == InternalColumn.COEFFICIENT else np.array([tables.objective_constant])
        return getattr(tables, table).get_column(column).to_numpy()

    def _share(self, key: tuple[str, str], column: str) -> tuple[tuple[str, str], slice]:
        """The vector that holds the numbers of the entry *key* under *column*, and the entry's part of it."""
        kind, name = key
        if kind == 'objective':
            return ('obj', column), slice(None)
        placement = self._placement(kind, name)
        first, last = placement.start, placement.start + placement.height
        if column == InternalColumn.COEFFICIENT:
            return ('matrix', column), slice(*self.build.tables.row_starts[[first, last]].tolist())
        return ('cols' if kind == 'variable' else 'rows', column), slice(first, last)

    def _of(self, key: tuple[str, str], column: str) -> Floats:
        vector, part = self._share(key, column)
        return self._vector(*vector)[part]

    def landed(self, key: tuple[str, str], landing: Landing, attached: AttachedSources) -> _Landed | None:
        """What the values in *attached* give the entry *key*.

        ``None`` where a number is not finite, or where a coefficient is zero
        that was not or stops being it, as a constraint has none for a zero.
        """
        kind, name = key
        values = values_of(attached.parameters[parameter] for parameter in landing.parameters)
        landed = {column: (m.at, m.of(values)) for column, m in landing.maps.items()}
        if landing.built is not None:
            at, numbers = landed[InternalColumn.COEFFICIENT]
            built = numbers[landing.built]
            if not built.all() or np.count_nonzero(numbers) != built.size:
                return None
            landed[InternalColumn.COEFFICIENT] = at, built
        if not all(np.isfinite(numbers).all() for _, numbers in landed.values()):
            return None
        if kind == 'variable' and self.build.attached.program.variables[name].domain != 'continuous':
            return {column: (at, whole_bound(column, numbers)) for column, (at, numbers) in landed.items()}
        return landed

    def fitted(self, key: tuple[str, str], landing: Landing, attached: AttachedSources) -> Landing:
        """*landing* once the constraint *key* has a coefficient at each place where the values in *attached* give one that is not zero, and at no other place of *landing*."""
        if landing.cells is None:
            return landing
        at, tables, rows = landing.maps[InternalColumn.COEFFICIENT], self.tables(), self._placement(*key)
        numbers = at.of(values_of(attached.parameters[parameter] for parameter in landing.parameters))
        built, first, last = np.flatnonzero(numbers), rows.start, rows.start + rows.height
        row, column = (of_each[built] for of_each in landing.cells)
        given = row * tables.column_count + column
        had = tables.row_chunk(first, last)[0].get_column(InternalColumn.COEFFICIENT).to_numpy()
        others = np.delete(np.arange(had.size), at.at)
        cells = np.concatenate([tables.cells(first, last)[others], given])
        order = np.argsort(cells, kind='stable')
        cells, coefficients = cells[order], np.concatenate([had[others], numbers[built]])[order]
        self.build = replace(self.build, tables=tables.with_coefficients(first, last, cells, coefficients))
        self._written = {}
        at = replace(at, at=np.searchsorted(cells, given))
        return replace(landing, built=built, maps={**landing.maps, InternalColumn.COEFFICIENT: at})

    def stand_as(self, key: tuple[str, str], landing: Landing) -> bool:
        """Whether *landing* gives the entry *key* the numbers it has, from the values the build read."""
        landed = self.landed(key, landing, self.build.attached)
        return landed is not None and all(
            np.allclose(numbers, was := self._of(key, column)[at], rtol=1e-9, atol=1e-9 * np.abs(was).max(initial=0.0))
            for column, (at, numbers) in landed.items()
        )

    def write(self, key: tuple[str, str], landed: _Landed, measured: Measured) -> None:
        """Give the entry *key* the numbers in *landed*, and *measured* their ranges."""
        for column, (at, numbers) in landed.items():
            vector, part = self._share(key, column)
            if vector not in self._written:
                self._written[vector] = self._vector(*vector).copy()
            self._written[vector][part][at] = numbers
        kind, name = key
        if kind == 'variable':
            measured.bounds[name] = magnitude_range(self._of(key, InternalColumn.LB), self._of(key, InternalColumn.UB))
        elif kind == 'objective':
            measured.objective_range = magnitude_range(self._of(key, InternalColumn.COEFFICIENT))
        else:
            for column in landed:
                ranges = measured.constant if column == InternalColumn.CONSTANT else measured.coefficients
                ranges[name] = magnitude_range(self._of(key, column))

    def tables(self) -> SinkTables:
        """The sink tables with what was written; a table no number of was written in is the one *build* has."""
        new: dict[str, Any] = {}  # pyrefly: ignore[explicit-any] — a table or the objective's constant
        for (table, column), numbers in self._written.items():
            if table != 'obj':
                now = new.get(table, getattr(self.build.tables, table)).clone()
                new[table] = now.replace_column(now.get_column_index(column), pl.Series(column, numbers))
            elif column == InternalColumn.COEFFICIENT:
                at = np.flatnonzero(numbers)
                new['obj'] = pl.DataFrame({InternalColumn.COL: at.astype(np.int32), column: numbers[at]})
            else:
                new['objective_constant'] = float(numbers[0])
        return self.build.tables.with_numbers(**new) if new else self.build.tables
