"""New numbers for the standing build, each entry's written into it where its structure stands.

Such an entry needs no query for them: its
[`EntryMap`][specsolve._engine.linear_maps.EntryMap] gives them. What no map
gives is left to an [`Assembly`][specsolve._engine.assembly.Assembly], which
builds it.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any

import numpy as np
import polars as pl

from specsolve._collect import in_memory
from specsolve._engine.assembly import Assembly, EntryKey, magnitude_range, whole_bound
from specsolve._names import InternalColumn

if TYPE_CHECKING:
    from specsolve._attached import AttachedSources
    from specsolve._clock import Lap
    from specsolve._engine.assembly import BuiltModel
    from specsolve._engine.conditions import Placement
    from specsolve._engine.linear_maps import EntryMap
    from specsolve._sinks.tables import Floats, Ints, SinkTables

#: The positions in an entry's share, and the number at each, by the column that holds them.
type _NewNumbers = dict[InternalColumn, tuple[Ints, Floats]]


@dataclass(frozen=True)
class Standing:
    """The standing build of an update, at the numbers the data attached now gives it, and what is left to build."""

    build: BuiltModel
    #: The entries with the structure they had whose new numbers no map gives.
    to_build: frozenset[EntryKey]
    #: Whether nothing is left to build, so ``build`` is the model of the data attached now.
    is_whole: bool


@in_memory()
def renewed(build: BuiltModel, attached: AttachedSources, lap: Lap) -> Standing:
    """*build* at the values in *attached*, which is a change of its data, for each entry whose new numbers a map gives.

    An entry is read for its map the first time a parameter in it changes, and
    later changes apply that map. None is read for an entry over a variable that
    gains or loses columns, as such an entry is built whatever its numbers are.
    What *build* measured takes the ranges of the new numbers, and *lap* ends a
    lap after each entry given them.
    """
    before, change = build.attached, attached.change
    assert change is not None, 'only data attached as a change of a build renews it'
    is_whole = attached.program is before.program and not change.coordinates
    numbers, maps, to_build = _Numbers(build), dict(build.maps), set[EntryKey]()
    reader: Assembly | None = None
    rebuilt, moved = set[str](), set[str]()
    for key, (_, reads) in build.reads.items():
        if not reads.structure_stands(change.names, change.coordinates):
            is_whole = False
            if key[0] == 'variable':
                rebuilt.add(key[1])
            continue
        if not (names := reads.arithmetic & change.names) or numbers.is_empty(key):
            continue
        entry_map = new = None
        if names.isdisjoint(change.order):
            entry_map = maps.get(key)
            if entry_map is None or not names <= {*entry_map.parameters}:
                reader = reader or Assembly.reading(build, attached)
                moved |= {name for name in rebuilt & reads.structure if reader.moves(name, build)}
                rebuilt -= reads.structure
                known = () if entry_map is None else entry_map.parameters
                stands = reads.structure.isdisjoint(moved)
                entry_map = _read(reader, numbers, key, names, known) if stands else None
            new = None if entry_map is None else numbers.new(key, entry_map, attached)
            if entry_map is not None and new is None:
                entry_map = numbers.fitted(key, entry_map, attached)
                new = numbers.new(key, entry_map, attached)
        if entry_map is None or new is None:
            to_build.add(key)
            continue
        maps[key] = entry_map
        numbers.write(key, new)
        lap('build', 'renewed', key[1] or key[0])
    is_whole = is_whole and not to_build
    build.measured.nonzeros = numbers.build.tables.matrix.height
    build = replace(build, attached=attached if is_whole else before, tables=numbers.tables(), maps=maps)
    return Standing(build, frozenset(to_build), is_whole)


def _read(
    reader: Assembly, numbers: _Numbers, key: EntryKey, names: frozenset[str], known: tuple[str, ...]
) -> EntryMap | None:
    """The map of *names* to the numbers of the entry *key*, or ``None`` where none gives them.

    The parameters *known* from its last map join them where one map gives the
    numbers of all, so parameters that take turns share one map. A map that does
    not give the numbers that stand from the values behind them is none either.
    """
    for together in dict.fromkeys((tuple(sorted(names.union(known))), tuple(sorted(names)))):
        entry_map = reader.entry_map(key, together, numbers.build)
        if entry_map is not None:
            return entry_map if numbers.agree_with(key, entry_map) else None
    return None


class _Numbers:
    """The numbers of *build*'s sink tables, each vector copied the first time a number in it is written."""

    def __init__(self, build: BuiltModel) -> None:
        self.build = build
        self._written: dict[tuple[str, str], Floats] = {}

    def is_empty(self, key: EntryKey) -> bool:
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

    def _share(self, key: EntryKey, column: str) -> tuple[tuple[str, str], slice]:
        """The vector that holds the numbers of the entry *key* under *column*, and the entry's part of it."""
        kind, name = key
        if kind == 'objective':
            return ('obj', column), slice(None)
        placement = self._placement(kind, name)
        first, last = placement.start, placement.start + placement.height
        if column == InternalColumn.COEFFICIENT:
            return ('matrix', column), slice(*self.build.tables.row_starts[[first, last]].tolist())
        return ('cols' if kind == 'variable' else 'rows', column), slice(first, last)

    def _of(self, key: EntryKey, column: str) -> Floats:
        vector, part = self._share(key, column)
        return self._vector(*vector)[part]

    def new(self, key: EntryKey, entry_map: EntryMap, attached: AttachedSources) -> _NewNumbers | None:
        """The numbers *entry_map* gives the entry *key* from the values in *attached*.

        ``None`` where a number is not finite, or where a coefficient is zero
        that was not or stops being it, as a constraint has none for a zero.
        """
        kind, name = key
        values = entry_map.values(attached.parameters)
        new = {column: (m.at, m.apply(values)) for column, m in entry_map.maps.items()}
        if entry_map.nonzero is not None:
            at, numbers = new[InternalColumn.COEFFICIENT]
            present = numbers[entry_map.nonzero]
            if not present.all() or np.count_nonzero(numbers) != present.size:
                return None
            new[InternalColumn.COEFFICIENT] = at, present
        if not all(np.isfinite(numbers).all() for _, numbers in new.values()):
            return None
        if kind == 'variable' and self.build.attached.program.variables[name].domain != 'continuous':
            return {column: (at, whole_bound(column, numbers)) for column, (at, numbers) in new.items()}
        return new

    def fitted(self, key: EntryKey, entry_map: EntryMap, attached: AttachedSources) -> EntryMap:
        """*entry_map* once the constraint *key* has a coefficient at each place where the values in *attached* give one that is not zero, and at no other place of the map."""
        if entry_map.cells is None:
            return entry_map
        coefficient_map, tables = entry_map.maps[InternalColumn.COEFFICIENT], self.tables()
        numbers = coefficient_map.apply(entry_map.values(attached.parameters))
        nonzero, rows = np.flatnonzero(numbers), self._placement(*key)
        first, last = rows.start, rows.start + rows.height
        row, column = (of_each[nonzero] for of_each in entry_map.cells)
        given = row * tables.column_count + column
        had = tables.row_chunk(first, last)[0].get_column(InternalColumn.COEFFICIENT).to_numpy()
        others = np.delete(np.arange(had.size), coefficient_map.at)
        cells = np.concatenate([tables.cells(first, last)[others], given])
        order = np.argsort(cells, kind='stable')
        cells, coefficients = cells[order], np.concatenate([had[others], numbers[nonzero]])[order]
        self.build = replace(self.build, tables=tables.with_coefficients(first, last, cells, coefficients))
        self._written = {}
        coefficient_map = replace(coefficient_map, at=np.searchsorted(cells, given))
        maps = {**entry_map.maps, InternalColumn.COEFFICIENT: coefficient_map}
        return replace(entry_map, nonzero=nonzero, maps=maps)

    def agree_with(self, key: EntryKey, entry_map: EntryMap) -> bool:
        """Whether *entry_map* gives the entry *key* the numbers it has, from the values the build read."""
        given = self.new(key, entry_map, self.build.attached)
        return given is not None and all(
            np.allclose(numbers, was := self._of(key, column)[at], rtol=1e-9, atol=1e-9 * np.abs(was).max(initial=0.0))
            for column, (at, numbers) in given.items()
        )

    def write(self, key: EntryKey, new: _NewNumbers) -> None:
        """Give the entry *key* the numbers in *new*, and what the build measured their ranges."""
        for column, (at, numbers) in new.items():
            vector, part = self._share(key, column)
            if vector not in self._written:
                self._written[vector] = self._vector(*vector).copy()
            self._written[vector][part][at] = numbers
        (kind, name), measured = key, self.build.measured
        if kind == 'variable':
            measured.bounds[name] = magnitude_range(self._of(key, InternalColumn.LB), self._of(key, InternalColumn.UB))
        elif kind == 'objective':
            measured.objective_range = magnitude_range(self._of(key, InternalColumn.COEFFICIENT))
        else:
            for column in new:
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
