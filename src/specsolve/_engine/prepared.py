"""An update that brings new values of parameters alone, looked up once for each set of them and then applied without a query.

[`PreparedUpdate`][] has what no value changes: the coordinates each parameter
lists, the entries that read it and the [`EntryMap`][] of each. Applied, it
gives a [`RevaluedModel`][]. The solver takes the numbers that one has, so the
two cannot differ.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from functools import cached_property
from typing import TYPE_CHECKING, Literal

import numpy as np
import polars as pl

from specsolve._attached import Change, at_other_values
from specsolve._collect import collected, in_memory
from specsolve._engine.assembly import BuiltModel, at_new_numbers
from specsolve._names import InternalColumn, PublicColumn
from specsolve._sinks.solver import NewCoefficients, NewNumbers

if TYPE_CHECKING:
    from collections.abc import Mapping

    from specsolve._attached import AttachedSources
    from specsolve._clock import Lap
    from specsolve._engine.assembly import EntryKey, Measured
    from specsolve._engine.conditions import Placement
    from specsolve._engine.linear_maps import EntryMap
    from specsolve._sinks.tables import Floats, Ints, SinkTables

#: An entry's numbers in each column of the sink tables that a parameter is in, a zero coefficient among them.
type Numbers = Mapping[InternalColumn, Floats]

#: The vector of a loaded model that has the numbers of a column of the sink tables.
_VECTORS: Mapping[InternalColumn, Literal['lb', 'ub', 'constant']] = {
    InternalColumn.LB: 'lb',
    InternalColumn.UB: 'ub',
    InternalColumn.CONSTANT: 'constant',
}


@dataclass(frozen=True)
class RevaluedModel:
    """The model *built* at other values of some parameters, which reads as a [`BuiltModel`][] does.

    Its tables are worked out when something first reads them, from what it
    holds alone, so they are the same whenever that is.
    """

    built: BuiltModel
    #: The tidy table of each of those.
    new: Mapping[str, pl.DataFrame]
    #: Those of each entry that reads one of them.
    numbers: Mapping[EntryKey, Numbers]
    objective_constant: float

    @cached_property
    def whole(self) -> BuiltModel:
        """This as a build gives it."""
        built, measured = self.built, self.built.measured.copy()
        in_build_order = [key for key in built.reads if key in self.numbers]
        numbers = {key: built.maps[key].placed(self.numbers[key]) for key in in_build_order}
        tables = at_new_numbers(built.tables, numbers, built.variables, built.constraints, measured)
        measured.nonzeros = tables.matrix.height
        return replace(built, attached=self.attached, tables=tables, measured=measured)

    @cached_property
    @in_memory()
    def attached(self) -> AttachedSources:
        """The data of *built* at these values."""
        attached = self.built.attached
        new = {
            name: at_other_values(attached.parameters[name].pipe(collected), table).lazy()
            for name, table in self.new.items()
        }
        change = Change(frozenset(new), frozenset(), frozenset())
        return replace(attached, parameters={**attached.parameters, **new}, change=change)

    @property
    def variables(self) -> dict[str, Placement]:
        """Those of *built*."""
        return self.built.variables

    @property
    def constraints(self) -> dict[str, Placement]:
        """Those of *built*."""
        return self.built.constraints

    @property
    def tables(self) -> SinkTables:
        """The sink tables at these numbers."""
        return self.whole.tables

    @property
    def measured(self) -> Measured:
        """What a build of this measures."""
        return self.whole.measured

    @cached_property
    def nonzeros(self) -> int:
        """How many coefficients the matrix has, counted without the tables."""
        count = self.built.tables.matrix.height
        for key, new in self.numbers.items():
            if key[0] == 'constraint' and InternalColumn.COEFFICIENT in new:
                run = _run(_span_of(self.built, key), self.built.tables.row_starts)
                count += np.count_nonzero(new[InternalColumn.COEFFICIENT]) - (run.stop - run.start)
        return int(count)


#: What a model is between two updates.
type StandingModel = BuiltModel | RevaluedModel


def base_of(model: StandingModel) -> BuiltModel:
    """The build that *model* is, or has other values than."""
    return model.built if isinstance(model, RevaluedModel) else model


def whole(model: StandingModel) -> BuiltModel:
    """*model* as a build gives it."""
    return model.whole if isinstance(model, RevaluedModel) else model


def _run(rows: slice, row_starts: Ints) -> slice:
    """Where *rows* have their coefficients in a ``matrix`` with these *row_starts*."""
    return slice(int(row_starts[rows.start]), int(row_starts[rows.stop]))


def new_numbers(loaded: StandingModel, now: StandingModel) -> list[NewNumbers | NewCoefficients] | None:
    """The numbers of *now* that may be other than the *loaded* ones, or ``None`` where more may be.

    An entry given no numbers between the two has the same vectors in both,
    and is left out without a look at them.
    """
    if not isinstance(now, RevaluedModel) or now.built is not base_of(loaded):
        return None
    built = now.built
    before: Mapping[EntryKey, Numbers] = loaded.numbers if isinstance(loaded, RevaluedModel) else {}
    new: list[NewNumbers | NewCoefficients] = []
    for key, columns in now.numbers.items():
        cells, at = built.maps[key].cells, _span_of(built, key)
        for column, numbers in columns.items():
            was = before.get(key, {}).get(column)
            if was is numbers or (key[0], column) == ('objective', InternalColumn.CONSTANT):
                continue
            if column != InternalColumn.COEFFICIENT:
                new.append(NewNumbers(_VECTORS[column], at, numbers))
                continue
            assert cells is not None, 'a map of coefficients has the cell of each'
            if key[0] == 'objective':
                new.append(NewNumbers('cost', cells[1], numbers))
            else:
                new.append(
                    NewCoefficients(at, cells, numbers, _numbers_of(built, key) != 0 if was is None else was != 0)
                )
    return new


def _numbers_of(built: BuiltModel, key: EntryKey) -> Floats:
    """The coefficients constraint *key* has in *built*, at each cell of its map."""
    numbers = built.maps[key].numbers_in(built.attached.parameters)
    assert numbers is not None, 'the numbers of a build are finite'
    return numbers[InternalColumn.COEFFICIENT]


@dataclass(frozen=True)
class PreparedUpdate:
    """What new values of some parameters do to a build, whatever those are."""

    #: The tidy table of each parameter, whose coordinates a new one has to list.
    tidied: Mapping[str, pl.DataFrame]
    #: The map of each entry that reads one of them.
    maps: Mapping[EntryKey, EntryMap]
    #: The build's values of every parameter these maps take.
    values: Mapping[str, Floats]

    @classmethod
    def of(cls, built: BuiltModel, tidied: Mapping[str, pl.DataFrame]) -> PreparedUpdate | None:
        """The update of the parameters *tidied* on *built*, or ``None`` where new values of one may change more than numbers, or an entry has no map of it yet."""
        names, attached = tidied.keys(), built.attached
        assert attached.plan is not None, 'the data of a build has been attached'
        read_whole = (attached.given, *(read for _, read in (*attached.plan.conditions, *attached.plan.assumptions)))
        if any(not names.isdisjoint(read) for read in read_whole):
            return None
        maps: dict[EntryKey, EntryMap] = {}
        for key, reads in built.reads.items():
            if not names.isdisjoint(reads.structure):
                return None
            changed, entry_map, span = names & reads.arithmetic, built.maps.get(key), _span_of(built, key)
            if not changed or span.start == span.stop:
                continue
            is_quadratic = key[0] == 'constraint' and span.stop > built.tables.linear_row_count
            if entry_map is None or is_quadratic or not changed <= {*entry_map.parameters}:
                return None
            maps[key] = entry_map
        read = {name for entry_map in maps.values() for name in entry_map.parameters}
        return cls(tidied, maps, {name: _values_of(attached.parameters[name].pipe(collected)) for name in read})

    def at(self, model: StandingModel, new: Mapping[str, pl.DataFrame], lap: Lap) -> RevaluedModel | None:
        """*model*, which is the build this is of or has other values than it, at the *new* values, each a table's last column, or ``None`` where a number is not finite."""
        if isinstance(model, BuiltModel):
            model = RevaluedModel(model, {}, {}, model.objective_constant)
        tables, numbers, constant = {**model.new, **new}, dict(model.numbers), model.objective_constant
        values = {name: _values_of(tables[name]) if name in tables else had for name, had in self.values.items()}
        for key, entry_map in self.maps.items():
            given = entry_map.numbers_at([values[name] for name in entry_map.parameters])
            if given is None:
                return None
            numbers[key] = given
            if key[0] == 'objective' and InternalColumn.CONSTANT in given:
                constant = float(given[InternalColumn.CONSTANT][0])
            lap('build', 'revalued', key[1] or key[0])
        return RevaluedModel(model.built, tables, numbers, constant)


def _span_of(built: BuiltModel, key: EntryKey) -> slice:
    """The columns or the rows of the entry *key*, the objective having one row of its own."""
    kind, name = key
    if kind == 'objective':
        return slice(0, 1)
    placement = (built.variables if kind == 'variable' else built.constraints)[name]
    return slice(placement.start, placement.start + placement.height)


def _values_of(table: pl.DataFrame) -> Floats:
    """The values of a parameter's *table*, as the maps take them."""
    return table.get_column(PublicColumn.VALUE).cast(pl.Float64).to_numpy()
