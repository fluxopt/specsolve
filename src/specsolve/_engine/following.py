"""An update of values alone: the landings of the build before followed, with no entry visited that reads none of them."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

import numpy as np
import polars as pl

from specsolve._names import InternalColumn, PublicColumn

if TYPE_CHECKING:
    from collections.abc import Mapping

    from specsolve._engine.assembly import BuiltModel
    from specsolve._sinks.tables import Ints


def readers(model: BuiltModel, names: frozenset[str]) -> tuple[tuple[tuple[str, str], tuple[str, ...]], ...] | None:
    """Each entry that reads *names*, and which; ``None`` where one is placed by them, or a check of the data reads them."""
    attached, checks = model.attached, model.attached.checks
    checked = {n for _, read in (*checks.conditions, *checks.assumptions) for n in read}
    if names & checked or names & attached.given.keys():
        return None
    found = []
    for key, (_, reads) in model.reads.items():
        if names & reads.placing:
            return None
        if mine := names & reads.arithmetic:
            found.append((key, tuple(sorted(mine))))
    return tuple(found)


def followed(
    model: BuiltModel, entries: tuple[tuple[tuple[str, str], tuple[str, ...]], ...], values: Mapping[str, pl.Series]
) -> tuple[BuiltModel, dict[str, Ints]] | None:
    """*model* at the new *values*, and the places in each vector they reach; ``None`` where an entry has no landing yet, or its pattern changes."""
    tables, attached = model.tables, model.attached
    parameters = dict(attached.parameters)
    for name, column in values.items():
        frame = parameters[name].collect(engine='in-memory')
        parameters[name] = frame.with_columns(column.cast(frame.schema[PublicColumn.VALUE])).lazy()
    numbers_of = {name: column.cast(pl.Float64).to_numpy() for name, column in values.items()}
    new: dict[str, np.ndarray] = {}
    reached: dict[str, list[np.ndarray]] = {}
    constant = tables.objective_constant

    def write(vector: str, table: pl.DataFrame, column: str, first: int, at: np.ndarray, numbers: np.ndarray) -> None:
        if vector not in new:
            new[vector], reached[vector] = table.get_column(column).to_numpy().copy(), []
        new[vector][first + at] = numbers
        reached[vector].append(first + at)

    for key, names in entries:
        landing = model.landings.get(key)
        if landing is None or landing.parameters != names:
            return None
        moved = np.concatenate([numbers_of[name] for name in names]) if len(names) > 1 else numbers_of[names[0]]
        kind, name = key
        if kind == 'variable':
            start = model.variables[name].start
            for side, one in zip((InternalColumn.LB, InternalColumn.UB), landing.bounds, strict=True):
                if one is not None:
                    write('lb' if side == InternalColumn.LB else 'ub', tables.cols, side, start, one.at, one.of(moved))
            continue
        if (c := landing.coefficients) is not None:
            numbers = c.of(moved)
            built = numbers[landing.built]
            if not built.all() or np.count_nonzero(numbers) != built.size or not np.isfinite(built).all():
                return None
            if kind == 'objective':
                write('cost', tables.obj, InternalColumn.COEFFICIENT, 0, c.at, built)
            else:
                first = int(tables.row_starts[model.constraints[name].start])
                write('coefficient', tables.matrix, InternalColumn.COEFFICIENT, first, c.at, built)
        if (c := landing.constants) is not None:
            numbers = c.of(moved)
            if not np.isfinite(numbers).all():
                return None
            if kind == 'objective':
                constant = float(numbers[0])
            else:
                write('constant', tables.rows, InternalColumn.CONSTANT, model.constraints[name].start, c.at, 0.0 - numbers)

    def put(table: pl.DataFrame, **columns: str) -> pl.DataFrame:
        there = [pl.Series(column, new[vector]) for vector, column in columns.items() if vector in new]
        return table.with_columns(there) if there else table

    tables = replace(
        tables,
        cols=put(tables.cols, lb=InternalColumn.LB, ub=InternalColumn.UB),
        obj=put(tables.obj, cost=InternalColumn.COEFFICIENT),
        rows=put(tables.rows, constant=InternalColumn.CONSTANT),
        matrix=put(tables.matrix, coefficient=InternalColumn.COEFFICIENT),
        objective_constant=constant,
    )
    built = replace(model, attached=replace(attached, parameters=parameters), tables=tables)
    return built, {vector: at[0] if len(at) == 1 else np.concatenate(at) for vector, at in reached.items()}
