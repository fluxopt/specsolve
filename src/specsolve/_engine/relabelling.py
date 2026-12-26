"""The standing build at other labels, each in the place of an old one: what an update makes of it when a time window moves on."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

import polars as pl

from specsolve._attached import Dimension
from specsolve._collect import collected, in_memory
from specsolve._names import InternalColumn

if TYPE_CHECKING:
    from collections.abc import Mapping

    from specsolve._engine.assembly import BuiltModel
    from specsolve._engine.conditions import Placement


@in_memory()
def relabelled(standing: BuiltModel, labels: Mapping[str, pl.Series]) -> BuiltModel:
    """*standing* with the *labels* of each dimension that has as many as it had, one in the place of another.

    Every index and every number stays. A dimension whose labels a comparison
    reads keeps its own
    ([`compared_dimensions`][specsolve._engine.attaching.compared_dimensions]),
    and *standing* itself comes back where no label differs.
    """
    attached = standing.attached
    program, checks, was = attached.program, attached.checks, attached.dimensions
    compared = frozenset[str]() if checks is None else checks.compared
    dimensions = {
        d: now
        for d, series in labels.items()
        if (program.dimensions[d].alias or d) not in compared
        and series.len() == was[d].size
        and not (now := Dimension.of(d, series)).has_labels_of(was[d])
    }
    if not dimensions:
        return standing
    changes = {d: (was[d].labels, now.labels) for d, now in dimensions.items()}

    def table(old: pl.LazyFrame, columns: Mapping[str, str]) -> pl.LazyFrame:
        """*old*, each of its *columns* over the dimension beside it, at the new labels."""
        over = {column: changes[d] for column, d in columns.items() if d in changes}
        return _at_labels(old.pipe(collected), over).lazy() if over else old

    def placement(old: Placement) -> Placement:
        present = old.present
        if present is not None:
            present = replace(present, table=table(present.table, {d: d for d in present.keys}))
        return replace(old, table=table(old.table, {d: d for d in old.dims}), present=present)

    return replace(
        standing,
        attached=replace(
            attached,
            dimensions={**was, **dimensions},
            parameters={
                name: table(old, {d: d for d in program.parameters[name].dims})
                for name, old in attached.parameters.items()
            },
            tables={
                name: table(old, dict(program.dimension_tables[name].columns)) for name, old in attached.tables.items()
            },
        ),
        variables={name: placement(old) for name, old in standing.variables.items()},
        constraints={name: placement(old) for name, old in standing.constraints.items()},
    )


def _at_labels(table: pl.DataFrame, changes: Mapping[str, tuple[pl.Series, pl.Series]]) -> pl.DataFrame:
    """*table* with each column in *changes*, all of whose values are among the first labels there, at the second, position by position."""
    return table.with_columns(
        _column_at_labels(table.get_column(column), *labels)
        for column, labels in changes.items()
        if column in table.columns
    )


def _column_at_labels(column: pl.Series, was: pl.Series, now: pl.Series) -> pl.Series:
    """*column* with each label of *was* as the one of *now* in its place.

    Labels all moved by one distance, as a time window's are, are added to:
    a join costs ten times that. A ``UInt64`` may not fit the ``Int64`` they
    are added in, so its labels are joined.
    """
    if was.dtype == pl.Enum:
        return now.gather(column.to_physical()).alias(column.name)
    if pl.UInt64 not in (was.dtype, now.dtype) and (was.dtype.is_integer() or was.dtype.is_temporal()):
        distance = now.to_physical().cast(pl.Int64) - was.to_physical().cast(pl.Int64)
        if distance.min() == distance.max():
            return (column.to_physical().cast(pl.Int64) + distance[0]).cast(now.dtype).alias(column.name)
    places = pl.DataFrame({InternalColumn.LABEL: was, column.name: now})
    found = (
        column.alias(InternalColumn.LABEL)
        .to_frame()
        .join(places, on=InternalColumn.LABEL, how='left', maintain_order='left')
    )
    return found.get_column(column.name)
