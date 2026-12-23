"""A build at other labels in the places of its own: what a time window that moved on makes of the one before."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

from specsolve._attached import Dimension, at_labels
from specsolve._collect import collected

if TYPE_CHECKING:
    from collections.abc import Mapping

    import polars as pl

    from specsolve._engine.assembly import BuiltModel
    from specsolve._engine.conditions import Placement
    from specsolve._engine.terms import Presence


def relabelled_build(build: BuiltModel, labels: Mapping[str, pl.Series]) -> BuiltModel:
    """*build* at *labels*, as many of each dimension as it has, each in the place of its own; *build* itself where they are the same.

    Every index and every number stays, so only a dimension whose labels no
    comparison reads may have other ones here
    ([`compared_dimensions`][specsolve._engine.attaching.compared_dimensions]).
    """
    attached = build.attached
    was = attached.dimensions
    dimensions = {d: Dimension.of(d, series) for d, series in labels.items()}
    dimensions = {d: was[d] if now.holds_the_labels_of(was[d]) else now for d, now in dimensions.items()}
    changes = {d: (was[d].labels, now.labels) for d, now in dimensions.items() if now is not was[d]}
    if not changes:
        return build

    def moved(table: pl.LazyFrame, columns: Mapping[str, str]) -> pl.LazyFrame:
        """*table*, each of its *columns* over the dimension beside it, at the new labels."""
        over = {column: changes[d] for column, d in columns.items() if d in changes}
        return at_labels(table.pipe(collected), over).lazy() if over else table

    def present(presence: Presence) -> Presence:
        return replace(
            presence,
            table=moved(presence.table, {d: d for d in presence.keys}),
            unclaimed=tuple(present(region) for region in presence.unclaimed),
        )

    def placed(placement: Placement) -> Placement:
        return replace(
            placement,
            table=moved(placement.table, {d: d for d in placement.dims}),
            present=None if placement.present is None else present(placement.present),
        )

    over = {name: {d: d for d in p.dims} for name, p in attached.program.parameters.items()}
    tables = attached.program.dimension_tables
    return replace(
        build,
        attached=replace(
            attached,
            dimensions=dimensions,
            parameters={name: moved(table, over[name]) for name, table in attached.parameters.items()},
            given={name: moved(table, over[name]) for name, table in attached.given.items()},
            tables={name: moved(table, dict(tables[name].columns)) for name, table in attached.tables.items()},
        ),
        variables={name: placed(p) for name, p in build.variables.items()},
        constraints={name: placed(p) for name, p in build.constraints.items()},
    )
