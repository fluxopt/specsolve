"""The standing build at other labels, each in the place of an old one: what an update makes of it when a time window moves on."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

from specsolve._attached import Dimension, Relabelling, at_labels
from specsolve._collect import collected, in_memory

if TYPE_CHECKING:
    from collections.abc import Mapping

    import polars as pl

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
    changes = {d: Relabelling(was[d].labels, now.labels) for d, now in dimensions.items()}

    def table(old: pl.LazyFrame, columns: Mapping[str, str]) -> pl.LazyFrame:
        """*old*, each of its *columns* over the dimension beside it, at the new labels."""
        over = {column: changes[d] for column, d in columns.items() if d in changes}
        return at_labels(old.pipe(collected), over).lazy() if over else old

    def parameter(name: str, old: pl.LazyFrame) -> pl.LazyFrame:
        return table(old, {d: d for d in program.parameters[name].dims})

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
            parameters={name: parameter(name, old) for name, old in attached.parameters.items()},
            given={name: parameter(name, old) for name, old in attached.given.items()},
            tables={
                name: table(old, dict(program.dimension_tables[name].columns)) for name, old in attached.tables.items()
            },
        ),
        variables={name: placement(old) for name, old in standing.variables.items()},
        constraints={name: placement(old) for name, old in standing.constraints.items()},
    )
