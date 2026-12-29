"""The standing build at other labels, each in the place of an old one: what an update makes of it when a time window moves on."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

from specsolve._attached import Relabelling, at_labels
from specsolve._collect import collected

if TYPE_CHECKING:
    from collections.abc import Mapping

    import polars as pl

    from specsolve._attached import Dimension
    from specsolve._engine.assembly import BuiltModel
    from specsolve._engine.conditions import Placement
    from specsolve._engine.terms import Factor


def relabelled(standing: BuiltModel, dimensions: Mapping[str, Dimension]) -> BuiltModel:
    """*standing* with each of the *dimensions* that has as many labels as it had, one in the place of another.

    Every index and every number stays. A dimension whose labels a comparison
    reads keeps its own
    ([`compared_dimensions`][specsolve._attached.compared_dimensions]),
    and *standing* itself comes back where no label differs.
    """
    attached = standing.attached
    program, plan, was = attached.program, attached.plan, attached.dimensions
    assert plan is not None, 'a standing build has its data attached'
    changes = {
        d: Relabelling(was[d].labels, now.labels)
        for d, now in dimensions.items()
        if now is not was[d] and now.size == was[d].size and (program.dimensions[d].alias or d) not in plan.compared
    }
    if not changes:
        return standing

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

    def factor(old: Factor) -> Factor:
        over = {d: changes[d] for d in old.dims if d in changes}
        return replace(old, values=at_labels(old.values, over)) if over else old

    return replace(
        standing,
        factored={
            key: {keys: share.with_each_factor(factor) for keys, share in shares.items()}
            for key, shares in standing.factored.items()
        },
        attached=replace(
            attached,
            dimensions={**was, **{d: dimensions[d] for d in changes}},
            parameters={name: parameter(name, old) for name, old in attached.parameters.items()},
            given={name: parameter(name, old) for name, old in attached.given.items()},
            tables={
                name: table(old, dict(program.dimension_tables[name].columns)) for name, old in attached.tables.items()
            },
        ),
        variables={name: placement(old) for name, old in standing.variables.items()},
        constraints={name: placement(old) for name, old in standing.constraints.items()},
    )
