"""The scope a query is built in: what each name stands for, and what a dimension means as a coordinate.

``variables`` and ``admitted`` are the build's own dicts, not copies: a
constraint queried after a variable is built sees its table, and a condition
an earlier entry read is not read again.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import polars as pl
from mathspec import program
from mathspec.program import MissingBy

from specsolve._names import InternalColumn, PublicColumn

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping, Sequence

    from polars._typing import JoinStrategy, MaintainOrderJoin

    from specsolve._attached import AttachedSources
    from specsolve._engine.conditions import Placement
    from specsolve._engine.terms import Term


def missing_value(program: program.Program, name: str) -> float | bool | None:
    """The value a missing row of *name* reads as; ``None`` under ``refused``, ``absent``, or for a non-parameter."""
    entry = program.parameters.get(name)
    if entry is None or isinstance(entry.missing, (str, MissingBy)):
        return None
    return entry.missing


def join_on(
    left: pl.LazyFrame,
    right: pl.LazyFrame,
    dims: Sequence[str],
    how: JoinStrategy,
    maintain_order: MaintainOrderJoin | None = None,
) -> pl.LazyFrame:
    """``left.join(right)`` keyed by *dims* — a cross join where there are none."""
    if dims:
        return left.join(right, on=list(dims), how=how, maintain_order=maintain_order)
    return left.join(right, how='cross', maintain_order=maintain_order)


@dataclass(frozen=True)
class Scope:
    """What a name resolves to: the program for its entry, the data and the variable tables for its rows."""

    program: program.Program
    attached: AttachedSources
    variables: Mapping[str, Placement]
    admitted: dict[tuple[program.Mask, tuple[str, ...]], pl.DataFrame] = field(
        default_factory=dict, compare=False, repr=False
    )
    """Kept by [`admitted`][specsolve._engine.conditions.admitted]."""

    def absent(self, parameter: str) -> bool:
        """Whether a missing row of *parameter* may read ``absent`` and the data is short of a row, so a read of it carries a presence.

        Under ``missing: {by: ...}`` attaching has written every row a value
        stands in for, so a row still missing is one that reads ``absent``.
        """
        entry = self.program.parameters[parameter]
        if entry.missing != 'absent' and not (
            isinstance(entry.missing, MissingBy) and 'absent' in entry.missing.readings
        ):
            return False
        return not self.attached.is_dense(parameter)

    def most_rows(self, dims: tuple[str, ...], *expressions: program.Expression) -> int:
        """The most rows a table of an entry over *dims* can have: its coordinates with no ``where``, or the rows of a variable, a parameter or a dual that *expressions* read."""
        rows = [self.attached.product_size(dims)]
        rows += [self.variables[name].height for name in program.variables_of(*expressions)]
        rows += [self.attached.parameter_rows[name] for name in program.parameters_of(*expressions)]
        rows += [self.attached.product_size(n.dims) for n in program.walk(*expressions) if isinstance(n, program.Dual)]
        return max(rows)

    def product(self, dims: tuple[str, ...]) -> pl.LazyFrame:
        """The labels and positions of *dims*, crossed in row-major order; the empty product is one [`InternalColumn.UNIT`][] row.

        Each cross join keeps its sides' order: left to itself, the streaming
        engine picks the side it buffers by size, and the order with it.
        """
        out: pl.LazyFrame | None = None
        for d in dims:
            table = self.attached.dimensions[d].table.select(
                pl.col(InternalColumn.LABEL).alias(d),
                pl.col(InternalColumn.POSITION).alias(InternalColumn.POSITION.of(d)),
            )
            out = table if out is None else out.join(table, how='cross', maintain_order='left_right')
        if out is None:
            return pl.LazyFrame({InternalColumn.UNIT: [0]})
        return out

    def parameter_join(
        self,
        table: pl.LazyFrame,
        parameter: str,
        table_dims: tuple[str, ...],
        alias: str,
        subject: str,
        how: JoinStrategy = 'left',
        maintain_order: MaintainOrderJoin | None = None,
    ) -> pl.LazyFrame:
        """Join *parameter* onto *table*, its value renamed to *alias*; one over a dimension *table* lacks is refused.

        A scalar parameter with no row still left-joins as a null, which a
        cross join with its empty table would not.
        """
        entry = self.program.parameters[parameter]
        assert not set(entry.dims) - set(table_dims), f'{subject} has dimensions outside {list(table_dims)}'
        values = self.attached.parameters[parameter].rename({PublicColumn.VALUE: alias})
        if not entry.dims and how == 'left':
            null = pl.LazyFrame({alias: [None]}, schema={alias: values.collect_schema()[alias]})
            values = pl.concat([values, null]).head(1)
        return join_on(table, values, entry.dims, how, maintain_order)

    def position_of(self, dim: str) -> pl.Expr:
        """The *dim* column as that dimension's positions."""
        return self.attached.dimensions[dim].position(pl.col(dim))

    def widen(
        self, table: pl.LazyFrame, have: Sequence[str], want: Sequence[str], carried: Sequence[str] = ()
    ) -> pl.LazyFrame:
        """``(want…, carried…)``: *table*, over *have*, repeated at every label of each dimension of *want* it lacks.

        A presence is silent about a dimension it omits, so widened it says the same thing.
        """
        for d in want:
            if d not in have:
                table = table.join(
                    self.attached.dimensions[d].table.select(pl.col(InternalColumn.LABEL).alias(d)), how='cross'
                )
        return table.select(*want, *carried)

    def spanned(self, terms: Sequence[Term]) -> tuple[str, ...]:
        """The dimensions *terms* carry between them, in the order the file declares them."""
        return self.in_dimension_order(d for p in terms for d in p.dims)

    def in_dimension_order(self, dims: Iterable[str]) -> tuple[str, ...]:
        """*dims* in the order the file declares them, each once, so two tables over them join on one key."""
        wanted = set(dims)
        return tuple(d for d in self.program.dimensions if d in wanted)
