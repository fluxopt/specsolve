"""The scope a query is built in: what each name stands for, and what a dimension means as a coordinate.

``variables`` is the build's own dict, not a copy: a constraint queried after
a variable is built has to see its table. ``admitted`` fills the same way, so
a condition an earlier entry read is not read again.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import polars as pl

from specsolve._attached import row_major
from specsolve._engine import positional
from specsolve._names import LABEL, POSITION, VALUE

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Mapping, Sequence

    from mathspec import program
    from polars._typing import JoinStrategy, MaintainOrderJoin

    from specsolve._attached import AttachedSources
    from specsolve._engine.indices import Indexed
    from specsolve._engine.terms import Term


def missing_value(program: program.Program, name: str) -> float | bool | None:
    """The value a missing row of the parameter *name* reads as, or ``None`` under ``refused`` or ``absent``.

    ``None`` too for a name that is no parameter, such as a variable a mask tests.
    """
    entry = program.parameters.get(name)
    if entry is None or isinstance(entry.missing, str):
        return None
    return entry.missing


def reads_as_zero(missing: program.ParameterMissing | None) -> bool:
    """Whether a missing row reads as zero, so a table short of rows is left sparse rather than filled.

    Every term and bound reads a sparse zero row as no contribution, so only a
    comparison has to see the zero, which [`missing_value`][] gives it.
    """
    return not isinstance(missing, str) and missing is not None and missing == 0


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


#: Carries the single row of the empty coordinate product, since polars cannot
#: hold a table with one row and no columns.
UNIT = '__unit__'


def position_column(dim: str) -> str:
    """The column carrying *dim*'s position in its declared order."""
    return f'__position {dim}__'


@dataclass(frozen=True)
class Scope:
    """What a name resolves to here: the program for its entry, the data and the variable tables for its rows."""

    program: program.Program
    attached: AttachedSources
    variables: Mapping[str, Indexed]
    admitted: dict[tuple[program.Mask, tuple[str, ...]], pl.DataFrame] = field(
        default_factory=dict, compare=False, repr=False
    )
    """The coordinates each condition admits over each tuple of dimensions, kept by [`indices.admitted`][specsolve._engine.indices.admitted]."""
    positional_cache: dict[tuple[str, str], positional.PositionMap] = field(
        default_factory=dict, compare=False, repr=False
    )
    """Each map read by position, by what it holds and its name, kept by [`positional`][specsolve._engine.positional]."""

    def absent(self, parameter: str) -> bool:
        """Whether *parameter* declares ``missing: absent`` and the data is short of a row, so a read of it carries a presence."""
        entry = self.program.parameters[parameter]
        if entry.missing != 'absent':
            return False
        return not self.attached.covers(parameter, entry.dims)

    def product(self, dims: tuple[str, ...]) -> pl.LazyFrame:
        """Cross join of the dimension tables: labels and positions, nothing else.

        Each cross join keeps its left side's order, then its right's, so the
        product arrives row-major, which is index order, on either engine; the
        streaming engine otherwise picks which side it buffers from the
        tables' sizes, and the order with it. [`indices.table`][] verifies it.
        The empty product is one real row carrying only [`UNIT`][], so a
        ``where`` on a scalar entry has a row to filter.
        """
        out: pl.LazyFrame | None = None
        for d in dims:
            table = self.attached.dimensions[d].table.select(
                pl.col(LABEL).alias(d), pl.col(POSITION).alias(position_column(d))
            )
            out = table if out is None else out.join(table, how='cross', maintain_order='left_right')
        if out is None:
            return pl.LazyFrame({UNIT: [0]})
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
        """Join *parameter* onto *table*, its value column renamed to *alias*.

        A parameter over a dimension *table* lacks would be reduced over it, so
        that is refused, naming *subject*. A left join of a parameter over no
        dimensions keeps every row of *table*, reading null where the parameter
        has no row, which a cross join with its empty table would not. A
        parameter with a row at every coordinate, and enough of them to be
        [read by position][specsolve._engine.positional.reads_by_position], is read at
        each row's [`position`][Scope.position] instead, which is what a left
        or an inner join of it finds.
        """
        entry = self.program.parameters[parameter]
        assert not set(entry.dims) - set(table_dims), f'{subject} has dimensions outside {list(table_dims)}'
        reads = how in ('left', 'inner') and positional.reads_by_position(self, parameter)
        position = self.position(entry.dims) if reads else None
        if position is not None:
            return table.with_columns(positional.parameter_column(self, parameter).at(position).alias(alias))
        values = self.attached.parameters[parameter].rename({VALUE: alias})
        if not entry.dims and how == 'left':
            null = pl.LazyFrame({alias: [None]}, schema={alias: values.collect_schema()[alias]})
            values = pl.concat([values, null]).head(1)
        return join_on(table, values, entry.dims, how, maintain_order)

    def position(self, dims: tuple[str, ...]) -> pl.Expr | None:
        """A table row's [`row_major`][Scope.row_major] position over *dims*, read off its dimension columns alone.

        ``None`` where a dimension's labels are neither an ``Enum`` nor a run of
        consecutive integers: their positions are then a lookup per row, which
        is the join this is offered in place of.
        """
        if not all(self.attached.dimensions[d].positioned for d in dims):
            return None
        return self.row_major(dims, self.position_of)

    def row_major(self, dims: tuple[str, ...], positions: Callable[[str], pl.Expr]) -> pl.Expr:
        """A coordinate's row-major position in the declared product of *dims*, contiguous over the full product.

        A solver index, a bound's position and a set's position all read this one rule, so two
        builds of one model agree on every index. *positions* reads a dimension's
        position off the table in hand.
        """
        return row_major((self.attached.dimensions[d].size for d in dims), (positions(d) for d in dims))

    def position_of(self, dim: str) -> pl.Expr:
        """A *dim* value column as that dimension's position.

        Attaching encodes an ``Enum`` in label order, so its physical code is the
        position, and a run of consecutive integers is its own position less its first.
        """
        return self.attached.dimensions[dim].position(pl.col(dim))

    def widen(self, presence: pl.LazyFrame, have: tuple[str, ...], want: tuple[str, ...]) -> pl.LazyFrame:
        """*presence* over every dimension in *want*, saying the same thing.

        A presence table is silent about the dimensions it omits, which reads as
        present at all of them.
        """
        return self.spread(presence, [d for d in want if d not in have]).select(*want)

    def spread(self, table: pl.LazyFrame, dims: Iterable[str]) -> pl.LazyFrame:
        """*table* repeated at every label of each of *dims*, which it does not carry."""
        for d in dims:
            table = table.join(self.attached.dimensions[d].table.select(pl.col(LABEL).alias(d)), how='cross')
        return table

    def spanned(self, terms: Sequence[Term]) -> tuple[str, ...]:
        """The dimensions *terms* carry between them, in the order the file declares them."""
        return self.in_dimension_order(d for p in terms for d in p.dims)

    def in_dimension_order(self, dims: Iterable[str]) -> tuple[str, ...]:
        """*dims* in the order the file declares them, duplicates dropped.

        Two tables keyed by the same dimensions in two orders would join on a key
        written twice.
        """
        wanted = set(dims)
        return tuple(d for d in self.program.dimensions if d in wanted)
