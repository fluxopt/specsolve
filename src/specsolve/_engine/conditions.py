"""A ``where:`` condition as a query: which rows of a coordinate product survive.

The program's condition nodes in; a boolean expression out, with the table
the walk joined the condition's parameters onto. [`narrowed`][] is the product
an entry is built over, cut by its condition.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass
from typing import TYPE_CHECKING, assert_never

import polars as pl
from mathspec import program

from specsolve._collect import collected
from specsolve._engine.scope import join_on, missing_value
from specsolve._engine.shifts import translate_rows
from specsolve._engine.tables import Grouping, mapping, walk_join
from specsolve._messages import position_out_of_range_message, short_groups_message
from specsolve._names import InternalColumn, PublicColumn
from specsolve.errors import DataError

if TYPE_CHECKING:
    import datetime
    from collections.abc import Callable, Hashable

    from polars._typing import JoinStrategy

    from specsolve._engine.scope import Scope


#: Numbers every column a [`Carrier`][] attaches, across carriers, so no two attachments share one.
_ATTACHED = itertools.count()


class Carrier:
    """A table a walk joins onto, each attachment made at most once.

    An attachment is keyed by what its column holds and what it reads, and
    the carrier numbers the column: two reads share a column only where their
    keys are equal, so a key holds everything the attached table is computed
    from.
    """

    def __init__(self, table: pl.LazyFrame) -> None:
        self.table = table
        self._columns: dict[tuple[InternalColumn, Hashable], str] = {}

    def attach(self, holds: InternalColumn, attach: Callable[[pl.LazyFrame, str], pl.LazyFrame]) -> str:
        """Join *attach* onto the table under a column of *holds* no other attachment has, and return the column."""
        column = holds.of(next(_ATTACHED))
        self.table = attach(self.table, column)
        return column

    def once(self, holds: InternalColumn, read: Hashable, attach: Callable[[pl.LazyFrame, str], pl.LazyFrame]) -> str:
        """Join *attach* onto the table unless *holds* of *read* already is, and return the column it is read from."""
        key = (holds, read)
        if key not in self._columns:
            self._columns[key] = self.attach(holds, attach)
        return self._columns[key]


def _defined(col: pl.Expr, dtype: program.ParameterDtype) -> pl.Expr:
    """What a bare parameter name in a ``where`` asks of *col*, by its declared dtype.

    A ``bool`` is its own answer, a ``str`` is defined wherever it has a row,
    and a number has to be finite as well.
    """
    if dtype == 'bool':
        return col.is_not_null() & col.cast(pl.Boolean)
    if dtype == 'str':
        return col.is_not_null()
    return col.is_not_null() & col.is_finite()


def narrowed(scope: Scope, dims: tuple[str, ...], where: program.Mask | None) -> pl.LazyFrame:
    """The coordinate product over *dims* where *where* holds, with the positions a caller sorts by.

    A joining condition that reads only some of *dims*, and none outside them, is
    evaluated over their product and semi-joined; every other shape filters the
    full product, so an error names all of its dimensions. Both keep row order.
    """
    out = scope.product(dims)
    if where is None:
        return out
    on = tuple(d for d in dims if d in where.dims)
    if on and len(on) < len(dims) and set(where.dims) <= set(dims):
        keyed = scope.product(on)
        carrier, condition = query_condition(scope, keyed, where, on)
        if carrier is keyed:
            return out.filter(falsy_if_null(condition))
        surviving = carrier.filter(falsy_if_null(condition)).select(*on)
        return out.join(surviving, on=list(on), how='semi')
    carrier, condition = query_condition(scope, out, where, dims)
    return carrier.filter(falsy_if_null(condition))


def passing(scope: Scope, atom: program.ParameterDefined | program.ParameterComparison) -> pl.LazyFrame:
    """How many rows of *atom*'s parameter it holds at, as a table of one value; a missing row reads as false."""
    keys = tuple(atom.dims)
    if not keys:
        carrier, condition = query_condition(scope, scope.product(()), program.Mask(atom), keys)
    else:
        own = scope.attached.parameters[atom.name]
        carrier, condition = query_condition(scope, own, program.Mask(atom), keys, atom.name)
    return carrier.filter(falsy_if_null(condition)).select(pl.len())


def passes_without_a_row(scope: Scope, atom: program.ParameterDefined | program.ParameterComparison) -> bool:
    """Whether *atom* holds where its parameter has no row: the parameter's missing value passes it."""
    return not _false_without_a_row(program.Mask(atom), atom.name, scope)


def counted_over_nothing(atom: program.CountComparison) -> bool:
    """Whether *atom* holds where a dimension it counts along has no label: its count is zero."""
    return pl.select(_COLUMN_COMPARISONS[atom.op](pl.lit(0), pl.lit(atom.value))).item()


def counts_nothing(scope: Scope, atom: program.CountComparison) -> bool:
    """Whether a dimension *atom* counts along has no label, so it counts no combination."""
    return any(not scope.attached.dimensions[d].size for d in atom.over)


def query_condition(
    scope: Scope, table: pl.LazyFrame, mask: program.Mask, dims: tuple[str, ...], carried: str | None = None
) -> tuple[pl.LazyFrame, pl.Expr]:
    """The table with the condition's parameters joined, and the boolean expression.

    The parameter *carried* names is not joined: *table* already holds its
    value under [`PublicColumn.VALUE`][specsolve._names.PublicColumn.VALUE], one value per row.

    Walking joins the parameters, so the condition is built before the table is
    read. A name *mask* is certain of ([`_certain_names`][]) is inner- or
    semi-joined rather than left-joined. No join maintains order: the code
    that reads the table verifies it ([`indices.in_position_order`][]).
    """
    certain = frozenset(name for name in _certain_names(mask) if _false_without_a_row(mask, name, scope))
    carrier = Carrier(table)
    if carried is not None:
        carrier.once(InternalColumn.WHERE_PARAMETER, carried, lambda f, column: f.rename({PublicColumn.VALUE: column}))
    walker = _ConditionWalk(scope, carrier, dims, certain)
    condition = walker.walk(mask.root)
    return walker.carrier.table, condition


@dataclass(frozen=True)
class _ConditionWalk:
    """One call of [`query_condition`][]: the table its leaves join onto, and what every join reads.

    Each leaf joins what it compares onto *carrier* and returns the column
    to compare, so a table two leaves read is joined once. *certain* are
    the names the condition is false without, inner- or semi-joined.
    """

    scope: Scope
    carrier: Carrier
    dims: tuple[str, ...]
    certain: frozenset[str]

    def _join_parameter(self, parameter: str) -> str:
        """*parameter* read at the walk's dimensions, keyed by its name: the dimensions and the join are the walk's."""
        how: JoinStrategy = 'inner' if parameter in self.certain else 'left'
        return self.carrier.once(
            InternalColumn.WHERE_PARAMETER,
            parameter,
            lambda f, alias: self.scope.parameter_join(
                f, parameter, self.dims, alias, f"where-parameter '{parameter}'", how
            ),
        )

    def _refuse_outside_table(self, reading: str, dimension: str) -> None:
        """A condition reading a dimension outside *dims* — refused at load, asserted here."""
        assert dimension in self.dims, f'where-comparison on {reading} is outside the dimensions {list(self.dims)}'

    def _join_position(self, dimension: str) -> str:
        self._refuse_outside_table(f"dimension '{dimension}'", dimension)
        return self.carrier.once(
            InternalColumn.WHERE_POSITION,
            dimension,
            lambda f, alias: f.join(
                self.scope.attached.dimensions[dimension].table.select(
                    pl.col(InternalColumn.LABEL).alias(dimension), pl.col(InternalColumn.POSITION).alias(alias)
                ),
                on=dimension,
                how='left',
            ),
        )

    def _join_group_offset(self, p: program.DimensionPosition) -> str:
        """One column: the row's position minus its own group's target position, keyed by the partition and the target."""
        assert p.partition is not None, 'an ungrouped position counts along the whole dimension and asks for no table'
        grouping = Grouping.of(self.scope.attached, p.partition)
        for dim in grouping.keys:
            self._refuse_outside_table(f"dimension '{dim}'", dim)
        _refuse_short_groups(p, grouping)
        target = pl.lit(p.position) if p.position >= 0 else pl.col(InternalColumn.GROUP_SIZE) + p.position
        offset = pl.col(InternalColumn.GROUP_RANK) - target
        return self.carrier.once(
            InternalColumn.WHERE_GROUP_OFFSET,
            (p.partition, p.position),
            lambda f, alias: f.join(
                grouping.table.select(
                    pl.col(InternalColumn.LABEL).alias(p.name), *grouping.joined, offset.alias(alias)
                ),
                on=list(grouping.keys),
                how='left',
            ),
        )

    def _join_table(self, table: str, dims: tuple[str, ...], column: str | None) -> str:
        """*table* read at *dims*, the key of the view a read there uses: one column, or with ``None`` whether a row is there.

        A column is null where its mapping gives the row no label.
        """
        for dim in dims:
            self._refuse_outside_table(f"table '{table}' reading dimension '{dim}'", dim)
        shape = self.scope.program.dimension_table(table, dims)
        roles = shape.key
        assert tuple(shape.dim(role) for role in roles) == dims, f"table '{table}' is read at its key"
        value = pl.col(column) if column is not None else pl.lit(value=True)
        return self.carrier.once(
            InternalColumn.WHERE_TABLE,
            (table, dims, column),
            lambda f, alias: f.join(
                self.scope.attached.tables[table].select(
                    *(pl.col(role).alias(dim) for role, dim in zip(roles, dims, strict=True)), value.alias(alias)
                ),
                on=list(dims),
                how='left',
            ),
        )

    def _join_reduction(self, label: str, build: Callable[[str], pl.LazyFrame], on: tuple[str, ...]) -> str:
        """A table a leaf reduces its own product to, joined onto the walk's by *on*, once per leaf.

        Two leaves of one condition can reduce the same table to different answers.
        """
        for dimension in on:
            self._refuse_outside_table(f'where {label}', dimension)
        return self.carrier.attach(InternalColumn.WHERE_REDUCTION, lambda f, a: join_on(f, build(a), on, 'left'))

    def walk(self, p: program.Condition) -> pl.Expr:
        """*p* as a boolean column of the carrier's table, its leaves joined on as they are reached."""
        if isinstance(p, program.ParameterComparison):
            column = pl.col(self._join_parameter(p.name))
            if (fill := missing_value(self.scope.program, p.name)) is not None:
                column = column.fill_null(fill)
            return _compare(column, p.op, p.value)
        if isinstance(p, program.ExpressionComparison):
            left, right = (_values(self.scope, side) for side in (p.left, p.right))
            columns = tuple(
                self._join_reduction('value', lambda a, v=values: v.rename({InternalColumn.CONSTANT_TERM: a}), on)
                for values, on in (left, right)
            )
            return _COLUMN_COMPARISONS[p.op](pl.col(columns[0]), pl.col(columns[1]))
        if isinstance(p, program.CountComparison):
            if counts_nothing(self.scope, p):
                return _COLUMN_COMPARISONS[p.op](pl.lit(0), pl.lit(p.value))
            keys = self.scope.in_dimension_order(p.dims)
            alias = self._join_reduction('count', lambda a: _counted(self.scope, p, a), keys)
            return _COLUMN_COMPARISONS[p.op](pl.col(alias).fill_null(0), pl.lit(p.value))
        if isinstance(p, program.TranslatedCondition):
            on = self.scope.in_dimension_order(p.dims)
            alias = self._join_reduction(f'shift {p.along}', lambda a: _translated(self.scope, p, on, a), on)
            return falsy_if_null(pl.col(alias))
        if isinstance(p, program.JoinedCondition):
            on = self.scope.in_dimension_order(p.dims)
            alias = self._join_reduction(f'at {p.columns.name}', lambda a: _joined(self.scope, p, a), on)
            return falsy_if_null(pl.col(alias))
        if isinstance(p, program.DimensionComparison):
            self._refuse_outside_table(f"dimension '{p.name}'", p.name)
            return _compare(_dimension_column(p.name, p.value), p.op, p.value)
        if isinstance(p, program.DimensionPosition):
            if p.partition is not None:
                return falsy_if_null(_COLUMN_COMPARISONS[p.op](pl.col(self._join_group_offset(p)), pl.lit(0)))
            at = _resolved_position(p, self.scope.attached.dimensions[p.name].size)
            return _COLUMN_COMPARISONS[p.op](pl.col(self._join_position(p.name)), pl.lit(at))
        if isinstance(p, program.DimensionTableComparison):
            column = pl.col(self._join_table(p.name, p.dims, p.column))
            if isinstance(p.value, str):
                column = column.cast(pl.String)
            return _compare(column, p.op, p.value)
        if isinstance(p, program.DimensionTablePairComparison):
            left = pl.col(self._join_table(p.name, p.dims, p.column))
            right = pl.col(self._join_table(p.other, p.dims, p.other_column))
            return _COLUMN_COMPARISONS[p.op](left, right)
        if isinstance(p, program.DimensionTableDefined):
            return pl.col(self._join_table(p.name, p.dims, p.column)).is_not_null()
        if isinstance(p, program.ParameterDefined):
            dtype = self.scope.program.parameters[p.name].dtype
            defined = _defined(pl.col(self._join_parameter(p.name)), dtype)
            if dtype == 'bool' or p.name not in self.scope.attached.given:
                return defined
            given = self.carrier.once(
                InternalColumn.WHERE_GIVEN,
                p.name,
                lambda f, alias: join_on(
                    f, self.scope.attached.given[p.name].with_columns(pl.lit(value=True).alias(alias)), p.dims, 'left'
                ),
            )
            return falsy_if_null(pl.col(given)) & defined
        if isinstance(p, program.VariableDefined):
            on = list(self.scope.program.variables[p.name].dims)
            coordinates = self.scope.variables[p.name].table.select(*on)
            if p.name in self.certain:
                self.carrier.once(
                    InternalColumn.WHERE_DEFINED, p.name, lambda f, _: f.join(coordinates, on=on, how='semi')
                )
                return pl.lit(value=True)
            flag = self.carrier.once(
                InternalColumn.WHERE_DEFINED,
                p.name,
                lambda f, alias: f.join(
                    coordinates.unique().with_columns(pl.lit(value=True).alias(alias)), on=on, how='left'
                ),
            )
            return falsy_if_null(pl.col(flag))
        if isinstance(p, program.BooleanLiteral):
            return pl.lit(value=p.value)
        if isinstance(p, program.ConditionReference):
            return self.walk(p.body)
        if isinstance(p, program.And):
            return self.walk(p.left) & self.walk(p.right)
        if isinstance(p, program.Or):
            return self.walk(p.left) | self.walk(p.right)
        if isinstance(p, program.Not):
            return ~falsy_if_null(self.walk(p.operand))
        assert_never(p)


def _values(scope: Scope, side: program.Expression) -> tuple[pl.LazyFrame, tuple[str, ...]]:
    """One side of a comparison of expressions as ``(dims…, InternalColumn.CONSTANT_TERM)``, and the dimensions it is keyed by.

    Read by the query builder, so it cannot drift from the rows. Its terms
    are added so that a null spreads, which [`falsy_if_null`][] reads as false.
    """
    # in-function: the query builder imports this module
    from specsolve._engine.queries import QueryBuilder

    builder = QueryBuilder(scope)
    terms = builder.expression(side, 'a where comparing expressions')
    assert not (terms.linear or terms.quadratic), (
        'a where compares expressions the language keeps every variable out of'
    )
    dims = scope.spanned(terms.constant)
    added = builder.summed_onto(terms.constant, scope.product(dims), absent='spreads')
    return added.select(*dims, InternalColumn.CONSTANT_TERM), dims


def _counted(scope: Scope, p: program.CountComparison, alias: str) -> pl.LazyFrame:
    """How many combinations of labels along ``over`` the condition admits, per coordinate of the rest.

    A coordinate no row survives at is missing, which the walk reads as zero.
    """
    dims = scope.in_dimension_order(p.condition.dims)
    keys = [d for d in dims if d not in p.over]
    surviving = narrowed(scope, dims, p.condition)
    if not keys:
        return surviving.select(pl.len().alias(alias))
    return surviving.group_by(keys).agg(pl.len().alias(alias))


def _translated(scope: Scope, p: program.TranslatedCondition, dims: tuple[str, ...], alias: str) -> pl.LazyFrame:
    """Where the operand holds *offset* coordinates back along ``along``, true-only.

    The end the move vacates is a missing row, which reads as false.
    """
    assert p.along in dims, f"a shift along '{p.along}' is read at a table carrying it"
    admitted = narrowed(scope, dims, p.operand).select(*dims).with_columns(pl.lit(value=True).alias(alias))
    return translate_rows(scope, admitted, dims, [alias], p.along, p.offset)


def _joined(scope: Scope, p: program.JoinedCondition, alias: str) -> pl.LazyFrame:
    """Where the operand holds at the coarse coordinate the table maps each fine one to, true-only.

    A fine coordinate the table has no row for is a missing row, which reads as false.
    """
    dims = scope.in_dimension_order(p.operand.dims)
    admitted = narrowed(scope, dims, p.operand).select(*dims).with_columns(pl.lit(value=True).alias(alias))
    traded, _ = walk_join(admitted, mapping(scope.attached.tables, p.columns), p.columns, dims, [alias])
    return traded


def _certain_names(mask: program.Mask) -> frozenset[str]:
    """Parameter and variable names whose absence alone makes the whole condition false.

    Only the ``AND`` spine counts: under ``OR`` or ``NOT`` an absent value can still leave the condition true.
    """
    atoms = (program.ParameterComparison, program.ParameterDefined, program.VariableDefined)
    return frozenset(a.name for a in mask.conjuncts if isinstance(a, atoms))


def _refuse_short_groups(p: program.DimensionPosition, grouping: Grouping) -> None:
    """Refuse a position no coordinate of some group occupies, as [`_resolved_position`][] does ungrouped.

    A coordinate in no group is not in the grouping's table, so it is never counted short.
    """
    assert p.partition is not None
    needed = p.position + 1 if p.position >= 0 else -p.position
    sizes = grouping.table.select(*grouping.key, InternalColumn.GROUP_SIZE).unique().pipe(collected)
    named = (row[0] if len(grouping.key) == 1 else row[:-1] for row in sizes.iter_rows() if row[-1] < needed)
    if short := sorted(str(group) for group in named):
        raise DataError(short_groups_message(p.name, p.partition.name, p.op, p.position, short))


def _false_without_a_row(mask: program.Mask, name: str, scope: Scope) -> bool:
    """Whether the mask is false at a coordinate where *name* has no row, so a join may drop that coordinate.

    A name with no fill value reads null there. One with a value reads it, and
    the mask is still false where a conjunct on the name is false at that value,
    as ``installed > 0`` is under ``missing: 0``.
    """
    fill = missing_value(scope.program, name)
    if fill is None:
        return True
    return any(
        isinstance(atom, program.ParameterDefined)
        or (
            isinstance(atom, program.ParameterComparison)
            and not pl.select(_compare(pl.lit(fill), atom.op, atom.value)).item()
        )
        for atom in mask.conjuncts
        if getattr(atom, 'name', None) == name
    )


def falsy_if_null(condition: pl.Expr) -> pl.Expr:
    """*condition* with null read as false: a missing row excludes the coordinate."""
    return condition.fill_null(value=False)


def _resolved_position(p: program.DimensionPosition, cardinality: int) -> int:
    """*p*'s position from 0 in a dimension of *cardinality* labels, where *p* may count negative from the end.

    Out of range is an error: a boundary clause that seeds no row leaves the recurrence unanchored.
    """
    at = p.position + cardinality if p.position < 0 else p.position
    if not 0 <= at < cardinality:
        raise DataError(position_out_of_range_message(p.name, p.op, p.position, at, cardinality))
    return at


def _dimension_column(dimension: str, value: float | str | datetime.date) -> pl.Expr:
    """The column a where-comparison on *dimension* reads.

    A string label is compared as ``String``, not ``Enum``: the where-string
    rules read an unknown label as matching nothing.
    """
    column = pl.col(dimension)
    return column.cast(pl.String) if isinstance(value, str) else column


#: The comparison operators, evaluated column against column.
_COLUMN_COMPARISONS: dict[program.ComparisonOperator, Callable[[pl.Expr, pl.Expr], pl.Expr]] = {
    '==': lambda left, right: left == right,
    '!=': lambda left, right: left != right,
    '<': lambda left, right: left < right,
    '<=': lambda left, right: left <= right,
    '>': lambda left, right: left > right,
    '>=': lambda left, right: left >= right,
}


def _compare(column: pl.Expr, op: program.ComparisonOperator, value: float | str | datetime.date) -> pl.Expr:
    """One where-comparison against a literal."""
    return _COLUMN_COMPARISONS[op](column, pl.lit(value))
