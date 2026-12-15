"""A ``where:`` condition as a query, and the contiguous solver indices of the coordinates it admits.

Two builds of one model must agree on every solver index
(docs/development/architecture.md, "The relational lane"). A missing row
reads as false everywhere a condition reads it.
"""

from __future__ import annotations

import itertools
import operator
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, cast

import polars as pl
from mathspec import program

from specsolve._collect import collected, collected_all, in_memory
from specsolve._engine.scope import join_on, missing_value
from specsolve._engine.tables import Grouping, mapping, table_join
from specsolve._engine.terms import Presence, where_present
from specsolve._messages import position_out_of_range_message, short_groups_message
from specsolve._names import InternalColumn, PublicColumn
from specsolve.errors import DataError

if TYPE_CHECKING:
    from collections.abc import Callable, Hashable, Iterable, Sequence

    from polars._typing import JoinStrategy

    from specsolve._attached import AttachedSources
    from specsolve._engine.scope import Scope


def narrowed(scope: Scope, dims: tuple[str, ...], where: program.Mask | None) -> pl.LazyFrame:
    """The coordinate product over *dims* where *where* holds, with the positions a caller sorts by.

    A joining condition over some of *dims* is evaluated over their product
    and semi-joined; any other filters the full product.
    """
    out = scope.product(dims)
    if where is None:
        return out
    on = tuple(d for d in dims if d in where.dims)
    if on and len(on) < len(dims) and set(where.dims) <= set(dims):
        keyed = scope.product(on)
        joined, condition = query_condition(scope, keyed, where, on)
        if joined is keyed:
            return out.filter(condition.fill_null(value=False))
        surviving = joined.filter(condition.fill_null(value=False)).select(*on)
        return out.join(surviving, on=list(on), how='semi')
    joined, condition = query_condition(scope, out, where, dims)
    return joined.filter(condition.fill_null(value=False))


def settle(conditions: Iterable[program.Mask], scope: Scope) -> dict[program.Expression, bool]:
    """Each atom of *conditions* the data settles: ``True`` where it holds everywhere, ``False`` where nowhere.

    Each atom is read once over its parameter's own table, all in one batch
    in memory: a model gates hundreds of entries on a few flags, and a read
    per entry over its product was most of the cost of the entries that build
    nothing. A missing row reads its missing value, which passes or fails at
    every such coordinate at once.
    """
    attached = scope.attached
    out: dict[program.Expression, bool] = {}
    queried: dict[program.Expression, pl.LazyFrame] = {}
    for atom in {atom for condition in conditions for atom in condition.atoms}:
        match atom:
            case program.Comparison(left=program.Count() as count, op=op, right=program.Constant(value=value)):
                if counts_nothing(scope, count):
                    out[atom] = _COMPARED[op](0, value)
            case _ if (read := _parameter_read(atom)) is not None:
                if attached.parameter_rows[read.name]:
                    queried[atom] = _passing(scope, atom, read)
                else:
                    out[atom] = not _false_without_a_row(program.Mask(atom), read.name, scope)
    with in_memory():
        counts = collected_all(queried.values())
    for atom, passed in zip(queried, counts, strict=True):
        if (holds := _settled(scope, atom, passed.item())) is not None:
            out[atom] = holds
    return out


def _parameter_read(atom: program.Expression) -> program.ParameterReference | None:
    """The parameter *atom* tests by name: alone, as a bool; defined; or against a literal. ``None`` for any other atom.

    These are the atoms one read of the parameter's own table settles, and the
    names a join may drop a coordinate for.
    """
    match atom:
        case program.ParameterReference() as read:
            return read
        case program.Defined(operand=program.ParameterReference() as read):
            return read
        case program.Comparison(left=program.ParameterReference() as read, right=program.Constant()):
            return read
    return None


def _passing(scope: Scope, atom: program.Expression, read: program.ParameterReference) -> pl.LazyFrame:
    """How many rows of *atom*'s parameter it holds at, read over the parameter's own table as one value."""
    own = scope.attached.parameters[read.name]
    joined, holds = query_condition(scope, own, program.Mask(atom), read.dims, read.name)
    return joined.filter(holds.fill_null(value=False)).select(pl.len())


def counts_nothing(scope: Scope, count: program.Count) -> bool:
    """Whether a dimension *count* counts along has no label, so it counts no combination."""
    return any(not scope.attached.dimensions[d].size for d in count.over)


def _settled(scope: Scope, atom: program.Expression, passed: int) -> bool | None:
    """Whether *atom* holds everywhere or nowhere, from the *passed* rows; ``None`` where the data leaves it open.

    A coordinate without a row reads the missing value, which passes or fails
    at every such coordinate at once.
    """
    read = _parameter_read(atom)
    assert read is not None, 'only a test of a parameter by name is settled from its own table'
    everywhere = scope.attached.product_size(read.dims)
    count = passed
    if not _false_without_a_row(program.Mask(atom), read.name, scope):
        count += everywhere - scope.attached.parameter_rows[read.name]
    if not count:
        return False
    return True if count == everywhere else None


def query_condition(
    scope: Scope, table: pl.LazyFrame, mask: program.Mask, dims: tuple[str, ...], carried: str | None = None
) -> tuple[pl.LazyFrame, pl.Expr]:
    """*table* with the condition's leaves joined on, and the condition as a boolean expression.

    *table* already holds parameter *carried* under [`PublicColumn.VALUE`][specsolve._names.PublicColumn.VALUE]. A name on the ``AND``
    spine whose absence alone makes the mask false is inner- or semi-joined.
    No join maintains order: its reader verifies it ([`in_position_order`][]).
    """
    names = {name for a in mask.conjuncts if (name := _name_tested(a)) is not None}
    certain = frozenset(name for name in names if _false_without_a_row(mask, name, scope))
    query = _ConditionQuery(scope, table, dims, certain)
    if carried is not None:
        query.once(InternalColumn.WHERE_PARAMETER, carried, lambda f, column: f.rename({PublicColumn.VALUE: column}))
    condition = query.condition(mask.root)
    return query.table, condition


#: Numbers every column a [`_ConditionQuery`][] joins on, across queries, so no two joins share one.
_ATTACHED = itertools.count()


@dataclass
class _ConditionQuery:
    """One call of [`query_condition`][]: each leaf joins what it compares onto *table* once, under a numbered column.

    A join is keyed by what its column holds and what it reads, so two leaves
    share a column only where their keys are equal: a key holds everything
    the joined table is computed from. *certain* are the names the condition
    is false without.
    """

    scope: Scope
    table: pl.LazyFrame
    dims: tuple[str, ...]
    certain: frozenset[str]
    columns: dict[tuple[InternalColumn, Hashable], str] = field(default_factory=dict)

    def attach(self, holds: InternalColumn, attach: Callable[[pl.LazyFrame, str], pl.LazyFrame]) -> str:
        """Join *attach* onto the table under a column of *holds* no other join has, and return the column."""
        column = holds.of(next(_ATTACHED))
        self.table = attach(self.table, column)
        return column

    def once(self, holds: InternalColumn, read: Hashable, attach: Callable[[pl.LazyFrame, str], pl.LazyFrame]) -> str:
        """Join *attach* onto the table unless *holds* of *read* already is, and return the column it is read from."""
        key = (holds, read)
        if key not in self.columns:
            self.columns[key] = self.attach(holds, attach)
        return self.columns[key]

    def _join_parameter(self, parameter: str) -> str:
        how: JoinStrategy = 'inner' if parameter in self.certain else 'left'
        subject = f"where-parameter '{parameter}'"
        return self.once(
            InternalColumn.WHERE_PARAMETER,
            parameter,
            lambda f, alias: self.scope.parameter_join(f, parameter, self.dims, alias, subject, how),
        )

    def _join_table(self, table: str, dims: tuple[str, ...], column: str | None) -> str:
        """*table* read at *dims*, the key of the view a read there uses: its *column*, or under ``None`` whether it has a row.

        A column is null where its mapping gives the row no label.
        """
        assert set(dims) <= set(self.dims), f"table '{table}' is read outside the dimensions {list(self.dims)}"
        shape = self.scope.program.dimension_table(table, dims)
        roles = shape.key
        assert tuple(shape.dim(role) for role in roles) == dims, f"table '{table}' is read at its key"
        value = pl.col(column) if column is not None else pl.lit(value=True)
        return self.once(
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
        """The table a leaf reduces its own product to, joined on by *on*, once per leaf: two can reduce one table differently."""
        assert set(on) <= set(self.dims), f'where {label} is read outside the dimensions {list(self.dims)}'
        return self.attach(InternalColumn.WHERE_REDUCTION, lambda f, a: join_on(f, build(a), on, 'left'))

    def _joined_as_false_where_absent(
        self, label: str, build: Callable[[str], pl.LazyFrame], on: tuple[str, ...]
    ) -> pl.Expr:
        """A true-only reduction joined on by *on*: a coordinate it has no row for reads as false."""
        return pl.col(self._join_reduction(label, build, on)).fill_null(value=False)

    def condition(self, p: program.Expression) -> pl.Expr:
        """*p* as a boolean column of the query's table, its leaves joined on as they are reached."""
        scope = self.scope
        match p:
            case program.Comparison(left=program.ParameterReference(name=name), op=op, right=program.Constant(value=v)):
                return _COMPARED[op](self._parameter_value(name), pl.lit(v))
            case program.Comparison(left=program.Count() as count, op=op, right=program.Constant(value=v)):
                return self._compare_count(count, op, v)
            case program.Comparison(left=program.Position() as position, op=op, right=program.Constant(value=v)):
                return self._compare_position(position, op, int(cast('float', v)))
            case program.Comparison(
                left=program.Label(column=None, dimension=name), op=op, right=program.Constant(value=v)
            ):
                assert name in self.dims, f"dimension '{name}' is read outside the dimensions {list(self.dims)}"
                return _COMPARED[op](_as_compared(pl.col(name), v), pl.lit(v))
            case program.Comparison(
                left=program.Label(column=program.Column() as column) as label, op=op, right=program.Constant(value=v)
            ):
                read = pl.col(self._join_table(column.table, label.dims, column.name))
                return _COMPARED[op](_as_compared(read, v), pl.lit(v))
            case program.Comparison(
                left=program.Label(column=program.Column() as column) as label,
                op=op,
                right=program.Label(column=program.Column() as other_column) as other,
            ):
                left = pl.col(self._join_table(column.table, label.dims, column.name))
                return _COMPARED[op](left, pl.col(self._join_table(other_column.table, other.dims, other_column.name)))
            case program.Comparison():
                return self._compare_expressions(p)
            case program.Translate(operand=operand, along=along, offset=int() as offset, dims=dims):
                on = scope.in_dimension_order(dims)
                return self._joined_as_false_where_absent(
                    f'shift {along}', lambda a: _translated(scope, program.Mask(operand), along, offset, on, a), on
                )
            case program.Join(operand=operand, columns=columns, dims=dims):
                on = scope.in_dimension_order(dims)
                return self._joined_as_false_where_absent(
                    f'at {columns.name}', lambda a: _joined(scope, program.Mask(operand), columns, a), on
                )
            case program.Defined(operand=program.Label(column=program.Column() as column) as label):
                read = self._join_table(column.table, label.dims, None if label.tests_tuples else column.name)
                return pl.col(read).is_not_null()
            case (
                program.ParameterReference(name=name, dims=dims)
                | program.Defined(operand=program.ParameterReference(name=name, dims=dims))
            ):
                return self._parameter_defined(name, dims)
            case program.Defined(operand=program.VariableReference(name=name)):
                return self._variable_defined(name)
            case program.Constant(value=bool() as value):
                return pl.lit(value=value)
            case program.ExpressionReference(body=body):
                return self.condition(body)
            case program.And(left=left, right=right):
                return self.condition(left) & self.condition(right)
            case program.Or(left=left, right=right):
                return self.condition(left) | self.condition(right)
            case program.Not(operand=operand):
                return ~self.condition(operand).fill_null(value=False)
        msg = f'{p!r} is no condition a where can hold'
        raise AssertionError(msg)

    def _parameter_value(self, name: str) -> pl.Expr:
        """The parameter's value joined on, its missing value filled in where it declares one."""
        column = pl.col(self._join_parameter(name))
        fill = missing_value(self.scope.program, name)
        return column if fill is None else column.fill_null(fill)

    def _compare_expressions(self, p: program.Comparison) -> pl.Expr:
        """Two expressions compared, each side added up per coordinate and joined on as a reduction ([`_values`][])."""
        columns = [
            self._join_reduction('value', lambda a, v=values: v.rename({InternalColumn.CONSTANT_TERM: a}), on)
            for values, on in (_values(self.scope, side) for side in (p.left, p.right))
        ]
        return _COMPARED[p.op](*map(pl.col, columns))

    def _compare_count(self, count: program.Count, op: program.ComparisonOperator, value: object) -> pl.Expr:
        """A count compared; a coordinate no row survives at counts zero, and so does a dimension with no label."""
        if counts_nothing(self.scope, count):
            return _COMPARED[op](pl.lit(0), pl.lit(value))
        on = self.scope.in_dimension_order(count.dims)
        alias = self._join_reduction('count', lambda a: _counted(self.scope, count, a), on)
        return _COMPARED[op](pl.col(alias).fill_null(0), pl.lit(value))

    def _parameter_defined(self, name: str, dims: tuple[str, ...]) -> pl.Expr:
        """A bare parameter name: defined by its dtype ([`_defined`][]), and given, where the sources say which rows were."""
        dtype = self.scope.program.parameters[name].dtype
        defined = _defined(pl.col(self._join_parameter(name)), dtype)
        if dtype == 'bool' or name not in self.scope.attached.given:
            return defined
        given = self.scope.attached.given[name]
        flag = self.once(
            InternalColumn.WHERE_GIVEN,
            name,
            lambda f, alias: join_on(f, given.with_columns(pl.lit(value=True).alias(alias)), dims, 'left'),
        )
        return pl.col(flag).fill_null(value=False) & defined

    def _variable_defined(self, name: str) -> pl.Expr:
        """Whether the variable is built at the coordinate; semi-joined where the condition is false without it."""
        on = list(self.scope.program.variables[name].dims)
        coordinates = self.scope.variables[name].table.select(*on)
        if name in self.certain:
            self.once(InternalColumn.WHERE_DEFINED, name, lambda f, _: f.join(coordinates, on=on, how='semi'))
            return pl.lit(value=True)
        flag = self.once(
            InternalColumn.WHERE_DEFINED,
            name,
            lambda f, alias: f.join(
                coordinates.unique().with_columns(pl.lit(value=True).alias(alias)), on=on, how='left'
            ),
        )
        return pl.col(flag).fill_null(value=False)

    def _compare_position(self, p: program.Position, op: program.ComparisonOperator, position: int) -> pl.Expr:
        """``position(d)`` compared, counted from 0 inside each group of its partition, the dimension one group without one.

        A position counted from the end resolves against the size of its
        group ([`_refuse_an_unoccupied_position`][]).

        Raises:
            DataError: A position outside the dimension, or outside some group.
        """
        attached = self.scope.attached
        name = p.dimension
        grouping = Grouping.of(attached, name if p.partition is None else p.partition.along_dim, p.partition)
        assert set(grouping.keys) <= set(self.dims), f'position({name}) is read outside {list(self.dims)}'
        _refuse_an_unoccupied_position(attached, p, op, position, grouping)
        target = pl.lit(position) if position >= 0 else pl.col(InternalColumn.GROUP_SIZE) + position
        offset = pl.col(InternalColumn.GROUP_RANK) - target
        alias = self.once(
            InternalColumn.WHERE_GROUP_OFFSET,
            (name, p.partition, position),
            lambda f, alias: f.join(
                grouping.table.select(pl.col(InternalColumn.LABEL).alias(name), *grouping.joined, offset.alias(alias)),
                on=list(grouping.keys),
                how='left',
            ),
        )
        return _COMPARED[op](pl.col(alias), pl.lit(0)).fill_null(value=False)


def _values(scope: Scope, side: program.Expression) -> tuple[pl.LazyFrame, tuple[str, ...]]:
    """One side of a comparison of expressions as ``(dims…, InternalColumn.CONSTANT_TERM)``, and the dimensions it is keyed by.

    Read by the query builder, so it cannot drift from the rows; its terms
    are added so that a null spreads, which the join reads as false.
    """
    # in-function: the query builder imports this module
    from specsolve._engine.queries import QueryBuilder

    builder = QueryBuilder(scope)
    terms = builder.expression(side, 'a where comparing expressions')
    assert not (terms.linear or terms.quadratic), 'a where compares expressions free of variables'
    on = scope.spanned(terms.constant)
    return builder.summed_onto(terms.constant, scope.product(on), absent='spreads').select(
        *on, InternalColumn.CONSTANT_TERM
    ), on


def _counted(scope: Scope, count: program.Count, alias: str) -> pl.LazyFrame:
    """How many combinations of labels along ``over`` the condition admits, per coordinate of the rest."""
    dims = scope.in_dimension_order(count.operand.dims)
    keys = [d for d in dims if d not in count.over]
    surviving = narrowed(scope, dims, program.Mask(count.operand))
    return surviving.group_by(keys).agg(pl.len().alias(alias)) if keys else surviving.select(pl.len().alias(alias))


def _translated(
    scope: Scope, operand: program.Mask, along: str, offset: int, on: tuple[str, ...], alias: str
) -> pl.LazyFrame:
    """Where *operand* holds *offset* coordinates back along *along*, true-only: the vacated end has no row."""
    assert along in on, f"a shift along '{along}' is read at a table carrying it"
    grouping, passed = Grouping.of(scope.attached, along, None), narrowed(scope, on, operand).select(*on)
    moved = pl.col(InternalColumn.GROUP_RANK) + offset
    return grouping.remap(passed.with_columns(pl.lit(value=True).alias(alias)), [alias], on, moved=moved)


def _joined(scope: Scope, operand: program.Mask, columns: program.JoinColumns, alias: str) -> pl.LazyFrame:
    """Where *operand* holds at the coordinate the table maps each one to, true-only: an unmapped one has no row."""
    dims = scope.in_dimension_order(operand.dims)
    table, passed = mapping(scope.attached.tables, columns), narrowed(scope, dims, operand).select(*dims)
    return table_join(passed.with_columns(pl.lit(value=True).alias(alias)), table, columns, dims, [alias])[0]


def _defined(column: pl.Expr, dtype: program.ParameterDtype) -> pl.Expr:
    """What a bare parameter name asks of *column* by its dtype: a ``bool`` is its own answer, a number is finite."""
    if dtype == 'bool':
        return column.is_not_null() & column.cast(pl.Boolean)
    return column.is_not_null() if dtype == 'str' else column.is_not_null() & column.is_finite()


def _as_compared(column: pl.Expr, value: object) -> pl.Expr:
    """*column* as a comparison with *value* reads it: against a string, as ``String`` rather than ``Enum``."""
    return column.cast(pl.String) if isinstance(value, str) else column


def _refuse_an_unoccupied_position(
    attached: AttachedSources, p: program.Position, op: program.ComparisonOperator, position: int, grouping: Grouping
) -> None:
    """Refuse a *position* no coordinate occupies, in the dimension or in some group of its partition.

    A boundary clause that seeds no row leaves the recurrence unanchored.
    """
    needed = position + 1 if position >= 0 else -position
    if p.partition is None:
        size = attached.dimensions[p.dimension].size
        if size < needed:
            at = position + size if position < 0 else position
            raise DataError(position_out_of_range_message(p.dimension, op, position, at, size))
        return
    sizes = grouping.table.select(*grouping.key, InternalColumn.GROUP_SIZE).unique().pipe(collected)
    named = (row[0] if len(grouping.key) == 1 else row[:-1] for row in sizes.iter_rows() if row[-1] < needed)
    if short := sorted(str(group) for group in named):
        raise DataError(short_groups_message(p.dimension, p.partition.name, op, position, short))


def _name_tested(atom: program.Expression) -> str | None:
    """The parameter or variable *atom* tests by name, whose absence alone can make it false."""
    if (read := _parameter_read(atom)) is not None:
        return read.name
    match atom:
        case program.Defined(operand=program.VariableReference(name=name)):
            return name
    return None


def _false_without_a_row(mask: program.Mask, name: str, scope: Scope) -> bool:
    """Whether *mask* is false where *name* has no row, so a join may drop that coordinate.

    A missing value can still fail a conjunct, as ``installed > 0`` does under ``missing: 0``.
    """
    fill = missing_value(scope.program, name)
    if fill is None:
        return True
    return any(_false_at(atom, fill) for atom in mask.conjuncts if _name_tested(atom) == name)


def _false_at(atom: program.Expression, fill: float) -> bool:
    """Whether *atom*, a test of one name, is false where that name reads its missing value *fill*."""
    match atom:
        case program.Comparison(op=op, right=program.Constant(value=value)):
            return not _COMPARED[op](fill, cast('float', value))
        case program.ParameterReference() | program.Defined(operand=program.ParameterReference()):
            return True
    return False


#: Each operator, on two expressions or on two scalars: Python and polars
#: compare a scalar alike unless it is NaN, which no ``missing:`` value and no
#: literal is.
_COMPARED = {
    '==': operator.eq,
    '!=': operator.ne,
    '<': operator.lt,
    '<=': operator.le,
    '>': operator.gt,
    '>=': operator.ge,
}


# ---------------------------------------------------------------------------
# the solver indices of what a condition admits
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Placement:
    """Where one entry sits in the solver's vector: its index table, and the contiguous run of solver indices it owns.

    Attributes:
        dims: The entry's dimensions, in the order it declares them.
        table: ``(dims…, index)`` in index order, ``([`InternalColumn.UNIT`][], index)`` over
            no dimensions.
        start: The first solver index of the run.
        height: How many indices the run holds.
        present: Where the entry is built, keyed by as few dimensions as say
            it, or ``None`` at every coordinate.
    """

    dims: tuple[str, ...]
    table: pl.LazyFrame
    start: int
    height: int
    present: Presence | None

    @property
    def dense(self) -> bool:
        """Whether the entry is built at every coordinate, so its index is ``start`` plus its row-major position."""
        return self.present is None

    def by_coordinate(self, values: pl.Series) -> pl.LazyFrame:
        """``(dims…, values.name)``: each coordinate beside its share of the solver vector *values*, in index order.

        Projected after the share is attached: with no dimensions,
        ``select(*dims)`` first would keep no column, and so no row.
        """
        share = values.slice(self.start, self.height)
        return self.table.with_columns(share).select(*self.dims, values.name)


def admitted(scope: Scope, dims: tuple[str, ...], condition: program.Mask) -> pl.DataFrame:
    """``(dims…)`` or ``(InternalColumn.UNIT)``: the coordinates *condition* admits, row-major, read once per scope.

    A condition that leaves some dimensions free is read over the ones it
    reads, its survivors crossed with the rest ([`_spread`][]): the full
    product is never built to be filtered.
    """
    key = (condition, dims)
    if key not in scope.admitted:
        condition_dims = _condition_dims(dims, condition)
        if condition_dims and len(condition_dims) < len(dims):
            scope.admitted[key] = _spread(scope, dims, condition_dims, admitted(scope, condition_dims, condition))
        else:
            keys, position = dims or (InternalColumn.UNIT,), InternalColumn.ENTRY_POSITION
            kept = narrowed(scope, dims, condition).select(*keys, _position(scope, dims).alias(position))
            scope.admitted[key] = in_position_order(kept.pipe(collected), position).select(*keys).rechunk()
    return scope.admitted[key]


def table(
    scope: Scope,
    dims: tuple[str, ...],
    condition: program.Mask | None,
    index: str,
    start: int,
    presences: Sequence[Presence] = (),
) -> pl.DataFrame:
    """The coordinates of *dims* that *condition* and every one of *presences* admit, with a contiguous *index* from *start*.

    The index is row-major, so it is the solver's own. The survivors of
    *presences* are put back in order by the number they had before. As in
    [`admitted`][], the full product is never built to be narrowed.

    Returns:
        ``(dims…, index)`` in index order, ``([`InternalColumn.UNIT`][], index)`` over no
        dimensions, each column in one chunk so it writes as one row group.
    """
    keys, position = dims or (InternalColumn.UNIT,), InternalColumn.ENTRY_POSITION
    condition_dims = _condition_dims(dims, condition, presences)
    if presences and condition_dims and len(condition_dims) < len(dims):
        kept = table(scope, condition_dims, condition, position, 0, presences).select(*condition_dims)
        return _numbered(_spread(scope, dims, condition_dims, kept), dims, index, start)
    if condition is None and not presences:
        numbers = pl.lit(start, dtype=pl.Int64) + _position(scope, dims)
        numbered = scope.product(dims).select(*keys, numbers.alias(index)).pipe(collected)
        return in_position_order(numbered, index).with_columns(pl.col(index).set_sorted()).rechunk()
    if condition is None:
        placed = scope.product(dims).select(*keys, _position(scope, dims).alias(position))
    else:
        kept = admitted(scope, dims, condition)
        if not presences:
            return _numbered(kept, dims, index, start)
        placed = kept.lazy().with_columns(pl.int_range(pl.len(), dtype=pl.Int64).alias(position))
    surviving = where_present(placed, presences).pipe(collected)
    return _numbered(in_position_order(surviving, position), dims, index, start)


def placement(
    scope: Scope,
    of: tuple[str, object],
    dims: tuple[str, ...],
    condition: program.Mask | None,
    table: pl.DataFrame,
    start: int,
) -> Placement:
    """Entry *of*'s [`Placement`][] over *table*, which [`table`][] built from *start* under *condition*.

    Its presence is keyed by the dimensions *condition* reads where that says
    all the entry holds, and by all of them otherwise. A scalar's marker is
    its [`InternalColumn.UNIT`][] column renamed: a select of a literal alone is one row, so
    an absent scalar would come back present.
    """
    height = table.height
    if height == scope.attached.product_size(dims):
        return Placement(dims, table.lazy(), start, height, None)
    condition_dims = _condition_dims(dims, condition)
    if condition_dims and len(condition_dims) < len(dims):
        assert condition is not None
        kept = admitted(scope, condition_dims, condition)
        if kept.height * scope.attached.product_size(d for d in dims if d not in condition_dims) == height:
            return Placement(dims, table.lazy(), start, height, Presence(kept.lazy(), condition_dims, of=of))
    coordinates = (
        table.select(*dims) if dims else table.select(pl.col(InternalColumn.UNIT).alias(InternalColumn.PRESENT))
    )
    return Placement(dims, table.lazy(), start, height, Presence(coordinates.lazy(), dims, of=of))


def in_position_order(materialised: pl.DataFrame, position: str) -> pl.DataFrame:
    """The table ordered by *position*, sorted only when the engine emitted another order."""
    if materialised.get_column(position).is_sorted():
        return materialised
    return materialised.sort(position)


def _numbered(ordered: pl.DataFrame, dims: tuple[str, ...], index: str, start: int) -> pl.DataFrame:
    """*ordered*'s coordinates numbered from *start* as *index*."""
    numbers = pl.int_range(start, start + pl.len(), dtype=pl.Int64).set_sorted().alias(index)
    return ordered.select(*(dims or (InternalColumn.UNIT,)), numbers).rechunk()


def _condition_dims(
    dims: tuple[str, ...], condition: program.Mask | None, presences: Sequence[Presence] = ()
) -> tuple[str, ...]:
    """The dimensions of *dims* that *condition* or one of *presences* reads."""
    reads = {d for x in presences for d in x.join_columns} | set(condition.dims if condition is not None else ())
    return tuple(d for d in dims if d in reads)


def _spread(
    scope: Scope, dims: tuple[str, ...], condition_dims: tuple[str, ...], survivors: pl.DataFrame
) -> pl.DataFrame:
    """Every coordinate of *dims* whose *condition_dims* part is among the row-major *survivors*, row-major.

    Built a run of condition or free dimensions at a time, each join keeping
    its sides' order: left to polars, a cross join loops over its larger side
    outermost.
    """
    out: pl.LazyFrame | None = None
    seen: tuple[str, ...] = ()
    for in_condition, dimensions in itertools.groupby(dims, key=lambda d: d in condition_dims):
        run = tuple(dimensions)
        on = seen if in_condition else ()
        if in_condition:
            seen = (*seen, *run)
            part = survivors.lazy().select(
                *seen, *(scope.position_of(d).alias(InternalColumn.POSITION.of(d)) for d in run)
            )
            if seen != condition_dims:
                part = part.unique(maintain_order=True)
        else:
            part = scope.product(run)
        out = part if out is None else join_on(out, part, on, 'inner', maintain_order='left_right')
    assert out is not None, 'a table with a condition and a free dimension has a run of each'
    placed = out.select(*dims, _position(scope, dims).alias(InternalColumn.ENTRY_POSITION)).pipe(collected)
    return in_position_order(placed, InternalColumn.ENTRY_POSITION).select(*dims).rechunk()


def _position(scope: Scope, dims: tuple[str, ...]) -> pl.Expr:
    """Each coordinate's [position][specsolve._attached.Positions] off a product table's position columns."""
    return scope.attached.positions(dims).of(lambda d: pl.col(InternalColumn.POSITION.of(d)))
