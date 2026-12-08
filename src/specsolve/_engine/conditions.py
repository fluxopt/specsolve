"""A ``where:`` condition as a query, and the contiguous solver indices of the coordinates it admits.

The program's condition nodes in; a boolean expression out, with the table
the walk joined the condition's parameters onto. [`narrowed`][] is the product
an entry is built over, cut by its condition, and [`table`][] numbers what
survives. ``COL`` is the solver's column index and ``ROW`` its row index, so
two builds of one model must agree on every solver index
(docs/development/architecture.md, "The relational lane"). A missing row
reads as false everywhere a condition reads it.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, assert_never

import polars as pl
from mathspec import program

from specsolve._collect import collected, collected_all, in_memory
from specsolve._engine.relations import GROUP_RANK, GROUP_SIZE, Grouping, mapping, walk_join
from specsolve._engine.scope import UNIT, join_on, missing_value, position_column
from specsolve._engine.terms import PRESENT, Presence, where_present
from specsolve._messages import position_out_of_range_message, short_groups_message
from specsolve._names import CONSTANT, LABEL, POSITION, VALUE
from specsolve.errors import DataError

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Sequence

    from polars._typing import JoinStrategy

    from specsolve._attached import AttachedSources
    from specsolve._engine.scope import Scope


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
        joined, condition = query_condition(scope, keyed, where, on)
        if joined is keyed:
            return out.filter(condition.fill_null(value=False))
        surviving = joined.filter(condition.fill_null(value=False)).select(*on)
        return out.join(surviving, on=list(on), how='semi')
    joined, condition = query_condition(scope, out, where, dims)
    return joined.filter(condition.fill_null(value=False))


def passing(scope: Scope, atom: program.ParameterDefined | program.ParameterComparison) -> pl.LazyFrame:
    """How many rows of *atom*'s parameter it holds at, as a table of one value; a missing row reads as false."""
    keys = tuple(atom.dims)
    if not keys:
        joined, condition = query_condition(scope, scope.product(()), program.Mask(atom), keys)
    else:
        own = scope.attached.parameters[atom.name].rename({VALUE: _parameter_alias(atom.name)})
        joined, condition = query_condition(scope, own, program.Mask(atom), keys, (atom.name,))
    return joined.filter(condition.fill_null(value=False)).select(pl.len())


def settle(conditions: Iterable[program.Mask], scope: Scope) -> dict[program.Condition, bool]:
    """Each atom of *conditions* that the data settles: ``True`` where it holds everywhere, ``False`` where nowhere.

    An atom the data leaves partial is not in the answer. Each atom is read
    once over its parameter's own table, all in one batch and in memory: a
    model gates hundreds of entries on the same few flags, and reading a flag
    per entry over the product of its dimensions was most of the cost of the
    entries that build nothing. A coordinate without a row of the parameter
    reads its missing value, which passes the atom or fails it everywhere at
    once. A parameter with no row, and a count along a dimension without a
    label, settle without a query: such a count is zero.
    """
    attached = scope.attached
    out: dict[program.Condition, bool] = {}
    queried: list[program.ParameterDefined | program.ParameterComparison] = []
    for atom in {atom for condition in conditions for atom in condition.atoms}:
        if isinstance(atom, program.CountComparison) and not attached.dimensions[atom.over].size:
            out[atom] = pl.select(_COMPARED[atom.op](pl.lit(0), pl.lit(atom.value))).item()
        elif isinstance(atom, program.ParameterDefined | program.ParameterComparison):
            if attached.parameter_rows[atom.name]:
                queried.append(atom)
            else:
                out[atom] = not _false_without_a_row(program.Mask(atom), atom.name, scope)
    with in_memory():
        counts = collected_all(passing(scope, atom) for atom in queried)
    for atom, passed in zip(queried, counts, strict=True):
        everywhere = attached.product_size(atom.dims)
        count = passed.item()
        if not _false_without_a_row(program.Mask(atom), atom.name, scope):
            count += everywhere - attached.parameter_rows[atom.name]
        if not count:
            out[atom] = False
        elif count == everywhere:
            out[atom] = True
    return out


def _parameter_alias(parameter: str) -> str:
    """The column a parameter's value is read from once it is joined onto a walk's table."""
    return f'__where {parameter}__'


def query_condition(
    scope: Scope, table: pl.LazyFrame, mask: program.Mask, dims: tuple[str, ...], carried: tuple[str, ...] = ()
) -> tuple[pl.LazyFrame, pl.Expr]:
    """The table with the condition's parameters joined, and the boolean expression.

    A parameter in *carried* is not joined: *table* already holds its value
    under its alias, one value per row. A parameter or variable on the
    condition's ``AND`` spine whose absence alone makes it false is inner- or
    semi-joined rather than left-joined; under ``OR`` or ``NOT`` an absent
    value can still leave it true. No join maintains order: the code that
    reads the table verifies it ([`in_position_order`][]).
    """
    atoms = (program.ParameterComparison, program.ParameterDefined, program.VariableDefined)
    names = {a.name for a in mask.conjuncts if isinstance(a, atoms)}
    certain = frozenset(name for name in names if _false_without_a_row(mask, name, scope))
    walker = _ConditionWalk(scope, table, dims, certain, {_parameter_alias(name) for name in carried})
    condition = walker.walk(mask.root)
    return walker.table, condition


@dataclass
class _ConditionWalk:
    """One call of [`query_condition`][]: the table its leaves join onto, and what every join reads.

    Each leaf joins what it compares onto *table* once, under an alias kept in
    *joined*, and returns the column to compare. *certain* are the names the
    condition is false without; *serial* numbers the aliases of leaves that
    reduce a table, since two can reduce the same one to different answers.
    """

    scope: Scope
    table: pl.LazyFrame
    dims: tuple[str, ...]
    certain: frozenset[str]
    joined: set[str]
    serial: itertools.count[int] = field(default_factory=itertools.count)

    def _once(self, alias: str, attach: Callable[[pl.LazyFrame, str], pl.LazyFrame]) -> str:
        if alias not in self.joined:
            self.table = attach(self.table, alias)
            self.joined.add(alias)
        return alias

    def _join_parameter(self, parameter: str) -> str:
        how: JoinStrategy = 'inner' if parameter in self.certain else 'left'
        subject = f"where-parameter '{parameter}'"
        return self._once(
            _parameter_alias(parameter),
            lambda f, alias: self.scope.parameter_join(f, parameter, self.dims, alias, subject, how),
        )

    def _assert_inside(self, reading: str, dimension: str) -> None:
        """A condition reading a dimension outside *dims* — refused at load, asserted here."""
        assert dimension in self.dims, f'where-comparison on {reading} is outside the dimensions {list(self.dims)}'

    def _join_relation(self, relation: str, dims: tuple[str, ...], column: str | None) -> str:
        """*relation* read at *dims* — one value column, or with ``None`` whether a row is there at all."""
        for dim in dims:
            self._assert_inside(f"relation '{relation}' reading dimension '{dim}'", dim)
        shape = self.scope.program.relations[relation]
        roles = shape.key or shape.roles
        assert tuple(shape.dim(role) for role in roles) == dims, f"relation '{relation}' is read at its key"
        value = pl.col(column) if column is not None else pl.lit(value=True)
        return self._once(
            f'__where relation {relation}.{column or ""}__',
            lambda f, alias: f.join(
                self.scope.attached.relations[relation].select(
                    *(pl.col(role).alias(dim) for role, dim in zip(roles, dims, strict=True)), value.alias(alias)
                ),
                on=list(dims),
                how='left',
            ),
        )

    def _join_reduction(self, label: str, build: Callable[[str], pl.LazyFrame], on: tuple[str, ...]) -> str:
        """A table a leaf reduces its own product to, joined onto the walk's by *on*, under a numbered alias."""
        for dimension in on:
            self._assert_inside(f'where {label}', dimension)
        alias = f'__where {label} {next(self.serial)}__'
        return self._once(alias, lambda f, a: join_on(f, build(a), on, 'left'))

    def _holding(self, operand: program.Mask, dims: tuple[str, ...], alias: str) -> pl.LazyFrame:
        """Where *operand* holds over *dims*, as ``(dims…, alias)`` true; elsewhere no row, which reads as false."""
        return narrowed(self.scope, dims, operand).select(*dims).with_columns(pl.lit(value=True).alias(alias))

    def walk(self, p: program.Condition) -> pl.Expr:
        """*p* as a boolean column of the walk's table, its leaves joined on as they are reached."""
        scope = self.scope
        if isinstance(p, program.ParameterComparison):
            column = pl.col(self._join_parameter(p.name))
            if (fill := missing_value(scope.program, p.name)) is not None:
                column = column.fill_null(fill)
            return _COMPARED[p.op](column, pl.lit(p.value))
        if isinstance(p, program.ExpressionComparison):
            left, right = (_values(scope, side) for side in (p.left, p.right))
            columns = tuple(
                self._join_reduction('value', lambda a, v=values: v.rename({CONSTANT: a}), on)
                for values, on in (left, right)
            )
            return _COMPARED[p.op](pl.col(columns[0]), pl.col(columns[1]))
        if isinstance(p, program.CountComparison):
            if not scope.attached.dimensions[p.over].size:
                return _COMPARED[p.op](pl.lit(0), pl.lit(p.value))
            keys = scope.in_dimension_order(p.dims)
            alias = self._join_reduction('count', lambda a: _counted(scope, p, a), keys)
            return _COMPARED[p.op](pl.col(alias).fill_null(0), pl.lit(p.value))
        if isinstance(p, program.TranslatedCondition):
            on = scope.in_dimension_order(p.dims)
            assert p.along in on, f"a shift along '{p.along}' is read at a table carrying it"
            grouping = Grouping.of(scope.attached, p.along, None)
            alias = self._join_reduction(
                f'shift {p.along}',
                lambda a: grouping.remap(self._holding(p.operand, on, a), [a], on, moved=pl.col(GROUP_RANK) + p.offset),
                on,
            )
            return pl.col(alias).fill_null(value=False)
        if isinstance(p, program.JoinedCondition):
            on = scope.in_dimension_order(p.dims)
            dims = scope.in_dimension_order(p.operand.dims)
            relation = mapping(scope.attached.relations, p.columns)
            alias = self._join_reduction(
                f'at {p.columns.name}',
                lambda a: walk_join(self._holding(p.operand, dims, a), relation, p.columns, dims, [a])[0],
                on,
            )
            return pl.col(alias).fill_null(value=False)
        if isinstance(p, program.DimensionComparison):
            self._assert_inside(f"dimension '{p.name}'", p.name)
            column = pl.col(p.name).cast(pl.String) if isinstance(p.value, str) else pl.col(p.name)
            return _COMPARED[p.op](column, pl.lit(p.value))
        if isinstance(p, program.DimensionPosition):
            return self._compare_position(p)
        if isinstance(p, program.RelationComparison):
            column = pl.col(self._join_relation(p.name, p.dims, p.column))
            if isinstance(p.value, str):
                column = column.cast(pl.String)
            return _COMPARED[p.op](column, pl.lit(p.value))
        if isinstance(p, program.RelationPairComparison):
            left = pl.col(self._join_relation(p.name, p.dims, p.column))
            right = pl.col(self._join_relation(p.other, p.dims, p.other_column))
            return _COMPARED[p.op](left, right)
        if isinstance(p, program.RelationDefined):
            return pl.col(self._join_relation(p.name, p.dims, None)).is_not_null()
        if isinstance(p, program.ParameterDefined):
            dtype = scope.program.parameters[p.name].dtype
            column = pl.col(self._join_parameter(p.name))
            if dtype == 'bool':
                return column.is_not_null() & column.cast(pl.Boolean)
            defined = column.is_not_null() if dtype == 'str' else column.is_not_null() & column.is_finite()
            if p.name not in scope.attached.given:
                return defined
            given = scope.attached.given[p.name]
            flag = self._once(
                f'__where given {p.name}__',
                lambda f, alias: join_on(f, given.with_columns(pl.lit(value=True).alias(alias)), p.dims, 'left'),
            )
            return pl.col(flag).fill_null(value=False) & defined
        if isinstance(p, program.VariableDefined):
            on = list(scope.program.variables[p.name].dims)
            coordinates = scope.variables[p.name].table.select(*on)
            if p.name in self.certain:
                self._once(f'__where defined {p.name}__', lambda f, _: f.join(coordinates, on=on, how='semi'))
                return pl.lit(value=True)
            flag = self._once(
                f'__where defined {p.name}__',
                lambda f, alias: f.join(
                    coordinates.unique().with_columns(pl.lit(value=True).alias(alias)), on=on, how='left'
                ),
            )
            return pl.col(flag).fill_null(value=False)
        if isinstance(p, program.BooleanLiteral):
            return pl.lit(value=p.value)
        if isinstance(p, program.ConditionReference):
            return self.walk(p.body)
        if isinstance(p, program.And):
            return self.walk(p.left) & self.walk(p.right)
        if isinstance(p, program.Or):
            return self.walk(p.left) | self.walk(p.right)
        if isinstance(p, program.Not):
            return ~self.walk(p.operand).fill_null(value=False)
        assert_never(p)

    def _compare_position(self, p: program.DimensionPosition) -> pl.Expr:
        """``position(d)`` compared, counted from 0 along the dimension or inside each group of its partition.

        A position counted from the end resolves against the dimension's size
        or each group's. One no coordinate occupies is refused: a boundary
        clause that seeds no row leaves the recurrence unanchored. A coordinate
        in no group is not in the grouping's table, so it is never counted short.

        Raises:
            DataError: A position outside the dimension, or outside some group.
        """
        attached = self.scope.attached
        if p.partition is None:
            self._assert_inside(f"dimension '{p.name}'", p.name)
            size = attached.dimensions[p.name].size
            at = p.position + size if p.position < 0 else p.position
            if not 0 <= at < size:
                raise DataError(position_out_of_range_message(p.name, p.op, p.position, at, size))
            alias = self._once(
                f'__where position {p.name}__',
                lambda f, alias: f.join(
                    attached.dimensions[p.name].table.select(
                        pl.col(LABEL).alias(p.name), pl.col(POSITION).alias(alias)
                    ),
                    on=p.name,
                    how='left',
                ),
            )
            return _COMPARED[p.op](pl.col(alias), pl.lit(at))
        grouping = Grouping.of(attached, p.partition.along_dim, p.partition)
        for dim in grouping.keys:
            self._assert_inside(f"dimension '{dim}'", dim)
        needed = p.position + 1 if p.position >= 0 else -p.position
        sizes = grouping.table.select(*grouping.key, GROUP_SIZE).unique().pipe(collected)
        named = (row[0] if len(grouping.key) == 1 else row[:-1] for row in sizes.iter_rows() if row[-1] < needed)
        if short := sorted(str(group) for group in named):
            raise DataError(short_groups_message(p.name, p.partition.name, p.op, p.position, short))
        target = pl.lit(p.position) if p.position >= 0 else pl.col(GROUP_SIZE) + p.position
        offset = pl.col(GROUP_RANK) - target
        alias = self._once(
            f'__where position {p.name} by {p.partition.name}__',
            lambda f, alias: f.join(
                grouping.table.select(pl.col(LABEL).alias(p.name), *grouping.joined, offset.alias(alias)),
                on=list(grouping.keys),
                how='left',
            ),
        )
        return _COMPARED[p.op](pl.col(alias), pl.lit(0)).fill_null(value=False)


def _values(scope: Scope, side: program.Expression) -> tuple[pl.LazyFrame, tuple[str, ...]]:
    """One side of a comparison of expressions as ``(dims…, CONSTANT)``, and the dimensions it is keyed by.

    Read by the query builder, so it cannot drift from the rows. Its terms are
    added so that a null spreads, which the comparison reads as false.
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
    return added.select(*dims, CONSTANT), dims


def _counted(scope: Scope, p: program.CountComparison, alias: str) -> pl.LazyFrame:
    """How many coordinates along ``over`` the condition admits, per coordinate of the rest.

    A coordinate no row survives at is missing, which the walk reads as zero.
    """
    dims = scope.in_dimension_order(p.condition.dims)
    keys = [d for d in dims if d != p.over]
    surviving = narrowed(scope, dims, p.condition)
    if not keys:
        return surviving.select(pl.len().alias(alias))
    return surviving.group_by(keys).agg(pl.len().alias(alias))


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
            and not pl.select(_COMPARED[atom.op](pl.lit(fill), pl.lit(atom.value))).item()
        )
        for atom in mask.conjuncts
        if getattr(atom, 'name', None) == name
    )


#: The comparison operators, evaluated column against column.
_COMPARED: dict[program.ComparisonOperator, Callable[[pl.Expr, pl.Expr], pl.Expr]] = {
    '==': lambda left, right: left == right,
    '!=': lambda left, right: left != right,
    '<': lambda left, right: left < right,
    '<=': lambda left, right: left <= right,
    '>': lambda left, right: left > right,
    '>=': lambda left, right: left >= right,
}


# ---------------------------------------------------------------------------
# the solver indices of what a condition admits
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Placement:
    """Where one entry sits in the solver's vector: its index table, and the contiguous run of solver indices it owns.

    Attributes:
        dims: The entry's dimensions, in the order it declares them.
        table: ``(dims…, index)`` in index order, one row per coordinate the
            entry is built at; ``([`UNIT`][], index)`` for an entry over no
            dimensions.
        start: The first solver index of the run.
        height: How many indices the run holds.
        present: Where the entry is built, or ``None`` at every coordinate of
            its dimensions. Keyed by as few dimensions as say it, the
            coordinates in row-major order: the entry holds each of them at
            every coordinate of its other dimensions.
    """

    dims: tuple[str, ...]
    table: pl.LazyFrame
    start: int
    height: int
    present: Presence | None

    @property
    def dense(self) -> bool:
        """Whether the entry is built at every coordinate, so a coordinate's index is ``start`` plus its row-major position."""
        return self.present is None

    def by_coordinate(self, values: pl.Series) -> pl.LazyFrame:
        """``(dims…, values.name)``: each coordinate beside its share of the solver vector *values*, in index order.

        Projected after the share is attached, never ``select(*dims)`` first:
        with no dimensions that keeps no column, and polars gives a table with
        no columns no rows, so a scalar's one value would be lost. A share of the
        wrong length raises rather than padding with nulls.
        """
        share = values.slice(self.start, self.height)
        return self.table.with_columns(share).select(*self.dims, values.name)


def admitted(scope: Scope, dims: tuple[str, ...], condition: program.Mask) -> pl.DataFrame:
    """The coordinates of *dims* that *condition* admits, in row-major order, read once per scope.

    Every reader of one condition over one tuple of dimensions is handed the
    same table: an entry's index, a variable's presence and a ``cases:``
    region's claim. A condition that leaves some of the dimensions free is read
    over the ones it reads alone, and its survivors crossed with the free ones
    in order ([`_spread`][]): the full product is never built to be filtered.

    Returns:
        ``(dims…)``, or ``([`UNIT`][])`` over no dimensions, each column in
        one chunk.
    """
    key = (condition, dims)
    if key not in scope.admitted:
        condition_dims = _condition_dims(dims, condition)
        if condition_dims and len(condition_dims) < len(dims):
            scope.admitted[key] = _spread(scope, dims, condition_dims, admitted(scope, condition_dims, condition))
        else:
            keys, position = dims or (UNIT,), '#position'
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
    """The coordinates of *dims* that *condition* admits and every one of *presences* holds, with a contiguous *index* from *start*.

    The index is row-major over the dimensions' positions, so it is the
    solver's own index with no remapping. *presences* are the variable
    presences that narrow a constraint's rows; which rows they remove is
    unknown until data is read, so the survivors are put back in order by the
    number they had before. Where *condition* and *presences* together read
    only some of the dimensions, the survivors are found over those and
    crossed with the others in order: the full product is never built to be
    narrowed.

    Returns:
        ``(dims…, index)`` in index order, each column in one chunk, so a
        table of values by coordinate on it is written as one parquet row
        group. With no dimensions it is ``([`UNIT`][], index)``, the column a
        reader keys a scalar on, since selecting nothing drops the empty
        product's one row.
    """
    keys, position = dims or (UNIT,), '#position'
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
    """Entry *of*'s [`Placement`][] over *table*, which [`table`][] built for it from *start* under *condition*.

    Its presence is the coordinates *condition* admits over the dimensions it
    reads ([`admitted`][], read already), where those crossed with the other
    dimensions are all the entry holds. An entry that a presence narrowed
    further, or whose condition reads every dimension, is keyed by them all.
    A scalar's marker is its [`UNIT`][] column renamed, never a ``pl.lit()``:
    a select of literals alone is length 1, so an absent scalar would come
    back present.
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
    coordinates = table.select(*dims) if dims else table.select(pl.col(UNIT).alias(PRESENT))
    return Placement(dims, table.lazy(), start, height, Presence(coordinates.lazy(), dims, of=of))


def nothing(attached: AttachedSources, dims: tuple[str, ...], index: str) -> pl.DataFrame:
    """[`table`][]'s answer for an entry that holds no row, read without a query: no row, in its columns and dtypes."""
    schema = {d: attached.dimensions[d].dtype for d in dims} if dims else {UNIT: pl.Int64}
    return pl.DataFrame(schema=schema | {index: pl.Int64})


def in_position_order(materialised: pl.DataFrame, position: str) -> pl.DataFrame:
    """The table ordered by *position*, sorted only when the engine emitted another order."""
    if materialised.get_column(position).is_sorted():
        return materialised
    return materialised.sort(position)


def _numbered(ordered: pl.DataFrame, dims: tuple[str, ...], index: str, start: int) -> pl.DataFrame:
    """*ordered*'s coordinates with *index* numbering its rows from *start*, each column in one chunk."""
    numbers = pl.int_range(start, start + pl.len(), dtype=pl.Int64).set_sorted().alias(index)
    return ordered.select(*(dims or (UNIT,)), numbers).rechunk()


def _condition_dims(
    dims: tuple[str, ...], condition: program.Mask | None, presences: Sequence[Presence] = ()
) -> tuple[str, ...]:
    """The dimensions of *dims* that *condition* or one of *presences* reads: an entry's rows differ along no other."""
    reads = {d for x in presences for d in x.join_columns} | set(condition.dims if condition is not None else ())
    return tuple(d for d in dims if d in reads)


def _spread(
    scope: Scope, dims: tuple[str, ...], condition_dims: tuple[str, ...], survivors: pl.DataFrame
) -> pl.DataFrame:
    """Every coordinate of *dims* whose *condition_dims* coordinates are among *survivors*, in row-major order.

    *survivors* is distinct and in row-major order. Built one run of
    consecutive condition or free dimensions at a time: a free run is crossed
    with its product, and a condition run joined with the survivors' distinct
    coordinates up to it, on the condition dimensions before it. Each join
    keeps its left side's order, then its right's; left to polars, a cross
    join loops over its larger side outermost, so the order would follow the
    sizes.
    """
    out: pl.LazyFrame | None = None
    seen: tuple[str, ...] = ()
    for in_condition, dimensions in itertools.groupby(dims, key=lambda d: d in condition_dims):
        run = tuple(dimensions)
        on = seen if in_condition else ()
        if in_condition:
            seen = (*seen, *run)
            part = survivors.lazy().select(*seen, *(scope.position_of(d).alias(position_column(d)) for d in run))
            if seen != condition_dims:
                part = part.unique(maintain_order=True)
        else:
            part = scope.product(run)
        out = part if out is None else join_on(out, part, on, 'inner', maintain_order='left_right')
    assert out is not None, 'a table with a condition and a free dimension has a run of each'
    placed = out.select(*dims, _position(scope, dims).alias('#position')).pipe(collected)
    return in_position_order(placed, '#position').select(*dims).rechunk()


def _position(scope: Scope, dims: tuple[str, ...]) -> pl.Expr:
    """Each coordinate's [position][specsolve._attached.Positions] over a product table, which carries its dimensions' positions."""
    return scope.attached.positions(dims).of(lambda d: pl.col(position_column(d)))
