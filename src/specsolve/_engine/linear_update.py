"""A linear update: the numbers of a standing build computed from new parameter values, in place of a build.

At fixed rows, a bound, a constant, a cost or a linear coefficient that is
linear in some parameters ([`is_linear`][]) is a base plus a factor times
each of their values. The objective's constant alone may also hold products
of two of them. [`linear_update`][specsolve._engine.assembly.linear_update]
reads a [`LinearUpdate`][] once, off a build with each parameter a variable
([`as_variables`][]), where a variable's coefficient is the factor. From
then on new values give new numbers by arithmetic on arrays, with no query.

A [`Template`][] is the same arithmetic for rows: the rows a label of a
dimension gives the constraints over it, from the values at that label,
where a new label adds rows like the others' and nothing else
([`grows_by`][]).
"""

from __future__ import annotations

from dataclasses import dataclass, fields, replace
from typing import TYPE_CHECKING

import numpy as np
import polars as pl
from mathspec import program

from specsolve._engine.attaching import specialized_on, wheres_and_regions
from specsolve._names import InternalColumn, PublicColumn
from specsolve._sinks.tables import as_index

if TYPE_CHECKING:
    from collections.abc import Collection, Mapping

    from mathspec.program import Program

    from specsolve import _sinks as sinks
    from specsolve._attached import AttachedSources
    from specsolve._engine.assembly import Measured
    from specsolve._sinks.tables import Floats, Ints


def is_linear(compiled: Program, names: Collection[str]) -> bool:
    """Whether *compiled*, at the rows it has, is linear in the values of the parameters *names*, so a [`LinearUpdate`][] gives its numbers.

    Each is a parameter of numbers, which
    [`new_values`][specsolve._sources.new_values] settles, and decides no
    coordinate: none is read by a ``where`` or a region
    ([`specialized_on`][]), or is a shift's or a window's amount. None is
    read by an assumption, which only a build checks. Every term that reads
    one is of degree one in them and of degree two at most with its
    variables, which rules out a divisor, a power and a nonzero fill over
    one. The objective may also multiply two of them where no variable stands
    beside them, which moves its constant alone. A quadratic constraint reads
    none, since a sink takes that row whole.
    """
    names = frozenset(names)
    if names & (specialized_on(compiled) | _amounts(compiled) | _assumed(compiled)):
        return False
    rows = [_degrees(c.lhs, names) | _degrees(c.rhs, names) for c in compiled.constraints.values()]
    o = compiled.objective
    objective = frozenset() if o is None else _degrees(o.expression, names)
    if not all(in_names <= 1 for terms in rows for _, in_names in terms):
        return False
    if not all(in_variables + in_names <= 2 for in_variables, in_names in objective):
        return False
    return not any(
        any(in_names for _, in_names in terms) and any(in_variables == 2 for in_variables, _ in terms) for terms in rows
    )


def grows_by(compiled: Program, dimension: str) -> frozenset[str] | None:
    """The parameters over *dimension*, where a label added to it adds rows like those its other labels have and moves nothing else; else ``None``.

    The dimension is over no variable and a column of no dimension table,
    its own included, and no ``where`` or region reads it. Only the
    constraints over it read it: no other constraint and no objective sums
    it away, and a bound reads it only through a dimension table. Each of
    those constraints reads the dimension at the row's own label, with no
    shift or window along it. No constraint of the program is quadratic,
    since a row added before a quadratic one renumbers it. The program is
    linear in the parameters ([`is_linear`][]), since a [`Template`][] is
    read off their [`LinearUpdate`][].
    """
    names = frozenset(name for name, p in compiled.parameters.items() if dimension in p.dims)
    over = {name: c for name, c in compiled.constraints.items() if dimension in c.dims}
    sides = {name: (c.lhs, c.rhs) for name, c in compiled.constraints.items()}
    elsewhere = [side for name, both in sides.items() if name not in over for side in both]
    if compiled.objective is not None:
        elsewhere.append(compiled.objective.expression)
    if (
        not names
        or any(dimension in dict(table.columns).values() for table in compiled.dimension_tables.values())
        or any(dimension in v.dims for v in compiled.variables.values())
        or any(program.is_quadratic(side) for both in sides.values() for side in both)
        or any(dimension in node.dims for node in program.walk(*elsewhere))
        or any(
            isinstance(node, program.Translate | program.WindowSum) and node.along == dimension
            for name in over
            for node in program.walk(*sides[name])
        )
        or any(_reads_dimension(mask, dimension) for mask in wheres_and_regions(compiled))
    ):
        return None
    return names if is_linear(compiled, names) else None


def _reads_dimension(mask: program.Mask, dimension: str) -> bool:
    """Whether *mask* reads *dimension*, at its own coordinates or under a count, a shift or a lookup that leaves it out of them."""
    inner = [
        atom.condition if isinstance(atom, program.CountComparison) else atom.operand
        for atom in mask.atoms
        if isinstance(atom, program.CountComparison | program.TranslatedCondition | program.JoinedCondition)
    ]
    return dimension in mask.dims or any(_reads_dimension(under, dimension) for under in inner)


def _amounts(compiled: Program) -> frozenset[str]:
    """The parameters *compiled* names as the amount of a shift or the width of a window."""
    amounts = (
        node.offset if isinstance(node, program.Translate) else node.width
        for node in program.walk(*compiled.roots)
        if isinstance(node, program.Translate | program.WindowSum)
    )
    return frozenset(amount for amount in amounts if isinstance(amount, str))


def _assumed(compiled: Program) -> frozenset[str]:
    """The parameters an ``assumptions:`` entry of *compiled* holds something of."""
    return frozenset(name for assumption in compiled.assumptions.values() for name in assumption.holds.names_read)


def _degrees(e: program.Expression, names: frozenset[str]) -> frozenset[tuple[int, int]]:
    """The degree of each term of *e*, as ``(in its variables, in the parameters names)``.

    ``(0, 3)`` stands for a term no factor describes: one of *names* under a
    divisor, a power, or a lookup or a shift that writes a nonzero fill,
    which the program admits over no variable.
    """
    if isinstance(e, program.ParameterReference):
        return frozenset({(0, int(e.name in names))})
    if isinstance(e, program.VariableReference):
        return frozenset({(1, 0)})
    if isinstance(e, program.Multiply):
        left, right = _degrees(e.left, names), _degrees(e.right, names)
        return frozenset((a + c, b + d) for a, b in left for c, d in right)
    closed = (
        (e.divisor,)
        if isinstance(e, program.Divide)
        else (e.base, e.exponent)
        if isinstance(e, program.Power)
        else (e.operand,)
        if isinstance(e, program.Join | program.Translate) and e.fill
        else ()
    )
    if program.parameters_of(*closed) & names:
        return frozenset({(0, 3)})
    open_children = [child for child in program.children(e) if all(child is not under for under in closed)]
    return frozenset({(0, 0)}).union(*(_degrees(child, names) for child in open_children))


def as_variables(compiled: Program, names: Collection[str]) -> Program:
    """*compiled* with each parameter of *names* a free variable of the same name wherever a constraint or the objective reads it.

    A build of such an entry then holds how its numbers move with the
    parameter's values. The variable's coefficient in a row is the factor of
    the value in what stands against the row's constant, and its product
    with a variable of *compiled* is the factor in that variable's
    coefficient. A bound still reads the parameter.
    """
    variables = dict(compiled.variables) | {
        name: program.Variable(dims=compiled.parameters[name].dims) for name in names
    }
    constraints = {
        name: replace(c, lhs=_with_variables(c.lhs, names), rhs=_with_variables(c.rhs, names))
        for name, c in compiled.constraints.items()
    }
    o = compiled.objective
    objective = None if o is None else replace(o, expression=_with_variables(o.expression, names))
    return replace(compiled, variables=variables, constraints=constraints, objective=objective)


def _with_variables(e: program.Expression, names: Collection[str]) -> program.Expression:
    """*e* with each read of a parameter of *names* a read of the variable of that name."""
    if isinstance(e, program.ParameterReference):
        return program.VariableReference(e.name, dims=e.dims) if e.name in names else e
    if isinstance(e, program.Cases):
        return replace(e, regions=tuple(program.Region(r.when, _with_variables(r.value, names)) for r in e.regions))
    children = {
        f.name: _with_variables(value, names)
        for f in fields(e)
        if isinstance(value := getattr(e, f.name), program.Expression)
    }
    return replace(e, **children) if children else e  # pyrefly: ignore[bad-argument-type] each field keeps its node type


@dataclass(frozen=True)
class LinearUpdate:
    """How the numbers of a standing build depend on the values of the parameters ``names``.

    Number ``i`` is ``base[i]`` plus ``factor[k] * values[value_at[k]]`` over
    every ``k`` whose ``number_at[k]`` is ``i``, where *values* are those of
    each name in turn, in the order of its table in ``keys``. The numbers are
    stacked as ``at_base`` lists them: constants, lower and upper bounds,
    costs, coefficients, and the objective's constant. A number that reads
    no name is not listed, and keeps what the build gave it.

    Attributes:
        objective_products: The products of two values in the objective's
            constant, as the place of each value and the factor of their
            product.
        at_base: The solver index of each number, beside its base.
        rows_at: The place of each constant's row in the ``rows`` table.
        whole: Whether each column with a bound listed takes whole values.
        coefficient_at: The place of each coefficient in the pattern.
        pattern_rows: The matrix of the build as ``(row, column, value)`` in
            row-major order, with a zero wherever a coefficient listed here
            has no entry in it; empty where no coefficient is listed.
        constant_ranges: ``(constraint, first, stop)`` over the ``rows``
            table for each constraint with a constant listed, which
            [`put_on`][] measures again; ``coefficient_ranges`` is the same
            over the solver rows and ``bound_ranges`` over the columns.
    """

    names: tuple[str, ...]
    keys: Mapping[str, pl.DataFrame]
    base: Floats
    number_at: Ints
    value_at: Ints
    factor: Floats
    objective_products: tuple[Ints, Ints, Floats]
    at_base: sinks.Numbers
    rows_at: Ints
    whole: np.ndarray[tuple[int, ...], np.dtype[np.bool_]]
    coefficient_at: Ints
    pattern_rows: Ints
    pattern_cols: np.ndarray[tuple[int, ...], np.dtype[np.int32]]
    pattern_values: Floats
    constant_ranges: tuple[tuple[str, int, int], ...]
    coefficient_ranges: tuple[tuple[str, int, int], ...]
    bound_ranges: tuple[tuple[str, int, int], ...]

    def numbers(self, tables: Mapping[str, pl.DataFrame]) -> sinks.Numbers | None:
        """The numbers at the values *tables* gives each name, or ``None`` where a constant, a cost or a coefficient is not finite, which a build refuses.

        A bound of a column that takes whole values is rounded as a build
        rounds it ([`_bounds`][specsolve._engine.assembly.Assembly._bounds]).
        """
        values = np.concatenate([tables[name][PublicColumn.VALUE].cast(pl.Float64).to_numpy() for name in self.names])
        with np.errstate(over='ignore', invalid='ignore'):
            moved = np.bincount(
                as_index(self.number_at), weights=self.factor * values[self.value_at], minlength=len(self.base)
            )
            numbers = self.base + moved
            one, other, factor = self.objective_products
            numbers[-1] += (factor * values[one] * values[other]).sum()
        at = self.at_base
        stops = np.cumsum([len(at.rows), len(at.bounded), len(at.bounded), len(at.priced), len(at.coefficient_rows)])
        constant, lower, upper, cost, coefficients, objective = np.split(numbers, stops)
        if not all(np.isfinite(v).all() for v in (constant, cost, coefficients, objective)):
            return None
        if self.whole.any():
            lower = np.where(self.whole, _whole(lower, np.ceil), lower)
            upper = np.where(self.whole, _whole(upper, np.floor), upper)
        return replace(
            at,
            constant=constant,
            lower=lower,
            upper=upper,
            cost=cost,
            coefficients=coefficients,
            objective_constant=float(objective[0]),
        )

    def attached(self, attached: AttachedSources, new: Mapping[str, pl.Series]) -> AttachedSources:
        """*attached* with *new*'s values in place of those of the names it holds, a ``float``'s as ``Float64``."""
        tables = {
            name: with_values(
                self.keys[name],
                series.cast(pl.Float64) if attached.program.parameters[name].dtype == 'float' else series,
            ).lazy()
            for name, series in new.items()
        }
        return replace(attached, parameters={**attached.parameters, **tables})

    def put_on(self, tables: sinks.SinkTables, numbers: sinks.Numbers, measured: Measured) -> sinks.SinkTables:
        """*tables* with *numbers*, which [`numbers`][] gave, in place; *measured* takes the ranges that moved.

        A coefficient at zero leaves the matrix and one that leaves zero
        enters it, as a build writes them.
        """
        changed: dict[str, object] = {'objective_constant': numbers.objective_constant}
        if len(numbers.rows):
            constant = tables.rows[InternalColumn.CONSTANT].to_numpy().copy()
            constant[self.rows_at] = numbers.constant
            changed['rows'] = with_column(tables.rows, InternalColumn.CONSTANT, pl.Series(constant))
            for name, first, stop in self.constant_ranges:
                measured.constant[name] = magnitude_range(constant[first:stop])
        if len(numbers.bounded):
            lower, upper = (tables.cols[c].to_numpy().copy() for c in (InternalColumn.LB, InternalColumn.UB))
            lower[numbers.bounded], upper[numbers.bounded] = numbers.lower, numbers.upper
            bounded = with_column(tables.cols, InternalColumn.LB, pl.Series(lower))
            changed['cols'] = with_column(bounded, InternalColumn.UB, pl.Series(upper))
            for name, first, stop in self.bound_ranges:
                measured.bounds[name] = magnitude_range(lower[first:stop], upper[first:stop])
        if len(numbers.priced):
            cost = np.zeros(tables.column_count)
            cost[tables.obj[InternalColumn.COL].to_numpy()] = tables.obj[InternalColumn.COEFFICIENT].to_numpy()
            cost[numbers.priced] = numbers.cost
            at = np.flatnonzero(cost)
            changed['obj'] = pl.DataFrame(
                {InternalColumn.COL: at.astype(np.int32), InternalColumn.COEFFICIENT: cost[at]},
                schema=tables.obj.schema,
            )
            measured.objective_range = magnitude_range(cost[at])
        if len(numbers.coefficients):
            values = self.pattern_values.copy()
            values[self.coefficient_at] = numbers.coefficients
            kept = values != 0
            rows, cols, values = self.pattern_rows[kept], self.pattern_cols[kept], values[kept]
            starts = np.zeros(tables.row_count + 1, dtype=np.int64)
            np.cumsum(np.bincount(as_index(rows), minlength=tables.row_count), out=starts[1:])
            changed['matrix'] = pl.DataFrame(
                {InternalColumn.COL: cols, InternalColumn.COEFFICIENT: values}, schema=tables.matrix.schema
            )
            changed['row_starts'] = starts
            measured.nonzeros = len(values)
            for name, first, stop in self.coefficient_ranges:
                measured.coefficients[name] = magnitude_range(values[starts[first] : starts[stop]])
        return replace(tables, **changed)  # pyrefly: ignore[bad-argument-type] each field keeps its type


#: One vector of numbers as ``(base, number_at, value_at, factor)``, which [`LinearUpdate`][] defines.
type Linear = tuple[Floats, Ints, Ints, Floats]


def _at_each(numbers: Linear, values: Floats) -> Floats:
    """*numbers* at each row of *values*, one row of numbers each; one past what a float holds is not finite."""
    base, number_at, value_at, factor = numbers
    sets, count = len(values), len(base)
    at = (np.arange(sets, dtype=np.int64)[:, None] * count + number_at).ravel()
    with np.errstate(over='ignore', invalid='ignore'):
        moved = np.bincount(as_index(at), weights=(values[:, value_at] * factor).ravel(), minlength=sets * count)
        return base + moved.reshape(sets, count)


@dataclass(frozen=True)
class RowTemplate:
    """The rows one label of a dimension gives one constraint over it, each number a base plus factors times the values at that label.

    A row stands at each coordinate of the constraint's other dimensions,
    row-major. ``rows`` and ``cols`` list every coefficient a label's rows
    may hold, by row and then by column, and ``sense`` is the one sense
    every row of the constraint has.
    """

    sense: pl.Series
    constant: Linear
    rows: Ints
    cols: np.ndarray[tuple[int, ...], np.dtype[np.int32]]
    coefficient: Linear

    def at(self, values: Floats, order: Ints) -> tuple[Floats, Ints, np.ndarray, Floats] | None:
        """The constraint's rows at *values*, one row of them a label, or ``None`` where a number is not finite, which a build refuses.

        ``order[label, row]`` is where the template's *row* at *label*
        stands among the constraint's rows.

        Returns:
            Each row's constant and its number of coefficients, then every
            coefficient's column and value, in row order. A coefficient at
            zero is left out, as a build leaves it.
        """
        constant, coefficient = _at_each(self.constant, values), _at_each(self.coefficient, values)
        if not (np.isfinite(constant).all() and np.isfinite(coefficient).all()):
            return None
        placed = np.empty(order.size, dtype=np.float64)
        placed[order.ravel()] = constant.ravel()
        kept = coefficient != 0
        rows = order[:, self.rows][kept]
        by_row = np.argsort(rows, kind='stable')
        cols = np.broadcast_to(self.cols, coefficient.shape)[kept][by_row]
        return placed, np.bincount(as_index(rows), minlength=order.size), cols, coefficient[kept][by_row]


@dataclass(frozen=True)
class Template:
    """The rows each label of ``dimension`` gives the constraints over it, which a label added to it is given without a build.

    Attributes:
        names: The parameters over the dimension ([`grows_by`][]), in the
            order their values at one label stand side by side.
        reads: Every other parameter those constraints read. The template
            holds what their values were when it was read.
        rows: Each constraint over the dimension to its rows.
    """

    dimension: str
    names: tuple[str, ...]
    reads: frozenset[str]
    rows: Mapping[str, RowTemplate]

    def values(self, attached: AttachedSources) -> Floats:
        """The values of ``names`` in *attached*, one row a label of the dimension: each name's at that label, in the row-major order of its other dimensions."""
        parts = []
        for name in self.names:
            dims = attached.program.parameters[name].dims
            sizes, axis = attached.positions(dims).sizes, dims.index(self.dimension)
            dense = attached.dense_values(name).to_numpy().reshape(sizes)
            parts.append(np.moveaxis(dense, axis, 0).reshape(sizes[axis], -1))
        return np.concatenate(parts, axis=1)


def with_column(table: pl.DataFrame, column: str, values: pl.Series) -> pl.DataFrame:
    """*table* with *values* as its *column*, in the type they have; it runs no query, which ``with_columns`` does."""
    return table.clone().replace_column(table.get_column_index(column), values.alias(column))


def with_values(table: pl.DataFrame, values: pl.Series) -> pl.DataFrame:
    """A parameter's *table* with *values* in place of its own, row by row."""
    return with_column(table, PublicColumn.VALUE, values)


def _whole(bound: Floats, inward: np.ufunc) -> Floats:
    """*bound* as a column of whole values takes it: the nearest whole number within 1e-6, else rounded *inward*."""
    with np.errstate(invalid='ignore'):
        nearest = np.rint(bound)
        return np.where(np.abs(bound - nearest) <= 1e-6, nearest, inward(bound))


def magnitude_range(*values: Floats) -> tuple[float, float] | None:
    """The smallest and largest finite nonzero magnitude among *values*, or ``None`` where there is none."""
    magnitudes = np.abs(np.concatenate(values))
    magnitudes = magnitudes[np.isfinite(magnitudes) & (magnitudes != 0)]
    return (float(magnitudes.min()), float(magnitudes.max())) if magnitudes.size else None
