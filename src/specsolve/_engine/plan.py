"""An update of numbers alone: how a model's numbers follow a set of parameters, worked out once and applied to every update after it.

A bound, a constant, a cost or a linear coefficient that reads a parameter
is a number plus a weighted sum of that parameter's values, so long as the
parameter decides no coordinate and stands under no divisor, power or
second parameter of the set ([`plannable`][]). The objective's constant
alone may also hold products of two such values. A [`Plan`][] holds those
weights for a standing build;
[`planned`][specsolve._engine.assembly.planned] reads them off the program
with each parameter rewritten as a variable ([`lifted`][]), where a
variable's coefficient is the weight. From then on new values are a
[`Stamp`][]: arithmetic on arrays, with no query.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, fields, replace
from typing import TYPE_CHECKING

import numpy as np
import polars as pl
from mathspec import program

from specsolve import _sinks as sinks
from specsolve._engine.attaching import specialized_on, wheres_and_regions
from specsolve._names import InternalColumn, PublicColumn
from specsolve._sinks.tables import as_index

if TYPE_CHECKING:
    from collections.abc import Collection, Mapping

    from mathspec.program import Program

    from specsolve._attached import AttachedSources
    from specsolve._engine.assembly import Measured
    from specsolve._sinks.tables import Floats, Ints


def plannable(compiled: Program, names: Collection[str]) -> bool:
    """Whether a [`Plan`][] can follow an update of the parameters *names* and nothing else.

    Each is a parameter of numbers, which
    [`renumbered`][specsolve._sources.renumbered] settles, and decides no
    coordinate: none is read by a ``where`` or a region ([`specialized_on`][]), or is a shift's or a
    window's amount. None is read by an assumption, which only a build
    checks. Every term that reads one is of degree one
    in them and of degree two at most with its variables, which rules out a
    divisor, a power and a nonzero fill over one. The objective may also
    multiply two of them where no variable stands beside them, which moves
    its constant alone. A quadratic constraint reads none, since a sink
    takes that row whole.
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
    since a row added before a quadratic one renumbers it. A [`Plan`][] can
    follow the parameters ([`plannable`][]), which is what a [`Template`][]
    is read off.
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
    return names if plannable(compiled, names) else None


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

    ``(0, 3)`` stands for a term no weight describes: one of *names* under a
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


def lifted(compiled: Program, names: Collection[str]) -> Program:
    """*compiled* with each parameter of *names* a free variable of the same name wherever a constraint or the objective reads it.

    A build of such an entry then holds how its numbers move with the
    parameter's values. The variable's coefficient in a row is the weight of
    the value in what stands against the row's constant, and its product
    with a variable of *compiled* is the weight in that variable's
    coefficient. A bound still reads the parameter.
    """
    variables = dict(compiled.variables) | {
        name: program.Variable(dims=compiled.parameters[name].dims) for name in names
    }
    constraints = {
        name: replace(c, lhs=_lifted(c.lhs, names), rhs=_lifted(c.rhs, names))
        for name, c in compiled.constraints.items()
    }
    o = compiled.objective
    objective = None if o is None else replace(o, expression=_lifted(o.expression, names))
    return replace(compiled, variables=variables, constraints=constraints, objective=objective)


def _lifted(e: program.Expression, names: Collection[str]) -> program.Expression:
    """*e* with each read of a parameter of *names* a read of the variable of that name."""
    if isinstance(e, program.ParameterReference):
        return program.VariableReference(e.name, dims=e.dims) if e.name in names else e
    if isinstance(e, program.Cases):
        return replace(e, regions=tuple(program.Region(r.when, _lifted(r.value, names)) for r in e.regions))
    children = {
        f.name: _lifted(value, names) for f in fields(e) if isinstance(value := getattr(e, f.name), program.Expression)
    }
    return replace(e, **children) if children else e  # pyrefly: ignore[bad-argument-type] each field keeps its node type


@dataclass(frozen=True)
class Affine:
    """Numbers that each are a constant plus a weighted sum of parameter values.

    Number ``i`` is ``base[i]`` plus ``weight[k] * values[value[k]]`` over
    every ``k`` whose ``number[k]`` is ``i``.
    """

    base: Floats
    number: Ints
    value: Ints
    weight: Floats

    @classmethod
    def fixed(cls, base: Floats) -> Affine:
        """*base*, moved by no value."""
        none = np.empty(0, dtype=np.int64)
        return cls(base, none, none, np.empty(0, dtype=np.float64))

    def at(self, values: Floats) -> Floats:
        """The numbers at *values*; one past what a float holds is not finite, which [`Plan.stamp`][specsolve._engine.plan.Plan.stamp] reads."""
        with np.errstate(over='ignore', invalid='ignore'):
            moved = np.bincount(
                as_index(self.number), weights=self.weight * values[self.value], minlength=len(self.base)
            )
            return self.base + moved

    def at_each(self, values: Floats) -> Floats:
        """The numbers at each row of *values*, one row of numbers each."""
        sets, count = len(values), len(self.base)
        number = (np.arange(sets, dtype=np.int64)[:, None] * count + self.number).ravel()
        with np.errstate(over='ignore', invalid='ignore'):
            weights = (values[:, self.value] * self.weight).ravel()
            return self.base + np.bincount(as_index(number), weights=weights, minlength=sets * count).reshape(
                sets, count
            )


@dataclass(frozen=True)
class Stamp:
    """Every number a [`Plan`][] follows, at one set of parameter values: one array per array of solver indices the plan holds."""

    values: Floats
    constant: Floats
    lower: Floats
    upper: Floats
    cost: Floats
    coefficient: Floats
    objective_constant: float


@dataclass(frozen=True)
class Plan:
    """How the numbers of a standing build follow the values of the parameters ``names``.

    The values of every name stand in one array, each name's at its
    ``spans`` entry in the order its attached table lists them, which
    ``keys`` holds. Every number that reads one is listed once, beside its
    solver index, and a number listed nowhere keeps what the build gave it.

    Attributes:
        rows: The solver row of each constant, with its place in the
            ``rows`` table, its [`SENSE_CODES`][specsolve._sinks.tables.SENSE_CODES]
            code and the constant itself beside it.
        bounded: The columns with a bound that reads a name, with both
            bounds of each and whether it takes whole values beside it.
        priced: The columns whose cost reads a name.
        objective_products: The products of two values in the objective's
            constant, as the place of each value and the weight of their
            product.
        coefficient_rows: The row of each linear coefficient that reads a
            name, with its column, the coefficient, and its place in the
            pattern beside it.
        pattern_rows: The matrix of the build as ``(row, column, value)`` in
            row-major order, with a zero wherever a coefficient listed here
            has no entry in it; empty where no coefficient is listed.
        constant_ranges: ``(constraint, first, stop)`` over the ``rows``
            table for each constraint with a constant listed, which
            [`stamped`][] measures again; ``coefficient_ranges`` is the same
            over the solver rows and ``bound_ranges`` over the columns.
    """

    names: frozenset[str]
    spans: Mapping[str, tuple[int, int]]
    keys: Mapping[str, pl.DataFrame]
    rows: Ints
    rows_at: Ints
    sense: np.ndarray[tuple[int, ...], np.dtype[np.uint8]]
    constant: Affine
    bounded: Ints
    whole: np.ndarray[tuple[int, ...], np.dtype[np.bool_]]
    lower: Affine
    upper: Affine
    priced: Ints
    cost: Affine
    coefficient_rows: Ints
    coefficient_cols: Ints
    coefficient_at: Ints
    coefficient: Affine
    objective_constant: Affine
    objective_products: tuple[Ints, Ints, Floats]
    pattern_rows: Ints
    pattern_cols: np.ndarray[tuple[int, ...], np.dtype[np.int32]]
    pattern_values: Floats
    constant_ranges: tuple[tuple[str, int, int], ...]
    coefficient_ranges: tuple[tuple[str, int, int], ...]
    bound_ranges: tuple[tuple[str, int, int], ...]

    def values(self, new: Mapping[str, pl.Series], last: Stamp | None) -> Floats:
        """The values of every name: *new*'s for the names it holds, each in the order of its name's ``keys``, and *last*'s for the rest, or the build's own where it has no stamp yet."""
        if last is None:
            values = np.concatenate(
                [table[PublicColumn.VALUE].cast(pl.Float64).to_numpy() for table in self.keys.values()]
            )
        else:
            values = last.values.copy()
        for name, series in new.items():
            first, stop = self.spans[name]
            values[first:stop] = series.cast(pl.Float64).to_numpy()
        return values

    def attached(self, attached: AttachedSources, new: Mapping[str, pl.Series]) -> AttachedSources:
        """*attached* with *new*'s values in place of those of the names it holds."""
        tables = {name: with_column(self.keys[name], PublicColumn.VALUE, series).lazy() for name, series in new.items()}
        return replace(attached, parameters={**attached.parameters, **tables})

    def stamp(self, values: Floats) -> Stamp | None:
        """Every number at *values*, or ``None`` where a constant, a cost or a coefficient is not finite, which a build refuses.

        A bound of a column that takes whole values is rounded as a build
        rounds it ([`_bounds`][specsolve._engine.assembly.Assembly._bounds]).
        """
        constant, cost, coefficient = (affine.at(values) for affine in (self.constant, self.cost, self.coefficient))
        one, other, weight = self.objective_products
        with np.errstate(over='ignore', invalid='ignore'):
            products = float((weight * values[one] * values[other]).sum())
        objective_constant = float(self.objective_constant.at(values)[0]) + products
        if not (math.isfinite(objective_constant) and all(np.isfinite(v).all() for v in (constant, cost, coefficient))):
            return None
        lower, upper = self.lower.at(values), self.upper.at(values)
        if self.whole.any():
            lower = np.where(self.whole, _whole(lower, np.ceil), lower)
            upper = np.where(self.whole, _whole(upper, np.floor), upper)
        return Stamp(
            values=values,
            constant=constant,
            lower=lower,
            upper=upper,
            cost=cost,
            coefficient=coefficient,
            objective_constant=objective_constant,
        )

    def stamped(self, tables: sinks.SinkTables, stamp: Stamp, measured: Measured) -> sinks.SinkTables:
        """*tables*, the build's or an earlier stamp's of this plan, with *stamp*'s numbers; *measured* takes the ranges that moved.

        A coefficient at zero leaves the matrix and one that leaves zero
        enters it, as a build writes them.
        """
        changed: dict[str, object] = {'objective_constant': stamp.objective_constant}
        if len(self.rows):
            constant = tables.rows[InternalColumn.CONSTANT].to_numpy().copy()
            constant[self.rows_at] = stamp.constant
            changed['rows'] = with_column(tables.rows, InternalColumn.CONSTANT, pl.Series(constant))
            for name, first, stop in self.constant_ranges:
                measured.constant[name] = magnitude_range(constant[first:stop])
        if len(self.bounded):
            lower, upper = (tables.cols[c].to_numpy().copy() for c in (InternalColumn.LB, InternalColumn.UB))
            lower[self.bounded], upper[self.bounded] = stamp.lower, stamp.upper
            bounded = with_column(tables.cols, InternalColumn.LB, pl.Series(lower))
            changed['cols'] = with_column(bounded, InternalColumn.UB, pl.Series(upper))
            for name, first, stop in self.bound_ranges:
                measured.bounds[name] = magnitude_range(lower[first:stop], upper[first:stop])
        if len(self.priced):
            cost = np.zeros(tables.column_count)
            cost[tables.obj[InternalColumn.COL].to_numpy()] = tables.obj[InternalColumn.COEFFICIENT].to_numpy()
            cost[self.priced] = stamp.cost
            at = np.flatnonzero(cost)
            changed['obj'] = pl.DataFrame(
                {InternalColumn.COL: at.astype(np.int32), InternalColumn.COEFFICIENT: cost[at]},
                schema=tables.obj.schema,
            )
            measured.objective_range = magnitude_range(cost[at])
        if len(self.coefficient_rows):
            values = self.pattern_values.copy()
            values[self.coefficient_at] = stamp.coefficient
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

    def moved(self, sent: Stamp | None, now: Stamp) -> sinks.Moved:
        """What a solver that holds *sent* is sent to hold *now*: every number that differs, or every one listed where it holds no stamp."""

        def differing(*pairs: tuple[Floats, Floats]) -> Ints | slice:
            if sent is None:
                return slice(None)
            return np.flatnonzero(np.any([before != after for before, after in pairs], axis=0))

        was = now if sent is None else sent
        constant = differing((was.constant, now.constant))
        bound = differing((was.lower, now.lower), (was.upper, now.upper))
        cost = differing((was.cost, now.cost))
        coefficient = differing((was.coefficient, now.coefficient))
        return sinks.Moved(
            bounded=self.bounded[bound],
            lower=now.lower[bound],
            upper=now.upper[bound],
            priced=self.priced[cost],
            cost=now.cost[cost],
            rows=self.rows[constant],
            sense=self.sense[constant],
            constant=now.constant[constant],
            coefficient_rows=self.coefficient_rows[coefficient],
            coefficient_cols=self.coefficient_cols[coefficient],
            coefficients=now.coefficient[coefficient],
        )


@dataclass(frozen=True)
class RowTemplate:
    """The rows one label of a dimension gives one constraint over it, as they follow the values at that label.

    A row stands at each coordinate of the constraint's other dimensions,
    row-major. ``rows`` and ``cols`` list every coefficient a label's rows
    may hold, by row and then by column, and ``sense`` is the one sense
    every row of the constraint has.
    """

    sense: pl.Series
    constant: Affine
    rows: Ints
    cols: np.ndarray[tuple[int, ...], np.dtype[np.int32]]
    coefficient: Affine

    def at(self, values: Floats, order: Ints) -> tuple[Floats, Ints, np.ndarray, Floats] | None:
        """The constraint's rows at *values*, one row of them a label, or ``None`` where a number is not finite, which a build refuses.

        ``order[label, row]`` is where the template's *row* at *label*
        stands among the constraint's rows.

        Returns:
            Each row's constant and its number of coefficients, then every
            coefficient's column and value, in row order. A coefficient at
            zero is left out, as a build leaves it.
        """
        constant, coefficient = self.constant.at_each(values), self.coefficient.at_each(values)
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
    """*table* with *values* as its *column*, in the type the column has; it runs no query, which ``with_columns`` does."""
    dtype = table.get_column(column).dtype
    return table.clone().replace_column(table.get_column_index(column), values.cast(dtype).alias(column))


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
