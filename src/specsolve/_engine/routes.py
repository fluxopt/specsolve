"""The routes of a build: where each parameter's values land in the numbers a solver holds, worked out once and then followed.

A parameter an update moves is read as a *variable* by the query builder that
builds the matrix. A row's ``demand`` is then one linear term and its
``avail * cap`` one quadratic pair, so the ``(row, column, coefficient)`` the
builder gives names the number, the row of the parameter it reads and the
factor between them. Sums, lookups, shifts, windows and regions are the
builder's, which takes a variable through each already.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, fields, replace
from typing import TYPE_CHECKING, Any

import numpy as np
import polars as pl
from mathspec import program

from specsolve._collect import collected, in_memory
from specsolve._engine.assembly import (
    BuiltModel,
    constant_query,
    declares_quadratic,
    ordered_pair,
    placed,
    structural_parameters,
    without_zeros,
)
from specsolve._engine.conditions import Placement
from specsolve._engine.queries import QueryBuilder
from specsolve._engine.scope import Scope, join_on
from specsolve._engine.terms import Presence
from specsolve._names import InternalColumn, PublicColumn
from specsolve._sinks.tables import Place, Renumbered

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping, Sequence

    from specsolve._engine.assembly import Measured
    from specsolve._engine.terms import Term
    from specsolve._sinks.tables import Floats, Ints, Vector

#: The smallest and the largest magnitude, as [`Measured`][specsolve._engine.assembly.Measured] holds them.
type MagnitudeRange = tuple[float, float] | None


#: Numbers and what they hold beside a route's products, where nothing is.
NOTHING: tuple[Ints, Floats] = np.empty(0, dtype=np.int64), np.empty(0)


class UnroutableError(Exception):
    """A change of the parameters asked about moves more than numbers that are linear in their values."""


@dataclass(frozen=True, eq=False)
class Route:
    """The numbers at *place*, each *fixed* plus its share of ``scale * values[source]``.

    Attributes:
        entry: The variable or the constraint the numbers are of, ``None`` for the objective.
        place: Where they stand.
        source: The values each reads, by their place in the routed parameters end to end.
        scale: What each value is multiplied by.
        onto: Which number each product adds to, ``None`` where each is one number.
        fixed: What each number holds beside them, ``None`` where nothing.
        reads: The parameters it reads.
        others: The magnitude range of the entry's numbers that no route writes.
    """

    entry: str | None
    place: Place
    source: slice | Ints
    scale: float | Floats
    onto: Ints | None
    fixed: Floats | None
    reads: frozenset[str]
    others: MagnitudeRange

    def numbers(self, values: Floats) -> Floats:
        """The numbers *values* give."""
        out = values[self.source]
        if not isinstance(self.scale, float) or self.scale != 1.0:
            out = out * self.scale
        if self.onto is not None:
            out = np.bincount(self.onto, weights=out, minlength=self.place.indices.size)
        return out if self.fixed is None else out + self.fixed


class Routes:
    """Every route of the parameters *hot* through one build, and the values followed last."""

    def __init__(self, compiled: program.Program, standing: BuiltModel, hot: frozenset[str]) -> None:
        """Work out the routes of *hot* through *standing*, whose spec is *compiled*.

        Raises:
            UnroutableError: A parameter of *hot* that decides which coordinates
                exist, that is not a number, or that a number is not linear in;
                or a coefficient that is zero now, which the matrix leaves out.
        """
        attached = standing.attached
        if isinstance(standing.tables, Renumbered):
            standing.tables.settle()
        _refuse_what_decides_more_than_numbers(compiled, standing, hot)
        self.hot = hot
        self._base = standing.tables
        self._n_cols = standing.tables.column_count
        self._spans: dict[str, slice] = {}
        #: Each parameter's encoded table, as the build read it.
        self._tables: dict[str, pl.DataFrame] = {}
        placements, variables = dict(standing.variables), dict(attached.program.variables)
        parts: list[Floats] = [np.empty(0)]
        start = 0
        with in_memory():
            for name in sorted(hot):
                table = attached.parameters[name].pipe(collected)
                self._spans[name] = slice(start, start + table.height)
                self._tables[name] = table
                placements[name], variables[name] = self._as_variable(standing, name, table)
                parts.append(table.get_column(PublicColumn.VALUE).cast(pl.Float64).to_numpy())
                start += table.height
            self._values = np.concatenate(parts)
            scope = Scope(replace(attached.program, variables=variables), attached, placements)
            builder = QueryBuilder(scope, builds=True)
            through = (
                *self._through_bounds(standing, scope),
                *self._through_constraints(standing, builder),
                *self._through_the_objective(standing, builder),
            )
            self._routes = [route for route in through if route is not None]
        self._ranges = {
            route: _joined_range(route.others, _range(route.numbers(self._values))) for route in self._routes
        }

    def followed(self, standing: BuiltModel, measured: Measured, given: Mapping[str, pl.Series]) -> BuiltModel | None:
        """*standing* with the values *given* its parameters in place of theirs, and *measured* brought up to them.

        ``None``, with nothing changed, where a coefficient falls to zero, as the
        matrix then has another pattern, or a number overflows, which a build
        has the words for.
        """
        parts = [
            given[name].to_numpy().astype(np.float64, copy=False) if name in given else self._values[span]
            for name, span in self._spans.items()
        ]
        values = parts[0] if len(parts) == 1 else np.concatenate(parts)
        with np.errstate(over='ignore', invalid='ignore'):
            numbers = {route: route.numbers(values) for route in self._routes if not route.reads.isdisjoint(given)}
        if any(route.place.vector == 'coefficient' and not now.all() for route, now in numbers.items()):
            return None
        if not all(np.isfinite(now).all() for now in numbers.values()):
            return None
        self._values = values
        self._measure(measured, numbers)
        tables = standing.tables
        had = tables.numbers if isinstance(tables, Renumbered) else {}
        written = {**had, **{route.place: now for route, now in numbers.items()}}
        parameters = dict(standing.attached.parameters)
        for name, column in given.items():
            parameters[name] = with_values(self._tables[name], column).lazy()
        return replace(
            standing,
            attached=replace(standing.attached, parameters=parameters),
            tables=Renumbered(tables, self._base, written),
        )

    def _measure(self, measured: Measured, numbers: Mapping[Route, Floats]) -> None:
        """Bring *measured*'s ranges up to the new *numbers* of each route."""
        self._ranges |= {route: _joined_range(route.others, _range(now)) for route, now in numbers.items()}
        for route in numbers:
            entry, vector = route.entry, route.place.vector
            if entry is None:
                if vector == 'cost':
                    measured.objective_range = self._ranges[route]
            elif vector == 'constant':
                measured.constant[entry] = self._ranges[route]
            elif vector == 'coefficient':
                measured.coefficients[entry] = self._ranges[route]
            else:
                both = (r for x, r in self._ranges.items() if x.entry == entry and x.place.vector in ('lb', 'ub'))
                measured.bounds[entry] = _joined_range(*both)

    def _as_variable(self, standing: BuiltModel, name: str, table: pl.DataFrame) -> tuple[Placement, program.Variable]:
        """Parameter *name* as a variable with a column per row of *table*, numbered after every column built.

        Raises:
            UnroutableError: A scalar with no value.
        """
        attached = standing.attached
        dims, start = attached.program.parameters[name].dims, self._n_cols + self._spans[name].start
        absent = Scope(attached.program, attached, {}).absent(name)
        if not dims and not table.height:
            raise UnroutableError(f"'{name}' has no value")
        at = table.select(dims) if dims else pl.DataFrame({InternalColumn.UNIT: [0]})
        columns = pl.int_range(start, start + table.height, dtype=pl.Int64, eager=True).alias(InternalColumn.COL)
        present = Presence(at.lazy(), dims, of=('parameter', name)) if absent else None
        return (
            Placement(dims, at.with_columns(columns).lazy(), start, table.height, present),
            program.Variable(dims=dims, missing='absent' if absent else 0.0),
        )

    def _through_bounds(self, standing: BuiltModel, scope: Scope) -> Iterable[Route | None]:
        """The routes into the columns' bounds."""
        tables = standing.tables
        for name, v in standing.attached.program.variables.items():
            placement = standing.variables[name]
            routed: dict[Vector, program.Expression] = {
                side: e
                for side, e in (('lb', v.lower), ('ub', v.upper))
                if e is not None and program.parameters_of(e) & self.hot
            }
            if not placement.height or not routed:
                continue
            run = slice(placement.start, placement.start + placement.height)
            built: dict[Vector, Floats] = {
                'lb': tables.cols[InternalColumn.LB].to_numpy(),
                'ub': tables.cols[InternalColumn.UB].to_numpy(),
            }
            beside = _joined_range(*(_range(vector[run]) for side, vector in built.items() if side not in routed))
            for side, e in routed.items():
                if not isinstance(e, program.ParameterReference) or v.domain != 'continuous':
                    raise UnroutableError(f"a bound of '{name}' is looked up or rounded")
                values = scope.variables[e.name].table.rename({InternalColumn.COL: InternalColumn.SECOND_COL})
                read = join_on(placement.table, values, e.dims, 'inner').with_columns(
                    pl.lit(1.0).alias(InternalColumn.COEFFICIENT)
                )
                products = self._products([read], InternalColumn.COL, InternalColumn.SECOND_COL)
                yield self._route(name, side, products, NOTHING, built[side], run, beside=beside)

    def _through_constraints(self, standing: BuiltModel, builder: QueryBuilder) -> Iterable[Route | None]:
        """The routes into the rows' constants and the matrix."""
        tables, scope = standing.tables, builder.scope
        for name, c in standing.attached.program.constraints.items():
            placement = standing.constraints[name]
            if not placement.height or not program.parameters_of(c.lhs, c.rhs) & self.hot:
                continue
            if declares_quadratic(c):
                raise UnroutableError(f"'{name}' is quadratic")
            left, right = (builder.expression(self._read(e), name, admits_quadratic=True) for e in (c.lhs, c.rhs))
            terms = left - right
            linear = [placed(scope, placement, p) for p in terms.linear]
            run = slice(placement.start, placement.start + placement.height)
            products = self._products(linear, InternalColumn.ROW, InternalColumn.COL, sign=-1.0)
            query, _ = constant_query(scope, placement.table, terms.constant, c)
            fixed = _columns([query] if terms.constant else [], InternalColumn.ROW, InternalColumn.CONSTANT)
            built = tables.rows[InternalColumn.CONSTANT].to_numpy()
            yield self._route(name, 'constant', products, fixed, built, run)
            yield self._through_the_matrix(standing, name, placement, scope, linear, terms.quadratic)

    def _through_the_matrix(
        self,
        standing: BuiltModel,
        name: str,
        placement: Placement,
        scope: Scope,
        linear: Sequence[pl.LazyFrame],
        quadratic: Sequence[Term],
    ) -> Route | None:
        """The route into the coefficients of constraint *name*, each known by ``row * columns + column`` until it is found in the matrix.

        Raises:
            UnroutableError: A coefficient that is zero now.
        """
        tables = standing.tables
        entry = pl.col(InternalColumn.ROW) * self._n_cols
        pairs = [
            placed(scope, placement, p)
            .select(InternalColumn.ROW, *ordered_pair(), InternalColumn.COEFFICIENT)
            .with_columns(entry + pl.col(InternalColumn.SMALLER_COL))
            for p in quadratic
        ]
        products = self._products(pairs, InternalColumn.ROW, InternalColumn.LARGER_COL)
        alone = [
            table.filter(pl.col(InternalColumn.COL) < self._n_cols).with_columns(entry + pl.col(InternalColumn.COL))
            for table in linear
        ]
        fixed = _columns(alone, InternalColumn.ROW, InternalColumn.COEFFICIENT)
        starts = tables.row_starts[placement.start : placement.start + placement.height + 1]
        run = slice(int(starts[0]), int(starts[-1]))
        rows = np.repeat(np.arange(placement.start, placement.start + placement.height), np.diff(starts))
        entries = rows * self._n_cols + tables.matrix_columns[run]
        built = tables.matrix[InternalColumn.COEFFICIENT].to_numpy()
        return self._route(name, 'coefficient', products, fixed, built, run, entries=entries)

    def _through_the_objective(self, standing: BuiltModel, builder: QueryBuilder) -> Iterable[Route | None]:
        """The routes into the columns' costs and the objective's constant."""
        o, tables = standing.attached.program.objective, standing.tables
        if o is None or not program.parameters_of(o.expression) & self.hot:
            return
        if program.is_quadratic(o.expression):
            raise UnroutableError('the objective is quadratic')
        terms = builder.expression(self._read(o.expression), 'objective', admits_quadratic=True)
        linear = [without_zeros(p.table) for p in terms.linear]
        first = pl.lit(0, dtype=pl.Int64).alias(InternalColumn.ROW)
        products = self._products([t.with_columns(first) for t in linear], InternalColumn.ROW, InternalColumn.COL)
        constants = [p.table.with_columns(first) for p in terms.constant]
        fixed = _columns(constants, InternalColumn.ROW, InternalColumn.CONSTANT_TERM)
        built = np.array([tables.objective_constant])
        yield self._route(None, 'objective_constant', products, fixed, built, slice(0, 1))
        pairs = [without_zeros(p.table).select(*ordered_pair(), InternalColumn.COEFFICIENT) for p in terms.quadratic]
        products = self._products(pairs, InternalColumn.SMALLER_COL, InternalColumn.LARGER_COL)
        fixed = _columns(linear, InternalColumn.COL, InternalColumn.COEFFICIENT)
        yield self._route(None, 'cost', products, fixed, tables.dense_cost(), slice(0, self._n_cols))

    def _read(self, e: Any) -> Any:  # pyrefly: ignore[explicit-any] — a node in, the same kind of node out
        """*e* with each parameter of *hot* read as the variable of its name.

        Raises:
            UnroutableError: A product, a quotient or a power that is not linear in them, or a fill, which is no multiple of a value.
        """
        if isinstance(e, program.ParameterReference):
            return program.VariableReference(e.name, dims=e.dims) if e.name in self.hot else e
        if not program.parameters_of(e) & self.hot:
            return e
        refused = {
            program.Multiply: lambda: (
                program.parameters_of(e.left) & self.hot and program.parameters_of(e.right) & self.hot
            ),
            program.Divide: lambda: program.parameters_of(e.divisor) & self.hot,
            program.Power: lambda: True,
            program.Translate: lambda: e.fill,
            program.Join: lambda: e.fill,
        }
        if type(e) in refused and refused[type(e)]():
            raise UnroutableError(f'a {type(e).__name__} is not linear in {sorted(self.hot)}')
        if isinstance(e, program.Cases):
            return replace(e, regions=tuple(replace(r, value=self._read(r.value)) for r in e.regions))
        children = {f.name: getattr(e, f.name) for f in fields(e) if isinstance(getattr(e, f.name), program.Expression)}
        return replace(e, **{name: self._read(child) for name, child in children.items()})

    def _products(
        self, tables: Sequence[pl.LazyFrame], number: str, value: str, sign: float = 1.0
    ) -> tuple[Ints, Ints, Floats]:
        """The number, the routed value and the factor of each product in *tables*, from their columns *number* and *value*."""
        routed = [
            t.filter(pl.col(value) >= self._n_cols).select(
                pl.col(number).cast(pl.Int64),
                pl.col(value).cast(pl.Int64) - self._n_cols,
                pl.col(InternalColumn.COEFFICIENT).cast(pl.Float64) * sign,
            )
            for t in tables
        ]
        if not routed:
            return np.empty(0, np.int64), np.empty(0, np.int64), np.empty(0)
        read = pl.concat(routed).pipe(collected)
        return read[number].to_numpy(), read[value].to_numpy(), read[InternalColumn.COEFFICIENT].to_numpy()

    def _route(
        self,
        entry: str | None,
        vector: Vector,
        products: tuple[Ints, Ints, Floats],
        fixed: tuple[Ints, Floats],
        built: Floats,
        run: slice,
        *,
        entries: Ints | None = None,
        beside: MagnitudeRange = None,
    ) -> Route | None:
        """The route of *products* into *vector*, in the cheapest form that says them, or ``None`` of no product.

        Args:
            entry: The entry the numbers are of.
            vector: The vector they stand in.
            products: The number, the value and the factor of each.
            fixed: A number and what it holds beside its products, any count of times.
            built: The whole vector as built.
            run: The part of *built* that is *entry*'s.
            entries: What *products* and *fixed* call each number of *run*, ascending, where that is not its index.
            beside: The magnitude range of the entry's numbers in other vectors that no route writes.

        Raises:
            UnroutableError: A number missing from *entries*, or one the route does not give as it was built.
        """
        at, source, scale = products
        if not at.size:
            return None
        if np.any(np.diff(at) < 0):
            order = np.argsort(at, kind='stable')
            at, source, scale = at[order], source[order], scale[order]
        first = np.diff(at, prepend=-1) != 0
        onto = None if first.all() else np.cumsum(first) - 1
        at = at[first]
        reads = frozenset(n for n, span in self._spans.items() if np.any((source >= span.start) & (source < span.stop)))
        fixed_sums = _summed_onto(at, *fixed)
        if entries is not None:
            found = np.searchsorted(entries, at)
            if found[-1] >= entries.size or not np.array_equal(entries[found], at):
                raise UnroutableError(f"a coefficient of '{entry}' is zero")
            at = found + run.start
        others = np.ones(run.stop - run.start, dtype=bool)
        others[at - run.start] = False
        route = Route(
            entry,
            Place(vector, _as_run(at)),
            _as_run(source),
            float(scale[0]) if (scale == scale[0]).all() else scale,
            onto,
            fixed_sums if fixed_sums.any() else None,
            reads,
            _joined_range(beside, _range(built[run][others])),
        )
        summed = max(float(np.abs(self._values[source] * scale).max()), float(np.abs(fixed_sums).max()))
        if not np.allclose(route.numbers(self._values), built[at], rtol=1e-9, atol=1e-9 * summed):
            raise UnroutableError(f"the numbers of '{entry}' are not what its routes give")
        return route


def values_in_place(p: program.Parameter, given: object, last: pl.DataFrame) -> pl.Series | None:
    """A copy of the values of *given*, a source of *p*, where it is the table *last* with other finite values, row for row.

    A copy, as polars may hold an array of the caller's own memory, and the
    numbers are read from it as late as the next solve. ``None`` for any other
    source: the full read takes it, or says what is wrong with it.
    """
    if not isinstance(given, pl.DataFrame) or set(given.columns) != {*p.dims, PublicColumn.VALUE}:
        return None
    for d in p.dims:
        labels, had = given.get_column(d), last.get_column(d)
        if labels.dtype != had.dtype or not labels.equals(had):
            return None
    values = given.get_column(PublicColumn.VALUE)
    dtype = values.dtype
    if values.len() != last.height or dtype != last.get_column(PublicColumn.VALUE).dtype or not dtype.is_numeric():
        return None
    if values.null_count():
        return None
    copied = values.to_numpy(writable=True)
    return pl.Series(PublicColumn.VALUE, copied, dtype=dtype) if np.isfinite(copied).all() else None


def with_values(table: pl.DataFrame, values: pl.Series) -> pl.DataFrame:
    """*table* with *values* in its value column, in that column's type; no query, which would cost a short update most of its time."""
    at = table.get_column_index(PublicColumn.VALUE)
    dtype = table.to_series(at).dtype
    return table.clone().replace_column(at, values if values.dtype == dtype else values.cast(dtype))


def _refuse_what_decides_more_than_numbers(
    compiled: program.Program, standing: BuiltModel, hot: frozenset[str]
) -> None:
    """Refuse a parameter whose values decide a coordinate, an assumption or a filled row, or are not numbers.

    Each is asked of *compiled*, as written, since the standing build's
    program no longer names what the old data settled.

    Raises:
        UnroutableError: Naming the parameter.
    """
    built = standing.attached
    assumed = {
        name
        for a in compiled.assumptions.values()
        for condition in (a.holds, a.where)
        if condition is not None
        for name in condition.names_read
    }
    refused = structural_parameters(compiled) | assumed | built.given.keys()
    for name in hot:
        p = built.program.parameters.get(name)
        if name in refused or p is None or p.dtype not in ('float', 'int'):
            raise UnroutableError(f"'{name}' decides more than numbers")


def _columns(tables: Sequence[pl.LazyFrame], number: str, value: str) -> tuple[Ints, Floats]:
    """The columns *number* and *value* of *tables*, stacked; empty without one."""
    if not tables:
        return NOTHING
    read = pl.concat(t.select(pl.col(number).cast(pl.Int64), pl.col(value).cast(pl.Float64)) for t in tables)
    stacked = read.pipe(collected)
    return stacked[number].to_numpy(), stacked[value].to_numpy()


def _as_run(indices: Ints) -> slice | Ints:
    """*indices*, at least one, as a slice where they are consecutive: numpy reads and writes through one without a copy."""
    return slice(int(indices[0]), int(indices[-1]) + 1) if (np.diff(indices) == 1).all() else indices


def _summed_onto(at: Ints, number: Ints, value: Floats) -> Floats:
    """Each *value* summed onto its *number*'s place in *at*, ascending; a number *at* lacks is left out."""
    place = np.minimum(np.searchsorted(at, number), at.size - 1)
    there = at[place] == number
    return np.bincount(place[there], weights=value[there], minlength=at.size)


def _range(numbers: Floats) -> MagnitudeRange:
    """The smallest and largest finite nonzero magnitude in *numbers*, in numpy, as an update asks it of one short vector."""
    if not numbers.size:
        return None
    low, high = float(numbers.min()), float(numbers.max())
    if low > 0 and high < math.inf:
        return low, high
    magnitudes = np.abs(numbers)
    if magnitudes.min() == 0 or not math.isfinite(magnitudes.max()):
        magnitudes = magnitudes[(magnitudes > 0) & np.isfinite(magnitudes)]
    return (float(magnitudes.min()), float(magnitudes.max())) if magnitudes.size else None


def _joined_range(*ranges: MagnitudeRange) -> MagnitudeRange:
    """The range that spans each of *ranges* that holds a number."""
    known = [r for r in ranges if r is not None]
    return (min(low for low, _ in known), max(high for _, high in known)) if known else None
