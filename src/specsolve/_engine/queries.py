"""Program → polars, lazily: nothing is read or executed here.

Column conventions, relied on by the engine:

===================  ==========================================
table                columns
===================  ==========================================
dimension table      ``InternalColumn.LABEL``, ``POSITION``
mapping table        its columns, each under its own name; null where a mapping gives none
parameter table      ``dims…``, ``value``
variable table       ``dims…``, ``InternalColumn.COL``
===================  ==========================================

A term's columns are in ``terms.py``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Literal, assert_never

import polars as pl
from mathspec import program

from specsolve._collect import collected, collected_all
from specsolve._engine.conditions import admitted, narrowed, query_condition
from specsolve._engine.scope import Scope, join_on, missing_value
from specsolve._engine.tables import mapping, shift_keys, table_join, translate_term, window_term
from specsolve._engine.terms import (
    ExpressionTerms,
    Presence,
    Term,
    Values,
    acted_along,
    combined,
    constant_scalar,
    fan_in,
    map_terms,
    presences_of,
    propagate_absence,
    refuse_a_term_without_the_dims,
    spread_term,
    where_present,
    with_written,
)
from specsolve._messages import negative_window_message
from specsolve._names import InternalColumn, PublicColumn
from specsolve.errors import DataError, SpecsolveError

if TYPE_CHECKING:
    from collections.abc import Callable, Collection, Mapping, Sequence

    from specsolve._engine.conditions import Placement


def _totalled(p: Term) -> pl.LazyFrame:
    """Constant term *p* added up per coordinate, null where any row is: a null is a divisor's gap, kept for the refusal."""
    total = (
        pl.when(pl.col(InternalColumn.CONSTANT_TERM).is_null().any())
        .then(None)
        .otherwise(pl.col(InternalColumn.CONSTANT_TERM).sum())
        .alias(InternalColumn.CONSTANT_TERM)
    )
    return p.table.group_by(p.dims).agg(total) if p.dims else p.table.select(total)


def _collected_in_memory(terms: ExpressionTerms) -> ExpressionTerms:
    """*terms* with every table they read, presences, regions and claims included, collected in one pass, a shared one once.

    Of a term's table its numbers alone are collected, so the term holds no
    factor after: a build reads no place, and what reads the places of an
    entry forms its terms with nothing collected here.
    """
    tables: dict[int, pl.LazyFrame] = {}
    for p in terms.every:
        tables.setdefault(id(p.table), p.table.select(*p.dims, *p.numbers))
        for x in (*p.presences, *p.regions):
            tables.setdefault(id(x.table), x.table)
            for u in x.unclaimed:
                tables.setdefault(id(u.table), u.table)
    kept = dict(zip(tables, (frame.lazy() for frame in collected_all(list(tables.values()))), strict=True))

    def gathered(x: Presence) -> Presence:
        return replace(x, table=kept[id(x.table)], unclaimed=tuple(gathered(u) for u in x.unclaimed))

    return map_terms(
        terms,
        lambda p: replace(
            p,
            table=kept[id(p.table)],
            presences=tuple(gathered(x) for x in p.presences),
            regions=tuple(gathered(x) for x in p.regions),
        ).with_factors(()),
    )


def _refuse_a_negative_window(scope: Scope, width: str) -> None:
    """Refuse a ``sum_back`` whose named *width* holds a negative value: a window counts positions.

    Raises:
        DataError: Naming the parameter and its negative values.
    """
    widths = scope.attached.parameters[width].select(pl.col(PublicColumn.VALUE))
    negative = widths.filter(pl.col(PublicColumn.VALUE) < 0).unique().sort(PublicColumn.VALUE).pipe(collected)
    if negative.height:
        raise DataError(negative_window_message(width, negative[PublicColumn.VALUE].to_list()))


def _read_by_row(
    constants: tuple[Term, ...], operand: program.Expression, changed: Collection[str] | None
) -> tuple[Term, ...]:
    """*constants* of *operand* as a product takes them: each that a query derived collected and read by row.

    Its values are derived from the parameters *operand* reads and from none
    other, so they stand where none of those is among *changed*, the
    builder's.
    """
    reads = program.parameters_of(operand)
    stands = changed is not None and reads.isdisjoint(changed)
    return tuple(p if p.literal or p.factors else p.read_by_row(reads, stands=stands) for p in constants)


def _one_coefficient(terms: tuple[Term, ...]) -> tuple[Term, ...]:
    """Constant *terms* over one set of dimensions and no presence added up to one term, else *terms* as they are.

    Multiplied as they stand, each pairs with every variable term of the other
    factor: ``bp_x - shift(bp_x)`` doubles a chord row's terms.
    """
    if len(terms) < 2:
        return terms
    dims = terms[0].dims
    if any(set(p.dims) != set(dims) or p.presences for p in terms):
        return terms
    stacked = Term(dims, pl.concat([p.table.select(*dims, InternalColumn.CONSTANT_TERM) for p in terms]), 'constant')
    parameters = frozenset[str]().union(*(p.parameters for p in terms))
    return (Term(dims, _totalled(stacked), 'constant', parameters=parameters),)


def _constant_products(a: ExpressionTerms, b: ExpressionTerms) -> tuple[Term, ...]:
    """Every constant term of *a* times every one of *b*, one by one, as the coverage check reads them term by term.

    A product owes a factor's parameters only where the other factor carries
    no variable.
    """
    a_carrying, b_carrying = bool(a.linear or a.quadratic), bool(b.linear or b.quadratic)
    return tuple(
        replace(
            combined(x, c),
            parameters=(frozenset() if b_carrying else x.parameters) | (frozenset() if a_carrying else c.parameters),
        )
        for x in a.constant
        for c in b.constant
    )


@dataclass(frozen=True)
class Solution:
    """What a solve left, for a read: ``dual`` is ``None`` where it left none, and ``no_duals`` then says why."""

    primal: pl.Series
    dual: pl.Series | None
    constraints: Mapping[str, Placement]
    no_duals: str | None


@dataclass(frozen=True)
class QueryBuilder:
    """Program nodes as polars queries over the model's tidy tables.

    ``solution`` is set on a read's builder alone: every variable and dual is
    a value there. ``builds`` is set on a build's alone: a build places a term
    by its own dimensions, so one that holds nothing can be left out, where a
    read takes its dimensions from its terms. ``shared`` names the expressions
    a build reads more than once, collected into memory once built.
    ``changed`` is set on the builder that forms the terms of an entry a
    standing build holds: the parameters with other values than that build
    read. Values derived from none of them are the ones it holds, and are not
    collected again.
    """

    scope: Scope
    solution: Solution | None = None
    builds: bool = False
    shared: frozenset[str] = frozenset()
    changed: Collection[str] | None = field(default=None, compare=False)
    _sparse_dims: dict[str, tuple[str, ...]] = field(default_factory=dict, compare=False, repr=False)
    _collected_terms: dict[str, ExpressionTerms] = field(default_factory=dict, compare=False, repr=False)
    _parameter_terms: dict[str, Term] = field(default_factory=dict, compare=False, repr=False)
    _named_terms: dict[tuple[str, bool, bool], ExpressionTerms] = field(default_factory=dict, compare=False, repr=False)

    def bounds(self, table: pl.LazyFrame, variable: str, v: program.Variable) -> pl.LazyFrame:
        """*table* with ``lb``/``ub`` columns for *variable*, declared as *v*.

        A bound with a row at every coordinate of a dense variable, over its
        dimensions in their order, is read by position: both list the
        coordinates in position order. Every other bound is joined.
        """
        placement, attached = self.scope.variables[variable], self.scope.attached
        named = (e.name for e in (v.lower, v.upper) if isinstance(e, program.ParameterReference))
        columns = {name: InternalColumn.BOUND_PARAMETER.of(i) for i, name in enumerate(dict.fromkeys(named))}
        for name, alias in columns.items():
            dims = tuple(self.scope.program.parameters[name].dims)
            if placement.dense and dims == placement.dims and attached.is_dense(name):
                table = table.with_columns(attached.dense_values(name).alias(alias))
            else:
                subject = f"bound parameter '{name}' of variable '{variable}'"
                table = self.scope.parameter_join(table, name, v.dims, alias, subject, maintain_order='left')
        looked: dict[tuple[object, ...], str] = {}
        for e in (v.lower, v.upper):
            if isinstance(e, program.Join) and (key := _bound_key(e)) not in looked:
                looked[key] = InternalColumn.BOUND_PARAMETER.of(len(columns) + len(looked))
                table = self._looked_up(table, looked[key], e)

        def bound(e: program.Expression | None, open_side: float) -> pl.Expr:
            if isinstance(e, program.Join):
                read = pl.col(looked[_bound_key(e)]).cast(pl.Float64)
                return read.fill_null(open_side if e.fill is None else e.fill)
            if e is None:
                return pl.lit(open_side, dtype=pl.Float64)
            if isinstance(e, program.Constant):
                return pl.lit(float(e.value), dtype=pl.Float64)
            if isinstance(e, program.ParameterReference):
                read = pl.col(columns[e.name]).cast(pl.Float64)
                if self.scope.absent(e.name):
                    return read.fill_null(open_side)
                fill = missing_value(self.scope.program, e.name)
                return read if fill is None else read.fill_null(float(fill))
            msg = f"unsupported node {type(e).__name__} in bounds of variable '{variable}'"
            raise AssertionError(msg)

        return table.with_columns(
            bound(v.lower, -math.inf).alias(InternalColumn.LB), bound(v.upper, math.inf).alias(InternalColumn.UB)
        )

    def _looked_up(self, table: pl.LazyFrame, alias: str, at: program.Join) -> pl.LazyFrame:
        """*table* with the bound ``at(parameter, by=…)`` reads under *alias*, null where the lookup reaches no row.

        A missing row of the parameter that a number stands in for is filled
        before the lookup: left sparse, the lookup would reach nothing there
        and read the side as open.
        """
        assert isinstance(at.operand, program.ParameterReference), 'a bound looks up a parameter and nothing else'
        name = at.operand.name
        dims = self.scope.program.parameters[name].dims
        values = self.scope.attached.parameters[name].select(*dims, pl.col(PublicColumn.VALUE).alias(alias))
        fill = missing_value(self.scope.program, name)
        if fill is not None and not self.scope.attached.is_dense(name):
            values = join_on(self.scope.product(dims).select(*dims), values, dims, 'left').with_columns(
                pl.col(alias).fill_null(float(fill))
            )
        read, over = table_join(values, mapping(self.scope.attached.tables, at.columns), at.columns, dims, (alias,))
        return join_on(table, read, over, 'left', maintain_order='left')

    def expression(
        self, expr: program.Expression, context: str, *, admits_quadratic: bool = False, reported: bool = False
    ) -> ExpressionTerms:
        """*expr*'s terms, *context* naming it in a message.

        *admits_quadratic* says whether the position may hold a product of two
        variables. *reported* is set by a read, where a quotient is absent
        wherever its divisor is zero. The asserts back ``mathspec.degree`` up.
        No join maintains order; a table's reader verifies it.
        """
        return _ExpressionQuery(self, context, admits_quadratic, reported).terms(expr)

    def parameter_term(self, name: str) -> Term:
        """[`_parameter_term`][] of *name* read by row, the same term at every read, so its values are collected once."""
        if name not in self._parameter_terms:
            stands = self.changed is not None and name not in self.changed
            self._parameter_terms[name] = self._parameter_term(name).read_by_row(frozenset({name}), name, stands=stands)
        return self._parameter_terms[name]

    def parameter_values(self, name: str) -> Values:
        """The values of parameter *name* as attached, as a term that reads it by row holds them."""
        dims = self.scope.program.parameters[name].dims
        value = pl.col(PublicColumn.VALUE).cast(pl.Float64).alias(InternalColumn.CONSTANT_TERM)
        table = self.scope.attached.parameters[name].select(*dims, value).pipe(collected)
        return Values(table, dims, frozenset({name}), name)

    def _parameter_term(self, name: str) -> Term:
        """A parameter as a constant term, present only at its rows under ``missing: absent``.

        The presence is keyed by the dimensions the rows leave a gap along: one
        keyed by a dimension the rows are complete along is that many times
        larger, and a ``cases:`` region widens it to the full product. A
        coordinate has one row, so rows that number the distinct keys of the
        rest times a dimension's size cover that dimension.
        """
        dims = self.scope.program.parameters[name].dims
        table = self.scope.attached.parameters[name].select(
            *dims, pl.col(PublicColumn.VALUE).cast(pl.Float64).alias(InternalColumn.CONSTANT_TERM)
        )
        present = (
            table.select(*dims)
            if dims
            else table.select(pl.col(InternalColumn.CONSTANT_TERM).is_not_null().alias(InternalColumn.PRESENT))
        )
        presences = ()
        if self.scope.absent(name):
            if name not in self._sparse_dims:
                keys, rows = list(dims), self.scope.attached.parameter_rows[name]
                for d in reversed(dims):
                    rest = [k for k in keys if k != d]
                    if not rest:
                        continue
                    distinct = present.select(rest).unique().select(pl.len()).pipe(collected).item()
                    if distinct * self.scope.attached.dimensions[d].size == rows:
                        keys, rows = rest, distinct
                self._sparse_dims[name] = tuple(keys)
            keys = self._sparse_dims[name]
            rows = present if keys == dims else present.select(*keys).unique()
            presences = (Presence(rows, keys, of=('parameter', name)),)
        return Term(dims, table, 'constant', presences=presences, parameters=frozenset({name}))

    def _variable_term(self, name: str) -> Term:
        """A variable as a linear term, or at a read as its primal, a constant term with the linear term's presence.

        Only a ``missing: absent`` variable carries its placement's presence.
        Read under a numeric ``missing:``, it is filled over the full product:
        a nonlinear read such as ``0.5 ** x`` tells a value from no row.
        """
        placement, entry = self.scope.variables[name], self.scope.program.variables[name]
        dims = placement.dims
        presences = () if placement.present is None or entry.missing != 'absent' else (placement.present,)
        if self.solution is None:
            table = placement.table.select(
                *dims, InternalColumn.COL, pl.lit(1.0, dtype=pl.Float64).alias(InternalColumn.COEFFICIENT)
            )
            return Term(dims, table, 'linear', presences=presences).as_signed_variable(name, 1.0)
        keys = dims or (InternalColumn.UNIT,)
        share = self.solution.primal.slice(placement.start, placement.height).alias(InternalColumn.CONSTANT_TERM)
        rows = placement.table.select(*keys).with_columns(share)
        if not placement.dense and not isinstance(entry.missing, str):
            everywhere = self.scope.product(dims).select(*keys)
            filled = pl.col(InternalColumn.CONSTANT_TERM).fill_null(float(entry.missing))
            rows = join_on(everywhere, rows, keys, 'left').with_columns(filled)
        return Term(dims, rows.select(*dims, InternalColumn.CONSTANT_TERM), 'constant', presences=presences)

    def _added_up(
        self, terms: ExpressionTerms, operand: program.Expression, *, absent: Literal['zero', 'spreads']
    ) -> ExpressionTerms:
        """*terms* as one constant term with one value per coordinate: a divisor, or a power's base or exponent.

        A sum reaches ``/`` and ``**`` still holding a row per summed term, and
        addition does not distribute over them, so both are added up first. At
        a build, *absent* is what a parameter with no row adds
        ([`summed_onto`][]); at a read a gap stays null, reported rather than
        divided by an invented zero. A term under a ``cases:`` region is added
        up even alone, so a region worth zero, which builds no term, reads zero
        rather than a gap. An operand carrying a variable passes through, for
        the assert behind it.
        """
        if terms.linear or terms.quadratic:
            return terms
        constant = terms.constant
        if len(constant) == 1 and not constant[0].regions:
            if all(fan_in(node) == 'one-to-one' for node in program.walk(operand)):
                return terms
            return ExpressionTerms((replace(constant[0], table=_totalled(constant[0])),))
        dims, presences = self.scope.spanned(constant), presences_of(constant)
        rows = where_present(self.scope.product(dims), presences)
        added = self.summed_onto(constant, rows, absent='gap' if self.solution is not None else absent)
        parameters = frozenset[str]().union(*(p.parameters for p in constant))
        return ExpressionTerms((Term(dims, added, 'constant', presences=tuple(presences), parameters=parameters),))

    def summed_onto(
        self, terms: Sequence[Term], rows: pl.LazyFrame, *, absent: Literal['zero', 'gap', 'spreads']
    ) -> pl.LazyFrame:
        """Constant *terms* added per coordinate onto *rows*, one per coordinate they span: its columns, then ``InternalColumn.CONSTANT_TERM``.

        *absent* is what a term with no value adds: ``zero``; ``gap``, null
        where no term has one; ``spreads``, null where any term has none inside
        its ``cases:`` regions. Outside them a term reads zero, as the
        regions of one block are disjoint.
        """
        assert terms, 'an expression has at least one term'
        assert all(p.kind == 'constant' for p in terms), 'a read turns every variable into its value'
        columns = [InternalColumn.CONSTANT_TERM.of(i) for i in range(len(terms))]
        dims = self.scope.spanned(terms)
        for p, column in zip(terms, columns, strict=True):
            rows = join_on(rows, constant_scalar(p).rename({InternalColumn.CONSTANT_TERM: column}), p.dims, 'left')
            if absent == 'spreads' and p.regions:
                keys = list(dims or (InternalColumn.UNIT,))
                claimed = (
                    where_present(self.scope.product(dims), p.regions)
                    .select(*keys)
                    .with_columns(pl.lit(True).alias(InternalColumn.IN_REGION))
                )
                value = pl.when(pl.col(InternalColumn.IN_REGION)).then(pl.col(column)).otherwise(0.0)
                rows = (
                    rows.join(claimed, on=keys, how='left')
                    .with_columns(value.alias(column))
                    .drop(InternalColumn.IN_REGION)
                )
        total = pl.sum_horizontal(columns, ignore_nulls=absent != 'spreads')
        if absent == 'gap':
            total = pl.when(pl.any_horizontal([pl.col(c).is_not_null() for c in columns])).then(total).otherwise(None)
        return rows.select(pl.exclude(columns), total.alias(InternalColumn.CONSTANT_TERM))

    def _empty_sums(self, p: Term) -> Term:
        """Reduced constant *p* with a zero row at every coordinate no label lands in, inside its presences.

        An empty sum is zero, and the coverage check cannot tell a missing row
        from a gap. A window whose width is absent is no window, so its zero
        stays out. The regions go: a sum reaches past the coordinates its
        operand's regions claim, and has a value at each it reaches.
        """
        if p.kind != 'constant':
            return p
        if not p.dims:
            zero = pl.LazyFrame(
                {InternalColumn.CONSTANT_TERM: [0.0]}, schema={InternalColumn.CONSTANT_TERM: pl.Float64}
            )
            return replace(p, table=with_written(p, zero)).with_factors(p.factors)
        first = self.scope.attached.dimensions[p.dims[0]].table.select(pl.col(InternalColumn.LABEL).alias(p.dims[0]))
        universe = self.scope.widen(first, p.dims[:1], p.dims)
        empty = universe.join(p.table.select(*p.dims).unique(), on=list(p.dims), how='anti')
        zeros = where_present(empty, p.presences).with_columns(
            pl.lit(0.0, dtype=pl.Float64).alias(InternalColumn.CONSTANT_TERM)
        )
        return replace(p, table=with_written(p, zeros), regions=()).with_factors(p.factors)

    def _pulled_back(self, p: Term, a: program.JoinColumns) -> tuple[tuple[Presence, ...], tuple[Presence, ...]]:
        """Where a lookup's variables exist, then its regions, over the fine dimensions they now span.

        The remap's inner join swallows the operand's absence and the
        table's; unreported, the row would assert ``x <= 0`` where the model
        said nothing.
        """
        kept = tuple(a.dim(role) for role in a.kept)
        fine = (*kept, *a.added_dims)
        table = mapping(self.scope.attached.tables, a)
        reachable = table.select(*kept, *(pl.col(InternalColumn.ADDED.of(d)).alias(d) for d in a.added_dims)).unique()

        def pulled(presence: Presence) -> Presence:
            presence = presence.written_out(self.scope)
            if not presence.keys:
                return Presence(presence.narrow(reachable), fine)
            if all(i in presence.keys for i in a.joined_dims):
                return Presence(*table_join(presence.table, table, a, presence.keys))
            widened = self.scope.widen(presence.table, presence.keys, p.dims)
            return Presence(*table_join(widened, table, a, p.dims))

        regions = tuple(pulled(x) for x in p.regions)
        if p.presences:
            return tuple(pulled(x) for x in p.presences), regions
        total = self.scope.attached.product_size(fine)
        reached = reachable.select(pl.len()).pipe(collected).item()
        return () if reached == total else (Presence(reachable, fine),), regions


@dataclass(frozen=True)
class _ExpressionQuery:
    """One call of [`QueryBuilder.expression`][]: the builder, and where the expression stands.

    Every operator reads the same three facts of that position: the context a
    message names, whether a product of two variables is admitted, and
    whether a quotient is reported. One query holds them, one method per
    operator.
    """

    builder: QueryBuilder
    context: str
    admits_quadratic: bool
    reported: bool

    @property
    def scope(self) -> Scope:
        return self.builder.scope

    def terms(self, e: program.Expression) -> ExpressionTerms:
        """*e*'s terms, one operator at a time, in the position [`expression`][specsolve._engine.queries.QueryBuilder.expression] set."""
        if isinstance(e, program.Constant):
            table = pl.LazyFrame(
                {InternalColumn.CONSTANT_TERM: [float(e.value)]}, schema={InternalColumn.CONSTANT_TERM: pl.Float64}
            )
            return ExpressionTerms((Term((), table, 'constant', literal=True),))
        if isinstance(e, program.ParameterReference):
            return ExpressionTerms((self.builder.parameter_term(e.name),))
        if isinstance(e, program.VariableReference):
            return ExpressionTerms((self.builder._variable_term(e.name),))
        if isinstance(e, program.Dual):
            return ExpressionTerms((self._dual_term(e.constraint),))
        if isinstance(e, program.Negate):
            return -self.terms(e.operand)
        if isinstance(e, program.Add):
            return self.terms(e.left) + self.terms(e.right)
        if isinstance(e, program.Multiply):
            return self._product(e)
        if isinstance(e, program.Divide):
            return self._quotient(e)
        if isinstance(e, program.Power):
            return self._power(e)
        if isinstance(e, program.Sum):
            return self._sum(e)
        if isinstance(e, program.Join):
            return self._lookup(e)
        if isinstance(e, program.Translate):
            return self._translate(e)
        if isinstance(e, program.WindowSum):
            return self._window(e)
        if isinstance(e, program.Cases):
            return self._cases(e)
        if isinstance(e, program.ExpressionReference):
            return self._shared_terms(e)
        assert_never(e)

    def _dual_term(self, constraint: str) -> Term:
        """``dual(constraint)`` at the solve's row duals: one value per row the constraint built, present exactly there.

        Raises:
            SpecsolveError: The solve left no duals.
        """
        assert self.builder.solution is not None, (
            f'in {self.context}: a dual reached a build — the language keeps one out of the math'
        )
        if self.builder.solution.dual is None:
            assert self.builder.solution.no_duals is not None, 'a solve without duals says why'
            raise SpecsolveError(self.builder.solution.no_duals)
        placement = self.builder.solution.constraints[constraint]
        table = placement.by_coordinate(self.builder.solution.dual.alias(InternalColumn.CONSTANT_TERM))
        presences = () if placement.present is None else (placement.present,)
        return Term(placement.dims, table, 'constant', presences=presences)

    def _power(self, e: program.Power) -> ExpressionTerms:
        """``a ** b``, where neither side carries a variable; each side is added up first ([`_added_up`][specsolve._engine.queries.QueryBuilder._added_up])."""
        a, b = (self.builder._added_up(self.terms(side), side, absent='zero') for side in (e.base, e.exponent))
        assert not (a.linear or a.quadratic or b.linear or b.quadratic), (
            f'in {self.context}: a power over variables reached the query builder'
        )
        assert len(a.constant) == 1 and len(b.constant) == 1, 'a variable-free operand is added up to one term'
        return ExpressionTerms((combined(a.constant[0], b.constant[0], '**'),))

    def _sum(self, e: program.Sum) -> ExpressionTerms:
        """A sum over dimensions, or through a table, which sums exactly the axes the join under it opens."""
        if isinstance(e.operand, program.Join) and e.operand.columns.axes:
            columns = e.operand.columns
            assert e.over == columns.axes, 'a sum through a table sums exactly the axes its join opens'
            inner = self.terms(e.operand.operand)
            return self._shaped(
                e, lambda p: self._group_term(p, columns), columns.joined_dims, columns.dropped_dims, inner
            )
        assert all(axis.column is None for axis in e.over), 'an axis a join opens is summed under that join'
        over = tuple(axis.dimension for axis in e.over)
        return self._shaped(e, lambda p: self._sum_term(p, over), over, over)

    def _read_elsewhere(self, operand: program.Expression) -> ExpressionTerms:
        """The terms of a shift's or a lookup's *operand*, or one with no row where it builds none.

        A ``cases:`` block worth zero wherever it applies builds no term
        ([`_cases`][]), and the coordinates the operator leaves absent, or
        writes a fill at, are written on a term.
        """
        terms = self.terms(operand)
        if terms.every:
            return terms
        nowhere = self.scope.product(operand.dims).select(*operand.dims).clear()
        worth = pl.lit(0.0, dtype=pl.Float64).alias(InternalColumn.CONSTANT_TERM)
        claim = Presence(nowhere, operand.dims)
        return ExpressionTerms((Term(operand.dims, nowhere.with_columns(worth), 'constant', regions=(claim,)),))

    def _lookup(self, e: program.Join) -> ExpressionTerms:
        """``at(by=)``: each term read at the coordinates the table maps it to."""
        columns = e.columns
        assert not columns.axes, f'in {self.context}: a join that opens axes stands under the sum over them'
        inner = self._read_elsewhere(e.operand)
        looked = self._shaped(e, lambda p: self._at_term(p, columns), columns.joined_dims, columns.dropped_dims, inner)
        return looked if e.fill is None else self._filled(looked, e.dims, e.fill)

    def _filled(self, terms: ExpressionTerms, dims: tuple[str, ...], fill: float) -> ExpressionTerms:
        """``at(x, by=…, missing=fill)``: *terms* present at every coordinate of *dims*, *fill* where the bare lookup is absent.

        Each term is cut to where the whole lookup is present and drops its
        presences. The constant terms become one, written at every
        coordinate, *fill* included and ``0`` too: a divisor or a power reads
        the lookup as one value, and a coordinate with no row would read as a
        missing divisor, or as 0 rather than 1 under a power. That term owes
        the coverage check nothing, since every coordinate has its value.
        Over a variable alone a fill writes nothing: the coordinate
        contributes no term, and the program admits no nonzero fill over a
        variable.
        """
        presences = presences_of(terms.every)
        if not presences:
            return terms
        kept = map_terms(propagate_absence(terms, self.scope, ()), lambda p: replace(p, presences=()))
        if not kept.constant:
            assert fill == 0, 'the program admits no nonzero fill over a variable'
            return kept
        everywhere = self.scope.product(dims).select(*dims)
        present = where_present(everywhere, presences)
        absent = everywhere.join(present, on=list(dims), how='anti').with_columns(
            pl.lit(float(fill), dtype=pl.Float64).alias(InternalColumn.CONSTANT_TERM)
        )
        written = pl.concat([self.builder.summed_onto(kept.constant, present, absent='zero'), absent])
        return ExpressionTerms((*kept.linear, *kept.quadratic, Term(dims, written, 'constant')))

    def _translate(self, e: program.Translate) -> ExpressionTerms:
        """A shift along one dimension, its nonzero fill written by the first term alone: the terms are added, so each one's fill would be too."""
        inner = self._read_elsewhere(e.operand)
        if not e.fill:
            return self._translated(e, inner)
        assert not (inner.linear or inner.quadratic), 'the program admits no nonzero fill over a variable'
        first, rest = ExpressionTerms(inner.every[:1]), ExpressionTerms(inner.every[1:])
        return self._translated(e, first) + self._translated(replace(e, fill=0.0), rest)

    def _translated(self, e: program.Translate, inner: ExpressionTerms) -> ExpressionTerms:
        """The terms *inner* of *e*'s operand shifted; whether one carries a variable decides what a fill writes."""
        over_a_variable = bool(inner.linear or inner.quadratic)
        return self._shaped(
            e,
            lambda p: translate_term(self.scope, p, e, self.context, over_a_variable=over_a_variable),
            shift_keys(self.scope, e),
            (e.along,),
            inner,
        )

    def _window(self, e: program.WindowSum) -> ExpressionTerms:
        """A ``sum_back`` along one dimension, one over a negative named width refused before its operand is read."""
        if isinstance(e.width, str):
            _refuse_a_negative_window(self.scope, e.width)
        keys = shift_keys(self.scope, e)
        return self._shaped(
            e, lambda p: self.builder._empty_sums(window_term(self.scope, p, e, self.context)), keys, (e.along,)
        )

    def _cases(self, e: program.Cases) -> ExpressionTerms:
        """Every region added; the language proved them disjoint at load, so nothing is ranked or subtracted.

        A region worth the literal zero builds no term: a term would carry its
        region's claim, and be owed at every row it lands on.
        """
        out = ExpressionTerms()
        for region in e.regions:
            if not (isinstance(region.value, program.Constant) and float(region.value.value) == 0):
                out += self._region(region)
        return out

    def _shared_terms(self, e: program.ExpressionReference) -> ExpressionTerms:
        """The named expression's terms, built once and collected into memory where it is [`shared`][specsolve._engine.queries.QueryBuilder.shared].

        A term is a query, so two entries reading one expression would run it
        twice. Read once, it stays a query, so the entry's own joins still push
        down into it.
        """
        if e.name not in self.builder.shared:
            key = (e.name, self.admits_quadratic, self.reported)
            if key not in self.builder._named_terms:
                self.builder._named_terms[key] = self.terms(e.body)
            return self.builder._named_terms[key]
        if e.name not in self.builder._collected_terms:
            self.builder._collected_terms[e.name] = _collected_in_memory(self.terms(e.body))
        return self.builder._collected_terms[e.name]

    def _product(self, e: program.Multiply) -> ExpressionTerms:
        """``a * b``, every pairing of both operands' terms formed once.

        A variable meets the other factor's constants added up
        ([`_one_coefficient`][]); a constant meets them one by one
        ([`_constant_products`][]).
        """
        a, b = self._factor(e.left), self._factor(e.right)
        assert not ((a.quadratic and b.linear) or (b.quadratic and a.linear) or (a.quadratic and b.quadratic)), (
            f'in {self.context}: a product of degree 3 reached the query builder'
        )
        assert self.admits_quadratic or not (a.linear and b.linear), (
            f'in {self.context}: a quadratic product in an affine position'
        )
        products = tuple(combined(t, u) for t in a.linear for u in b.linear)
        for of, other, operand in ((a, b, e.right), (b, a, e.left)):
            if variables := of.linear + of.quadratic:
                one = _read_by_row(_one_coefficient(other.constant), operand, self.builder.changed)
                products += tuple(combined(t, c) for t in variables for c in one)
        return ExpressionTerms(products + _constant_products(a, b))

    def _factor(self, operand: program.Expression) -> ExpressionTerms:
        """A product's factor, each constant term added up to one value per coordinate where a reduction is under it.

        A sum leaves one row per term of the sum for the aggregate at assembly;
        joined to the other factor as it is, each of its rows would repeat every
        term there. A total is a value a query derived, read by row
        ([`_read_by_row`][]), so the product goes on holding its factors.
        """
        terms = self.terms(operand)
        if all(fan_in(node) == 'one-to-one' for node in program.walk(operand)):
            return terms

        def total(p: Term) -> Term:
            (read,) = _read_by_row((replace(p, table=_totalled(p)),), operand, self.builder.changed)
            return read

        return map_terms(terms, lambda p: total(p) if p.kind == 'constant' else p)

    def _quotient(self, e: program.Divide) -> ExpressionTerms:
        """``a / b``, where *b* carries no variable, added up first to one value per coordinate.

        *a* is repeated along *b*'s dimensions first, so a divisor's gap leaves
        the null its refusal looks for rather than dropping the quotient. A read
        makes the divisor absent where it is zero, and nowhere else, so a gap
        still reaches the refusal.
        """
        a = self.terms(e.numerator)
        b = self.builder._added_up(self.terms(e.divisor), e.divisor, absent='spreads')
        assert not (b.linear or b.quadratic), (
            f'in {self.context}: a divisor carrying a variable reached the query builder'
        )
        assert len(b.constant) == 1, 'a variable-free divisor is added up to one term'
        divisor = b.constant[0]
        if self.reported:
            zeros = divisor.table.filter(pl.col(InternalColumn.CONSTANT_TERM) == 0)
            if divisor.dims:
                present = self.scope.product(divisor.dims).select(*divisor.dims)
                present = present.join(zeros.select(*divisor.dims), on=list(divisor.dims), how='anti')
            else:
                count = zeros.select(pl.len().alias(InternalColumn.ZERO_DIVISORS))
                present = (
                    pl.LazyFrame({InternalColumn.PRESENT: [True]})
                    .join(count, how='cross')
                    .filter(pl.col(InternalColumn.ZERO_DIVISORS) == 0)
                )
                present = present.select(InternalColumn.PRESENT)
            divisor = replace(divisor, presences=(*divisor.presences, Presence(present, divisor.dims)))
        if a.linear or a.quadratic:
            (divisor,) = _read_by_row((divisor,), e.divisor, self.builder.changed)
        return map_terms(a, lambda p: combined(spread_term(self.scope, p, divisor.dims), divisor, '/'))

    def _shaped(
        self,
        e: program.Sum | program.Join | program.Translate | program.WindowSum,
        rewrite: Callable[[Term], Term],
        reads: tuple[str, ...],
        acts: tuple[str, ...],
        inner: ExpressionTerms | None = None,
    ) -> ExpressionTerms:
        """One shape operator's *rewrite* over its operand's terms, *inner* where the caller holds them already.

        A term is repeated along the dimensions in *reads* it lacks first; a
        constant only along those outside *acts*, which the operator refuses
        it short of. Before a fan-in, absence reaches the operand
        ([`propagate_absence`][specsolve._engine.terms.propagate_absence]).
        """
        inner = self.terms(e.operand) if inner is None else inner
        constant_along = tuple(d for d in reads if d not in acts)
        inner = map_terms(
            inner, lambda p: spread_term(self.scope, p, constant_along if p.kind == 'constant' else reads)
        )
        if fan_in(e) != 'one-to-one':
            assert isinstance(e, program.Sum | program.WindowSum), 'only a sum fans in'
            inner = propagate_absence(inner, self.scope, acted_along(e))
        return map_terms(inner, rewrite)

    def _sum_term(self, p: Term, over: tuple[str, ...]) -> Term:
        """*p* with the summed dimensions dropped, with no aggregate: assembly sums the rows.

        Constructed rather than replaced, so the presence is dropped: a
        reduction skips absent coordinates.
        """
        refuse_a_term_without_the_dims(p, over, self.context, f'sum(over={list(over)})')
        keep = tuple(d for d in p.dims if d not in over)
        table = p.table.select(*keep, *p.kept)
        summed = Term(keep, table, p.kind, parameters=p.parameters).with_factors(p.factors)
        return self.builder._empty_sums(
            summed if p.signed_variable is None else summed.as_signed_variable(*p.signed_variable)
        )

    def _group_term(self, p: Term, columns: program.JoinColumns) -> Term:
        """*p* through a sum through a table: the dimensions the join drops relabelled to the ones it adds."""
        over = columns.dropped_dims
        refuse_a_term_without_the_dims(p, over, self.context, f'sum(by=) over {list(over)}')
        return self.builder._empty_sums(self._remap_term(p, columns))

    def _at_term(self, p: Term, columns: program.JoinColumns) -> Term:
        """*p* through a lookup, which is pointwise, so it reports absence ([`_pulled_back`][specsolve._engine.queries.QueryBuilder._pulled_back])."""
        refuse_a_term_without_the_dims(p, columns.dropped_dims, self.context, 'at(by=)')
        presences, regions = self.builder._pulled_back(p, columns)
        return replace(self._remap_term(p, columns), presences=presences, regions=regions)

    def _remap_term(self, p: Term, columns: program.JoinColumns) -> Term:
        """Trade the dimensions *columns* drops for the ones it adds, through its table."""
        mapped = mapping(self.scope.attached.tables, columns)
        table, dims = table_join(p.table, mapped, columns, p.dims, p.kept)
        return Term(dims, table, p.kind, parameters=p.parameters).with_factors(p.factors)

    def _region(self, r: program.Region) -> ExpressionTerms:
        """One region's value, kept where the region applies; the regions are disjoint.

        In a build, a region that claims nothing builds no term, since its
        presences would span the full product only to be cut away; a read
        keeps it, as it may be the only one over a dimension. A term is
        inner-joined to the claimed coordinates, gaining the condition's
        dimensions. Its presences stay silent outside the region, or they would
        unmake rows another region covers: the claimed rows ride beside a
        presence as ``unclaimed`` rather than the complement written out.
        """
        when = r.when
        on = tuple(d for d in self.scope.program.dimensions if d in when.dims)
        truth = admitted(self.scope, on, when) if on else None
        if truth is not None and not truth.height and self.builder.builds:
            return ExpressionTerms()
        claimed = truth.lazy() if truth is not None else None
        if claimed is not None:
            claim = Presence(claimed, on, of=('condition', when))
        else:
            holds = narrowed(self.scope, (), when).with_columns(pl.lit(value=True).alias(InternalColumn.PRESENT))
            claim = Presence(holds.select(InternalColumn.PRESENT), ())

        def relaxed(x: Presence) -> Presence:
            if claimed is not None and on and x.keys:
                return replace(x, unclaimed=(*x.unclaimed, claim))
            x = x.written_out(self.scope)
            join_columns = tuple(dict.fromkeys((*x.keys, *on)))
            complement = narrowed(self.scope, on, ~when)
            if not join_columns:
                marks = [
                    f.with_columns(pl.lit(True).alias(InternalColumn.PRESENT)).select(InternalColumn.PRESENT)
                    for f in (x.table, complement)
                ]
                return Presence(pl.concat(marks).unique(), join_columns)
            elsewhere = complement.select(*on) if on else complement.select(InternalColumn.UNIT)
            widened = [self.scope.widen(x.table, x.keys, join_columns), self.scope.widen(elsewhere, on, join_columns)]
            return Presence(pl.concat(widened, how='vertical_relaxed').unique(), join_columns)

        def kept(p: Term) -> Term:
            presences = tuple(relaxed(x) for x in p.presences)
            regions = (*p.regions, claim) if p.kind == 'constant' else ()
            if claimed is None:
                joined, condition = query_condition(self.scope, p.table, when, p.dims)
                table = joined.filter(condition.fill_null(value=False)).select(*p.dims, *p.kept)
                return replace(p, table=table, presences=presences, regions=regions).with_factors(p.factors)
            shared = tuple(d for d in p.dims if d in on)
            out_dims = p.dims + tuple(d for d in on if d not in p.dims)
            table = join_on(p.table, claimed, shared, 'inner').select(*out_dims, *p.kept)
            kept = replace(p, dims=out_dims, table=table, presences=presences, regions=regions)
            return kept.with_factors(p.factors)

        return map_terms(self.terms(r.value), kept)


def _bound_key(e: program.Join) -> tuple[object, ...]:
    """What tells one bound lookup from another, so a variable whose two sides read the same lookup reads it once."""
    return (e.columns.name, e.columns.joined, e.columns.grouped, e.columns.spreads, e.operand, e.fill)
