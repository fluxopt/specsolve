"""Program → polars. Lazy: nothing is read, nothing is executed.

Column conventions, relied on by the engine:

===================  ==========================================
table                columns
===================  ==========================================
dimension table      ``LABEL``, ``POSITION``
relation table       its declared columns, each under its own name
parameter table      ``dims…``, ``value``
variable table       ``dims…``, ``COL``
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
from specsolve._engine.attaching import refuse_a_negative_window
from specsolve._engine.conditions import admitted, narrowed, query_condition
from specsolve._engine.relations import landing, mapping, shift_keys, translate_term, walk_join, window_term
from specsolve._engine.scope import UNIT, Scope, join_on, missing_value
from specsolve._engine.terms import (
    PRESENT,
    ExpressionTerms,
    Presence,
    Term,
    both_regions,
    constant_scalar,
    fan_in,
    map_terms,
    presences_of,
    propagate_absence,
    refuse_a_term_without_the_dims,
    region_over,
    spread_term,
    times_constant,
    times_variable,
    to_the_power,
    where_present,
)
from specsolve._names import COEFF, COL, CONSTANT, LABEL, VALUE
from specsolve.errors import SpecsolveError

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence

    from specsolve._engine.conditions import Placement


def _totalled(p: Term) -> pl.LazyFrame:
    """Constant term *p* added up to one ``CONSTANT`` per coordinate, null where any of its rows is.

    A null term of a sum is a divisor's gap, so the total keeps it for the refusal.
    """
    total = pl.when(pl.col(CONSTANT).is_null().any()).then(None).otherwise(pl.col(CONSTANT).sum()).alias(CONSTANT)
    return p.table.group_by(p.dims).agg(total) if p.dims else p.table.select(total)


def _collected_in_memory(terms: ExpressionTerms) -> ExpressionTerms:
    """*terms* with every table they read collected in one pass: their own, their presences' and those presences' claims.

    A table two places share is collected once and stays shared. A presence
    keeps its [`identity`][specsolve._engine.terms.Presence.identity], which
    a collected table changes only for one compared by its table object.
    """
    tables: dict[int, pl.LazyFrame] = {}
    for p in terms.every:
        tables.setdefault(id(p.table), p.table)
        for x in p.presences:
            tables.setdefault(id(x.table), x.table)
            for u in x.unclaimed:
                tables.setdefault(id(u.table), u.table)
    kept = dict(zip(tables, (frame.lazy() for frame in collected_all(list(tables.values()))), strict=True))

    def presence(x: Presence) -> Presence:
        unclaimed = tuple(replace(u, table=kept[id(u.table)]) for u in x.unclaimed)
        return replace(x, table=kept[id(x.table)], unclaimed=unclaimed)

    return map_terms(
        terms, lambda p: replace(p, table=kept[id(p.table)], presences=tuple(presence(x) for x in p.presences))
    )


def _one_coefficient(terms: tuple[Term, ...]) -> tuple[Term, ...]:
    """Constant *terms* over one set of dimensions added up to one term ([`_totalled`][]), else *terms* as they are.

    Multiplied as they stand, each term pairs with every variable term of the
    other factor, and the matrix sums the copies back at assembly: a
    difference such as ``bp_x - shift(bp_x)`` doubles a chord row's terms.
    A term under a presence keeps its own pairing, since the presence narrows
    where the product may count.
    """
    if len(terms) < 2:
        return terms
    dims = terms[0].dims
    if any(set(p.dims) != set(dims) or p.presences for p in terms):
        return terms
    stacked = Term(dims, pl.concat([p.table.select(*dims, CONSTANT) for p in terms]), 'constant')
    parameters = frozenset[str]().union(*(p.parameters for p in terms))
    return (Term(dims, _totalled(stacked), 'constant', parameters=parameters),)


@dataclass(frozen=True)
class Solution:
    """What a solve left, for a query builder reading a named expression at it.

    ``dual`` is ``None`` where the solve left no duals, and ``no_duals`` then
    says why, which is what reading one raises.
    """

    primal: pl.Series
    dual: pl.Series | None
    constraints: Mapping[str, Placement]
    no_duals: str | None


@dataclass(frozen=True)
class QueryBuilder:
    """Turn program nodes into polars queries over the model's tidy tables.

    ``solution`` is set on the builder a read makes and on no other: with it
    every variable and every ``dual(c)`` turns into a value. ``builds`` is set
    on the builder of a build and on no other: a build places each term on an
    entry's rows by the term's own dimensions, so a term that holds nothing
    can be left out, where a read takes its dimensions from the terms it is
    given. ``shared`` names the expressions a build reads more than once,
    which it holds in memory once built. ``context``, ``admits_quadratic`` and
    ``reported`` are the position of the expression being walked
    ([`expression`][]).
    """

    scope: Scope
    solution: Solution | None = None
    builds: bool = False
    shared: frozenset[str] = frozenset()
    context: str = ''
    admits_quadratic: bool = False
    reported: bool = False
    _sparse_dims: dict[str, tuple[str, ...]] = field(default_factory=dict, compare=False, repr=False)
    _collected_terms: dict[str, ExpressionTerms] = field(default_factory=dict, compare=False, repr=False)

    def bounds(self, table: pl.LazyFrame, variable: str, v: program.Variable) -> pl.LazyFrame:
        """*table* with ``lb``/``ub`` columns for the variable *variable* declares as *v*.

        A bound is a number, a parameter name, or ``None`` where that side is
        open; the program admits nothing else. A bound with a row at every
        coordinate, over the variable's dimensions in their order, is read by
        position where the variable is dense: its index table lists the
        coordinates in position order, so the two line up row for row. Every
        other bound is joined.
        """
        placement, attached = self.scope.variables[variable], self.scope.attached
        named = (e.name for e in (v.lower, v.upper) if isinstance(e, program.ParameterReference))
        for name in dict.fromkeys(named):
            alias = f'__bound {name}__'
            dims = tuple(self.scope.program.parameters[name].dims)
            if placement.dense and dims == placement.dims and attached.is_dense(name):
                table = table.with_columns(attached.dense_values(name).alias(alias))
            else:
                subject = f"bound parameter '{name}' of variable '{variable}'"
                table = self.scope.parameter_join(table, name, v.dims, alias, subject, maintain_order='left')

        def bound(e: program.Expression | None, open_side: float) -> pl.Expr:
            if e is None:
                return pl.lit(open_side, dtype=pl.Float64)
            if isinstance(e, program.Constant):
                return pl.lit(float(e.value), dtype=pl.Float64)
            if isinstance(e, program.ParameterReference):
                read = pl.col(f'__bound {e.name}__').cast(pl.Float64)
                if self.scope.absent(e.name):
                    return read.fill_null(open_side)
                fill = missing_value(self.scope.program, e.name)
                return read if fill is None else read.fill_null(float(fill))
            msg = f"unsupported node {type(e).__name__} in bounds of variable '{variable}'"
            raise AssertionError(msg)

        return table.with_columns(bound(v.lower, -math.inf).alias('lb'), bound(v.upper, math.inf).alias('ub'))

    def expression(
        self, expr: program.Expression, context: str, *, admits_quadratic: bool = False, reported: bool = False
    ) -> ExpressionTerms:
        """Turn an expression into its linear, quadratic and constant terms.

        *admits_quadratic* is the position's ceiling: whether it may hold a
        product of two variables, as the objective and a quadratic constraint
        may. *reported* is set by a read, where a quotient is absent wherever
        its divisor is zero. The asserts are the program-boundary backstop to
        ``mathspec.degree``. No join in the walk maintains order; the code that
        reads a table verifies order there.
        """
        walk = replace(self, context=context, admits_quadratic=admits_quadratic, reported=reported)
        return walk.terms(expr)

    def terms(self, e: program.Expression) -> ExpressionTerms:
        """*e*'s terms, one operator at a time, in the position [`expression`][] set."""
        if isinstance(e, program.Constant):
            table = pl.LazyFrame({CONSTANT: [float(e.value)]}, schema={CONSTANT: pl.Float64})
            return ExpressionTerms((Term((), table, 'constant'),))
        if isinstance(e, program.ParameterReference):
            return ExpressionTerms((self._parameter_term(e.name),))
        if isinstance(e, program.VariableReference):
            if self.solution is not None:
                return ExpressionTerms((self._solved_term(e.name),))
            placement = self.scope.variables[e.name]
            table = placement.table.select(*placement.dims, COL, pl.lit(1.0, dtype=pl.Float64).alias(COEFF))
            term = Term(placement.dims, table, 'linear', presences=self._variable_presences(e.name))
            return ExpressionTerms((term.as_signed_variable(e.name, 1.0),))
        if isinstance(e, program.Dual):
            assert self.solution is not None, (
                f'in {self.context}: a dual reached a build — the language keeps one out of the math'
            )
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
            a, b = (self._added_up(self.terms(side), side, absent='zero') for side in (e.base, e.exponent))
            assert not (a.linear or a.quadratic or b.linear or b.quadratic), (
                f'in {self.context}: a power over variables reached the query builder'
            )
            assert len(a.constant) == 1 and len(b.constant) == 1, 'a variable-free operand is added up to one term'
            return ExpressionTerms((to_the_power(a.constant[0], b.constant[0]),))
        if isinstance(e, program.Sum):
            if isinstance(e.operand, program.Join) and e.operand.columns.axes:
                columns = e.operand.columns
                assert e.over == columns.axes, 'a sum through a relation sums exactly the axes its join opens'
                return self._shaped(e, columns.joined_dims, columns.dropped_dims, self.terms(e.operand.operand))
            assert all(axis.column is None for axis in e.over), 'an axis a join opens is summed under that join'
            over = tuple(axis.dimension for axis in e.over)
            return self._shaped(e, over, over)
        if isinstance(e, program.Join):
            assert not e.columns.axes, f'in {self.context}: a join that opens axes stands under the sum over them'
            return self._shaped(e, e.columns.joined_dims, e.columns.dropped_dims)
        if isinstance(e, program.Translate):
            return self._shaped(e, shift_keys(self.scope, e), (e.along,))
        if isinstance(e, program.WindowSum):
            if isinstance(e.width, str):
                refuse_a_negative_window(self.scope.attached, e.width)
            return self._shaped(e, shift_keys(self.scope, e), (e.along,))
        if isinstance(e, program.Cases):
            out = ExpressionTerms()
            for region in e.regions:
                if not (isinstance(region.value, program.Constant) and float(region.value.value) == 0):
                    out += self._region(region)
            return out
        if isinstance(e, program.ExpressionReference):
            return self._shared_terms(e.name, lambda: self.terms(e.body))
        assert_never(e)

    def _parameter_term(self, name: str) -> Term:
        """A parameter as a constant term, keyed by its declared dimensions, present only at its rows under ``missing: absent``.

        Its presence is named by the parameter, so any two reads of it are one
        to [`Presence.identity`][specsolve._engine.terms.Presence.identity].
        """
        dims = self.scope.program.parameters[name].dims
        table = self.scope.attached.parameters[name].select(*dims, pl.col(VALUE).cast(pl.Float64).alias(CONSTANT))
        present = table.select(*dims) if dims else table.select(pl.col(CONSTANT).is_not_null().alias(PRESENT))
        presences = ()
        if self.scope.absent(name):
            keys = self._sparse_along(name, dims, present) if dims else dims
            rows = present if keys == dims else present.select(*keys).unique()
            presences = (Presence(rows, keys, of=('parameter', name)),)
        return Term(dims, table, 'constant', presences=presences, parameters=frozenset({name}))

    def _sparse_along(self, name: str, dims: tuple[str, ...], present: pl.LazyFrame) -> tuple[str, ...]:
        """The dimensions of parameter *name* its rows leave a gap along, so its presence is keyed by those alone.

        A presence keyed by a dimension the rows are complete along is that
        many times larger than it needs to be, and a ``cases:`` region over
        the others widens it to their full product. A coordinate never has two
        rows, so rows that number the distinct keys of the other dimensions
        times the size of one cover that one completely.
        """
        if name in self._sparse_dims:
            return self._sparse_dims[name]
        keys, rows = list(dims), self.scope.attached.parameter_rows[name]
        for d in reversed(dims):
            rest = [k for k in keys if k != d]
            if not rest:
                continue
            distinct = present.select(rest).unique().select(pl.len()).pipe(collected).item()
            if distinct * self.scope.attached.dimensions[d].size == rows:
                keys, rows = rest, distinct
        self._sparse_dims[name] = tuple(keys)
        return tuple(keys)

    def _shared_terms(self, name: str, build: Callable[[], ExpressionTerms]) -> ExpressionTerms:
        """The terms of the named expression *name*, built once and collected where it is shared.

        A term is a query, so two entries reading one expression run it twice.
        A shared one's tables are collected once, together, and each reader
        joins what is in memory. Read once, it stays a query, so the entry's
        own joins still push down into it.
        """
        if name not in self.shared:
            return build()
        if name not in self._collected_terms:
            self._collected_terms[name] = _collected_in_memory(build())
        return self._collected_terms[name]

    def _variable_presences(self, name: str) -> tuple[Presence, ...]:
        """The presence of a variable under ``missing: absent`` that is not built at every coordinate: its index table's own.

        That one is keyed by the dimensions the variable's condition reads
        ([`Placement`][specsolve._engine.conditions.Placement]). Keyed by all
        of them, a ``cases:`` region over fewer would widen it to their full
        product.
        """
        present = self.scope.variables[name].present
        if present is None or self.scope.program.variables[name].missing != 'absent':
            return ()
        return (present,)

    def _solved_term(self, name: str) -> Term:
        """A variable at its primal — the constant term a read turns it into, carrying the presence its linear term would.

        Under a numeric ``missing:`` it is filled with that number over the
        full product, because a nonlinear read such as ``0.5 ** x`` tells a
        value from no row.
        """
        assert self.solution is not None
        placement, entry = self.scope.variables[name], self.scope.program.variables[name]
        dims = placement.dims
        keys = dims or (UNIT,)
        share = self.solution.primal.slice(placement.start, placement.height).alias(CONSTANT)
        rows = placement.table.select(*keys).with_columns(share)
        if not placement.dense and not isinstance(entry.missing, str):
            everywhere = self.scope.product(dims).select(*keys)
            filled = pl.col(CONSTANT).fill_null(float(entry.missing))
            rows = join_on(everywhere, rows, keys, 'left').with_columns(filled)
        return Term(dims, rows.select(*dims, CONSTANT), 'constant', presences=self._variable_presences(name))

    def _dual_term(self, name: str) -> Term:
        """``dual(name)`` at the solve's row duals — one value per row the constraint built, and present exactly there.

        Raises:
            SpecsolveError: The solve left no duals.
        """
        solution = self.solution
        assert solution is not None
        if solution.dual is None:
            assert solution.no_duals is not None, 'a solve without duals says why'
            raise SpecsolveError(solution.no_duals)
        placement = solution.constraints[name]
        table = placement.by_coordinate(solution.dual.alias(CONSTANT))
        presences = () if placement.present is None else (placement.present,)
        return Term(placement.dims, table, 'constant', presences=presences)

    def _added_up(
        self, terms: ExpressionTerms, operand: program.Expression, *, absent: Literal['zero', 'spreads']
    ) -> ExpressionTerms:
        """*terms* as one constant term with one value per coordinate — a divisor, or a power's base or exponent.

        A sum reaches ``/`` and ``**`` still holding one row per term of the sum,
        so an operand with a reduction under it is totalled first
        ([`_totalled`][]). Several terms are added up too: addition does not
        distribute over ``/`` or ``**``. At a build, *absent* is what a
        parameter with no row adds ([`summed_onto`][]): a divisor ``spreads``,
        so the null coefficient is refused naming the parameter, and a power's
        operand reads it as ``zero``. A term built under a ``cases:`` region is
        added up even alone: a region worth the literal zero builds no term, so
        the coordinates it claims read zero rather than a null, which a divisor
        would refuse as a missing row. At a read, several terms add up null
        where no term has a value, so a divisor's gap is reported rather than
        divided by an invented zero. An operand carrying a variable passes
        through, for the program-boundary assert behind it.
        """
        if terms.linear or terms.quadratic:
            return terms
        constant = terms.constant
        if len(constant) == 1 and constant[0].region is None:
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
        """Constant *terms* added per coordinate onto *rows* — its columns, then ``CONSTANT``.

        *rows* holds one row per coordinate of
        [`spanned`][specsolve._engine.scope.Scope.spanned], narrowed by the
        caller to where every variable under the terms exists. *absent* is
        what a term with no value adds: ``zero``; ``gap``, null where no term
        has a value; ``spreads``, null where any term has none inside the
        ``cases:`` region it was built under. A term built under a region has
        rows only inside it, and the regions are disjoint, so outside it the
        term reads zero rather than a gap at every coordinate another region
        claims.
        """
        assert terms, 'an expression has at least one term'
        assert all(p.kind == 'constant' for p in terms), 'a read turns every variable into its value'
        columns = [f'__term {i}__' for i in range(len(terms))]
        dims = self.scope.spanned(terms)
        for p, column in zip(terms, columns, strict=True):
            rows = join_on(rows, constant_scalar(p).rename({CONSTANT: column}), p.dims, 'left')
            if absent == 'spreads' and p.region is not None:
                keys = list(dims or (UNIT,))
                claimed = narrowed(self.scope, dims, p.region).select(*keys).with_columns(pl.lit(True).alias('#in'))
                value = pl.when(pl.col('#in')).then(pl.col(column)).otherwise(0.0)
                rows = rows.join(claimed, on=keys, how='left').with_columns(value.alias(column)).drop('#in')
        total = pl.sum_horizontal(columns, ignore_nulls=absent != 'spreads')
        if absent == 'gap':
            total = pl.when(pl.any_horizontal([pl.col(c).is_not_null() for c in columns])).then(total).otherwise(None)
        return rows.select(pl.exclude(columns), total.alias(CONSTANT))

    def _product(self, e: program.Multiply) -> ExpressionTerms:
        """``a * b``, every pairing of both operands' terms formed once, both mixed products included.

        A factor with a reduction under it is added up first ([`_totalled`][]):
        a sum leaves one row per term of the sum for the aggregate at assembly,
        and joined as it is, each of its rows would repeat every term of the
        other factor. A variable meets the other factor's constants added up
        ([`_one_coefficient`][]); a constant meets them one by one, since the
        coverage check reads those products term by term and region by region.
        A constant term owes a factor's parameters only where the other factor
        carries no variable ([`Term.parameters`][specsolve._engine.terms.Term.parameters]).
        """

        def factor(operand: program.Expression) -> ExpressionTerms:
            terms = self.terms(operand)
            if all(fan_in(node) == 'one-to-one' for node in program.walk(operand)):
                return terms
            return map_terms(terms, lambda p: replace(p, table=_totalled(p)) if p.kind == 'constant' else p)

        a, b = factor(e.left), factor(e.right)
        assert not ((a.quadratic and b.linear) or (b.quadratic and a.linear) or (a.quadratic and b.quadratic)), (
            f'in {self.context}: a product of degree 3 reached the query builder'
        )
        assert self.admits_quadratic or not (a.linear and b.linear), (
            f'in {self.context}: a quadratic product in an affine position'
        )
        a_one, b_one = _one_coefficient(a.constant), _one_coefficient(b.constant)
        a_carrying, b_carrying = a.linear + a.quadratic, b.linear + b.quadratic
        products = tuple(times_variable(t, u) for t in a.linear for u in b.linear)
        products += tuple(times_constant(t, c) for t in a_carrying for c in b_one)
        products += tuple(times_constant(t, c) for t in b_carrying for c in a_one)
        products += tuple(
            replace(
                times_constant(x, c),
                parameters=(frozenset() if b_carrying else x.parameters)
                | (frozenset() if a_carrying else c.parameters),
            )
            for x in a.constant
            for c in b.constant
        )
        return ExpressionTerms(products)

    def _quotient(self, e: program.Divide) -> ExpressionTerms:
        """``a / b``, where *b* carries no variable, added up first to one value per coordinate.

        *a* is repeated along the dimensions of *b* it lacks first: joined across
        the divisor's rows, a coordinate the divisor has no row for would drop
        the quotient rather than leave the null its refusal looks for. A read
        makes the divisor absent wherever it is zero: its presence admits every
        coordinate but the zeros, not every coordinate the divisor has, so a
        divisor parameter short of a row stays a null for the refusal to find.
        """
        a = self.terms(e.numerator)
        b = self._added_up(self.terms(e.divisor), e.divisor, absent='spreads')
        assert not (b.linear or b.quadratic), (
            f'in {self.context}: a divisor carrying a variable reached the query builder'
        )
        assert len(b.constant) == 1, 'a variable-free divisor is added up to one term'
        divisor = b.constant[0]
        if self.reported:
            zeros = divisor.table.filter(pl.col(CONSTANT) == 0)
            if divisor.dims:
                present = self.scope.product(divisor.dims).select(*divisor.dims)
                present = present.join(zeros.select(*divisor.dims), on=list(divisor.dims), how='anti')
            else:
                count = zeros.select(pl.len().alias('#zeros'))
                present = pl.LazyFrame({PRESENT: [True]}).join(count, how='cross').filter(pl.col('#zeros') == 0)
                present = present.select(PRESENT)
            divisor = replace(divisor, presences=(*divisor.presences, Presence(present, divisor.dims)))
        return map_terms(a, lambda p: times_constant(spread_term(self.scope, p, divisor.dims), divisor, divide=True))

    def _shaped(
        self,
        e: program.Sum | program.Join | program.Translate | program.WindowSum,
        reads: tuple[str, ...],
        acts: tuple[str, ...],
        inner: ExpressionTerms | None = None,
    ) -> ExpressionTerms:
        """One shape operator applied to its operand's terms, *inner* where the caller already holds them.

        *reads* are the dimensions the operator keys each term by, and *acts*
        those among them it moves or sums along. A term lacking one is constant
        along it, so it is repeated there first: a term along all of them, and
        a constant along the ones it does not act along, since the operator
        refuses a constant short of those. A node that is not one-to-one mixes
        input coordinates, so absence reaches the operand first
        ([`propagate_absence`][specsolve._engine.terms.propagate_absence]).
        """
        inner = self.terms(e.operand) if inner is None else inner
        constant_along = tuple(d for d in reads if d not in acts)
        inner = map_terms(
            inner, lambda p: spread_term(self.scope, p, constant_along if p.kind == 'constant' else reads)
        )
        if fan_in(e) != 'one-to-one':
            assert isinstance(e, program.Sum | program.WindowSum), 'only a sum fans in'
            along = tuple(axis.dimension for axis in e.over) if isinstance(e, program.Sum) else (e.along,)
            inner = propagate_absence(inner, self.scope, along)
        if isinstance(e, program.Translate):
            over_a_variable = bool(inner.linear or inner.quadratic)
            return map_terms(
                inner, lambda p: translate_term(self.scope, p, e, self.context, over_a_variable=over_a_variable)
            )
        return map_terms(inner, lambda p: self._reshaped(e, p))

    def _reshaped(self, e: program.Sum | program.Join | program.WindowSum, p: Term) -> Term:
        """*p* through a sum, a sum through a relation, a lookup or a window.

        A sum drops the summed dimensions and a sum through a relation relabels
        the ones it drops to the ones it adds, with no aggregate: the terminal
        ``sum(coeff)`` at assembly collapses the rows, and a keyed relation
        neither duplicates nor drops a term. Both drop the presence, since a
        reduction skips absent coordinates. A lookup spreads the dropped
        dimensions back out over the added ones, the adjoint of a group; it is
        pointwise, so it reports absence ([`_pulled_back`][]).
        """
        if isinstance(e, program.WindowSum):
            return self._empty_sums(window_term(self.scope, p, e, self.context))
        if isinstance(e, program.Join):
            missing = [d for d in e.columns.dropped_dims if d not in p.dims]
            if missing:
                refuse_a_term_without_the_dims(p, missing, self.context, 'at(by=)')
            return replace(self._remap_term(p, e.columns), presences=self._pulled_back(p, e.columns))
        if isinstance(e.operand, program.Join) and e.operand.columns.axes:
            columns = e.operand.columns
            missing = [d for d in columns.dropped_dims if d not in p.dims]
            if missing:
                over = list(columns.dropped_dims)
                refuse_a_term_without_the_dims(p, missing, self.context, f'sum(by=) over {over}')
            return self._empty_sums(self._remap_term(p, columns))
        over = tuple(axis.dimension for axis in e.over)
        missing = [d for d in over if d not in p.dims]
        if missing:
            refuse_a_term_without_the_dims(p, missing, self.context, f'sum(over={list(over)})')
        keep = tuple(d for d in p.dims if d not in over)
        table = p.table.select(*keep, *p.carried)
        summed = Term(keep, table, p.kind, region=region_over(p.region, keep), parameters=p.parameters)
        return self._empty_sums(summed if p.signed_variable is None else summed.as_signed_variable(*p.signed_variable))

    def _empty_sums(self, p: Term) -> Term:
        """Reduced *p* with a zero row at every coordinate of its dimensions that no label lands in.

        An empty sum is zero, not a gap, and the coverage check cannot tell the
        two apart, so the zero is written here: a dimension with no labels, a
        group its relation maps no label to, a window of width zero or over no
        row, and a label a ``cases:`` region leaves out all land nowhere. A
        ``missing: 0`` parameter short of a label leaves the sum one term
        fewer. Only for a constant term: a sum of no variable has no column to
        put a zero on. A zero stays inside the presences *p* carries, as every
        term's rows do: a window whose width is absent is no window, and a
        power of its zero would be a coefficient.
        """
        if p.kind != 'constant':
            return p
        if not p.dims:
            zero = pl.LazyFrame({CONSTANT: [0.0]}, schema={CONSTANT: pl.Float64})
            return replace(p, table=pl.concat([p.table.select(*p.carried), zero.select(*p.carried)]))
        first = self.scope.attached.dimensions[p.dims[0]].table.select(pl.col(LABEL).alias(p.dims[0]))
        universe = self.scope.spread(first, p.dims[1:])
        empty = universe.join(p.table.select(*p.dims).unique(), on=list(p.dims), how='anti')
        zeros = where_present(empty, p.presences).with_columns(pl.lit(0.0, dtype=pl.Float64).alias(CONSTANT))
        return replace(p, table=pl.concat([p.table.select(*p.dims, *p.carried), zeros.select(*p.dims, *p.carried)]))

    def _pulled_back(self, p: Term, a: program.JoinColumns) -> tuple[Presence, ...]:
        """Where a lookup's variables exist, joined on the fine dimensions they now span.

        The remap's inner join swallows both the operand's absence and the
        relation's; unreported, the row survives to assert ``x <= 0`` where
        the model said nothing.
        """
        kept = tuple(a.dim(role) for role in a.kept)
        fine = (*kept, *a.added_dims)
        table = mapping(self.scope.attached.relations, a)
        reachable = table.select(*kept, *(pl.col(landing(d)).alias(d) for d in a.added_dims)).unique()
        if not p.presences:
            total = self.scope.attached.product_size(fine)
            reached = reachable.select(pl.len()).pipe(collected).item()
            return () if reached == total else (Presence(reachable, fine),)

        def pulled(presence: Presence) -> Presence:
            presence = presence.written_out(self.scope)
            if not presence.keys:
                return Presence(presence.narrow(reachable), fine)
            if all(i in presence.keys for i in a.joined_dims):
                return Presence(*walk_join(presence.table, table, a, presence.keys))
            widened = self.scope.widen(presence.table, presence.keys, p.dims)
            return Presence(*walk_join(widened, table, a, p.dims))

        return tuple(pulled(x) for x in p.presences)

    def _remap_term(self, p: Term, columns: program.JoinColumns) -> Term:
        """Trade the dimensions *columns* drops for the ones it adds, through its relation."""
        table, dims = walk_join(p.table, mapping(self.scope.attached.relations, columns), columns, p.dims, p.carried)
        return Term(dims, table, p.kind, region=region_over(p.region, dims), parameters=p.parameters)

    def _region(self, r: program.Region) -> ExpressionTerms:
        """One region's value, kept only where that region applies; the language proved the regions disjoint at load.

        A region worth the literal zero builds no term: a term would carry its
        region's claim, which a pullback cannot follow, and be owed at every
        row it lands on. The coordinates a region claims are read once per
        build, over the dimensions its condition reads
        ([`admitted`][specsolve._engine.conditions.admitted]). In a build, a
        region that claims none builds no term: each term would carry presences
        over the full product of its dimensions, read only to be cut away. A
        read keeps it, since a read takes its dimensions from its terms and the
        region may be the only one over a dimension. Each term is cut down to
        what the region claims by an inner join, so a value narrower than the
        condition gains the condition's dimensions; a condition reading no
        dimension filters by its own constant instead.

        A term's presences are kept silent about the coordinates the region
        does not claim: unwidened, they would unmake rows another region
        covers. The region's few claimed rows are kept beside a presence, as
        the presence of the region's condition, rather than its complement
        written out, which is the product of its dimensions widened to the
        presence's columns. Keyed by no dimension, both halves are the scalar
        marker [`PRESENT`][specsolve._engine.terms.PRESENT], since a table
        with no columns holds no rows.
        """
        when = r.when
        on = tuple(d for d in self.scope.program.dimensions if d in when.dims)
        truth = admitted(self.scope, on, when) if on else None
        if truth is not None and not truth.height and self.builds:
            return ExpressionTerms()
        claimed = truth.lazy() if truth is not None else None

        def relaxed(x: Presence) -> Presence:
            if claimed is not None and on and x.keys:
                return replace(x, unclaimed=(*x.unclaimed, Presence(claimed, on, of=('condition', when))))
            x = x.written_out(self.scope)
            join_columns = tuple(dict.fromkeys((*x.keys, *on)))
            complement = narrowed(self.scope, on, ~when)
            if not join_columns:
                marks = [f.with_columns(pl.lit(True).alias(PRESENT)).select(PRESENT) for f in (x.table, complement)]
                return Presence(pl.concat(marks).unique(), join_columns)
            elsewhere = complement.select(*on) if on else complement.select(UNIT)
            widened = [self.scope.widen(x.table, x.keys, join_columns), self.scope.widen(elsewhere, on, join_columns)]
            return Presence(pl.concat(widened, how='vertical_relaxed').unique(), join_columns)

        def kept(p: Term) -> Term:
            presences = tuple(relaxed(x) for x in p.presences)
            region = both_regions(p.region, when)
            if claimed is None:
                joined, condition = query_condition(self.scope, p.table, when, p.dims)
                table = joined.filter(condition.fill_null(value=False)).select(*p.dims, *p.carried)
                return replace(p, table=table, presences=presences, region=region)
            shared = tuple(d for d in p.dims if d in on)
            out_dims = p.dims + tuple(d for d in on if d not in p.dims)
            table = join_on(p.table, claimed, shared, 'inner').select(*out_dims, *p.carried)
            return replace(p, dims=out_dims, table=table, presences=presences, region=region)

        return map_terms(self.terms(r.value), kept)
