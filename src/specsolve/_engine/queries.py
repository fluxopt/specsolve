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
from collections import Counter
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Literal, assert_never

import numpy as np
import polars as pl
from mathspec import program
from mathspec.program import walk

from specsolve._collect import collected, collected_all
from specsolve._engine.attaching import refuse_a_negative_window
from specsolve._engine.conditions import Carrier, falsy_if_null, narrowed, query_condition
from specsolve._engine.relations import landed, mapping, walk_join
from specsolve._engine.scope import UNIT, Scope, missing_value
from specsolve._engine.shifts import translate_term, walked_dims, window_term
from specsolve._engine.specialize import FINITE, largest, magnitude
from specsolve._engine.terms import (
    PRESENT,
    ExpressionTerms,
    Presence,
    Term,
    Unclaimed,
    acted_along,
    both_regions,
    constant_scalar,
    fan_in,
    join_on,
    map_terms,
    negate,
    presences_of,
    propagate_absence,
    refuse_a_term_without_the_dims,
    region_over,
    spread_term,
    times_constant,
    times_variable,
    to_the_power,
)
from specsolve._names import COEFF, COL, CONSTANT, LABEL, ROW, VALUE
from specsolve.errors import SpecsolveError

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence

    from specsolve._engine.indices import Indexed


def _totalled(p: Term) -> pl.LazyFrame:
    """Constant term *p* added up to one ``CONSTANT`` per coordinate, null where any of its rows is.

    A null term of a sum is a divisor's hole, so the total keeps it for the refusal.
    """
    total = pl.when(pl.col(CONSTANT).is_null().any()).then(None).otherwise(pl.col(CONSTANT).sum()).alias(CONSTANT)
    return p.table.group_by(p.dims).agg(total) if p.dims else p.table.select(total)


def _collected(terms: ExpressionTerms) -> ExpressionTerms:
    """*terms* with every table they read collected in one pass: their own, their presences' and those presences' claims."""
    every = [*terms.linear, *terms.constant, *terms.quadratic]
    tables = [p.table for p in every]
    tables += [x.table for p in every for x in p.presences]
    tables += [u.table for p in every for x in p.presences for u in x.unclaimed]
    collected_tables = iter(frame.lazy() for frame in collected_all(tables))
    own = [next(collected_tables) for _ in every]

    def held_presence(x: Presence) -> Presence:
        table = next(collected_tables)
        return replace(x, table=table)

    presences = [tuple(held_presence(x) for x in p.presences) for p in every]
    claims = [[tuple(Unclaimed(next(collected_tables), u.on) for u in x.unclaimed) for x in ps] for ps in presences]
    rebuilt = [
        replace(p, table=t, presences=tuple(replace(x, unclaimed=c) for x, c in zip(ps, cs, strict=True)))
        for p, t, ps, cs in zip(every, own, presences, claims, strict=True)
    ]
    n_lin, n_con = len(terms.linear), len(terms.constant)
    return ExpressionTerms(
        tuple(rebuilt[:n_lin]), tuple(rebuilt[n_lin : n_lin + n_con]), tuple(rebuilt[n_lin + n_con :])
    )


def _one_coefficient(terms: tuple[Term, ...]) -> tuple[Term, ...]:
    """Constant *terms* over one set of dimensions added up to one term ([`_totalled`][]), else *terms* as they are.

    Multiplied as they stand, each term pairs with every variable term of the
    other factor, and the matrix sums the copies back at assembly: a
    difference such as ``bp_x - shift(bp_x)`` doubles a chord row's terms.
    The total is what that pairing would give: a term without a row there is
    not in the stack, and a null value keeps the total null for the coverage
    refusal. A term under a presence keeps its own pairing, since the
    presence narrows where the product may count.
    """
    if len(terms) < 2:
        return terms
    dims = terms[0].dims
    if any(set(p.dims) != set(dims) or p.presences for p in terms):
        return terms
    stacked = Term(dims, pl.concat([p.table.select(*dims, CONSTANT) for p in terms]), 'constant')
    parameters = frozenset[str]().union(*(p.parameters for p in terms))
    return (Term(dims, _totalled(stacked), 'constant', parameters=parameters),)


def _presence(held: Indexed, dims: tuple[str, ...], index: str) -> pl.LazyFrame:
    """The coordinates an entry's rows exist at.

    A scalar's marker is renamed from the *index* column, never a ``pl.lit()``:
    a select of literals alone is length 1, so an absent scalar would come back present.
    """
    if dims:
        return held.table.select(*dims)
    return held.table.select(pl.col(index).alias(PRESENT))


@dataclass(frozen=True)
class Solution:
    """What a solve left, for a query builder reading a named expression at it.

    ``dual`` is ``None`` where the solve left no duals, and ``no_duals`` then
    says why, which is what reading one raises.
    """

    primal: pl.Series
    dual: pl.Series | None
    constraints: Mapping[str, Indexed]
    no_duals: str | None


@dataclass(frozen=True)
class QueryBuilder:
    """Turn program nodes into polars queries over the model's tidy tables.

    ``solution`` is set on the builder a read makes and on no other: with it
    every variable and every ``dual(c)`` turns into a value. ``builds`` is set
    on the builder of a build and on no other: a build places each term on an
    entry's rows by the term's own dimensions, so a term that holds nothing
    can be left out, where a read takes its dimensions from the terms it is given.
    """

    scope: Scope
    solution: Solution | None = None
    builds: bool = False
    _presence_keys: dict[str, tuple[str, ...]] = field(default_factory=dict, compare=False, repr=False)
    _variable_keys: dict[str, pl.DataFrame] = field(default_factory=dict, compare=False, repr=False)
    _read_counts: dict[str, int] = field(default_factory=dict, compare=False, repr=False)
    _named: dict[tuple[str, bool], ExpressionTerms] = field(default_factory=dict, compare=False, repr=False)
    _multiplying: dict[str, bool] = field(default_factory=dict, compare=False, repr=False)
    _bounds: dict[int, float] = field(default_factory=dict, compare=False, repr=False)
    _magnitudes: dict[str, float] = field(default_factory=dict, compare=False, repr=False)
    _claims: dict[tuple[program.Mask, tuple[str, ...]], pl.DataFrame] = field(
        default_factory=dict, compare=False, repr=False
    )

    # ------------------------------------------------------------------
    # bounds
    # ------------------------------------------------------------------

    def bounds(self, table: pl.LazyFrame, variable: str, v: program.Variable) -> pl.LazyFrame:
        """*table* with ``lb``/``ub`` columns for the variable *variable* declares as *v*."""
        carrier = Carrier(table)

        def attach_bound(f: pl.LazyFrame, alias: str, name: str) -> pl.LazyFrame:
            aligned = self._aligned_bound(f, name, v, alias)
            if aligned is not None:
                return aligned
            subject = f"bound parameter '{name}' of variable '{variable}'"
            return self.scope.parameter_join(f, name, v.dims, alias, subject, maintain_order='left')

        def bound(e: program.Expression | None, open_side: float) -> pl.Expr:
            """A bound is a number, a parameter name, or ``None`` where that side is open; the program admits nothing else."""
            if e is None:
                return pl.lit(open_side, dtype=pl.Float64)
            if isinstance(e, program.Constant):
                return pl.lit(float(e.value), dtype=pl.Float64)
            if isinstance(e, program.ParameterReference):
                alias = carrier.once(f'__bound {e.name}__', lambda f, a: attach_bound(f, a, e.name))
                read = pl.col(alias).cast(pl.Float64)
                if self.scope.absent(e.name):
                    return read.fill_null(open_side)
                fill = missing_value(self.scope.program, e.name)
                return read if fill is None else read.fill_null(float(fill))
            msg = f"unsupported node {type(e).__name__} in bounds of variable '{variable}'"
            raise AssertionError(msg)

        lower, upper = bound(v.lower, -math.inf), bound(v.upper, math.inf)
        return carrier.table.with_columns(lower.alias('lb'), upper.alias('ub'))

    def _aligned_bound(
        self, table: pl.LazyFrame, parameter: str, v: program.Variable, alias: str
    ) -> pl.LazyFrame | None:
        """*table* with *parameter* attached by position, or ``None`` to join.

        Position lines up only for a dense parameter over the dimensions of a
        variable without a condition, in order. Height stands in for density because
        duplicates are refused by [`tidy_sources`][specsolve._sources.tidy_sources].
        """
        entry = self.scope.program.parameters[parameter]
        if v.where is not None or tuple(entry.dims) != tuple(v.dims) or not v.dims:
            return None

        expected = math.prod(self.scope.data.dimensions[d].size for d in v.dims)
        values = self.scope.data.parameters[parameter]
        if values.select(pl.len()).pipe(collected).item() != expected:
            return None

        position = self.scope.row_major(v.dims, self.scope.position_of)
        pairs = values.select(position.alias('__at__'), pl.col(VALUE)).pipe(collected)
        return table.with_columns(pl.Series(alias, _scattered(pairs['__at__'], pairs[VALUE], expected)))

    # ------------------------------------------------------------------
    # expressions → terms
    # ------------------------------------------------------------------

    def expression(
        self,
        expr: program.Expression,
        context: str,
        *,
        admits_quadratic: bool = False,
        reported: bool = False,
        drops_zeros: bool = False,
    ) -> ExpressionTerms:
        """Turn an expression into its linear, quadratic and constant terms.

        *admits_quadratic* is the position's ceiling: whether it may hold a
        product of two variables, as the objective and a quadratic constraint
        may. *reported* is set by a read, where a quotient is absent wherever
        its divisor is zero ([`_read_divisor`][]). *drops_zeros* is set by a
        build for a position where a variable term that is exactly zero
        changes nothing: the objective, and a constraint whose every row holds
        a term no product forms. There a product with a variable leaves out
        the rows where it is exactly zero ([`_ExpressionWalk._product`][]),
        which assembly would prune. The asserts are the program-boundary
        backstop to ``mathspec.degree``. No join in the walk maintains order;
        the code that reads a table verifies order there.
        """
        return _ExpressionWalk(self, context, admits_quadratic, reported, drops_zeros).terms(expr)

    def _bound(self, e: program.Expression) -> float:
        """[`largest`][] of *e* against this build's data, each node and each parameter asked once per builder."""
        return largest(e, self.scope.data, self._bounds, self._magnitude)

    def _magnitude(self, name: str) -> float:
        """[`magnitude`][] of parameter *name*, read the first time a product asks and held for the build."""
        if name not in self._magnitudes:
            self._magnitudes[name] = magnitude(name, self.scope.data)
        return self._magnitudes[name]

    def _parameter_term(self, name: str) -> Term:
        """A parameter as a constant term, keyed by its declared dimensions, present only at its rows under ``missing: absent``."""
        dims = self.scope.program.parameters[name].dims
        table = self.scope.data.parameters[name].select(*dims, pl.col(VALUE).cast(pl.Float64).alias(CONSTANT))
        present = table.select(*dims) if dims else table.select(pl.col(CONSTANT).is_not_null().alias(PRESENT))
        presences = ()
        if self.scope.absent(name):
            keys = self._sparse_along(name, dims, present) if dims else dims
            presences = (Presence(present if keys == dims else present.select(*keys).unique(), keys),)
        return Term(dims, table, 'constant', presences=presences, parameters=frozenset({name}))

    def _sparse_along(self, name: str, dims: tuple[str, ...], present: pl.LazyFrame) -> tuple[str, ...]:
        """The dimensions of parameter *name* its rows leave a hole along, so its presence is keyed by those alone.

        A presence keyed by a dimension the rows are complete along is that
        many times larger than it needs to be, and a ``cases:`` region over
        the others widens it to their full product. A coordinate is never
        held twice, so rows that number the distinct keys of the other
        dimensions times the size of one cover that one completely.
        """
        if name in self._presence_keys:
            return self._presence_keys[name]
        keys, rows = list(dims), self.scope.data.parameter_rows[name]
        for d in reversed(dims):
            rest = [k for k in keys if k != d]
            if not rest:
                continue
            distinct = present.select(rest).unique().select(pl.len()).pipe(collected).item()
            if distinct * self.scope.data.dimensions[d].size == rows:
                keys, rows = rest, distinct
        self._presence_keys[name] = tuple(keys)
        return tuple(keys)

    def _named_terms(self, name: str, build: Callable[[], ExpressionTerms], *, drops_zeros: bool) -> ExpressionTerms:
        """The terms of the named expression *name*, built once per build where the program reads it more than once.

        A term is a query, so two entries reading one expression run it twice.
        Where its read count is two or more, its tables, the tables that say
        where its terms exist and the coordinates its cases claim are collected
        once, together, and each reader joins what is in memory. Read once, it stays
        a query, so the entry's own joins still push down into it. A read is
        built every time: it reads at a solution. Built with *drops_zeros*,
        the terms are held apart from those built without, since they lack
        rows a position without it reads.
        """
        if not self.builds or self.solution is not None:
            return build()
        if not self._read_counts:
            counts = Counter(
                n.name for n in walk(*self.scope.program.roots) if isinstance(n, program.ExpressionReference)
            )
            self._read_counts.update(counts)
        if self._read_counts[name] < 2:
            return build()
        key = (name, drops_zeros)
        if key not in self._named:
            self._named[key] = _collected(build())
        return self._named[key]

    def _multiplies(self, e: program.ExpressionReference) -> bool:
        """Whether *e* holds a product with a variable under it, the one place ``drops_zeros`` changes a term."""
        if e.name not in self._multiplying:
            self._multiplying[e.name] = any(
                isinstance(n, program.Multiply) and program.carries_variable(n) for n in walk(e.body)
            )
        return self._multiplying[e.name]

    def _claimed(self, when: program.Mask, on: tuple[str, ...]) -> pl.DataFrame:
        """The coordinates over *on* where *when* holds, read once per build however many regions ask."""
        key = (when, on)
        if key not in self._claims:
            self._claims[key] = narrowed(self.scope, on, when).select(*on).pipe(collected)
        return self._claims[key]

    def _variable_term(self, name: str) -> Term:
        """A variable as a linear term with unit coefficients."""
        dims = self.scope.program.variables[name].dims
        table = self.scope.variables[name].table.select(*dims, COL, pl.lit(1.0, dtype=pl.Float64).alias(COEFF))
        return Term(dims, table, 'linear', presences=self._variable_presences(name, dims))

    def _variable_presences(self, name: str, dims: tuple[str, ...]) -> tuple[Presence, ...]:
        """Presence only for a variable with a condition under ``missing: absent``, keyed explicitly as [`Presence`][] requires.

        A variable is its condition crossed with every dimension the condition
        does not read, so its presence is keyed by the dimensions it reads.
        Keyed by all of them, a ``cases:`` region over fewer widens it to
        their full product.
        """
        entry = self.scope.program.variables[name]
        if entry.where is None or entry.missing != 'absent':
            return ()
        read = tuple(d for d in dims if d in entry.where.dims)
        if read and len(read) < len(dims):
            if name not in self._variable_keys:
                self._variable_keys[name] = narrowed(self.scope, read, entry.where).select(*read).pipe(collected)
            return (Presence(self._variable_keys[name].lazy(), read),)
        return (Presence(_presence(self.scope.variables[name], dims, COL), dims),)

    def _solved_term(self, name: str) -> Term:
        """A variable at its primal — the constant term a read turns it into, carrying the presence its linear term would.

        Under a numeric ``missing:`` it is filled with that number over the full product,
        because a nonlinear read such as ``0.5 ** x`` tells a value from no row.
        """
        assert self.solution is not None
        held, entry = self.scope.variables[name], self.scope.program.variables[name]
        dims = entry.dims
        keys = dims or (UNIT,)
        rows = held.table.select(*keys).with_columns(held.share(self.solution.primal).alias(CONSTANT))
        if entry.where is not None and not isinstance(entry.missing, str):
            everywhere = narrowed(self.scope, dims, None).select(*keys)
            rows = join_on(everywhere, rows, keys, 'left').with_columns(
                pl.col(CONSTANT).fill_null(float(entry.missing))
            )
        return Term(dims, rows.select(*dims, CONSTANT), 'constant', presences=self._variable_presences(name, dims))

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
        held, dims = solution.constraints[name], self.scope.program.constraints[name].dims
        table = held.valued(dims, solution.dual.alias(CONSTANT))
        return Term(dims, table, 'constant', presences=(Presence(_presence(held, dims, ROW), dims),))

    def _read_divisor(self, divisor: Term) -> Term:
        """*divisor* absent wherever it is zero, which is how a reported quotient reads a zero divisor.

        *divisor* is already one value per coordinate ([`_added_up`][]). The
        presence admits every coordinate but the zeros, not every coordinate
        the divisor has: a divisor parameter short of a row stays a null for
        the refusal to find.
        """
        zeros = divisor.table.filter(pl.col(CONSTANT) == 0)
        if divisor.dims:
            present = narrowed(self.scope, divisor.dims, None).select(*divisor.dims)
            present = present.join(zeros.select(*divisor.dims), on=list(divisor.dims), how='anti')
        else:
            count = zeros.select(pl.len().alias('__zeros__'))
            present = pl.LazyFrame({PRESENT: [True]}).join(count, how='cross').filter(pl.col('__zeros__') == 0)
            present = present.select(PRESENT)
        return replace(divisor, presences=(*divisor.presences, Presence(present, divisor.dims)))

    def _factor(self, terms: ExpressionTerms, operand: program.Expression) -> ExpressionTerms:
        """A product's factor with each constant term added up to one value per coordinate ([`_totalled`][]).

        A sum leaves one row per term of the sum for the aggregate at assembly.
        Joined to the other factor as it is, each of its rows would repeat every
        term there, so a factor with a reduction under it is added up first.
        """
        if all(fan_in(node) == 'one-to-one' for node in program.walk(operand)):
            return terms
        return replace(terms, constant=tuple(replace(p, table=_totalled(p)) for p in terms.constant))

    def _added_up(
        self, terms: ExpressionTerms, operand: program.Expression, *, absent: Literal['zero', 'spreads']
    ) -> ExpressionTerms:
        """*terms* as one constant term with one value per coordinate — a divisor, or a power's base or exponent.

        A sum reaches ``/`` and ``**`` still holding one row per term of the sum
        ([`_sum_term`][]), so an operand with a reduction under it is totalled
        first ([`_totalled`][]). Several terms are added up too: addition does
        not distribute over ``/`` or ``**``. At a build, *absent* is what a
        parameter with no row adds ([`summed_onto`][]): a divisor ``spreads``,
        so the null coefficient is refused naming the parameter, and a power's
        operand reads it as ``zero``. A term built under a ``cases:`` region
        is added up even alone: a region worth the literal zero builds no term,
        so the coordinates it claims read zero rather than a null, which a
        divisor would refuse as a missing row. At a read, several terms add up
        null where no term has a value, so a divisor's hole is reported rather
        than divided by an invented zero. An operand carrying a variable passes
        through, for the program-boundary assert behind it.
        """
        if terms.linear or terms.quadratic:
            return terms
        constant = terms.constant
        if len(constant) == 1 and constant[0].region is None:
            if all(fan_in(node) == 'one-to-one' for node in program.walk(operand)):
                return terms
            return ExpressionTerms((), (replace(constant[0], table=_totalled(constant[0])),))
        dims, presences = self.scope.spanned(constant), presences_of(constant)
        carrier = narrowed(self.scope, dims, None)
        for presence in presences:
            carrier = presence.narrow(carrier, presence.joined_on or ())
        added = self.summed_onto(constant, carrier, absent='hole' if self.solution is not None else absent)
        parameters = frozenset[str]().union(*(p.parameters for p in constant))
        return ExpressionTerms((), (Term(dims, added, 'constant', presences=tuple(presences), parameters=parameters),))

    def summed_onto(
        self, terms: Sequence[Term], carrier: pl.LazyFrame, *, absent: Literal['zero', 'hole', 'spreads']
    ) -> pl.LazyFrame:
        """Constant *terms* added per coordinate onto *carrier* — its columns, then ``CONSTANT``.

        *carrier* holds one row per coordinate of
        [`spanned`][specsolve._engine.scope.Scope.spanned], narrowed by
        the caller to where every variable under the terms exists. *absent*
        is what a term with no value adds: ``zero``; ``hole``, null where no
        term has a value; ``spreads``, null where any term has none inside
        the ``cases:`` region it was built under ([`_zero_outside`][]).
        """
        assert terms, 'an expression has at least one term'
        assert all(p.kind == 'constant' for p in terms), 'a read turns every variable into its value'
        columns = [f'__term {i}__' for i in range(len(terms))]
        for p, column in zip(terms, columns, strict=True):
            carrier = join_on(carrier, constant_scalar(p).rename({CONSTANT: column}), p.dims, 'left')
            if absent == 'spreads' and p.region is not None:
                carrier = self._zero_outside(carrier, column, p.region, self.scope.spanned(terms))
        total = pl.sum_horizontal(columns, ignore_nulls=absent != 'spreads')
        if absent == 'hole':
            total = pl.when(pl.any_horizontal([pl.col(c).is_not_null() for c in columns])).then(total).otherwise(None)
        return carrier.select(pl.exclude(columns), total.alias(CONSTANT))

    def _zero_outside(
        self, carrier: pl.LazyFrame, column: str, region: program.Mask, dims: tuple[str, ...]
    ) -> pl.LazyFrame:
        """*carrier* with *column* read as zero at the coordinates of *dims* that *region* does not claim.

        A term built under a ``cases:`` region has rows only inside it, and the
        regions are disjoint, so a divisor that is null wherever any term has
        no row would find a hole at every coordinate another region claims.
        """
        keys = list(dims or (UNIT,))
        claimed = narrowed(self.scope, dims, region).select(*keys).with_columns(pl.lit(True).alias('__claimed__'))
        inside = carrier.join(claimed, on=keys, how='left')
        value = pl.when(pl.col('__claimed__')).then(pl.col(column)).otherwise(0.0)
        return inside.with_columns(value.alias(column)).drop('__claimed__')

    # ------------------------------------------------------------------
    # shape operators — one dimension rewritten per term
    # ------------------------------------------------------------------

    def _sum_term(self, p: Term, over: tuple[str, ...], context: str) -> Term:
        """Drop the summed dimensions — not an aggregate; the terminal ``sum(coeff)`` at assembly collapses the rows.

        Constructed rather than ``replace``d so presence is dropped: a reduction
        skips absent slots.
        """
        missing = [d for d in over if d not in p.dims]
        if missing:
            refuse_a_term_without_the_dims(p, missing, context, f'sum(over={list(over)})')
        keep = tuple(d for d in p.dims if d not in over)
        table = p.table.select(*keep, *p.carried)
        return self._empty_sums(Term(keep, table, p.kind, region=region_over(p.region, keep), parameters=p.parameters))

    def _group_term(self, p: Term, columns: program.JoinColumns, context: str) -> Term:
        """Relabel the dimensions the join drops to the ones it adds, through its relation.

        No aggregate, as for [`_sum_term`][]: a keyed relation neither
        duplicates nor drops a term, and a bare one fans out into the
        many-to-many sum.
        """
        over = columns.dropped_dims
        missing = [d for d in over if d not in p.dims]
        if missing:
            refuse_a_term_without_the_dims(p, missing, context, f'sum(by=) over {list(over)}')
        return self._empty_sums(self._remap_term(p, columns))

    def _empty_sums(self, p: Term) -> Term:
        """Reduced *p* with a zero row at every coordinate of its dimensions that no label lands in.

        An empty sum is zero, not a hole, and [`coverage.constant_side`][]
        cannot tell the two apart, so the zero is written here: a dimension
        with no labels, a group its relation maps no label to, a window of
        width zero or over no row, and a label a ``cases:`` region leaves out
        all land nowhere. Asked of the term rather than the relation for that
        last reason. A `missing: 0` parameter short of a label leaves the sum one
        term fewer. Only for a constant term: a row with no terms is not built.
        """
        if p.kind != 'constant':
            return p
        if not p.dims:
            zero = pl.LazyFrame({CONSTANT: [0.0]}, schema={CONSTANT: pl.Float64})
            return replace(p, table=pl.concat([p.table.select(*p.carried), zero.select(*p.carried)]))
        first = self.scope.data.dimensions[p.dims[0]].table.select(pl.col(LABEL).alias(p.dims[0]))
        universe = self.scope.spread(first, p.dims[1:])
        empty = universe.join(p.table.select(*p.dims).unique(), on=list(p.dims), how='anti')
        zeros = empty.with_columns(pl.lit(0.0, dtype=pl.Float64).alias(CONSTANT)).select(*p.dims, *p.carried)
        return replace(p, table=pl.concat([p.table.select(*p.dims, *p.carried), zeros]))

    def _at_term(self, p: Term, a: program.JoinColumns, context: str) -> Term:
        """Spread the dropped dimensions back out over the added ones — the adjoint of a group.

        The join fans out, so a later reduction can bring two copies of one
        ``COL`` into a row, where the terminal aggregate adds them. Unlike
        a group it is pointwise, so it reports absence.
        """
        missing = [d for d in a.dropped_dims if d not in p.dims]
        if missing:
            refuse_a_term_without_the_dims(p, missing, context, 'at(by=)')
        remapped = self._remap_term(p, a)
        return replace(remapped, presences=self._pulled_back_presences(p, a))

    def _pulled_back_presences(self, p: Term, a: program.JoinColumns) -> tuple[Presence, ...]:
        """Where a lookup's variables exist, joined on the fine dimensions they now span, as [`Presence`][] requires.

        [`_remap_term`][]'s inner join swallows both the operand's absence and
        the relation's; unreported, the row survives to assert ``x <= 0`` where
        the model said nothing.
        """
        joined = tuple(a.dim(role) for role in a.kept)
        fine = (*joined, *a.added_dims)
        table = mapping(self.scope.data.relations, a)
        reachable = landed(table, a).unique()
        if not p.presences:
            total = math.prod(self.scope.data.dimensions[d].size for d in fine)
            reached = reachable.select(pl.len()).pipe(collected).item()
            return () if reached == total else (Presence(reachable, fine),)

        def pulled(presence: Presence) -> Presence:
            presence = presence.materialized(self.scope, p.dims)
            join_columns = presence.join_columns(p.dims)
            if not join_columns:
                return Presence(presence.narrow(reachable, join_columns), fine)
            carries_targets = all(i in join_columns for i in a.joined_dims)
            source, join_columns = (
                (presence.table, join_columns)
                if carries_targets
                else (self.scope.widen(presence.table, join_columns, p.dims), p.dims)
            )
            return Presence(*walk_join(source, table, a, join_columns))

        return tuple(pulled(x) for x in p.presences)

    def _remap_term(self, p: Term, columns: program.JoinColumns) -> Term:
        """Trade the dimensions *columns* drops for the ones it adds, through its relation."""
        table, dims = walk_join(p.table, mapping(self.scope.data.relations, columns), columns, p.dims, p.carried)
        return Term(dims, table, p.kind, region=region_over(p.region, dims), parameters=p.parameters)


@dataclass(frozen=True)
class _ExpressionWalk:
    """One call of [`QueryBuilder.expression`][]: the builder, and the position the expression stands in.

    Every operator reads the same five values: the builder, the context its
    assertions name, whether a product of two variables is admitted, whether
    a quotient is read, and whether a product may leave out its exact zeros
    ([`QueryBuilder.expression`][]). One walk holds them, one method per
    operator.
    """

    builder: QueryBuilder
    context: str
    admits_quadratic: bool
    reported: bool
    drops_zeros: bool = False

    @property
    def scope(self) -> Scope:
        return self.builder.scope

    def _within(self, *, drops_zeros: bool) -> _ExpressionWalk:
        """This walk for an operand, which may leave out its exact zeros only where *drops_zeros* says so."""
        return self if drops_zeros == self.drops_zeros else replace(self, drops_zeros=drops_zeros)

    def terms(self, e: program.Expression) -> ExpressionTerms:
        """*e*'s terms, one operator at a time."""
        builder, context = self.builder, self.context
        if isinstance(e, program.Constant):
            table = pl.LazyFrame({CONSTANT: [float(e.value)]}, schema={CONSTANT: pl.Float64})
            return ExpressionTerms((), (Term((), table, 'constant'),))
        if isinstance(e, program.ParameterReference):
            return ExpressionTerms((), (builder._parameter_term(e.name),))
        if isinstance(e, program.VariableReference):
            if builder.solution is None:
                return ExpressionTerms((builder._variable_term(e.name),), ())
            return ExpressionTerms((), (builder._solved_term(e.name),))
        if isinstance(e, program.Dual):
            assert builder.solution is not None, (
                f'in {context}: a dual reached a build — the language keeps one out of the math'
            )
            return ExpressionTerms((), (builder._dual_term(e.constraint),))
        if isinstance(e, program.Negate):
            return map_terms(self.terms(e.operand), negate)
        if isinstance(e, program.Add):
            a, b = self.terms(e.left), self.terms(e.right)
            return ExpressionTerms(a.linear + b.linear, a.constant + b.constant, a.quadratic + b.quadratic)
        if isinstance(e, program.Multiply):
            return self._product(e)
        if isinstance(e, program.Divide):
            return self._quotient(e)
        if isinstance(e, program.Power):
            return self._power(e)
        if isinstance(e, program.Sum):
            if isinstance(e.operand, program.Join) and e.operand.columns.axes:
                join = e.operand
                assert e.over == join.columns.axes, 'a sum through a relation sums exactly the axes its join opens'
                columns = join.columns
                return self._shaped(
                    e,
                    lambda p: builder._group_term(p, columns, context),
                    columns.joined_dims,
                    columns.dropped_dims,
                    self.terms(join.operand),
                )
            over = _dimensions(e.over)
            return self._shaped(e, lambda p: builder._sum_term(p, over, context), over, over)
        if isinstance(e, program.Join):
            assert not e.columns.axes, f'in {context}: a join that opens axes stands under the sum over them'
            at = e.columns
            return self._shaped(e, lambda p: builder._at_term(p, at, context), at.joined_dims, at.dropped_dims)
        if isinstance(e, program.Translate):
            operand = self.terms(e.operand)
            over_a_variable = bool(operand.linear or operand.quadratic)
            return self._shaped(
                e,
                lambda p: translate_term(self.scope, p, e, context, over_a_variable=over_a_variable),
                walked_dims(self.scope, e),
                (e.along,),
                operand,
            )
        if isinstance(e, program.WindowSum):
            if isinstance(e.width, str):
                refuse_a_negative_window(self.scope.data, e.width)
            walk = walked_dims(self.scope, e)
            return self._shaped(
                e, lambda p: builder._empty_sums(window_term(self.scope, p, e, context)), walk, (e.along,)
            )
        if isinstance(e, program.Cases):
            return self._cases(e)
        if isinstance(e, program.ExpressionReference):
            within = self._within(drops_zeros=self.drops_zeros and builder._multiplies(e))
            return builder._named_terms(e.name, lambda: within.terms(e.body), drops_zeros=within.drops_zeros)
        assert_never(e)

    def _product(self, e: program.Multiply) -> ExpressionTerms:
        """``a * b``, every pairing of both operands' terms formed once, both mixed products included.

        A variable meets the other factor's constants added up
        ([`_one_coefficient`][]); a constant meets them one by one, since
        the coverage check reads those products term by term and region by
        region. A constant term owes a factor's parameters only where the
        other factor carries no variable ([`Term.parameters`][]).

        Under ``drops_zeros``, a pairing with a variable is formed only where
        the constant it meets is not zero, and not at all where the other
        factor is zero at every row: its coefficient there is exactly zero.
        That needs the variable's side bounded ([`largest`][]), since a null
        or an infinite coefficient times zero is refused rather than zero, and
        a factor keeps ``drops_zeros`` only where the other is bounded, which
        keeps a zero it left out zero. A constant meets a constant whole.
        """
        builder = self.builder
        bounds = (builder._bound(e.left), builder._bound(e.right)) if self.drops_zeros else (math.inf, math.inf)
        exact = tuple(self.drops_zeros and bound <= FINITE for bound in bounds)
        a, b = (
            builder._factor(self._within(drops_zeros=other).terms(f), f)
            for f, other in zip((e.left, e.right), reversed(exact), strict=True)
        )
        a_vanishes, b_vanishes = exact[0] and bounds[1] == 0, exact[1] and bounds[0] == 0
        assert not ((a.quadratic and b.linear) or (b.quadratic and a.linear) or (a.quadratic and b.quadratic)), (
            f'in {self.context}: a product of degree 3 reached the query builder'
        )
        assert self.admits_quadratic or not (a.linear and b.linear), (
            f'in {self.context}: a quadratic product in an affine position'
        )
        a_one, b_one = _one_coefficient(a.constant), _one_coefficient(b.constant)
        if exact[0]:
            b_one = _nonzero(b_one)
        if exact[1]:
            a_one = _nonzero(a_one)
        quadratic = tuple(
            _formed(times_variable(t, u), vanishes=a_vanishes or b_vanishes) for t in a.linear for u in b.linear
        )
        quadratic += tuple(
            _formed(times_constant(q, c, 'quadratic'), vanishes=a_vanishes) for q in a.quadratic for c in b_one
        )
        quadratic += tuple(
            _formed(times_constant(q, c, 'quadratic'), vanishes=b_vanishes) for q in b.quadratic for c in a_one
        )
        linear = tuple(_formed(times_constant(t, c, t.kind), vanishes=a_vanishes) for t in a.linear for c in b_one)
        linear += tuple(_formed(times_constant(t, c, t.kind), vanishes=b_vanishes) for t in b.linear for c in a_one)
        a_carries, b_carries = bool(a.linear or a.quadratic), bool(b.linear or b.quadratic)
        constant = tuple(
            replace(
                times_constant(x, c, 'constant'),
                parameters=(frozenset() if b_carries else x.parameters) | (frozenset() if a_carries else c.parameters),
            )
            for x in a.constant
            for c in b.constant
        )
        return ExpressionTerms(linear, constant, quadratic)

    def _quotient(self, e: program.Divide) -> ExpressionTerms:
        """``a / b``, where *b* carries no variable, added up first to one value per coordinate.

        *a* is repeated along the dimensions of *b* it lacks first: joined across
        the divisor's rows, a coordinate the divisor has no row for would
        drop the quotient rather than leave the null its refusal looks for.
        *a* keeps its exact zeros, since zero over a missing or a zero divisor
        is refused.
        """
        operands = self._within(drops_zeros=False)
        a = operands.terms(e.numerator)
        b = self.builder._added_up(operands.terms(e.divisor), e.divisor, absent='spreads')
        assert not (b.linear or b.quadratic), (
            f'in {self.context}: a divisor carrying a variable reached the query builder'
        )
        assert len(b.constant) == 1, 'a variable-free divisor is added up to one term'
        inv = self.builder._read_divisor(b.constant[0]) if self.reported else b.constant[0]
        a = map_terms(a, lambda p: spread_term(self.scope, p, inv.dims))
        linear = tuple(times_constant(t, inv, t.kind, divide=True) for t in a.linear)
        quadratic = tuple(times_constant(q, inv, 'quadratic', divide=True) for q in a.quadratic)
        constant = tuple(times_constant(x, inv, 'constant', divide=True) for x in a.constant)
        return ExpressionTerms(linear, constant, quadratic)

    def _power(self, e: program.Power) -> ExpressionTerms:
        """``a ** b``, where neither side carries a variable; each side is added up first."""
        a = self.builder._added_up(self.terms(e.base), e.base, absent='zero')
        b = self.builder._added_up(self.terms(e.exponent), e.exponent, absent='zero')
        assert not (a.linear or a.quadratic or b.linear or b.quadratic), (
            f'in {self.context}: a power over variables reached the query builder'
        )
        assert len(a.constant) == 1 and len(b.constant) == 1, 'a variable-free operand is added up to one term'
        return ExpressionTerms((), (to_the_power(a.constant[0], b.constant[0]),))

    def _shaped(
        self,
        e: program.Sum | program.Join | program.Translate | program.WindowSum,
        rewrite: Callable[[Term], Term],
        reads: tuple[str, ...],
        acts: tuple[str, ...],
        inner: ExpressionTerms | None = None,
    ) -> ExpressionTerms:
        """One shape operator applied to its operand's terms, *inner* where the caller already holds them.

        *reads* are the dimensions the rewrite keys each term by, and *acts*
        those among them it moves or sums along. A term lacking one is
        constant along it, so it is repeated there first, as the
        operator's input: a term along all of them, and a constant along
        the ones it does not act along, since the rewrite refuses a
        constant short of those ([`refuse_a_term_without_the_dims`][]).
        A node that is not one-to-one mixes input slots, so absence reaches
        the operand next, a repeated term with it, before the rewrite
        consumes it.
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

    def _cases(self, e: program.Cases) -> ExpressionTerms:
        """Every region added; the language proved them disjoint at load, so nothing is ranked or subtracted.

        A region worth the literal zero adds nothing, so it builds no
        term: a term would carry its region's claim, which a pullback
        cannot follow, and be owed at every row it lands on.
        """
        built = [self._region(r) for r in e.regions if not _zero(r.value)]
        return ExpressionTerms(
            tuple(f for c in built for f in c.linear),
            tuple(f for c in built for f in c.constant),
            tuple(f for c in built for f in c.quadratic),
        )

    def _region(self, r: program.Region) -> ExpressionTerms:
        """One region's value, kept only where that region applies.

        The coordinates it claims are read once, over the dimensions its
        condition reads. In a build, a region that claims none builds no
        term: each term would carry presences over the full product of its
        dimensions, read only to be cut away. A read keeps it, since a read
        takes its dimensions from its terms and the region may be the only
        one over a dimension.
        """
        on = tuple(d for d in self.scope.program.dimensions if d in r.when.dims)
        truth = self.builder._claimed(r.when, on) if on else None
        if truth is not None and not truth.height and self.builder.builds:
            return ExpressionTerms((), ())
        claimed = truth.lazy() if truth is not None else None
        return map_terms(self.terms(r.value), lambda p: self._kept(p, r.when, on, claimed))

    def _kept(self, p: Term, when: program.Mask, on: tuple[str, ...], claimed: pl.LazyFrame | None) -> Term:
        """One term cut down to the coordinates *claimed* over *on*, where the region's condition *when* holds.

        An inner join, so a value narrower than the condition gains
        the condition's dimensions. A condition reading no dimension
        filters by its own constant instead, and *claimed* is ``None``.
        """
        presences = tuple(self._relaxed(x, p.dims, when, on, claimed) for x in p.presences)
        region = both_regions(p.region, when)
        if claimed is None:
            carrier, condition = query_condition(self.scope, p.table, when, p.dims)
            table = carrier.filter(falsy_if_null(condition)).select(*p.dims, *p.carried)
            return replace(p, table=table, presences=presences, region=region)
        shared = tuple(d for d in p.dims if d in on)
        out_dims = p.dims + tuple(d for d in on if d not in p.dims)
        table = join_on(p.table, claimed, shared, 'inner').select(*out_dims, *p.carried)
        return replace(p, dims=out_dims, table=table, presences=presences, region=region)

    def _relaxed(
        self, x: Presence, dims: tuple[str, ...], when: program.Mask, on: tuple[str, ...], claimed: pl.LazyFrame | None
    ) -> Presence:
        """A region's presence, silent about the coordinates the region does not claim.

        Unwidened, it would unmake rows another region covers. The
        regions are disjoint, so each coordinate is still held to the
        one region that claims it. The region's few *claimed* rows are kept
        beside the presence ([`Unclaimed`][specsolve._engine.terms.Unclaimed])
        rather than its complement written out, which is the product of *on*
        widened to the presence's columns. Keyed by no dimension, both halves
        are the scalar marker [`PRESENT`][], since a table with no columns
        holds no rows.
        """
        keys = x.keys(dims)
        if claimed is not None and on and keys:
            return Presence(x.table, keys, (*x.unclaimed, Unclaimed(claimed, on)))
        x = x.materialized(self.scope, dims)
        have = x.join_columns(dims)
        join_columns = tuple(dict.fromkeys((*have, *on)))
        complement = narrowed(self.scope, on, ~when)
        if not join_columns:
            marks = [f.with_columns(pl.lit(True).alias(PRESENT)).select(PRESENT) for f in (x.table, complement)]
            return Presence(pl.concat(marks).unique(), join_columns)
        elsewhere = complement.select(*on) if on else complement.select(UNIT)
        widened = [self.scope.widen(x.table, have, join_columns), self.scope.widen(elsewhere, on, join_columns)]
        return Presence(pl.concat(widened, how='vertical_relaxed').unique(), join_columns)


def _dimensions(over: tuple[program.Axis, ...]) -> tuple[str, ...]:
    """The dimensions a plain sum is over: a join's axis is summed by the group, never here."""
    assert all(axis.column is None for axis in over), 'an axis a join opens is summed under that join'
    return tuple(axis.dimension for axis in over)


def _zero(e: program.Expression) -> bool:
    return isinstance(e, program.Constant) and float(e.value) == 0


def _nonzero(terms: tuple[Term, ...]) -> tuple[Term, ...]:
    """Constant *terms* without their rows that are exactly zero; a null stays, for the refusal that reads it."""
    return tuple(replace(p, table=p.table.filter(pl.col(CONSTANT).ne_missing(0.0))) for p in terms)


def _formed(p: Term, *, vanishes: bool) -> Term:
    """*p*, or *p* with no rows where every coefficient it has is zero, its presences kept: they still place rows."""
    return replace(p, table=p.table.clear()) if vanishes else p


def _scattered(at: pl.Series, values: pl.Series, size: int) -> np.ndarray[tuple[int, ...], np.dtype[np.float64]]:
    """*values* moved to the positions *at* names, one pass, order checked."""
    indices = at.to_numpy()
    written = np.zeros(size, dtype=bool)
    written[indices] = True
    if not written.all():
        msg = 'a parameter passed the density check but does not cover the coordinate product'
        raise SpecsolveError(msg)

    out = np.empty(size, dtype=np.float64)
    out[indices] = values.to_numpy()
    return out
