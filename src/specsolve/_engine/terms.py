"""The terms an expression turns into — linear, quadratic or constant — and the arithmetic over them.

Column conventions:

===================  ==========================================
table                columns
===================  ==========================================
linear term          ``dims…``, ``InternalColumn.COL``, ``InternalColumn.COEFFICIENT``
quadratic term       ``dims…``, ``InternalColumn.COL``, ``InternalColumn.SECOND_COL``, ``InternalColumn.COEFFICIENT``
constant term        ``dims…``, ``InternalColumn.CONSTANT_TERM``
===================  ==========================================
"""

from __future__ import annotations

import operator
from dataclasses import dataclass, replace
from functools import cached_property
from itertools import count
from typing import TYPE_CHECKING, Literal, assert_never

import polars as pl
from mathspec import program

from specsolve._collect import collected
from specsolve._engine.scope import join_on
from specsolve._names import InternalColumn
from specsolve.errors import SpecsolveError

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from specsolve._engine.scope import Scope


@dataclass(frozen=True)
class Presence:
    """The coordinates of *keys* something exists at, standing for every coordinate of every other dimension.

    Where an entry is built, where a term's variable exists, which rows a
    ``missing: absent`` parameter has, which coordinates a region claims. Not
    which rows a term's table has: a ``missing: 0`` gap is a zero coefficient
    there, a condition's gap is absence, and the table cannot tell them apart.

    Attributes:
        table: ``(keys…)``, one row per coordinate; with no key, the one
            column [`InternalColumn.PRESENT`][] and a row where the scalar is present.
        keys: As few dimensions as say it, so narrowing by it joins few rows.
        unclaimed: The ``cases:`` regions that relaxed this presence: a
            coordinate outside all of them is present whatever *table* holds.
            A condition reads a missing row as false under a negation too, so
            outside a region's table is exactly its complement.
        of: The variable, constraint, parameter or condition *table* holds
            and nothing else, so any two presences of it are one; else ``None``.
    """

    table: pl.LazyFrame
    keys: tuple[str, ...]
    unclaimed: tuple[Presence, ...] = ()
    of: tuple[str, object] | None = None

    @property
    def join_columns(self) -> tuple[str, ...]:
        """The columns this presence narrows by: its keys, then each region's."""
        return tuple(dict.fromkeys((*self.keys, *(d for u in self.unclaimed for d in u.keys))))

    @property
    def identity(self) -> tuple[object, ...]:
        """Equal for two presences that narrow alike, and never for two that admit different rows."""
        owner = self.of if self.of is not None else id(self.table)
        return (owner, self.keys, tuple(u.identity for u in self.unclaimed))

    def narrow(self, table: pl.LazyFrame) -> pl.LazyFrame:
        """The rows of *table*, which holds every join column, that this presence admits.

        A region's claim is a flag a left join attaches, read by one filter: a
        split into the rows inside and the rest would read *table* twice.
        """
        keys = list(self.keys)
        if not self.unclaimed:
            if keys:
                return table.join(self.table.select(keys), on=keys, how='semi')
            return table.join(self.table.select(InternalColumn.PRESENT), how='cross').drop(InternalColumn.PRESENT)
        assert keys, 'a presence a region relaxed has a key'
        present = InternalColumn.IN_PRESENCE
        flags = [InternalColumn.IN_REGION.of(i) for i in range(len(self.unclaimed))]
        marked = table.join(
            self.table.select(keys).unique().with_columns(pl.lit(value=True).alias(present)), on=keys, how='left'
        )
        for flag, u in zip(flags, self.unclaimed, strict=True):
            claimed = u.table.select(*u.keys).with_columns(pl.lit(value=True).alias(flag))
            marked = marked.join(claimed, on=list(u.keys), how='left')
        admitted = pl.col(present).is_not_null() | pl.any_horizontal(pl.col(f).is_null() for f in flags)
        return marked.filter(admitted).drop(present, *flags)

    def written_out(self, scope: Scope) -> Presence:
        """This presence as one table over its join columns, for an operator that moves coordinates.

        A region's complement does not survive a map that sends several coordinates to one.
        """
        if not self.unclaimed:
            return self
        columns = self.join_columns
        parts = [scope.widen(self.table.select(*self.keys), self.keys, columns)]
        for u in self.unclaimed:
            everywhere = scope.product(u.keys).select(*u.keys)
            complement = everywhere.join(u.table.select(*u.keys), on=list(u.keys), how='anti')
            parts.append(scope.widen(complement, u.keys, columns))
        return Presence(pl.concat(parts, how='vertical_relaxed').unique(), columns)


@dataclass(frozen=True)
class Factor:
    """Values a term's coefficients are multiplied or divided by, held beside the term rather than in its coefficients.

    A coefficient is its term's own number times the value each factor has at
    the row the term names, so other values at the same coordinates give other
    coefficients and run no query of the term.

    Attributes:
        column: The column of the term's table that names, for each of its
            rows, the row of *values* it reads; null where a divisor has none.
        values: ``(dims…, CONSTANT_TERM)``, one row per coordinate.
        dims: The dimensions *values* is over.
        divides: Whether the coefficient is divided by the value.
    """

    column: str
    values: pl.DataFrame
    dims: tuple[str, ...]
    divides: bool

    def read(self, rows: pl.Series) -> pl.Series:
        """The value at each of *rows*, null where the row is null or the value is."""
        return self.values.get_column(InternalColumn.CONSTANT_TERM).cast(pl.Float64).gather(rows)

    def at_the_rows_of(self, had: Factor) -> Factor | None:
        """This factor with its values in the order *had* has them, or ``None`` where it is over other coordinates."""
        if self.dims != had.dims or self.values.height != had.values.height:
            return None
        if self.values is had.values:
            return self
        keys = list(self.dims)
        if any(self.values.schema[k] != had.values.schema[k] for k in keys):
            return None
        if not keys or self.values.select(keys).equals(had.values.select(keys)):
            return self
        ordered = had.values.select(keys).join(self.values, on=keys, how='left', maintain_order='left', nulls_equal=True)
        if not ordered.select(keys).equals(had.values.select(keys)):
            return None
        present = self.values.select(pl.col(InternalColumn.CONSTANT_TERM).is_not_null().sum()).item()
        if ordered.select(pl.col(InternalColumn.CONSTANT_TERM).is_not_null().sum()).item() != present:
            return None
        return replace(self, values=ordered)

    def has_the_values_of(self, had: Factor) -> bool:
        """Whether this factor, in *had*'s order, reads the same value at every row."""
        value = InternalColumn.CONSTANT_TERM
        return self.values.get_column(value).equals(had.values.get_column(value))


#: Numbers each factor of a process, so no two columns of a term's table share a name.
_FACTOR_NUMBERS = count()


@dataclass(frozen=True)
class Term:
    """One additive term of an expression, over its own dimensions."""

    dims: tuple[str, ...]
    table: pl.LazyFrame
    kind: Literal['linear', 'quadratic', 'constant']
    """What the term carries: one variable, a product of two, or none."""

    presences: tuple[Presence, ...] = ()
    """Where the variables under this term exist; none after a reduction, which skips absent coordinates."""

    regions: tuple[Presence, ...] = ()
    """The ``cases:`` regions a constant term stands in: outside any of them it is worth zero and owes no value.

    Each moves with the term's rows. None under a variable, nor after a
    reduction, which has a value at every coordinate.
    """

    parameters: frozenset[str] = frozenset()
    """The parameters the coverage check asks of: none under a variable, where a gap is a zero coefficient."""

    factors: tuple[Factor, ...] = ()
    """What the coefficients of a term under a variable are multiplied or divided by, in that order; none of a constant term."""

    literal: bool = False
    """Whether a constant term is a number the model writes, which no data changes."""

    _signed_variable: tuple[pl.LazyFrame, str, float] | None = None

    @cached_property
    def values(self) -> pl.DataFrame:
        """A constant term's values, ``(dims…, CONSTANT_TERM)``, collected once for every term that holds them as a factor."""
        return self.table.select(*self.dims, InternalColumn.CONSTANT_TERM).pipe(collected)

    @property
    def value_column(self) -> str:
        """``InternalColumn.COEFFICIENT`` where a variable is under it, ``InternalColumn.CONSTANT_TERM`` otherwise."""
        return InternalColumn.CONSTANT_TERM if self.kind == 'constant' else InternalColumn.COEFFICIENT

    @property
    def signed_variable(self) -> tuple[str, float] | None:
        """The variable this term is, negated or summed, and its sign, else ``None``.

        Known beside the table it had then: rewritten, the term holds another
        table, so it stops being one without being told.
        """
        if self._signed_variable is None or self._signed_variable[0] is not self.table:
            return None
        return self._signed_variable[1:]

    def as_signed_variable(self, name: str, sign: float) -> Term:
        """This term known as variable *name* at *sign*, for as long as it holds its table."""
        return replace(self, _signed_variable=(self.table, name, sign))

    def __neg__(self) -> Term:
        """This term negated; a signed variable stays one, at the opposite sign."""
        negated = replace(self, table=self.table.with_columns(-pl.col(self.value_column)))
        signed = self.signed_variable
        return negated if signed is None else negated.as_signed_variable(signed[0], -signed[1])

    @property
    def carried(self) -> list[str]:
        """The columns besides its dimensions: the column indices, then the value."""
        indices = {
            'linear': [InternalColumn.COL],
            'quadratic': [InternalColumn.COL, InternalColumn.SECOND_COL],
            'constant': [],
        }[self.kind]
        return [*indices, self.value_column, *(factor.column for factor in self.factors)]


def refuse_a_term_without_the_dims(p: Term, dims: Sequence[str], context: str, operator: str) -> None:
    """Refuse *p* where it lacks one of *dims*, which the operator acts along: a constant one is valid YAML this engine cannot build.

    A linear term was repeated along every dimension the operator reads
    ([`spread_term`][]), so one here is a malformed program.
    """
    dims = [d for d in dims if d not in p.dims]
    if not dims:
        return
    if p.kind == 'constant':
        raise SpecsolveError(
            f'in {context}: {operator} acts along {dims}, which a constant term of the expression '
            f'does not carry, and specsolve cannot build that. A constant term becomes its own '
            f'table, so a term with no rows for {dims} has no coordinates for the operator to act on — '
            f'and under a condition, which coordinates those are is known only to the rows. Declare the '
            f'parameter over {dims} and supply it there: the model is the same and the number is unchanged.'
        )
    msg = f'in {context}: {operator} along {dims}, which the expression does not span'
    raise AssertionError(msg)


def spread_term(scope: Scope, p: Term, dims: Sequence[str]) -> Term:
    """*p* repeated at every label of each of *dims* it lacks, the same value at each."""
    missing = [d for d in dims if d not in p.dims]
    if not missing:
        return p
    out = scope.in_dimension_order((*p.dims, *missing))
    return replace(p, dims=out, table=scope.widen(p.table, p.dims, out, p.carried))


@dataclass(frozen=True)
class ExpressionTerms:
    """An expression as the terms it adds up."""

    every: tuple[Term, ...] = ()
    """Every term, of whatever kind, in the order the expression adds them."""

    @property
    def linear(self) -> tuple[Term, ...]:
        """The terms that carry one variable."""
        return tuple(p for p in self.every if p.kind == 'linear')

    @property
    def quadratic(self) -> tuple[Term, ...]:
        """The terms that carry a product of two variables."""
        return tuple(p for p in self.every if p.kind == 'quadratic')

    @property
    def constant(self) -> tuple[Term, ...]:
        """The terms that carry no variable."""
        return tuple(p for p in self.every if p.kind == 'constant')

    def __add__(self, other: ExpressionTerms) -> ExpressionTerms:
        """The terms of the two expressions added."""
        return ExpressionTerms(self.every + other.every)

    def __neg__(self) -> ExpressionTerms:
        """The terms of the expression negated."""
        return map_terms(self, operator.neg)

    def __sub__(self, other: ExpressionTerms) -> ExpressionTerms:
        """The terms of this expression minus *other*."""
        return self + -other


def constant_scalar(p: Term) -> pl.LazyFrame:
    """The constant term summed per coordinate: ``(dims…, InternalColumn.CONSTANT_TERM)``."""
    if not p.dims:
        return p.table.select(pl.col(InternalColumn.CONSTANT_TERM).sum())
    return p.table.group_by(p.dims).agg(pl.col(InternalColumn.CONSTANT_TERM).sum())


def presences_of(terms: Sequence[Term]) -> list[Presence]:
    """The presences a constraint's rows or a read's are contained in, each once: a second semi join removes nothing."""
    unique: dict[tuple[object, ...], Presence] = {}
    for p in terms:
        for x in p.presences:
            unique.setdefault(x.identity, x)
    return list(unique.values())


def where_present(table: pl.LazyFrame, presences: Sequence[Presence]) -> pl.LazyFrame:
    """*table* cut to the rows every one of *presences* admits."""
    for presence in presences:
        table = presence.narrow(table)
    return table


def acted_along(expression: program.Sum | program.WindowSum) -> tuple[str, ...]:
    """The dimensions a node that is not one-to-one sums along, a join's axis by the dimension it runs over."""
    if isinstance(expression, program.Sum):
        return tuple(axis.dimension for axis in expression.over)
    return (expression.along,)


def fan_in(expression: program.Expression) -> Literal['one-to-one', 'many-to-one', 'one-to-many']:
    """How *expression*'s output rows relate to its operand's; [`propagate_absence`][] runs before a fan-in."""
    if isinstance(expression, program.ExpressionReference):
        return fan_in(expression.body)
    if isinstance(expression, program.Sum):
        return 'many-to-one'
    if isinstance(expression, program.WindowSum):
        return 'one-to-many'
    if isinstance(
        expression,
        (
            program.Constant,
            program.ParameterReference,
            program.VariableReference,
            program.Dual,
            program.Negate,
            program.Add,
            program.Multiply,
            program.Power,
            program.Divide,
            program.Join,
            program.Translate,
            program.Cases,
        ),
    ):
        return 'one-to-one'
    assert_never(expression)


def propagate_absence(terms: ExpressionTerms, scope: Scope, along: Sequence[str]) -> ExpressionTerms:
    """Narrow every term to where the *whole* expression exists, before a node that is not one-to-one.

    Afterwards no row says which of the operand's coordinates behind it
    survived. A term is first repeated along a presence's dimensions it lacks,
    never along *along*, which the operator refuses itself. It is never
    narrowed by a presence it carries, nor twice by one.
    """
    absent = [(p, x) for p in terms.every for x in p.presences]
    if not absent:
        return terms

    def narrow(p: Term) -> Term:
        table, dims = p.table, p.dims
        for presence in _foreign_presences(p, absent):
            missing = [d for d in presence.join_columns if d not in dims]
            if any(d in along for d in missing):
                continue
            if missing:
                wider = scope.in_dimension_order((*dims, *missing))
                table, dims = scope.widen(table, dims, wider, p.carried), wider
            table = presence.narrow(table)
        return p if table is p.table else replace(p, dims=dims, table=table)

    return map_terms(terms, narrow)


def _foreign_presences(p: Term, absent: Sequence[tuple[Term, Presence]]) -> list[Presence]:
    """The presences of *absent* that *p* must be narrowed by, each once.

    Not one *p* carries itself, as its rows are inside it by construction, and
    not one twice: a second semi join removes no row and still costs a pass.
    """
    seen = {x.identity for x in p.presences}
    out = []
    for source, presence in absent:
        if source is p or presence.identity in seen:
            continue
        seen.add(presence.identity)
        out.append(presence)
    return out


def map_terms(
    terms: ExpressionTerms,
    rewrite: Callable[[Term], Term],
) -> ExpressionTerms:
    """*rewrite* of every term, one at a time: a node needing them together is refused at load."""
    return ExpressionTerms(tuple(rewrite(p) for p in terms.every))


def combined(a: Term, b: Term, op: Literal['*', '/', '**'] = '*') -> Term:
    """``a * b``, ``a / b`` or ``a ** b``, joined on the dimensions they share and broadcast over the rest, *a*'s first.

    *b* carries a variable only in a product of two, which is one quadratic
    term, its pairs ordered at assembly. A divide joins left, so a divisor's
    gap is a null coefficient for the refusal rather than a dropped term; a
    power joins inner, as a null would poison the coefficient rather than
    report. Both sides' presences travel out: at a read *b* may be a variable
    at its primal.
    """
    if a.kind != 'constant' and b.kind == 'constant' and not b.literal:
        return _with_factor(a, b, op)
    quadratic, operand = b.kind == 'linear', InternalColumn.RIGHT_OPERAND
    right = b.table.rename(
        {InternalColumn.COL: InternalColumn.SECOND_COL, InternalColumn.COEFFICIENT: operand}
        if quadratic
        else {InternalColumn.CONSTANT_TERM: operand}
    )
    joined = join_on(a.table, right, [d for d in a.dims if d in b.dims], 'left' if op == '/' else 'inner')
    if op == '/':
        joined = where_present(joined, b.presences)
    dims = a.dims + tuple(d for d in b.dims if d not in a.dims)
    value, other = pl.col(a.value_column), pl.col(operand)
    result = {'*': value * other, '/': value / other, '**': value.pow(other)}[op]
    factors = a.factors + b.factors if quadratic else a.factors
    columns = (
        [InternalColumn.COL, InternalColumn.SECOND_COL, InternalColumn.COEFFICIENT, *(f.column for f in factors)]
        if quadratic
        else a.carried
    )
    return Term(
        dims,
        joined.with_columns(result.alias(a.value_column)).select(*dims, *columns),
        'quadratic' if quadratic else a.kind,
        presences=a.presences + b.presences,
        regions=a.regions + b.regions if a.kind == 'constant' else (),
        parameters=_parameters_to_cover(a, b, op),
        factors=factors,
        literal=a.literal and b.literal,
    )


def _with_factor(a: Term, b: Term, op: Literal['*', '/', '**']) -> Term:
    """*a*, under a variable, times or divided by the constant *b*, as a [`Factor`][] beside *a*'s coefficients.

    *b* is collected, so the row each coefficient reads is a row of a table
    that stands; *a* joins its coordinates and never its values.
    """
    assert op != '**', 'a power over a variable reached the query builder'
    column = InternalColumn.FACTOR_ROW.of(next(_FACTOR_NUMBERS))
    values = b.values
    rows = values.lazy().with_row_index(column).select(*b.dims, column)
    joined = join_on(a.table, rows, [d for d in a.dims if d in b.dims], 'left' if op == '/' else 'inner')
    if op == '/':
        joined = where_present(joined, b.presences)
    dims = a.dims + tuple(d for d in b.dims if d not in a.dims)
    return Term(
        dims,
        joined.select(*dims, *a.carried, column),
        a.kind,
        presences=a.presences + b.presences,
        factors=(*a.factors, Factor(column, values, b.dims, op == '/')),
    )


def _parameters_to_cover(a: Term, b: Term, op: Literal['*', '/', '**']) -> frozenset[str]:
    """The parameters the coverage check asks of ``a op b``: none under a variable, and a divisor's gap is refused as a divisor."""
    if a.kind != 'constant':
        return frozenset()
    return a.parameters if op == '/' else a.parameters | b.parameters
