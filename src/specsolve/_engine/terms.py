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

import numpy as np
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


@dataclass(frozen=True, eq=False)
class Values:
    """The values of a constant term, collected, which coefficients read by row.

    The rows stand for as long as the structure of the model does, so other
    values at the same coordinates are other coefficients, and no query of the
    term that reads them is run.

    Attributes:
        table: ``(dims…, CONSTANT_TERM)``, one row per coordinate.
        dims: The dimensions *table* is over.
        reads: The parameters the values are of or were derived from, so
            those of an update that changes none of them stand.
        parameter: The parameter whose table *table* is, row for row, so an
            update reads the values it has then with no query; ``None`` of
            values a query of the model derived.
    """

    table: pl.DataFrame
    dims: tuple[str, ...]
    reads: frozenset[str]
    parameter: str | None = None

    @cached_property
    def magnitude(self) -> float:
        """The most a product with one of the values, or a quotient by one, scales a number up or down by; infinite where one is."""
        sizes = self.table.get_column(InternalColumn.CONSTANT_TERM).abs()
        return magnitude_of(sizes)

    def at_the_rows_of(self, had: Values) -> Values | None:
        """These values in the order *had* has them, or ``None`` where they are over other coordinates."""
        if self.dims != had.dims or self.table.height != had.table.height:
            return None
        keys = list(self.dims)
        if any(self.table.schema[k] != had.table.schema[k] for k in keys):
            return None
        if not keys or self.table.select(keys).equals(had.table.select(keys)):
            return self
        ordered = had.table.select(keys).join(self.table, on=keys, how='left', maintain_order='left', nulls_equal=True)
        if not ordered.select(keys).equals(had.table.select(keys)):
            return None
        present = self.table.select(pl.col(InternalColumn.CONSTANT_TERM).is_not_null().sum()).item()
        if ordered.select(pl.col(InternalColumn.CONSTANT_TERM).is_not_null().sum()).item() != present:
            return None
        return replace(self, table=ordered)

    def keep_the_rows_of(self, had: Values, *, divide: bool) -> bool:
        """Whether a share of coefficients built at *had* has a row wherever these values, in *had*'s order, give a number or one to refuse.

        A value that is zero leaves its row out of the share, and so does a
        zero the model wrote. So the share stands for a build only where every
        zero of *had* is still one, and where no value turned into one a build
        refuses at a row left out: one that is missing or not finite, or with
        *divide*, where the values are read under a divisor, one that is zero.
        """
        value = InternalColumn.CONSTANT_TERM
        new, was = self.table.get_column(value), had.table.get_column(value)

        def refused(values: pl.Series) -> np.ndarray:
            numbers = values.to_numpy()
            return ~np.isfinite(numbers) | (numbers == 0) if divide else ~np.isfinite(numbers)

        if ((was.to_numpy() == 0) & (new.to_numpy() != 0)).any():
            return False
        now = refused(new)
        return not now.any() or not (now & ~refused(was)).any()

    def are_those_of(self, had: Values) -> bool:
        """Whether these values, in *had*'s order, are the same at every row."""
        value = InternalColumn.CONSTANT_TERM
        return self.table.get_column(value).equals(had.table.get_column(value))


def magnitude_of(sizes: pl.Series) -> float:
    """The largest of *sizes*, which are not negative, and of one over each that is not zero; one where none is a number above zero."""
    above_zero = sizes.filter(sizes > 0)
    if above_zero.is_empty():
        return 1.0
    return max(float(above_zero.max()), 1.0 / float(above_zero.min()))  # pyrefly: ignore[bad-argument-type] — a float column's extremes are floats


@dataclass(frozen=True)
class Factor:
    """Values a term's numbers are multiplied or divided by, kept beside the term rather than in its numbers.

    Attributes:
        column: The column of the term's table that names, for each of its
            rows, the row of *values* it reads; null where a divisor has none.
        values: The values read.
        divides: Whether the number is divided by the value.
    """

    column: str
    values: Values
    divides: bool = False


#: Numbers each factor of a process, so no two columns of a term's table share a name.
_FACTOR_NUMBERS = count()

#: What a factor's column names in a row that reads no value of the factor: the number one. A null there is a divisor with no value.
NO_ROW = 2**32 - 1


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

    literal: bool = False
    """Whether a constant term is a number the model writes, which no data changes."""

    _signed_variable: tuple[pl.LazyFrame, str, float] | None = None

    _factors: tuple[pl.LazyFrame | None, tuple[Factor, ...]] = (None, ())

    @property
    def factors(self) -> tuple[Factor, ...]:
        """What the numbers of this term are multiplied or divided by, each read by row, in that order.

        A term under a variable holds its coefficients as the model wrote them
        and every value of the data as a factor. A constant term holds its
        values, and may hold beside them the same values as a number and its
        factors, in ``SCALE`` and one column each: known beside the table it
        had then, so a term whose rows or values were rewritten stops holding
        them without being told.
        """
        table, factors = self._factors
        return factors if self.kind != 'constant' or table is self.table else ()

    def with_factors(self, factors: tuple[Factor, ...]) -> Term:
        """This term holding *factors*, for as long as a constant one holds its table."""
        return replace(self, _factors=(self.table, factors))

    def read_by_row(self, reads: frozenset[str], parameter: str | None = None, *, stands: bool = False) -> Term:
        """This constant term as the number one and one factor: its own values, collected, read by row.

        Args:
            reads: The parameters the values are of or were derived from.
            parameter: The one whose table they are, row for row, if any.
            stands: Whether a standing build holds these values as they are
                now. They are then not collected: the factor's values have no
                row, and are to be replaced by the ones that build holds.
        """
        column = InternalColumn.FACTOR_ROW.of(next(_FACTOR_NUMBERS))
        table = self.table.select(*self.dims, InternalColumn.CONSTANT_TERM)
        read = pl.DataFrame(schema=table.collect_schema()) if stands else collected(table)
        table = (table if stands else read.lazy()).with_row_index(column)
        by_row = table.with_columns(pl.lit(1.0).alias(InternalColumn.SCALE))
        return replace(self, table=by_row).with_factors((Factor(column, Values(read, self.dims, reads, parameter)),))

    @property
    def scale_column(self) -> str:
        """The column that holds the number of this term no value of the data is in: all of it where it holds no factor."""
        return InternalColumn.SCALE if self.kind == 'constant' and self.factors else self.value_column

    @property
    def by_row_columns(self) -> list[str]:
        """The columns in which a constant term holds its factors: ``SCALE``, then each factor's."""
        if self.kind != 'constant' or not self.factors:
            return []
        return [InternalColumn.SCALE, *(factor.column for factor in self.factors)]

    @property
    def kept(self) -> list[str]:
        """The columns a rewrite that moves this term's rows and changes no value carries, so the term it gives holds the same factors."""
        return [*self.carried, *self.by_row_columns]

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
        values = [self.value_column, *self.by_row_columns[:1]]
        negated = replace(self, table=self.table.with_columns(-pl.col(c) for c in values)).with_factors(self.factors)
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
        if self.kind == 'constant':
            return [self.value_column]
        return [*indices, self.value_column, *(factor.column for factor in self.factors)]


def with_written(p: Term, rows: pl.LazyFrame) -> pl.LazyFrame:
    """Constant *p*'s table with *rows* after it, each a number the model wrote, in ``CONSTANT_TERM``.

    Where *p* holds its factors, such a row holds that number and reads no
    value ([`NO_ROW`][specsolve._engine.terms.NO_ROW]), so the term goes on
    holding them.
    """
    if p.factors:
        unread = (pl.lit(NO_ROW, dtype=pl.UInt32).alias(factor.column) for factor in p.factors)
        rows = rows.with_columns(pl.col(InternalColumn.CONSTANT_TERM).alias(InternalColumn.SCALE), *unread)
    columns = [*p.dims, *p.kept]
    return pl.concat([p.table.select(columns), rows.select(columns)], how='vertical_relaxed')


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
    return replace(p, dims=out, table=scope.widen(p.table, p.dims, out, p.kept)).with_factors(p.factors)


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

    A value of the data that is read by row is not multiplied in under a
    variable: it is a factor of the term ([`_by_row`][]). So is one under a
    constant term that holds its factors. Any other is multiplied in, and
    under a variable a quotient by a value that is not finite is then no
    number, as [`_defined`][] has it by row, where the division alone would
    leave a zero that says nothing.
    """
    if op != '**' and b.kind == 'constant':
        if a.kind != 'constant' and b.factors:
            return _by_row(a, b, op)
        if a.kind == 'constant' and (a.factors or b.factors) and all(p.factors or p.literal for p in (a, b)):
            return _by_row(a, b, op)
    quadratic, operand = b.kind == 'linear', InternalColumn.RIGHT_OPERAND
    factors, named = _factors_beside(a, b) if quadratic else (a.factors, list[pl.Expr]())
    right = (
        b.table.select(
            *b.dims,
            pl.col(InternalColumn.COL).alias(InternalColumn.SECOND_COL),
            pl.col(InternalColumn.COEFFICIENT).alias(operand),
            *named,
        )
        if quadratic
        else b.table.rename({InternalColumn.CONSTANT_TERM: operand})
    )
    joined = join_on(a.table, right, [d for d in a.dims if d in b.dims], 'left' if op == '/' else 'inner')
    if op == '/':
        joined = where_present(joined, b.presences)
    dims = a.dims + tuple(d for d in b.dims if d not in a.dims)
    value, other = pl.col(a.value_column), pl.col(operand)
    over = other if a.kind == 'constant' else other + other * 0.0
    result = {'*': value * other, '/': value / over, '**': value.pow(other)}[op]
    columns = (
        [InternalColumn.COL, InternalColumn.SECOND_COL, InternalColumn.COEFFICIENT, *(f.column for f in factors)]
        if quadratic
        else a.carried
    )
    out = Term(
        dims,
        joined.with_columns(result.alias(a.value_column)).select(*dims, *columns),
        'quadratic' if quadratic else a.kind,
        presences=a.presences + b.presences,
        regions=a.regions + b.regions if a.kind == 'constant' else (),
        parameters=_parameters_to_cover(a, b, op),
        literal=a.literal and b.literal,
    )
    return out if out.kind == 'constant' else out.with_factors(factors)


def _by_row(a: Term, b: Term, op: Literal['*', '/']) -> Term:
    """``a * b`` or ``a / b`` with the values of the data left where they are: the numbers the model wrote multiplied, each factor's row beside them.

    *b* is a constant term that holds its factors, or a number the model
    wrote. *a* joins *b*'s coordinates, and of its values only the number that
    is no data's, so what either reads of the data is a row that stands.

    Under a variable that number also says what the value does to the row
    ([`_defined`][]): zero where it is multiplied by a zero, so the row leaves
    the share as it does where the model wrote the zero, and not finite where
    the value leaves no number, so the row stays for its refusal. A share
    therefore has no row at a value that was zero when it was built.
    """
    scale, operand, right_scale = InternalColumn.SCALE, InternalColumn.RIGHT_OPERAND, InternalColumn.RIGHT_SCALE
    constant = a.kind == 'constant'
    factors, named = _factors_beside(a, b, divides=op == '/')
    right = b.table.select(
        *b.dims,
        pl.col(InternalColumn.CONSTANT_TERM).alias(operand),
        pl.col(scale if b.factors else InternalColumn.CONSTANT_TERM).alias(right_scale),
        *named,
    )
    joined = join_on(a.table, right, [d for d in a.dims if d in b.dims], 'left' if op == '/' else 'inner')
    if op == '/':
        joined = where_present(joined, b.presences)
    dims = a.dims + tuple(d for d in b.dims if d not in a.dims)

    def result(left: str, right: str) -> pl.Expr:
        return (pl.col(left) / pl.col(right) if op == '/' else pl.col(left) * pl.col(right)).alias(left)

    if constant:
        own = scale if a.factors else InternalColumn.CONSTANT_TERM
        numbers = [result(InternalColumn.CONSTANT_TERM, operand), result(own, right_scale).alias(scale)]
        kept = [InternalColumn.CONSTANT_TERM, scale]
    else:
        coefficient, defined = pl.col(InternalColumn.COEFFICIENT), _defined(pl.col(operand))
        by = pl.col(right_scale) * defined
        numbers = [(coefficient / by if op == '/' else coefficient * by).alias(InternalColumn.COEFFICIENT)]
        kept = [c for c in a.carried if c not in {f.column for f in a.factors}]
    table = joined.with_columns(numbers).select(*dims, *kept, *(f.column for f in factors))
    return Term(
        dims,
        table,
        a.kind,
        presences=a.presences + b.presences,
        regions=a.regions + b.regions if constant else (),
        parameters=_parameters_to_cover(a, b, op),
    ).with_factors(factors)


def _factors_beside(a: Term, b: Term, *, divides: bool = False) -> tuple[tuple[Factor, ...], list[pl.Expr]]:
    """The factors of *a* then those of *b*, and how *b*'s table names its own beside *a*'s.

    Both may read the same values in a column of the same name, as every read
    of a parameter is one term, so a column of *b* that *a* has is given
    another. With *divides*, *b* divides *a*, so each of its factors does what
    it did not.
    """
    taken, factors, named = {f.column for f in a.factors}, list(a.factors), list[pl.Expr]()
    for factor in b.factors:
        column = factor.column
        if column in taken:
            column = InternalColumn.FACTOR_ROW.of(next(_FACTOR_NUMBERS))
        taken.add(column)
        named.append(pl.col(factor.column).alias(column))
        factors.append(Factor(column, factor.values, factor.divides != divides))
    return tuple(factors), named


def _defined(value: pl.Expr) -> pl.Expr:
    """One where *value* is a number other than zero, zero where it is zero, and what it is where it is no number: null, or not finite."""
    return pl.when(value == 0).then(0.0).otherwise(value * 0.0 + 1.0)


def _parameters_to_cover(a: Term, b: Term, op: Literal['*', '/', '**']) -> frozenset[str]:
    """The parameters the coverage check asks of ``a op b``: none under a variable, and a divisor's gap is refused as a divisor."""
    if a.kind != 'constant':
        return frozenset()
    return a.parameters if op == '/' else a.parameters | b.parameters
