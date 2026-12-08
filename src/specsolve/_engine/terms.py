"""The terms an expression turns into — linear, quadratic or constant — and the arithmetic over them.

Column conventions:

===================  ==========================================
table                columns
===================  ==========================================
linear term          ``dims…``, ``COL``, ``COEFF``
quadratic term       ``dims…``, ``COL``, ``COL_2``, ``COEFF``
constant term        ``dims…``, ``CONSTANT``
===================  ==========================================
"""

from __future__ import annotations

import operator
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Literal, NoReturn, assert_never

import polars as pl
from mathspec import program

from specsolve._engine import positional
from specsolve._engine.scope import join_on
from specsolve._names import COEFF, COL, COL_2, CONSTANT
from specsolve.errors import SpecsolveError

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from polars._typing import JoinStrategy

    from specsolve._engine.positional import Positional
    from specsolve._engine.scope import Scope


#: The right operand's value while a join holds both. The spaces make it
#: unrepresentable as a declared name.
_RIGHT = '__right operand__'

#: The one column of a scalar presence table: polars holds no table with rows and no columns.
PRESENT = '__present__'


@dataclass(frozen=True)
class Presence:
    """The coordinates of *keys* something exists at, standing for every coordinate of every other dimension.

    One type says where an entry is built, where the variable under a term
    exists, which rows a ``missing: absent`` parameter has and which
    coordinates a ``cases:`` region claims. It is not which rows a term's
    table has: a `missing: 0` parameter's missing rows are a zero coefficient,
    those a variable's condition leaves out are absence, and the table cannot
    tell them apart.

    Attributes:
        table: ``(keys…)``, one row per coordinate. With no key it holds the
            one column [`PRESENT`][], and a row where the scalar is present.
        keys: The dimensions *table* says anything about, as few as say it:
            a variable under a condition is keyed by the dimensions its
            condition reads, so narrowing by it joins that many rows.
        unclaimed: The regions of a ``cases:`` that relaxed this presence. A
            coordinate outside any of them is present too, whatever *table*
            holds. Each is the presence of what its condition claims, and a
            condition reads a missing row as false under a negation too
            ([`falsy_if_null`][specsolve._engine.conditions.falsy_if_null]),
            so the coordinates outside its table are exactly its complement.
            A presence with one has a key.
        of: What *table* holds, where that is all it holds: any two presences
            of one variable, constraint, parameter or condition hold the same
            coordinates. Every other presence is itself only.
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
        """What two presences that narrow alike share: what they are of, or one table, on the same keys, outside the same regions.

        Never equal for two presences that admit different rows: a presence
        names what it is [`of`][specsolve._engine.terms.Presence] only where its
        table holds that and nothing else.
        """
        owner = self.of if self.of is not None else id(self.table)
        return (owner, self.keys, tuple(u.identity for u in self.unclaimed))

    def narrow(self, table: pl.LazyFrame) -> pl.LazyFrame:
        """Keep only the rows of *table*, which holds every join column, that this presence admits.

        With no key, every row survives a present scalar and none an absent one.
        A row outside the presence's own table survives where some region in
        ``unclaimed`` does not claim it. Each part is a flag a left join
        attaches, read by one filter: a split into the rows inside and the
        rest would read *table* twice, and narrowed by several presences,
        twice per presence.
        """
        keys = list(self.keys)
        if not self.unclaimed:
            if keys:
                return table.join(self.table.select(keys), on=keys, how='semi')
            return table.join(self.table.select(PRESENT), how='cross').drop(PRESENT)
        assert keys, 'a presence a region relaxed has a key'
        present = '__in presence__'
        flags = [f'__claimed {i}__' for i in range(len(self.unclaimed))]
        marked = table.join(
            self.table.select(keys).unique().with_columns(pl.lit(value=True).alias(present)), on=keys, how='left'
        )
        for flag, u in zip(flags, self.unclaimed, strict=True):
            claimed = u.table.select(*u.keys).with_columns(pl.lit(value=True).alias(flag))
            marked = marked.join(claimed, on=list(u.keys), how='left')
        admitted = pl.col(present).is_not_null() | pl.any_horizontal(pl.col(f).is_null() for f in flags)
        return marked.filter(admitted).drop(present, *flags)

    def written_out(self, scope: Scope) -> Presence:
        """This presence as one table over its join columns, each region's complement written out.

        For an operator that moves coordinates rather than filtering them: a
        complement does not survive a map that sends several coordinates to one.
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


#: What a term carries: one variable, a product of two, or none.
Kind = Literal['linear', 'quadratic', 'constant']


@dataclass(frozen=True)
class Term:
    """One additive term of an expression, over its own dimensions."""

    dims: tuple[str, ...]
    table: pl.LazyFrame
    """The term as a read by join takes it: ``(dims…, column-index columns, value)``, one row per coordinate it holds."""
    kind: Kind

    presences: tuple[Presence, ...] = ()
    """Where the variables under this term exist; a quadratic term is absent where either is.

    Empty for a constant term and after a reduction, which skips absent coordinates.
    """

    region: program.Mask | None = None
    """The region of a `Cases` this term covers by construction, or ``None``.

    The coverage check asks its question only there. A product carries the
    conjunction, and a reduction that drops a dimension the region reads drops the
    region ([`region_over`][]).
    """

    parameters: frozenset[str] = frozenset()
    """The parameters standing as constant terms under this term — what the coverage check asks of.

    A linear or quadratic term carries none, since a sparse coefficient is a zero, and a divisor has its own check.
    """

    _signed_variable: tuple[pl.LazyFrame, str, float] | None = None
    _positional: tuple[pl.LazyFrame, Positional] | None = None

    @property
    def value_column(self) -> str:
        """``COEFF`` where a variable is under it, ``CONSTANT`` otherwise."""
        return value_column(self.kind)

    @property
    def signed_variable(self) -> tuple[str, float] | None:
        """The variable this term is and its sign at every coordinate, 1 or -1, else ``None``.

        The term is one variable alone, negated or summed over some of its
        dimensions. It is known beside the table it had then
        ([`as_signed_variable`][]): scaled, shifted or otherwise rewritten it
        holds another table, so it stops being one without being told.
        """
        if self._signed_variable is None or self._signed_variable[0] is not self.table:
            return None
        return self._signed_variable[1:]

    def as_signed_variable(self, name: str, sign: float) -> Term:
        """This term known as variable *name* at *sign* everywhere, for as long as it holds its table."""
        return replace(self, _signed_variable=(self.table, name, sign))

    @property
    def positional(self) -> Positional | None:
        """This term read by position, else ``None``: it is then read by join alone.

        It is known beside the table it had then ([`read_by_position`][]):
        rewritten by an operator without a by-position arm it holds another
        table, so it is read by join from there on without being told.
        """
        if self._positional is None or self._positional[0] is not self.table:
            return None
        return self._positional[1]

    def read_by_position(self, positional: Positional) -> Term:
        """This term read as *positional* says, for as long as it holds its table."""
        return replace(self, _positional=(self.table, positional))

    def __neg__(self) -> Term:
        """This term negated, read by position where it was; a signed variable stays one, at the opposite sign."""
        negated = replace(self, table=self.table.with_columns(-pl.col(self.value_column)))
        if (by_position := self.positional) is not None:
            negated = negated.read_by_position(positional.negated(by_position))
        signed = self.signed_variable
        return negated if signed is None else negated.as_signed_variable(signed[0], -signed[1])

    @property
    def carried(self) -> list[str]:
        """The non-dimension columns a projection has to keep."""
        return carried_columns(self.kind)


def refuse_a_term_without_the_dims(p: Term, dims: list[str], context: str, operator: str) -> NoReturn:
    """Refuse a term an operator cannot act on, in the right class.

    A constant term lacking the dimensions is valid YAML this engine cannot
    build, so it is a `SpecsolveError`; a linear term is repeated along every
    dimension an operator reads before the operator runs ([`spread_term`][]),
    so one here is a malformed program. *operator* is the spelling the user
    wrote.
    """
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
    table = scope.spread(p.table, missing).select(*out, *p.carried)
    return replace(p, dims=out, table=table)


#: The column-index columns each kind carries, in the order a projection keeps them.
_INDEX_COLUMNS: dict[Kind, list[str]] = {
    'linear': [COL],
    'quadratic': [COL, COL_2],
    'constant': [],
}


def value_column(kind: Kind) -> str:
    """The value column a term of this kind carries."""
    return CONSTANT if kind == 'constant' else COEFF


def carried_columns(kind: Kind) -> list[str]:
    """The non-dimension columns a projection of this kind of term has to keep."""
    return [*_INDEX_COLUMNS[kind], value_column(kind)]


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
    """The constant term summed per coordinate: ``(dims…, CONSTANT)``."""
    if not p.dims:
        return p.table.select(pl.col(CONSTANT).sum())
    return p.table.group_by(p.dims).agg(pl.col(CONSTANT).sum())


def presences_of(terms: Sequence[Term]) -> list[Presence]:
    """The presence tables a constraint's rows — or a read's — have to be contained in.

    One that two terms share leaves once: a second semi join by it removes no
    row and still costs a pass over every row the first left.
    """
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


#: How a node's output rows relate to its operand's coordinates.
FanIn = Literal['one-to-one', 'many-to-one', 'one-to-many']


def acted_along(expression: program.Sum | program.WindowSum) -> tuple[str, ...]:
    """The dimensions a node that is not one-to-one sums along, a join's axis by the dimension it runs over."""
    if isinstance(expression, program.Sum):
        return tuple(axis.dimension for axis in expression.over)
    return (expression.along,)


def fan_in(expression: program.Expression) -> FanIn:
    """How *expression*'s output rows relate to its operand's coordinates.

    Both classes other than ``'one-to-one'`` sum several of the operand's coordinates into an
    output row, so [`propagate_absence`][] runs before them.
    """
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
    """Narrow every term to where the *whole* expression exists.

    Needed before a node that is not one-to-one ([`fan_in`][]): the row-level
    intersection at assembly cannot say which of the operand's coordinates behind a row survived.
    A term lacking a dimension a presence is joined on is first repeated
    along it, never along a dimension in *along*, which the operator refuses itself
    ([`refuse_a_term_without_the_dims`][]). A term is never narrowed
    by a presence it carries itself, whichever term it came from: its rows
    are inside it by construction. Nor twice by one presence that several
    other terms carry: a second semi join removes no row and still costs a
    pass over every row the first left.
    """
    absent = [(p, x) for p in terms.every for x in p.presences]
    if not absent:
        return terms

    def narrow(p: Term) -> Term:
        table, dims = p.table, p.dims
        seen = {x.identity for x in p.presences}
        for source, presence in absent:
            identity = presence.identity
            if source is p or identity in seen:
                continue
            seen.add(identity)
            missing = [d for d in presence.join_columns if d not in dims]
            if any(d in along for d in missing):
                continue
            if missing:
                dims = scope.in_dimension_order((*dims, *missing))
                table = scope.spread(table, missing).select(*dims, *p.carried)
            table = presence.narrow(table)
        return p if table is p.table else replace(p, dims=dims, table=table)

    return map_terms(terms, narrow)


def map_terms(
    terms: ExpressionTerms,
    rewrite: Callable[[Term], Term],
) -> ExpressionTerms:
    """Apply *rewrite* to every term.

    A rewrite sees one term at a time; a node needing them together is global and refused at load.
    """
    return ExpressionTerms(tuple(rewrite(p) for p in terms.every))


def both_regions(a: program.Mask | None, b: program.Mask | None) -> program.Mask | None:
    """The region a product of two terms stands over — where both of them do."""
    if a is None or b is None:
        return a or b
    return a if a == b else a & b


def region_over(region: program.Mask | None, dims: Sequence[str]) -> program.Mask | None:
    """*region* where a term over *dims* can still be cut to it, else ``None``."""
    return region if region is not None and set(region.dims) <= set(dims) else None


def _paired(a: Term, b: Term, right: pl.LazyFrame, how: JoinStrategy) -> tuple[pl.LazyFrame, tuple[str, ...]]:
    """*a*'s table joined to *right*, *b*'s table with its value renamed, and the dimensions out, *a*'s first.

    The join is on the dimensions the two share, so *b* broadcasts over the rest.
    """
    joined = join_on(a.table, right, [d for d in a.dims if d in b.dims], how)
    return joined, a.dims + tuple(d for d in b.dims if d not in a.dims)


def times_constant(a: Term, c: Term, divide: bool = False) -> Term:
    """``a * c`` (or ``a / c``) where *c* is a constant term, broadcast over the dimensions not shared.

    The right operand is renamed first: a suffix collision on ``CONSTANT`` would
    multiply a column by itself. A divide joins left, so a coordinate the
    divisor has no value for yields a null coefficient rather than dropping the
    term; a coordinate where the divisor is absent leaves the table, the
    quotient being absent too. The presences of both sides travel out: at a
    read *c* may be a variable at its primal. A product of two terms read by
    position is read by position.
    """
    out_dims = a.dims + tuple(d for d in c.dims if d not in a.dims)
    joined, _ = _paired(a, c, c.table.rename({CONSTANT: _RIGHT}), 'left' if divide else 'inner')
    if divide:
        for presence in c.presences:
            joined = presence.narrow(joined)
    value, right = pl.col(a.value_column), pl.col(_RIGHT)
    combined = value / right if divide else value * right
    table = joined.with_columns(combined.alias(a.value_column)).select(*out_dims, *a.carried)
    if a.kind != 'constant':
        parameters = frozenset[str]()
    elif divide:
        parameters = a.parameters
    else:
        parameters = a.parameters | c.parameters
    out = replace(
        a,
        dims=out_dims,
        table=table,
        presences=a.presences + c.presences,
        region=both_regions(a.region, c.region),
        parameters=parameters,
    )
    a_at, c_at = a.positional, c.positional
    if divide or a_at is None or c_at is None:
        return out
    return out.read_by_position(positional.product(a_at, c_at))


def to_the_power(a: Term, b: Term) -> Term:
    """``a ** b``, both constant terms — one constant term out.

    An inner join, unlike divide's left: a null base or exponent would poison
    the coefficient it multiplies rather than report anything.
    """
    joined, out_dims = _paired(a, b, b.table.rename({CONSTANT: _RIGHT}), 'inner')
    table = joined.with_columns(pl.col(CONSTANT).pow(pl.col(_RIGHT)).alias(CONSTANT)).select(
        *out_dims, *carried_columns('constant')
    )
    return Term(
        out_dims,
        table,
        'constant',
        presences=a.presences + b.presences,
        region=both_regions(a.region, b.region),
        parameters=a.parameters | b.parameters,
    )


def times_variable(a: Term, b: Term) -> Term:
    """``a * b`` where both carry a variable — one quadratic term.

    The second column index is renamed on the way in: a suffix collision would pair a
    variable with itself, which ``p * p`` makes a legal term. Pairs are
    canonicalised later, once column indices exist
    ([`Assembly._build_objective`][specsolve._engine.assembly.Assembly._build_objective]).
    """
    joined, out_dims = _paired(a, b, b.table.rename({COL: COL_2, COEFF: _RIGHT}), 'inner')
    table = joined.with_columns((pl.col(COEFF) * pl.col(_RIGHT)).alias(COEFF)).select(
        *out_dims, *carried_columns('quadratic')
    )
    return Term(
        out_dims, table, 'quadratic', presences=a.presences + b.presences, region=both_regions(a.region, b.region)
    )
