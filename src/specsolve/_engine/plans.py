"""How each entry's numbers follow from the parameters, worked out once per entry and applied by every update.

An entry is read once more by the query builder that built it, with each
parameter, or each quotient or power of parameters alone, standing as a
*variable*: a [`Factor`][]. The ``(row, column, coefficient)`` the builder
gives then names the number, the value it reads and the factor between them.
None of it depends on a parameter's value, so a plan lasts as long as the
coordinates do.
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass, field, fields, replace
from functools import cached_property
from typing import TYPE_CHECKING, Any

import numpy as np
import polars as pl
from mathspec import program

from specsolve._collect import collected, collected_all, in_memory
from specsolve._engine.assembly import declares_quadratic, ordered_pair, placed, renumbering
from specsolve._engine.attaching import entry_conditions
from specsolve._engine.conditions import admitted
from specsolve._engine.queries import QueryBuilder
from specsolve._engine.reads import sources_of
from specsolve._engine.scope import Scope
from specsolve._engine.terms import place_column
from specsolve._names import InternalColumn, PublicColumn
from specsolve._sinks.tables import Floats, SinkTables

if TYPE_CHECKING:
    from collections.abc import Collection, Mapping, Sequence

    from specsolve._attached import AttachedSources
    from specsolve._clock import Lap
    from specsolve._engine.assembly import BuiltModel, Kept, Measured
    from specsolve._engine.terms import Term
    from specsolve._sinks.tables import Ints, ModelNumbers, ModelStructure, VectorName

#: Added to a value's place where a bound's query carries it, so no bound of a model is taken for one.
_PLACE = 2.0**51


@dataclass(eq=False)
class Factor:
    """A parameter, or an expression of parameters alone that is not linear in them, and its value at each coordinate it has."""

    name: str
    expression: program.Expression
    reads: frozenset[str]
    term: Term
    #: Each value's coordinate, by its position in the product of its dimensions; ``None`` for a parameter, whose rows an update keeps.
    positions: Ints | None
    values: Floats

    def read_again(self, scope: Scope, given: Mapping[str, Floats]) -> None:
        """Take the values of *scope*, of which *given* holds the parameters that moved."""
        if isinstance(self.expression, program.ParameterReference):
            self.values = given[self.name]
        elif (divisor := _inverted(self.expression)) is not None:
            with np.errstate(divide='ignore'):
                self.values = 1.0 / given[divisor.name]
        else:
            self.values = _evaluated(scope, self)


@dataclass(frozen=True, eq=False)
class Product:
    """*scale* times one value of each factor, added at *onto*, or number for number where that is ``None``."""

    factors: tuple[tuple[Factor, slice | Ints], ...]
    scale: float | Floats
    onto: Ints | None


@dataclass(frozen=True, eq=False)
class Formula:
    """The numbers at *at* of one entry's vector: *beside* plus every one of *products*."""

    at: slice | Ints
    size: int
    products: tuple[Product, ...]
    beside: Floats | None
    #: For a bound of a column that takes whole numbers, which way it rounds.
    rounds: str | None = None

    @cached_property
    def reads(self) -> frozenset[str]:
        """The parameters the numbers depend on."""
        return frozenset[str]().union(*(factor.reads for product in self.products for factor, _ in product.factors))

    def numbers(self) -> Floats:
        """The numbers the factors give now."""
        out = self.beside
        for product in self.products:
            (factor, source), *others = product.factors
            share = factor.values[source]
            for factor, source in others:
                share = share * factor.values[source]
            if not isinstance(product.scale, float) or product.scale != 1.0:
                share = share * product.scale
            if product.onto is not None:
                share = np.bincount(product.onto, weights=share, minlength=self.size)
            out = share if out is None else out + share
        assert out is not None, 'a formula has a product'
        if self.rounds is not None:
            whole = np.round(out)
            out = np.where(np.abs(out - whole) <= 1e-6, whole, (np.ceil if self.rounds == 'lb' else np.floor)(out))
        return out


@dataclass(eq=False)
class VectorPlan:
    """The formulas of one entry's numbers in one vector; a number no formula gives reads no parameter and stays."""

    formulas: Sequence[Formula]

    def apply(self, standing: Floats, moved: Collection[str]) -> Floats | None:
        """*standing* with what reads *moved* worked out again, or ``None`` where nothing does."""
        due = [f for f in self.formulas if not f.reads.isdisjoint(moved)]
        with np.errstate(over='ignore', invalid='ignore', divide='ignore'):
            if len(due) == 1 and due[0].size == standing.size:
                return due[0].numbers()
            if not due:
                return None
            standing = standing.copy()
            for f in due:
                standing[f.at] = f.numbers()
        return standing

    def matches(self, standing: Floats) -> bool:
        """Whether every formula gives the numbers that stand, to the last bits a sum in another order moves."""
        for f in self.formulas:
            now = f.numbers()
            slack = 1e-9 * max(1.0, float(np.abs(now[np.isfinite(now)]).max(initial=0.0)))
            if not np.allclose(now, standing[f.at], rtol=1e-9, atol=slack):
                return False
        return True


@dataclass(eq=False)
class VariablePlan:
    """How a variable's bounds follow from the parameters."""

    lb: VectorPlan
    ub: VectorPlan


@dataclass(eq=False)
class PatternPlan:
    """How numbers that leave the pattern where they are zero follow from the parameters.

    The plan has a place for every number that some value could make nonzero:
    a coefficient of one constraint, or a product of the objective.
    """

    plan: VectorPlan
    #: The columns of every place: a coefficient's, or the smaller and the larger of a product.
    columns: tuple[np.ndarray[tuple[int, ...], np.dtype[np.int32]], ...]
    #: Where each row's places start, for a constraint.
    row_starts: Ints | None
    #: The places the standing model has a number at, or ``None`` for all of them.
    kept: np.ndarray[tuple[int, ...], np.dtype[np.bool_]] | None

    def every(self, standing: Floats) -> Floats:
        """*standing* with a zero at each place it leaves out."""
        if self.kept is None:
            return standing
        numbers = np.zeros(self.kept.size)
        numbers[self.kept] = standing
        return numbers

    def apply(self, standing: Floats, moved: Collection[str]) -> tuple[Floats | None, bool]:
        """The numbers *moved* gives, the zeros left out, and whether they stand at other places than before."""
        now = self.plan.apply(self.every(standing), moved)
        if now is None:
            return None, False
        kept = _nonzero(now)
        other = not _same_places(kept, self.kept)
        if other:
            self.kept = kept
        return now if kept is None else now[kept], other

    def standing_at(self) -> tuple[np.ndarray, ...]:
        """The columns of the places kept."""
        return self.columns if self.kept is None else tuple(c[self.kept] for c in self.columns)

    def counts(self) -> Ints:
        """How many places kept each row has."""
        assert self.row_starts is not None, 'a constraint has rows'
        if self.kept is None:
            return np.diff(self.row_starts)
        before = np.concatenate([[0], np.cumsum(self.kept)])
        return np.diff(before[self.row_starts])


@dataclass(eq=False)
class ConstraintPlan:
    """How a constraint's constants and coefficients follow from the parameters."""

    constant: VectorPlan
    coefficient: PatternPlan


@dataclass(eq=False)
class ObjectivePlan:
    """How the costs, the products of two columns and the constant follow from the parameters."""

    cost: VectorPlan
    quadratic: PatternPlan
    constant: VectorPlan


def _nonzero(numbers: Floats) -> np.ndarray[tuple[int, ...], np.dtype[np.bool_]] | None:
    """Where *numbers* is not zero, or ``None`` where it never is."""
    return None if np.count_nonzero(numbers) == numbers.size else numbers != 0.0


def _same_places(a: np.ndarray | None, b: np.ndarray | None) -> bool:
    return a is b or (a is not None and b is not None and np.array_equal(a, b))


@dataclass(frozen=True)
class Reached:
    """The entries whose numbers read a parameter that moved: names, as a variable and a constraint may share one."""

    variables: frozenset[str] = frozenset()
    constraints: frozenset[str] = frozenset()
    objective: bool = False

    @classmethod
    def by(cls, standing: BuiltModel, moved: Collection[str]) -> Reached:
        """The entries of *standing* that hold a number and read one of *moved*."""
        p, names = standing.attached.program, frozenset(moved)

        def reads(*expressions: program.Expression | None) -> bool:
            return not names.isdisjoint(program.parameters_of(*(e for e in expressions if e is not None)))

        return cls(
            frozenset(n for n, v in p.variables.items() if standing.variables[n].height and reads(v.lower, v.upper)),
            frozenset(n for n, c in p.constraints.items() if standing.constraints[n].height and reads(c.lhs, c.rhs)),
            p.objective is not None and reads(p.objective.expression),
        )

    def __or__(self, other: Reached) -> Reached:
        return Reached(
            self.variables | other.variables, self.constraints | other.constraints, self.objective or other.objective
        )


@dataclass
class UpdatePlan:
    """How each entry's numbers follow from the parameters, worked out for an entry when an update first reaches it."""

    factors: dict[program.Expression, Factor] = field(default_factory=dict)
    variables: dict[str, VariablePlan] = field(default_factory=dict)
    constraints: dict[str, ConstraintPlan] = field(default_factory=dict)
    objective: ObjectivePlan | None = None
    #: The entries whose numbers moved since they were last measured.
    unmeasured: Reached = field(default_factory=Reached)
    #: Whether an update found that a full build has to answer, so nothing asks this plan again.
    spent: bool = False

    def measure(self, measured: Measured, built: BuiltModel) -> None:
        """Bring *measured* up to *built*, asked for only where someone reads it."""
        numbers, due = built.tables.numbers, self.unmeasured
        for name in due.variables:
            at = built.variables[name].span
            measured.bounds[name] = _joined_range(_range(numbers.lb[at]), _range(numbers.ub[at]))
        for name in due.constraints:
            measured.constant[name] = _range(numbers.constant[built.constraints[name].span])
            measured.coefficients[name] = _range(numbers.coefficient[_coefficients(built, name)])
        if due.constraints:
            measured.nonzeros = numbers.coefficient.size
        if due.objective:
            measured.objective_range = _range(numbers.cost)
        self.unmeasured = Reached()

    def apply(
        self, standing: BuiltModel, attached: AttachedSources, given: Mapping[str, Floats], lap: Lap
    ) -> BuiltModel | None:
        """*standing* with the parameters of *attached*, whose values *given* moved, every part that reads none of them the same object.

        ``None`` where a full build has to answer: a number has no value or is
        infinite, or a formula does not give the number that stands. The plan
        is then part of the way through the new numbers, so it answers no
        other update.
        """
        if self.spent:
            return None
        self.spent = True
        reached = Reached.by(standing, given)
        with in_memory():
            if not self._covers(standing, reached):
                return None
            scope = Scope(attached.program, attached, standing.variables)
            for factor in self.factors.values():
                if not factor.reads.isdisjoint(given):
                    factor.read_again(scope, given)
        lap('build', 'plan', None)
        numbers, written, patterns = standing.tables.numbers, dict[str, Floats](), dict[str, Floats]()

        def put(vector: VectorName, at: slice, now: Floats | None) -> None:
            if now is None:
                return
            whole = written.setdefault(vector, getattr(numbers, vector))
            if now.size == whole.size:
                written[vector] = now
                return
            if whole is getattr(numbers, vector):
                whole = written[vector] = whole.copy()
            whole[at] = now

        for name in sorted(reached.variables):
            plan, at = self.variables[name], standing.variables[name].span
            put('lb', at, plan.lb.apply(numbers.lb[at], given))
            put('ub', at, plan.ub.apply(numbers.ub[at], given))
            lap('build', 'variables', name)
        for name in sorted(reached.constraints):
            plan, at = self.constraints[name], standing.constraints[name].span
            put('constant', at, plan.constant.apply(numbers.constant[at], given))
            at = _coefficients(standing, name)
            coefficient, other = plan.coefficient.apply(numbers.coefficient[at], given)
            if other and coefficient is not None:
                patterns[name] = coefficient
            else:
                put('coefficient', at, coefficient)
            lap('build', 'constraints', name)
        structure = standing.tables.structure
        if reached.objective and self.objective is not None:
            plan, everything = self.objective, slice(None)
            put('cost', everything, plan.cost.apply(numbers.cost, given))
            put('objective_constant', everything, plan.constant.apply(numbers.objective_constant, given))
            quadratic, other = plan.quadratic.apply(numbers.quadratic, given)
            if quadratic is not None:
                written['quadratic'] = quadratic
            if other:
                pairs = zip(structure.pairs.columns, plan.quadratic.standing_at(), strict=True)
                structure = replace(structure, pairs=pl.DataFrame(dict(pairs), schema=structure.pairs.schema))
            lap('build', 'objective', None)
        if not all(np.isfinite(now).all() for vector, now in written.items() if vector not in ('lb', 'ub')) or not all(
            np.isfinite(now).all() for now in patterns.values()
        ):
            return None
        numbers = replace(numbers, **written)
        if patterns:
            structure, numbers = self._with_patterns(standing, structure, numbers, patterns)
        tail = structure.linear_row_count
        if tail < structure.row_count and not np.array_equal(numbers.constant[tail:], structure.quadratic_constants):
            structure = replace(structure, quadratic_constants=numbers.constant[tail:])
        self.unmeasured |= reached
        built = replace(standing, attached=attached, tables=SinkTables(structure, numbers))
        lap('build', 'sink_tables', None)
        self.spent = False
        return built

    def kept(self, kept: Kept, before: BuiltModel, now: BuiltModel, moved: Collection[str]) -> UpdatePlan:
        """What this plan says of the entries *kept* from the build *before* in the build *now*, after the sources *moved*."""
        due, objective = self.unmeasured, self.objective
        unmeasured = Reached(
            due.variables & kept.variables, due.constraints & kept.constraints, due.objective and kept.objective
        )
        compiled = now.attached.program
        constraints = {name: plan for name, plan in self.constraints.items() if name in kept.constraints}
        if (columns := renumbering(before, now.variables, kept.variables)) is not None:
            for plan in constraints.values():
                places = plan.coefficient
                places.columns = tuple(columns[c] for c in places.columns)
            objective = None
        return UpdatePlan(
            {e: f for e, f in self.factors.items() if sources_of(compiled, e).isdisjoint(moved)},
            {name: plan for name, plan in self.variables.items() if name in kept.variables},
            constraints,
            objective if kept.objective else None,
            unmeasured,
        )

    def _with_patterns(
        self, standing: BuiltModel, structure: ModelStructure, numbers: ModelNumbers, patterns: Mapping[str, Floats]
    ) -> tuple[ModelStructure, ModelNumbers]:
        """*structure* and *numbers* with the coefficients *patterns* says, each at the places its plan keeps now."""
        columns, coefficients, counts = list[np.ndarray](), list[Floats](), np.diff(structure.row_starts)
        for name, placement in standing.constraints.items():
            at = _coefficients(standing, name)
            if name in patterns:
                plan = self.constraints[name].coefficient
                columns += plan.standing_at()
                coefficients.append(patterns[name])
                counts[placement.span] = plan.counts()
            else:
                columns.append(structure.matrix_columns[at])
                coefficients.append(numbers.coefficient[at])
        structure = replace(
            structure, matrix_columns=np.concatenate(columns), row_starts=np.concatenate([[0], np.cumsum(counts)])
        )
        return structure, replace(numbers, coefficient=np.concatenate(coefficients))

    def _covers(self, standing: BuiltModel, reached: Reached) -> bool:
        """Work out how the numbers of the entries in *reached* follow, once, and say whether they come out as they stand."""
        reader, numbers, checks = _Reader(self, standing), standing.tables.numbers, list[bool]()
        for name in reached.variables - self.variables.keys():
            plan, at = reader.variable(name), standing.variables[name].span
            self.variables[name] = plan
            checks += [plan.lb.matches(numbers.lb[at]), plan.ub.matches(numbers.ub[at])]
        for name in reached.constraints - self.constraints.keys():
            plan, at = reader.constraint(name), standing.constraints[name].span
            self.constraints[name], places = plan, plan.coefficient
            stand = places.every(numbers.coefficient[_coefficients(standing, name)])
            checks += [plan.constant.matches(numbers.constant[at]), places.plan.matches(stand)]
        if reached.objective and self.objective is None:
            plan = self.objective = reader.objective()
            checks += [
                plan.cost.matches(numbers.cost),
                plan.quadratic.plan.matches(plan.quadratic.every(numbers.quadratic)),
                plan.constant.matches(numbers.objective_constant),
            ]
        return all(checks)


def _coefficients(built: BuiltModel, name: str) -> slice:
    """Where constraint *name*'s coefficients stand in the matrix of *built*."""
    at, starts = built.constraints[name].span, built.tables.row_starts
    return slice(int(starts[at.start]), int(starts[at.stop]))


def moved_values(
    compiled: program.Program, standing: BuiltModel, attached: AttachedSources, moved: Collection[str]
) -> dict[str, tuple[pl.LazyFrame, Floats]]:
    """The table and values of each source in *moved* that is a parameter with nothing but its values moved, in the row order *standing* has it.

    *attached* is what every source in *moved* gives. A parameter that a
    condition or an amount reads is among them only where that reads as it
    did.
    """
    before = standing.attached
    out: dict[str, tuple[pl.LazyFrame, Floats]] = {}
    for name in moved:
        if name not in compiled.parameters or not (sources_of(compiled, name) - {name}).isdisjoint(moved):
            continue
        dims = compiled.parameters[name].dims
        had, now = (a.parameters[name].pipe(collected) for a in (before, attached))
        if had.height != now.height:
            continue
        if dims and not now.select(dims).equals(had.select(dims)):
            now = had.select(dims).join(now, on=list(dims), how='left', maintain_order='left')
            if now[PublicColumn.VALUE].null_count():
                continue
        out[name] = now.lazy(), now[PublicColumn.VALUE].cast(pl.Float64).to_numpy()
    if not out:
        return out
    decided = _decided_otherwise(compiled, standing, attached, out.keys(), set(moved) - out.keys())
    return {name: found for name, found in out.items() if name not in decided}


def _decided_otherwise(
    compiled: program.Program, standing: BuiltModel, attached: AttachedSources, names: Collection[str], gone: set[str]
) -> set[str]:
    """The parameters of *names* read by a condition or an amount that *attached* decides otherwise, or that reads a source in *gone* beside it."""
    before, wanted, decided = standing.attached, set(names), set[str]()
    scopes = [Scope(a.program, a, standing.variables) for a in (before, attached)]
    for condition in set(entry_conditions(compiled)):
        if any(before.settled.get(atom) != attached.settled.get(atom) for atom in condition.atoms):
            decided |= condition.names_read & wanted
    for condition in set(entry_conditions(before.program)):
        read = condition.names_read & wanted
        if not read <= decided and (
            not sources_of(compiled, condition).isdisjoint(gone) or not _same_rows(scopes, condition)
        ):
            decided |= read
    for node in program.walk(*compiled.roots):
        if not isinstance(node, program.Translate | program.WindowSum):
            continue
        amount = node.offset if isinstance(node, program.Translate) else node.width
        if isinstance(amount, str) and amount in wanted:
            had, now = (a.parameters[amount].pipe(collected) for a in (before, attached))
            if not had.equals(now):
                decided.add(amount)
    return decided


def _same_rows(scopes: Sequence[Scope], condition: program.Mask) -> bool:
    """Whether *condition* holds at the same coordinates in both of *scopes*."""
    dims = scopes[0].in_dimension_order(condition.dims)
    had, now = (admitted(scope, dims, condition) for scope in scopes)
    return had.equals(now)


type Products = list[tuple[Ints, tuple[tuple[Factor, Ints], ...], Floats]]


@dataclass(frozen=True)
class _PlanBuilder(QueryBuilder):
    """The query builder with each input worth one, times the value at the place a column beside it names."""

    inputs: Mapping[str, Factor] = field(default_factory=dict)

    def _parameter_term(self, name: str) -> Term:
        read = self.inputs[name]
        dims, column = read.term.dims, place_column(0)
        places = pl.int_range(read.values.size, dtype=pl.Int64, eager=True).alias(column)
        ones = pl.repeat(1.0, read.values.size, dtype=pl.Float64, eager=True).alias(InternalColumn.CONSTANT_TERM)
        coordinates = collected(read.term.table)
        table = pl.DataFrame([*(coordinates[d] for d in dims), places, ones]).lazy()
        return replace(read.term, table=table, parameters=frozenset(), places=((column, name),))


class _Reader:
    """Reads one entry of *standing* into formulas."""

    def __init__(self, plan: UpdatePlan, standing: BuiltModel) -> None:
        self.plan = plan
        self.standing = standing
        self.scope = Scope(standing.attached.program, standing.attached, standing.variables)
        self.n_cols = standing.tables.column_count
        self.used: dict[str, Factor] = {}
        self.builder = _PlanBuilder(self.scope, builds=True, inputs=self.used)

    def variable(self, name: str) -> VariablePlan:
        """How variable *name*'s bounds follow, its query run once with each value's place in the value's stead."""
        attached, v = self.standing.attached, self.standing.attached.program.variables[name]
        placement = self.standing.variables[name]
        parameters, spans = dict(attached.parameters), list[tuple[Factor, int]]()
        start = 0
        for parameter in sorted(program.parameters_of(*(e for e in (v.lower, v.upper) if e is not None))):
            read = self._factor(program.ParameterReference(parameter, dims=attached.program.parameters[parameter].dims))
            places = pl.int_range(start, start + read.values.size, dtype=pl.Int64, eager=True).cast(pl.Float64) + _PLACE
            table = collected(attached.parameters[parameter])
            parameters[parameter] = table.with_columns(places.alias(PublicColumn.VALUE)).lazy()
            spans.append((read, start))
            start += read.values.size
        scope = Scope(attached.program, replace(attached, parameters=parameters), self.standing.variables)
        query = QueryBuilder(scope, builds=True).bounds(placement.table, name, v)
        table = query.select(InternalColumn.COL, InternalColumn.LB, InternalColumn.UB).pipe(collected)
        at = table[InternalColumn.COL].to_numpy() - placement.start

        def side(column: InternalColumn, rounds: str) -> VectorPlan:
            place, formulas = table[column].to_numpy(), list[Formula]()
            there = np.isfinite(place) & (place >= _PLACE)
            for read, start in spans:
                source = place - _PLACE - start
                mine = np.flatnonzero(there & (source >= 0) & (source < read.values.size))
                if mine.size:
                    f = _formula([(at[mine], ((read, source[mine].astype(np.int64)),), np.ones(mine.size))])
                    assert f is not None, 'a value stands at each place'
                    formulas.append(replace(f, rounds=None if v.domain == 'continuous' else rounds))
            return VectorPlan(formulas)

        return VariablePlan(side(InternalColumn.LB, 'lb'), side(InternalColumn.UB, 'ub'))

    def constraint(self, name: str) -> ConstraintPlan:
        """How constraint *name*'s constants and coefficients follow; a quadratic one's coefficients are not worked out."""
        c, placement = self.standing.attached.program.constraints[name], self.standing.constraints[name]
        structure, at = self.standing.tables.structure, _coefficients(self.standing, name)
        quadratic = declares_quadratic(c)
        left, right = (self.builder.expression(self._read(e), name, admits_quadratic=quadratic) for e in (c.lhs, c.rhs))
        terms = left - right
        row = pl.col(InternalColumn.ROW) - placement.start

        def products(some: Sequence[Term], number: pl.Expr, sign: float) -> Products:
            return self._products([(p, placed(self.scope, placement, _as_coefficient(p))) for p in some], number, sign)

        constant = VectorPlan(_formulas(products(terms.constant, row, -1.0)))
        starts = structure.row_starts[placement.start : placement.start + placement.height + 1] - at.start
        columns, kept, formulas = structure.matrix_columns[at], None, list[Formula]()
        coefficients = products(() if quadratic else terms.linear, row * self.n_cols + pl.col(InternalColumn.COL), 1.0)
        if any(factors for _, factors, _ in coefficients):
            keys = _ascending([number for number, _, _ in coefficients])
            formulas = _formulas([(_place(keys, number), factors, scale) for number, factors, scale in coefficients])
            if keys.size != columns.size:
                rows = np.repeat(np.arange(placement.height), np.diff(starts))
                kept = _among(keys, rows * self.n_cols + columns)
                counts = np.bincount(keys // self.n_cols, minlength=placement.height)
                columns = (keys % self.n_cols).astype(columns.dtype)
                starts = np.concatenate([[0], np.cumsum(counts)])
        return ConstraintPlan(constant, PatternPlan(VectorPlan(formulas), (columns,), starts, kept))

    def objective(self) -> ObjectivePlan:
        """How the columns' costs, the products of two columns and the objective's constant follow."""
        o, pairs_now = self.standing.attached.program.objective, self.standing.tables.structure.pairs
        assert o is not None, 'an entry of the program'
        terms = self.builder.expression(self._read(o.expression), 'objective', admits_quadratic=True)

        def follows(some: Sequence[Term], number: pl.Expr) -> list[Formula]:
            return _formulas(self._products([(p, _as_coefficient(p).table) for p in some], number, 1.0))

        smaller, larger = ordered_pair()
        kept, formulas = None, list[Formula]()
        columns = tuple(column.to_numpy() for column in pairs_now)
        pair = smaller.cast(pl.Int64) * self.n_cols + larger
        pairs = self._products([(p, p.table) for p in terms.quadratic], pair, 1.0)
        if any(factors for _, factors, _ in pairs):
            keys = _ascending([number for number, _, _ in pairs])
            formulas = _formulas([(_place(keys, number), factors, scale) for number, factors, scale in pairs])
            if keys.size != columns[0].size:
                kept = _among(keys, columns[0].astype(np.int64) * self.n_cols + columns[1])
                columns = tuple(at.astype(np.int32) for at in (keys // self.n_cols, keys % self.n_cols))
        return ObjectivePlan(
            VectorPlan(follows(terms.linear, pl.col(InternalColumn.COL))),
            PatternPlan(VectorPlan(formulas), columns, None, kept),
            VectorPlan(follows(terms.constant, pl.lit(0))),
        )

    def _factor(self, e: program.Expression) -> Factor:
        """The input *e* stands as, read once for every entry."""
        if e not in self.plan.factors:
            name = e.name if isinstance(e, program.ParameterReference) else f'factor {next(_NUMBERS)}'
            self.plan.factors[e] = _read_factor(self.scope, name, e)
        return self.plan.factors[e]

    def _as_factor(self, e: program.Expression) -> program.ParameterReference:
        read = self._factor(e)
        self.used[read.name] = read
        return program.ParameterReference(read.name, dims=read.term.dims)

    def _read(self, e: Any) -> Any:  # pyrefly: ignore[explicit-any] — a node in, a node out
        """*e* with a parameter of its own for each quotient by a parameter and each power, which no product gives."""
        if not program.parameters_of(e):
            return e
        if isinstance(e, program.ExpressionReference):
            return self._read(e.body)
        if isinstance(e, program.ParameterReference | program.Power):
            return self._as_factor(e)
        if isinstance(e, program.Divide) and program.parameters_of(e.divisor):
            one = program.Divide(program.Constant(1.0, dims=()), e.divisor, dims=e.divisor.dims)
            return program.Multiply(self._read(e.numerator), self._as_factor(one), dims=e.dims)
        if isinstance(e, program.Cases):
            return replace(e, regions=tuple(replace(r, value=self._read(r.value)) for r in e.regions))
        children = {f.name: getattr(e, f.name) for f in fields(e) if isinstance(getattr(e, f.name), program.Expression)}
        return replace(e, **{name: self._read(child) for name, child in children.items()})

    def _products(self, tables: Sequence[tuple[Term, pl.LazyFrame]], number: pl.Expr, sign: float) -> Products:
        """The number, the place in each factor and the factor beside them of each product, a run per term."""
        value = pl.col(InternalColumn.COEFFICIENT).cast(pl.Float64) * sign
        queries = [
            table.select(number.cast(pl.Int64).alias('number'), *(c for c, _ in p.places), value.alias('value'))
            for p, table in tables
        ]
        products: Products = []
        for (p, _), read in zip(tables, collected_all(queries), strict=True):
            for places, rows in _by_presence(read, p.places):
                factors = tuple((self.used[name], rows[column].to_numpy()) for column, name in places)
                products.append((rows['number'].to_numpy(), factors, rows['value'].to_numpy()))
        return [product for product in products if product[0].size]


def _by_presence(
    read: pl.DataFrame, places: tuple[tuple[str, str], ...]
) -> list[tuple[tuple[tuple[str, str], ...], pl.DataFrame]]:
    """The rows of *read* with the *places* each has: a fill stands where a factor has no value, and is in the number beside the others."""
    if not any(read[column].null_count() for column, _ in places):
        return [(places, read)]
    (column, name), *others = places
    fill = pl.col(column).is_null()
    return [
        *_by_presence(read.filter(fill), tuple(others)),
        *((((column, name), *more), rows) for more, rows in _by_presence(read.filter(~fill), tuple(others))),
    ]


def _among(keys: Ints, places: Ints) -> np.ndarray[tuple[int, ...], np.dtype[np.bool_]]:
    """Which of the ascending *keys* are in *places*."""
    kept = np.zeros(keys.size, dtype=bool)
    kept[np.searchsorted(keys, places)] = True
    return kept


def _formulas(products: Products) -> list[Formula]:
    """*products* in formulas over ranges of numbers that do not overlap, so that each term alone in its range is written straight there."""
    groups: list[tuple[int, Products]] = []
    for product in sorted(products, key=lambda product: int(product[0].min())):
        lo, hi = int(product[0].min()), int(product[0].max())
        if groups and lo <= groups[-1][0]:
            groups[-1] = (max(hi, groups[-1][0]), [*groups[-1][1], product])
        else:
            groups.append((hi, [product]))
    return [f for _, some in groups if (f := _formula(some)) is not None]


def _formula(products: Products) -> Formula | None:
    """*products* as one formula, in the cheapest form that says them, or ``None`` where no factor is in them."""
    reached = [number for number, factors, _ in products if factors]
    if not reached:
        return None
    at = _ascending(reached)
    summed, beside = list[Product](), np.zeros(at.size)
    for number, factors, scale in products:
        if not factors:
            beside += _summed_onto(at, number, scale)
            continue
        onto = _place(at, number)
        if np.any(np.diff(onto) < 0):
            order = np.argsort(onto, kind='stable')
            onto, scale = onto[order], scale[order]
            factors = tuple((read, source[order]) for read, source in factors)
        alone = onto.size == at.size and bool((np.diff(onto) == 1).all())
        summed.append(
            Product(
                tuple((read, _as_run(source)) for read, source in factors),
                float(scale[0]) if (scale == scale[0]).all() else scale,
                None if alone else onto,
            )
        )
    return Formula(_as_run(at), at.size, tuple(summed), beside if beside.any() else None)


def _as_coefficient(p: Term) -> Term:
    """*p* with its value where a coefficient stands."""
    if p.kind != 'constant':
        return p
    return replace(p, table=p.table.rename({InternalColumn.CONSTANT_TERM: InternalColumn.COEFFICIENT}))


def _inverted(e: program.Expression) -> program.ParameterReference | None:
    """The parameter *e* is one over, whose values it reads row for row, or ``None`` for any other expression."""
    if isinstance(e, program.Divide) and isinstance(e.divisor, program.ParameterReference):
        return e.divisor
    return None


def _read_factor(scope: Scope, name: str, e: program.Expression) -> Factor:
    """*e* with its values as *scope* has them."""
    if (divisor := _inverted(e)) is not None:
        read = _read_factor(scope, name, divisor)
        with np.errstate(divide='ignore'):
            return replace(read, expression=e, values=1.0 / read.values)
    if isinstance(e, program.ParameterReference):
        term = QueryBuilder(scope, builds=True)._parameter_term(e.name)
        table = term.table.pipe(collected)
        values = table[InternalColumn.CONSTANT_TERM].to_numpy()
        return Factor(name, e, frozenset({e.name}), replace(term, table=table.lazy()), None, values)
    term = _alone(scope, e)
    table = term.table.with_columns(
        scope.attached.positions(term.dims).of(scope.position_of).alias(InternalColumn.POSITION)
    ).pipe(collected)
    table = table.sort(InternalColumn.POSITION)
    values = table[InternalColumn.CONSTANT_TERM].cast(pl.Float64).fill_null(math.nan).to_numpy()
    return Factor(
        name,
        e,
        program.parameters_of(e),
        replace(term, table=table.lazy()),
        table[InternalColumn.POSITION].to_numpy(),
        values,
    )


def _alone(scope: Scope, e: program.Expression) -> Term:
    """*e*, of parameters alone, as one constant term with one value per coordinate."""
    builder = QueryBuilder(scope, builds=True)
    (term,) = builder._added_up(builder.expression(e, 'an update'), e, absent='spreads').constant
    return term


def _evaluated(scope: Scope, read: Factor) -> Floats:
    """*read*'s values with the parameters *scope* holds, each at its place."""
    term = _alone(scope, read.expression)
    position = scope.attached.positions(term.dims).of(scope.position_of).alias(InternalColumn.POSITION)
    table = term.table.select(position, pl.col(InternalColumn.CONSTANT_TERM).cast(pl.Float64)).pipe(collected)
    at, values = table[InternalColumn.POSITION].to_numpy(), table[InternalColumn.CONSTANT_TERM]
    values = (values.fill_null(math.nan) if values.null_count() else values).to_numpy()
    assert read.positions is not None, 'only a parameter has none'
    if np.array_equal(at, read.positions):
        return values
    out = np.empty(read.values.size)
    out[np.searchsorted(read.positions, at)] = values
    return out


#: Names an input that is no parameter; a plan that drops one never gives its name again.
_NUMBERS = itertools.count()

type MagnitudeRange = tuple[float, float] | None


def values_in_place(p: program.Parameter, given: pl.DataFrame, last: pl.DataFrame) -> pl.Series | None:
    """The values of *given*, a table for *p*, where it is the table *last* with other finite values, row for row.

    ``None`` for any other table: the full read takes it, or says what is
    wrong with it.
    """
    if set(given.columns) != {*p.dims, PublicColumn.VALUE}:
        return None
    if given.height != last.height or any(given.schema[d] != last.schema[d] for d in p.dims):
        return None
    if not all(given.get_column(d).equals(last.get_column(d)) for d in p.dims):
        given = last.select(p.dims).join(given, on=list(p.dims), how='left', maintain_order='left')
    values = given.get_column(PublicColumn.VALUE)
    dtype = values.dtype
    if values.len() != last.height or dtype != last.get_column(PublicColumn.VALUE).dtype or not dtype.is_numeric():
        return None
    return values if np.isfinite(values.to_numpy()).all() else None


def attached_with(attached: AttachedSources, moved: Mapping[str, pl.Series]) -> AttachedSources:
    """*attached* with the values *moved* in the tables of their parameters."""
    tables = {name: with_values(collected(attached.parameters[name]), values).lazy() for name, values in moved.items()}
    return replace(attached, parameters={**attached.parameters, **tables})


def with_values(table: pl.DataFrame, values: pl.Series) -> pl.DataFrame:
    """*table* with *values* in its value column, in that column's type; no query, which would cost a short update most of its time."""
    at = table.get_column_index(PublicColumn.VALUE)
    dtype = table.to_series(at).dtype
    return table.clone().replace_column(at, values if values.dtype == dtype else values.cast(dtype))


def _ascending(numbers: Sequence[Ints]) -> Ints:
    """Every number in *numbers*, each a run, once and ascending; runs that ascend already are merged, not sorted."""
    if len(numbers) == 1 and (np.diff(numbers[0]) > 0).all():
        return numbers[0]
    ordered = np.sort(np.concatenate(numbers), kind='stable')
    return ordered[np.diff(ordered, prepend=ordered[0] - 1) != 0]


def _place(among: Ints, numbers: Ints) -> Ints:
    """Where each of *numbers* stands in *among*, ascending and holding each."""
    if among[-1] - among[0] == among.size - 1:
        return numbers - among[0]
    return np.arange(among.size) if np.array_equal(among, numbers) else np.searchsorted(among, numbers)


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
