"""Is the data there where an entry builds a row? Asked of a divisor and of a constant, never of a ``missing: absent`` one."""

from __future__ import annotations

from dataclasses import replace
from operator import itemgetter
from typing import TYPE_CHECKING, Any

import xarray as xr
from mathspec import program

from specsolve._messages import (
    non_finite_message,
    reported_divisor_message,
    sparse_divisor_message,
    uncovered_constant_message,
)
from specsolve.errors import DataError
from tests.linopy_lane import absence
from tests.linopy_lane.where import evaluate_where

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

    from tests.linopy_lane.where import EvaluationContext


def _count(flags: Any, mask: Any) -> int:
    """How many of *flags* hold where *mask*, if not ``None``, still admits the row."""
    return int((flags if mask is None else flags & mask).sum())


def _and(mask: Any, other: Any) -> Any:
    return other if mask is None else mask & other


def check_constant_side_covers(name: str, row: program.Constraint, ctx: EvaluationContext, mask: Any) -> None:
    """A comparison's constant term must have values wherever the row is built, since a zero there *is* the bound."""
    found = [pair for side in (row.lhs, row.rhs) for pair in _constant_leaves(side, ctx, mask, coefficient=False)]
    for param, narrowed in sorted((pair for pair in found if not ctx.absent(pair[0])), key=itemgetter(0)):
        if missing := _count(ctx.dataset[param].isnull(), narrowed):
            raise DataError(uncovered_constant_message(param, missing, name))


def _constant_leaves(
    node: program.Expression, ctx: EvaluationContext, mask: Any, coefficient: bool
) -> Iterator[tuple[str, Any]]:
    """Every parameter in a variable-free additive position under *node*, outside a reduction, with the rows it covers."""
    if isinstance(node, (program.VariableReference, program.Sum, program.WindowSum)):
        return
    if isinstance(node, program.ParameterReference):
        if not coefficient:
            yield node.name, mask
        return
    if isinstance(node, program.Cases):
        for region in node.regions:
            inside = evaluate_where(region.when, ctx)
            yield from _constant_leaves(region.value, ctx, _and(mask, inside), coefficient)
        return
    if isinstance(node, program.Multiply):
        yield from _constant_leaves(node.left, ctx, mask, coefficient or program.carries_variable(node.right))
        yield from _constant_leaves(node.right, ctx, mask, coefficient or program.carries_variable(node.left))
        return
    if isinstance(node, program.Divide):
        yield from _constant_leaves(node.numerator, ctx, mask, coefficient)
        return
    for child in program.children(node):
        yield from _constant_leaves(child, ctx, mask, coefficient)


def _under_regions(
    node: program.Expression, ctx: EvaluationContext, mask: Any
) -> Iterator[tuple[program.Expression, Any]]:
    """Every node under *node*, with the rows it has to cover, narrowed at each ``cases:`` region to where it applies."""
    yield node, mask
    if isinstance(node, program.Cases):
        for region in node.regions:
            inside = evaluate_where(region.when, ctx)
            yield from _under_regions(region.value, ctx, _and(mask, inside))
        return
    for child in program.children(node):
        yield from _under_regions(child, ctx, mask)


def check_divisors_cover(
    name: str,
    expressions: tuple[program.Expression, ...],
    ctx: EvaluationContext,
    mask: Any,
    evaluate: Callable[[program.Expression], Any],
    *,
    terms: bool = True,
) -> None:
    """A divisor must have a value, and not zero, wherever this entry divides by it, not wherever it is indexed.

    With *terms* false a zero under a dividend that carries a variable is left to the built row.
    """
    for quotient, params, needed in _quotients(expressions, ctx, mask):
        for param in sorted(p for p in _in_place(quotient.divisor, program.ParameterReference) if not ctx.absent(p)):
            if missing := _count(ctx.dataset[param].isnull(), needed):
                raise DataError(f'{name}: {sparse_divisor_message(param, missing)}')
        if not terms and program.carries_variable(quotient.numerator):
            continue
        if zeros := _count(xr.DataArray(evaluate(quotient.divisor)) == 0, needed):
            raise DataError(f'{name}: {non_finite_message(", ".join(sorted(params)), zeros)}')


def check_read_divisors_cover(
    name: str, expression: program.Expression, ctx: EvaluationContext, evaluate: Callable[[EvaluationContext], Any]
) -> None:
    """A divisor must have a value wherever a quotient by it reaches the read: where only a read of one there answers."""
    divisors = program.parameters_of(*(n.divisor for n in program.walk(expression) if isinstance(n, program.Divide)))
    holed = sorted(p for p in divisors if not ctx.absent(p) and bool(ctx.dataset[p].isnull().any()))
    if not holed:
        return
    filled = ctx.dataset.assign({p: ctx.dataset[p].fillna(1.0) for p in holed})
    with_ones = evaluate(replace(ctx, dataset=filled))
    without = evaluate(replace(ctx, absent_parameter=lambda a: a if a.name in holed else absence.coefficient(a)))
    reached = int((xr.DataArray(with_ones).notnull() & xr.DataArray(without).isnull()).sum())
    if reached:
        raise DataError(f'{name}: {reported_divisor_message(", ".join(sorted(divisors)), reached)}')


def _quotients(
    expressions: tuple[program.Expression, ...], ctx: EvaluationContext, mask: Any
) -> Iterator[tuple[program.Divide, frozenset[str], Any]]:
    """Every quotient by a parameter, its divisor's parameters, and where it divides.

    The region narrowed by each absent variable in the numerator, and at the row's coordinate by each beside it.
    """
    at_the_row = [node for e in expressions for node in _at_the_row(e)]
    row_variables = {node.name for node in at_the_row if isinstance(node, program.VariableReference)}
    for expression in expressions:
        for quotient, region in _under_regions(expression, ctx, mask):
            if not isinstance(quotient, program.Divide):
                continue
            params = program.parameters_of(quotient.divisor)
            if not params:
                continue
            needed = region
            for variable in sorted(_in_place(quotient.numerator)):
                if isinstance(ctx.program.variables[variable].missing, str):
                    needed = _and(needed, absence.present(ctx.model, variable))
            if any(quotient is node for node in at_the_row):
                own = {d for p in params for d in ctx.dataset[p].dims} | set(getattr(needed, 'dims', ()))
                for variable in sorted(row_variables):
                    if isinstance(ctx.program.variables[variable].missing, str):
                        present = absence.present(ctx.model, variable)
                        needed = _and(needed, present.any([d for d in present.dims if d not in own]))
            yield quotient, params, needed


def _in_place(
    expression: program.Expression,
    kind: type[program.VariableReference | program.ParameterReference] = program.VariableReference,
) -> set[str]:
    """The variables, or the parameters, under *expression* not moved by a sum, a window, a shift or a lookup."""
    if isinstance(expression, kind):
        return {expression.name}
    if isinstance(expression, program.Sum | program.WindowSum | program.Translate | program.Join):
        return set()
    return set().union(*(_in_place(child, kind) for child in program.children(expression)))


def _at_the_row(expression: program.Expression) -> Iterator[program.Expression]:
    """The nodes under *expression* at its own coordinate everywhere: not moved, nor inside a ``cases:`` region."""
    yield expression
    if isinstance(expression, program.Sum | program.WindowSum | program.Translate | program.Join | program.Cases):
        return
    for child in program.children(expression):
        yield from _at_the_row(child)
