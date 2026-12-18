"""An absent value in each position it is spelled differently in, under linopy's v1 convention; NaN stays absent."""

from __future__ import annotations

import math
import operator
from functools import reduce
from typing import TYPE_CHECKING, Any

import xarray as xr

if TYPE_CHECKING:
    from collections.abc import Callable


def present(model: Any, name: str) -> Any:
    """The coordinates variable *name* occupies — ``-1`` is linopy's own marker for an absent coordinate."""
    return model.variables[name].labels != -1


def unmapped(key: object) -> bool:
    """Whether a relation left this label in no group: ``None``, or the NaN that never equals itself."""
    return key is None or key != key


def variable_term(variable: Any, missing: str | float) -> Any:
    """The variable carrying its declared ``missing:``: absent under v1, or filled per expression with ``fillna``."""
    return variable if isinstance(missing, str) else variable.fillna(missing)


def variable_value(variable: Any, missing: str | float) -> Any:
    """The variable's primal carrying its declared ``missing:``, as :func:`variable_term` reads its term."""
    solution = variable.solution
    return solution if isinstance(missing, str) else solution.fillna(float(missing))


def coefficient(parameter: Any) -> Any:
    """A parameter in a coefficient position: an uncovered coordinate, NaN after the reindex, is zero for linopy."""
    return parameter.fillna(0.0)


def gaps(side: Any) -> xr.DataArray | None:
    """Where *side*, a value rather than a linopy term, is absent; ``None`` where it holds no absence."""
    if not isinstance(side, xr.DataArray) or side.dtype.kind not in 'fc':
        return None
    null = side.isnull()
    return null if bool(null.any()) else None


def combined(op: Callable[[Any, Any], Any], left: Any, right: Any, *, neutral: float = 0.0) -> Any:
    """``op(left, right)``, a NaN on a value side beside a linopy term carried as the term's absence.

    linopy refuses NaN in a constant, so the NaN is filled with *neutral* and the result made absent again there.
    """
    terms = [hasattr(side, 'to_linexpr') or hasattr(side, 'nterm') for side in (left, right)]
    found = [gaps(side) for side in (left, right)]
    if not any(terms) or all(gap is None for gap in found):
        return op(left, right)
    absent = reduce(operator.or_, (gap for gap in found if gap is not None))
    sides = [side.fillna(neutral) if gap is not None else side for side, gap in zip((left, right), found, strict=True)]
    result = op(*sides)
    if hasattr(result, 'to_linexpr'):
        result = result.to_linexpr()
    return result.where(~absent)


def power(base: Any, exponent: Any) -> Any:
    """``base ** exponent``, absent wherever either side is, though IEEE answers ``nan ** 0`` and ``1 ** nan`` with 1."""
    raised = base**exponent
    for side in (base, exponent):
        if (gap := gaps(side)) is not None:
            raised = raised.where(~gap)
    return raised


def quotient(numerator: Any, divisor: Any) -> Any:
    """``numerator / divisor`` as a build divides: a term's zero constant stays zero over a zero divisor.

    ``0 / 0`` would mark a sum with no terms absent; a coefficient keeps its infinity, for the builder to refuse.
    """
    result = combined(operator.truediv, numerator, divisor, neutral=1.0)
    if not hasattr(result, 'const') or not isinstance(divisor, xr.DataArray):
        return result
    before = numerator.to_linexpr().const if hasattr(numerator, 'to_linexpr') else numerator.const
    const = result.const.where(~((before == 0) & (divisor == 0)), 0.0)
    return type(result)(result.data.assign(const=const), result.model)


def divisor(value: Any) -> Any:
    """A divisor as a read takes it: absent where it is zero, since a reported quotient by zero has no value (#1776)."""
    if hasattr(value, 'where'):
        return value.where(value != 0)
    return value if value != 0 else math.nan


def vacated(shifted: Any, operand: Any, over: str, vacated: Any, fill: float) -> Any:
    """*shifted*, filled where the shift vacated a position and, over a term, the operand carries the coordinate.

    Filling a coordinate the operand never had would build ``x <= 0`` where the model said nothing.
    """
    carried = True if isinstance(operand, xr.DataArray) else (~operand.isnull()).any(over)
    keep = carried & (~shifted.isnull() | vacated)
    return filled(shifted, fill).where(keep)


def filled(expression: Any, fill: float) -> Any:
    """*expression* with every absence standing as *fill*; a bare ``Variable`` as an expression, whose fill is stable."""
    if hasattr(expression, 'to_linexpr'):
        expression = expression.to_linexpr()
    return expression.fillna(fill)
