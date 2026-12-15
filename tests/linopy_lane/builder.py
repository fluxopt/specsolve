"""Model builder: program + data → linopy Model.

**One section per kind of translation**, in the order a build performs them:
the four kinds of entry (``Variables``, ``Special-ordered sets``,
``Constraints``, ``Objectives``) each ending in the ``model.add_*`` call they
exist to make, then ``Program evaluation`` for what an expression is worth.

Two questions a build asks are answered beside it: ``operators.py`` evaluates
a built-in once its operands are values, and ``where.py`` turns a condition
into the boolean array that narrows an entry. The positions an absent
value is spelled differently in are ``absence.py``. *Which* linopy call each
construct becomes is the table in ``docs/about/linopy.md``.
"""

from __future__ import annotations

import functools
import graphlib
import math
import operator
from dataclasses import replace
from typing import TYPE_CHECKING, Any, assert_never

import numpy as np
import xarray as xr
from mathspec import program

from specsolve._messages import negative_window_message, non_finite_message
from specsolve._sinks import capabilities as sink_capabilities
from specsolve._sinks.capabilities import Capabilities, Capability
from specsolve.errors import DataError, SpecsolveError
from tests.linopy_lane import absence
from tests.linopy_lane._notes import note
from tests.linopy_lane.coverage import check_constant_side_covers, check_divisors_cover
from tests.linopy_lane.loader import OracleCannotBuildError
from tests.linopy_lane.operators import (
    operator_at,
    operator_grouped_sum,
    operator_shift,
    operator_sum,
    operator_sum_back,
)
from tests.linopy_lane.where import EvaluationContext, as_linopy_mask, bound_relation, evaluate_where

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

    import linopy
    import pandas as pd

_SIGN_MAP = {'==': '=', '<=': '<=', '>=': '>='}


def build_model(
    model: linopy.Model,
    program: program.Program,
    dataset: xr.Dataset,
    master_coords: dict[str, pd.Index],
    relations: dict[tuple[str, str], xr.DataArray],
    given: Mapping[str, xr.DataArray] | None = None,
) -> None:
    """Populate a linopy Model from a compiled program and loaded parameters.

    This mutates *model* in-place, adding variables, constraints and the
    objective as declared in *program*. Nothing is re-checked here: a program
    is trusted by construction, loading having decided every rule the
    language can decide without data. *given* is
    :func:`~tests.linopy_lane.loader.given_rows`' answer, for a bare name in a
    ``where``.
    """
    ctx = EvaluationContext(dataset, master_coords, model, relations, program, given=given or {})
    _build_variables(ctx)
    _build_sos(ctx)
    _build_constraints(ctx)
    _build_objective(ctx)


# ---------------------------------------------------------------------------
# Variables
# ---------------------------------------------------------------------------


def _build_variables(ctx: EvaluationContext) -> None:
    for name in _in_build_order(ctx.program.variables):
        vdef = ctx.program.variables[name]
        with note(f"while building variable '{name}'"):
            coords = {d: ctx.master_coords[d] for d in vdef.dims}
            mask = evaluate_where(vdef.where, ctx)
            lower, upper = _bound(vdef.lower, ctx, -math.inf), _bound(vdef.upper, ctx, math.inf)
            if vdef.domain != 'continuous':
                lower, upper = _whole(lower, np.ceil), _whole(upper, np.floor)
            ctx.model.add_variables(
                lower=lower,
                upper=upper,
                coords=coords,
                name=name,
                mask=as_linopy_mask(mask),
                binary=vdef.domain == 'binary',
                integer=vdef.domain == 'integer',
            )


def _in_build_order(variables: Mapping[str, program.Variable]) -> tuple[str, ...]:
    """Each variable's name after the names of the variables its ``where:`` reads, which it masks itself by."""
    reads = {
        name: [n for n in variables if v.where is not None and n in v.where.names_read] for name, v in variables.items()
    }
    return tuple(graphlib.TopologicalSorter(reads).static_order())


def _bound(bound: program.Expression | None, ctx: EvaluationContext, open_side: float) -> Any:
    """A bound as linopy takes it: the literal, the named parameter's array, or *open_side* where it is open.

    A gap is open under ``missing: absent``; under a value it reads as that value.
    """
    if bound is None:
        return open_side
    if isinstance(bound, program.Constant):
        return bound.value
    if isinstance(bound, program.ParameterReference):
        values = ctx.dataset[bound.name]
        return values.fillna(open_side) if ctx.absent(bound.name) else values
    msg = f'bounds accept a number or a parameter, and compiling admits nothing else — got {type(bound).__name__}'
    raise AssertionError(msg)


def _whole(bound: Any, inward: Callable[[Any], Any]) -> Any:
    """An integer variable's bound as the whole number it admits: the nearest within 1e-6, else rounded *inward*.

    linopy hands HiGHS a fractional bound on an integer column as it is, and
    HiGHS answers it with a value that is not whole.
    """
    nearest = np.round(bound)
    with np.errstate(invalid='ignore'):  # an open side is infinite, and inf - inf is NaN, which is not close
        close = abs(bound - nearest) <= 1e-6
    if isinstance(bound, xr.DataArray):
        return nearest.where(close, inward(bound))
    return nearest if close else inward(bound)


# ---------------------------------------------------------------------------
# Special-ordered sets
# ---------------------------------------------------------------------------


def _build_sos(ctx: EvaluationContext) -> None:
    """Attach every ``sos:`` block to the variable it names."""
    for name, sos in ctx.program.sos.items():
        with note(f"while building sos '{name}'"):
            ctx.model.add_sos_constraints(
                ctx.model.variables[sos.variable],
                sos_type=sos.sos_type,
                sos_dim=sos.along,
            )


# ---------------------------------------------------------------------------
# Constraints
# ---------------------------------------------------------------------------


#: What this lane can build, in the sinks' vocabulary: it accepts the same
#: language, and cannot build a quadratic constraint —
#: ``linopy.Model.add_constraints`` refuses a ``QuadraticExpression`` outright
#: and no reformulation of it is exact.
CAPABILITIES = Capabilities(
    supports=frozenset({'integrality', 'sos', 'quadratic_objective', 'nonconvex_quadratic_objective'}),
)


def _declared(p: program.Program) -> frozenset[Capability]:
    """What *p* declares, in the sinks' vocabulary — the file's upper bound, since this lane has no built model to read."""
    footprint = p.footprint
    needed: set[Capability] = set()
    if footprint.domains - {'continuous'}:
        needed.add('integrality')
    if 'objective' in footprint.quadratic:
        needed.add('quadratic_objective')
    if 'constraint' in footprint.quadratic:
        needed.add('quadratic_constraint')
    if footprint.sos_types:
        needed.add('sos')
    return frozenset(needed)


def _refuse_what_the_lane_cannot_build(p: program.Program) -> None:
    """Refuse a construct the language accepts and this lane cannot build, before linopy is asked."""
    declared = _declared(p)
    if missing := [c for c in sink_capabilities.CAPABILITIES if c in declared and c not in CAPABILITIES.supports]:
        spelled = ', '.join(sink_capabilities.CAPABILITIES[c] for c in missing)
        raise OracleCannotBuildError(
            f'the linopy lane cannot build {spelled}, and no reformulation of it is exact. '
            f'The language accepts it and specsolve builds it, so this is a limit of the lane rather '
            f'than of the spec.'
        )


def _build_constraints(ctx: EvaluationContext) -> None:
    _refuse_what_the_lane_cannot_build(ctx.program)
    for name, row in ctx.program.constraints.items():
        with note(f"while building constraint '{name}'"):
            mask = evaluate_where(row.where, ctx)
            context = f"constraint '{name}'"

            check_divisors_cover(context, (row.lhs, row.rhs), ctx, mask, lambda node: _eval(node, ctx), terms=False)
            check_constant_side_covers(context, row, ctx, mask)

            if mask is not None and not bool(np.asarray(mask).any()):
                continue
            lhs = _linear_where_squares_vanish(_eval(row.lhs, ctx), context)
            rhs = _linear_where_squares_vanish(_eval(row.rhs, ctx), context)
            term, other, sense = _sides(lhs, rhs, row.sense)
            term = _holding_every_row(context, term, ctx.model)
            if (gap := absence.gaps(other)) is not None:
                mask, other = mask & ~gap, other.fillna(0.0)
                if not bool(np.asarray(mask).any()):
                    continue
            term, other = _refuse_a_coefficient_that_is_not_finite(context, row, term, other, mask)
            ctx.model.add_constraints(term, _SIGN_MAP[sense], other, name=name, mask=as_linopy_mask(mask))


def _refuse_a_coefficient_that_is_not_finite(
    context: str, row: program.Constraint, term: Any, other: Any, mask: Any
) -> tuple[Any, Any]:
    """Refuse a quotient by zero that reaches a row the build keeps, and clear one that reaches none.

    A zero under a term is asked of the row rather than of the divisor's own
    coordinates: a ``where``, a condition on the dividend, a shift and a sum with
    no terms each decide whether the quotient lands in a row, and the built
    row is where all four have answered. Asked only of a row that divides, so
    an infinite limit on a side with no divisor stays the limit that never
    binds. linopy refuses an infinity even in a row it then leaves out, so what
    reaches no row is cleared: a coefficient to zero, a constant to absent.

    Raises:
        DataError: A coefficient, or a term's constant, that is not finite in
            a row the build keeps.
    """
    from linopy.constants import TERM_DIM

    divisors = program.parameters_of(
        *(node.divisor for node in program.walk(row.lhs, row.rhs) if isinstance(node, program.Divide))
    )
    if not divisors:
        return term, other
    whole = (term - other).data
    kept = mask & whole.const.notnull() & (whole.vars != -1).any(TERM_DIM)
    sides = [side.to_linexpr() if hasattr(side, 'to_linexpr') else side for side in (term, other)]
    terms = [side for side in sides if hasattr(side, 'nterm')]
    coefficients = sum(int(((s.vars != -1) & ~np.isfinite(s.coeffs) & kept).sum()) for s in terms)
    constants = sum(int((np.isinf(s.const) & kept).sum()) for s in terms)
    if coefficients or constants:
        raise DataError(f'{context}: {non_finite_message(", ".join(sorted(divisors)), coefficients or constants)}')
    return tuple(_cleared(side, ~kept) for side in sides)


def _cleared(side: Any, unbuilt: xr.DataArray) -> Any:
    """*side* with every value that is not finite at an *unbuilt* row made one linopy takes."""
    if hasattr(side, 'nterm'):
        data = side.data
        coeffs = data.coeffs.where(~(unbuilt & (data.vars != -1) & ~np.isfinite(data.coeffs)), 0.0)
        const = data.const.where(~(unbuilt & np.isinf(data.const)))
        return type(side)(data.assign(coeffs=coeffs, const=const), side.model)
    if isinstance(side, xr.DataArray):
        return side.where(~(unbuilt & np.isinf(side)), 0.0)
    return side


def _linear_where_squares_vanish(side: Any, context: str) -> Any:
    """*side* as a linear expression where every square in it carries a zero coefficient.

    A file can write a square into a row its data never prices — a cost the
    assumptions hold at zero wherever the row stands — and linopy takes no
    quadratic row at all.

    Raises:
        OracleCannotBuildError: A square with a coefficient that is not zero.
    """
    from linopy.constants import FACTOR_DIM
    from linopy.expressions import LinearExpression, QuadraticExpression

    if not isinstance(side, QuadraticExpression):
        return side
    data = side.data
    squared = data.vars.isel({FACTOR_DIM: 1}) != -1
    if bool(((data.coeffs != 0) & squared).any()):
        raise OracleCannotBuildError(f'{context}: the linopy lane cannot build a quadratic constraint')
    linear = xr.Dataset(
        {
            'coeffs': data.coeffs.where(~squared, 0.0),
            'vars': data.vars.isel({FACTOR_DIM: 0}).where(~squared, -1),
            'const': data.const,
        }
    )
    return LinearExpression(linear, side.model)


#: What reading a comparison from its other side does to it.
_FLIPPED: dict[program.ConstraintSense, program.ConstraintSense] = {'==': '==', '<=': '>=', '>=': '<='}


def _sides(lhs: Any, rhs: Any, sense: program.ConstraintSense) -> tuple[Any, Any, program.ConstraintSense]:
    """The comparison with a term on the left, which is the only side linopy takes one on.

    Either side may carry the terms — ``cap >= p`` and ``p <= cap`` both build
    — and ``add_constraints`` accepts an expression as its ``lhs`` alone,
    answering anything else with a ``TypeError`` naming a linopy type. Reading
    the row from the other side reverses the comparison.

    Where neither side carries a term, the ``rhs`` comes back on the left, for
    [`_holding_every_row`][] to make an expression of.
    """
    if not _term_free(lhs):
        return lhs, rhs, sense
    return rhs, lhs, _FLIPPED[sense]


def _holding_every_row(context: str, side: Any, model: linopy.Model) -> Any:
    """*side* as an expression with a variable at every row it does not leave absent.

    The language keeps a row that a sum or the data leaves with no variable,
    such as ``0 >= 10``, and drops only a row absence reaches. linopy builds
    no row without a variable, so such a row takes one existing column at
    coefficient zero, which the solve keeps under ``sanitize_zeros=False``. A
    row arithmetic made absent is null under v1, and stays out.

    Raises:
        OracleCannotBuildError: A row with no variable in a model with no column.
    """
    from linopy import LinearExpression

    held = _a_column(model)
    if not hasattr(side, 'to_linexpr') and not hasattr(side, 'nterm'):
        if held is None:
            raise OracleCannotBuildError(f'{context}: the linopy lane cannot build a row in a model with no column')
        gap = absence.gaps(side)
        expression = 0 * held + (side if gap is None else side.fillna(0.0))
        return expression if gap is None else expression.where(~gap)
    expression = side.to_linexpr() if hasattr(side, 'to_linexpr') else side
    vacant = (expression.vars == -1).all('_term') & ~expression.isnull()
    if not bool(vacant.any()):
        return expression
    if held is None:
        raise OracleCannotBuildError(f'{context}: the linopy lane cannot build a row in a model with no column')
    if expression.nterm == 0:
        return expression + 0 * held
    first = vacant & (xr.DataArray(np.arange(expression.nterm), dims='_term') == 0)
    data = expression.data.assign(
        vars=expression.vars.where(~first, int(held.labels)), coeffs=expression.coeffs.where(~first, 0.0)
    )
    return LinearExpression(data, model)


def _a_column(model: linopy.Model) -> Any:
    """The first column the model built, as a scalar variable, or ``None`` before it has one."""
    for name in model.variables:
        variable = model.variables[name]
        built = np.argwhere(variable.labels.values != -1)
        if len(built):
            return variable.isel(dict(zip(variable.labels.dims, built[0], strict=True)))
    return None


def _term_free(side: Any) -> bool:
    """Whether *side* has nowhere for a variable term to sit.

    A bare ``Variable`` is a term; a ``LinearExpression`` over an empty axis has
    a term dimension of length zero; anything else is data, such as a sum over
    a dimension with no labels.
    """
    if hasattr(side, 'to_linexpr'):
        return False
    return getattr(side, 'nterm', 0) == 0


# ---------------------------------------------------------------------------
# Objectives
# ---------------------------------------------------------------------------


def _build_objective(ctx: EvaluationContext) -> None:
    """Build the declared objective, if any, onto the model.

    An objective has no ``where``, so its divisor check runs with no row condition.
    The expression is scalar by the time it gets here, the language having
    refused one carrying dimensions, so it is evaluated like any other; linopy's
    ``*`` answers a product of two variables with a ``QuadraticExpression`` on
    its own.
    """
    odef = ctx.program.objective
    if odef is None:
        return
    with note('while building the objective'):
        check_divisors_cover('objective', (odef.expression,), ctx, None, lambda node: _eval(node, ctx))

        expr = _eval(odef.expression, ctx)
        _refuse_an_objective_constant(expr)

        ctx.model.add_objective(expr, overwrite=True, sense=_LINOPY_SENSE[odef.sense])


#: The objective sense as linopy spells it.
_LINOPY_SENSE: dict[program.ObjectiveSense, str] = {'minimize': 'min', 'maximize': 'max'}


#: The one construct this lane accepts and cannot build, as the sentence a user reads.
OBJECTIVE_CONSTANT_IS_A_LANE_GAP = (
    "the objective carries a constant term, and this lane cannot build one: linopy's objective "
    'takes no constant. The relational lane builds it and returns the right number, so the spec '
    'is in the language and only this lane is short: run it with `specsolve.solve` / `specsolve.build`. '
    'Dropping the constant here is refused deliberately — it would answer a different model.'
)


def _refuse_an_objective_constant(expr: Any) -> None:
    """Refuse an objective this lane cannot build, before linopy is asked."""
    const = getattr(expr, 'const', None)
    if const is not None and bool(np.any(np.asarray(const) != 0)):
        raise OracleCannotBuildError(OBJECTIVE_CONSTANT_IS_A_LANE_GAP)


# ---------------------------------------------------------------------------
# Program evaluation
# ---------------------------------------------------------------------------


def _eval(node: program.Expression, ctx: EvaluationContext) -> Any:
    """One program node as a linopy term, an array, or a number.

    One node kind per branch: a variable is its linopy term, a parameter its
    filled array, arithmetic the Python operator linopy overloads, and an
    operator its function in ``operators.py``.
    """
    if isinstance(node, program.Constant):
        return node.value

    if isinstance(node, program.VariableReference):
        variable, declared = ctx.model.variables[node.name], ctx.program.variables[node.name].missing
        return absence.variable_value(variable, declared) if ctx.solved else absence.variable_term(variable, declared)

    if isinstance(node, program.Dual):
        assert ctx.solved, 'a dual reached a build — the language keeps one out of the math'
        return _dual(node.constraint, ctx)

    if isinstance(node, program.ParameterReference):
        values = ctx.dataset[node.name]
        return values if ctx.absent(node.name) else ctx.absent_parameter(values)

    if isinstance(node, program.Negate):
        return -_eval(node.operand, ctx)

    if isinstance(node, program.Add):
        return absence.combined(operator.add, _eval(node.left, ctx), _eval(node.right, ctx))

    if isinstance(node, program.Multiply):
        left, right = _eval(node.left, ctx), _eval(node.right, ctx)
        return _unsupplied_left_out(absence.combined(_times, left, right), node, (left, right), ctx)

    if isinstance(node, program.Divide):
        numerator, divisor = _eval(node.numerator, ctx), _eval(node.divisor, ctx)
        if ctx.solved:
            return absence.combined(operator.truediv, numerator, absence.divisor(divisor), neutral=1.0)
        return absence.quotient(numerator, divisor)

    if isinstance(node, program.Power):
        return absence.power(_eval(node.base, ctx), _eval(node.exponent, ctx))

    if isinstance(node, program.Sum) and isinstance(node.operand, program.Join) and node.operand.columns.axes:
        return _grouped_sum(_eval(node.operand.operand, ctx), node.operand.columns, ctx)

    if isinstance(node, program.Sum):
        summed = _eval(node.operand, ctx)
        for axis in node.over:
            summed = operator_sum(summed, axis.dimension)
        return summed

    if isinstance(node, program.Join):
        columns = node.columns
        read = _walked_arrays(columns, columns.dropped, ctx)
        return operator_at(_eval(node.operand, ctx), read, into=columns.dropped_dims)

    if isinstance(node, program.Translate):
        return operator_shift(
            _eval(node.operand, ctx),
            over=node.along,
            offset=_kept_absent(node.offset, ctx),
            wrap=node.wrap,
            fill=node.fill,
            by=_partition(node, ctx),
        )

    if isinstance(node, program.WindowSum):
        if isinstance(node.width, str):
            _refuse_a_negative_window(node.width, ctx)
        return operator_sum_back(
            _eval(node.operand, ctx),
            over=node.along,
            within=_kept_absent(node.width, ctx),
            wrap=node.wrap,
            by=_partition(node, ctx),
        )

    if isinstance(node, program.Cases):
        return _cases(node, ctx)

    if isinstance(node, program.ExpressionReference):
        return _eval(node.body, ctx)

    assert_never(node)


def _times(left: Any, right: Any) -> Any:
    """``left * right``, the factor with more terms first.

    linopy multiplies an expression by a factor of one term at most, and
    refuses a wider one even where the other factor has a single term — a
    ``cases:`` block, an addition or a sum each makes one — so the order is
    what lets the product be taken.
    """
    if _terms(right) > _terms(left):
        return right * left
    return left * right


def _unsupplied_left_out(product: Any, node: program.Multiply, sides: tuple[Any, Any], ctx: EvaluationContext) -> Any:
    """*product* contributing nothing where its value factor is zero only because a ``neutral`` parameter has no row.

    A missing ``neutral`` row leaves no term to multiply, so a row it leaves
    with none is not built (the absence page), while a zero the data gave is a
    term whose row stands. Filled with zero, the two read alike, so the factor
    is evaluated again with the missing rows kept NaN to tell them apart. A
    coordinate already absent stays absent.
    """
    if not _terms(product):
        return product
    for operand, value in zip((node.left, node.right), sides, strict=True):
        if _terms(value) or not isinstance(value, xr.DataArray) or not _reads_a_neutral_parameter(operand, ctx):
            continue
        raw = _eval(operand, replace(ctx, absent_parameter=lambda arr: arr))
        unsupplied = raw.isnull() & (value == 0) & ~product.isnull()
        if bool(unsupplied.any()):
            product = product.where(~unsupplied, 0)
    return product


def _zero(missing: object) -> bool:
    return not isinstance(missing, str) and missing == 0


def _reads_a_neutral_parameter(node: program.Expression, ctx: EvaluationContext) -> bool:
    return any(
        isinstance(n, program.ParameterReference) and _zero(ctx.program.parameters[n.name].missing)
        for n in program.walk(node)
    )


def _terms(side: Any) -> int:
    """How many terms *side* holds: a variable one, a value none."""
    if hasattr(side, 'to_linexpr'):
        return 1
    return getattr(side, 'nterm', 0)


def _dual(name: str, ctx: EvaluationContext) -> xr.DataArray:
    """``dual(name)`` at the solve — linopy's own ``.dual`` on the constraint.

    Refused on a model declaring integrality before linopy is asked: HiGHS
    hands a MIP back with a dual of zero on every row, and linopy stores it,
    so the number would be read rather than the absence the other lane
    reports.

    Raises:
        SpecsolveError: A variable declares integrality, so the duals are
            undefined; or the solver stored none.
    """
    discrete = sorted(n for n, v in ctx.program.variables.items() if v.domain != 'continuous')
    if discrete:
        raise SpecsolveError(
            f'named expression reads dual({name}), and duals are undefined for a mixed-integer model: '
            f'{", ".join(discrete)} declare integrality. Read it off a continuous model.'
        )
    try:
        return ctx.model.constraints[name].dual
    except AttributeError:
        raise SpecsolveError(
            f'named expression reads dual({name}), and this solve stored no duals — the solver returned none.'
        ) from None


def _in_region(value: Any, mask: xr.DataArray) -> Any:
    """*value* where the region holds, and a hard zero everywhere else.

    A **fill**, not a multiplication: inside the mask absence still stands, and
    outside it the value is a hard zero. A bare number has no absence to
    protect, so there the mask multiplies.
    """
    if hasattr(value, 'to_linexpr'):
        value = value.to_linexpr()
    if hasattr(value, 'where'):
        return value.where(mask, 0)
    return mask * value


def _cases(node: program.Cases, ctx: EvaluationContext) -> Any:
    """A value defined by region, as the regions added.

    The regions are disjoint and total — the language proved that before any
    data attached — so each one filled with zero outside itself and the lot
    added gives every coordinate exactly one region's value.
    """
    filled = (_in_region(_eval(region.value, ctx), evaluate_where(region.when, ctx)) for region in node.regions)
    return functools.reduce(functools.partial(absence.combined, operator.add), filled)


def _amount(amount: int | str, ctx: EvaluationContext) -> Any:
    """An offset or a width: the number, or the integer parameter naming it.

    Read through :func:`absence.coefficient` like any other parameter — a step
    nobody supplied is a step of nothing, which is what a zero offset means.
    """
    return absence.coefficient(ctx.dataset[amount]) if isinstance(amount, str) else amount


def _kept_absent(amount: int | str, ctx: EvaluationContext) -> Any:
    """An amount as :func:`_amount` reads it, a ``missing: absent`` row kept NaN for the operator to carry."""
    return ctx.dataset[amount] if isinstance(amount, str) and ctx.absent(amount) else _amount(amount, ctx)


def _refuse_a_negative_window(name: str, ctx: EvaluationContext) -> None:
    """A width below zero counts no positions, so the data is refused, as the other lane refuses it."""
    widths = np.asarray(ctx.dataset[name], dtype=float).ravel()
    negative = sorted({int(w) for w in widths[widths < 0]})
    if negative:
        raise DataError(negative_window_message(name, negative))


def _grouped_sum(operand: Any, columns: program.JoinColumns, ctx: EvaluationContext) -> Any:
    """``sum(x, over=a, by=relation[b])``: the join and the sum over the axes it opens, as one grouping.

    Where the call sums key columns away and groups by value columns, the
    relation is a map read at its key, and a ``groupby`` on the value arrays
    is the whole of it; every other shape is a membership sum
    (:func:`_member_sum`).
    """
    relation = columns.relation
    if relation.values and set(columns.dropped) <= set(relation.key) and set(columns.added) <= set(relation.values):
        return operator_grouped_sum(
            operand,
            _walked_arrays(columns, columns.added, ctx),
            into=columns.added_dims,
            joined=tuple(columns.dim(role) for role in columns.kept),
            labels=ctx.master_coords,
        )
    return _member_sum(operand, columns, ctx)


def _member_sum(operand: Any, columns: program.JoinColumns, ctx: EvaluationContext) -> Any:
    """A sum through the rows of a relation: every row carries its dropped columns' term to its added ones.

    The operand's dimensions become the relation's roles, so two roles over one
    dimension stay apart; the membership array multiplies in, a pair it does
    not relate leaves no term rather than a zero one, the dropped roles sum
    out, and the added roles take their dimensions back.

    Raises:
        OracleCannotBuildError: The call joins on or groups by a value
            column while not reading the relation as a map at its key.
    """
    relation = columns.relation
    if valued := [role for role in (*columns.dropped, *columns.added) if role in relation.values]:
        raise OracleCannotBuildError(
            f"the linopy lane sums through the rows of '{columns.name}' over its key columns alone, and this "
            f'sum reads its value columns {valued} as well. The language accepts it and the relational lane '
            f'builds it, so this is a limit of the lane rather than of the spec.'
        )
    entering = {columns.dim(r): r for r in columns.joined if columns.dim(r) != r}
    leaving = {r: columns.dim(r) for r in columns.grouped if columns.dim(r) != r}
    membership = _membership(columns, ctx)
    summed = (operand.rename(entering) * membership).where(membership != 0, 0)
    for role in columns.dropped:
        summed = operator_sum(summed, role)
    return summed.rename(leaving)


def _membership(columns: program.JoinColumns, ctx: EvaluationContext) -> xr.DataArray:
    """One where the relation has a row and zero elsewhere, over its key's roles.

    A bare relation arrives as that array; a keyed one has a row wherever one
    of its value columns holds a value at the key.
    """
    relation = columns.relation
    if not relation.values:
        return bound_relation(columns.name, '', ctx.relations)
    held = functools.reduce(
        operator.or_, (bound_relation(columns.name, v, ctx.relations).notnull() for v in relation.values)
    )
    return held.rename({relation.dim(r): r for r in relation.key if relation.dim(r) != r}).astype(float)


def _walked_arrays(columns: program.JoinColumns, roles: tuple[str, ...], ctx: EvaluationContext) -> tuple[Any, ...]:
    """The relation's value columns *roles* as arrays over the dimensions its key names, in the order given."""
    return tuple(bound_relation(columns.name, role, ctx.relations) for role in roles)


def _partition(node: program.Translate | program.WindowSum, ctx: EvaluationContext) -> Any:
    """The relation a windowed operator may not reach across, as its values.

    **Named for the dimension its values are labels of**, not for itself: an
    amount declared over the group's own dimension is read through this array by
    :func:`~tests.linopy_lane.operators._per_group`, which pairs the two by that
    name.
    """
    if node.partition is None:
        return None
    (column,) = node.partition.grouped
    array = bound_relation(node.partition.name, column, ctx.relations)
    return array.rename(node.partition.dim(column))
