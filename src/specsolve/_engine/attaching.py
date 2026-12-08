"""What a model makes of its data before an entry is built: missing rows filled, the program specialized, assumptions checked.

[`attach`][]'s result is the one way data reaches a build or a read, so every
decision the data makes about the program lives here rather than in each
place that takes a shortcut.
"""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING, assert_never

import polars as pl
from mathspec import program
from mathspec.program import assumption_message

from specsolve._attached import label_product
from specsolve._clock import untimed
from specsolve._collect import collected
from specsolve._engine.conditions import narrowed, settle
from specsolve._engine.scope import Scope, position_column
from specsolve._messages import coordinate_text
from specsolve._names import VALUE
from specsolve.errors import DataError

if TYPE_CHECKING:
    from collections.abc import Mapping

    from specsolve._attached import AttachedSources
    from specsolve._clock import Lap


def attach(program: program.Program, data: AttachedSources, lap: Lap = untimed) -> AttachedSources:
    """*data* as *program* reads it: missing rows filled, the program specialized to the data, the assumptions checked.

    A missing value is written in, in label order, so a sum adds its terms in
    one order at every build; a ``missing: 0`` parameter stays sparse unless
    a divisor or a power reads it ([`filled_parameters`][]). Each atom of a
    ``where`` is read once ([`settle`][specsolve._engine.conditions.settle])
    for the assumptions and the build both, and the result holds the program
    [`specialized`][] to it. The assumptions are checked against *program*
    as written. *lap* ends a lap after ``fill``, ``specialize`` and
    ``assumptions``.

    Raises:
        DataError: An ``assumptions:`` entry the data does not hold.
    """
    parameters, rows, given = dict(data.parameters), dict(data.parameter_rows), dict(data.given)
    filled = filled_parameters(program)
    for name, p in program.parameters.items():
        if isinstance(p.missing, str) or p.missing is None or (p.missing == 0 and name not in filled):
            continue
        if rows[name] < data.product_size(p.dims):
            table = parameters[name].pipe(collected)
            given[name] = table.select(*p.dims).lazy()
            if p.dims:
                product = label_product({d: data.dimensions[d] for d in p.dims})
                whole = product.join(table.lazy(), on=list(p.dims), how='left', maintain_order='left')
                value = pl.col(VALUE).fill_null(p.missing).cast(table.schema[VALUE])
                table = whole.select(*p.dims, value).pipe(collected)
            elif not table.height:
                table = pl.DataFrame({VALUE: [p.missing]}, schema={VALUE: table.schema[VALUE]})
            parameters[name], rows[name] = table.lazy(), table.height
    lap('attach', 'fill', None)
    attached = replace(data, parameters=parameters, parameter_rows=rows, given=given)
    attached = replace(attached, settled=settle(_conditions(program), Scope(program, attached, {})))
    attached = replace(attached, program=specialized(program, attached))
    lap('attach', 'specialize', None)
    check_assumptions(program, attached)
    lap('attach', 'assumptions', None)
    return attached


def filled_parameters(compiled: program.Program) -> frozenset[str]:
    """The parameters read under a divisor or a power, where a missing 0 is a number: ``x / (1 + d)``, ``g ** d``."""
    named = tuple(e.expression for e in compiled.expressions.values())
    nodes = program.walk(*compiled.roots, *named)
    under = [
        n.divisor if isinstance(n, program.Divide) else n
        for n in nodes
        if isinstance(n, program.Divide | program.Power)
    ]
    return program.parameters_of(*under)


def check_assumptions(program: program.Program, attached: AttachedSources) -> None:
    """Refuse *attached* data that does not hold what *program* assumes of it.

    A condition is read as a ``where:`` is, so it agrees with the rows built.

    Raises:
        DataError: An assumption the data does not hold, naming the first
            coordinate it fails at in dimension order.
    """
    scope = Scope(program, attached, {})
    for name, assumption in program.assumptions.items():
        failing = ~assumption.holds
        if assumption.where is not None:
            failing = failing & assumption.where
        dims = scope.in_dimension_order(failing.dims)
        if rules_out(assumption.where, attached) or any(not attached.dimensions[d].size for d in dims):
            continue
        in_order = narrowed(scope, dims, failing).sort([position_column(d) for d in dims])
        offending = in_order.head(1).pipe(collected)
        if offending.height:
            row = offending.row(0, named=True)
            at = coordinate_text({d: row[d] for d in dims})
            raise DataError(f'{assumption_message(name, assumption)}' + (f'\n  Not so at {at}' if at else ''))


def specialized_on(compiled: program.Program) -> frozenset[str]:
    """The parameters [`specialized`][] rewrites *compiled* by, so an update of one builds again."""
    return frozenset(name for condition in _conditions(compiled) for name in condition.names_read)


def specialized(compiled: program.Program, attached: AttachedSources) -> program.Program:
    """*compiled* with each ``where`` and ``cases:`` region it builds rows from specialized to the atoms *attached* settled.

    A ``where`` settled true is dropped, so the entry takes the dense path;
    one settled false stays, for [`is_empty`][]. A region settled false
    leaves its ``cases:``, and one left alone holding true stands for it. An
    assumption keeps its ``where`` for its refusal to quote ([`rules_out`][]),
    and a named expression stays as written, since a read takes its
    dimensions from its terms.
    """
    settled = attached.settled
    if not settled:
        return compiled

    def where(entry: program.Variable | program.Constraint) -> program.Mask | None:
        if entry.where is None:
            return None
        kept = program.Mask(_substituted(entry.where.root, settled))
        return None if _holds(kept, value=True) else kept

    def rewritten(e: program.Expression | None) -> program.Expression | None:
        return None if e is None else _regions_specialized(e, settled)

    variables = {
        n: replace(v, where=where(v), lower=rewritten(v.lower), upper=rewritten(v.upper))
        for n, v in compiled.variables.items()
    }
    constraints = {
        n: replace(
            c, where=where(c), lhs=_regions_specialized(c.lhs, settled), rhs=_regions_specialized(c.rhs, settled)
        )
        for n, c in compiled.constraints.items()
    }
    o = compiled.objective
    objective = None if o is None else replace(o, expression=_regions_specialized(o.expression, settled))
    return replace(compiled, variables=variables, constraints=constraints, objective=objective)


def rules_out(where: program.Mask | None, attached: AttachedSources) -> bool:
    """Whether the data settled *where* false at every coordinate, so nothing it gates is read."""
    return where is not None and _holds(program.Mask(_substituted(where.root, attached.settled)), value=False)


def is_empty(entry: program.Variable | program.Constraint, attached: AttachedSources) -> bool:
    """Whether *entry* holds nothing: a dimension without a label, or a ``where`` ruled out."""
    return any(not attached.dimensions[d].size for d in entry.dims) or rules_out(entry.where, attached)


def _conditions(compiled: program.Program) -> list[program.Mask]:
    """Every ``where``, and every ``cases:`` region the rows and bounds read."""
    entries = [*compiled.variables.values(), *compiled.constraints.values(), *compiled.assumptions.values()]
    bounds = [b for v in compiled.variables.values() for b in (v.lower, v.upper) if b is not None]
    regions = [
        r.when
        for node in program.walk(*compiled.roots, *bounds)
        if isinstance(node, program.Cases)
        for r in node.regions
    ]
    return [*(e.where for e in entries if e.where is not None), *regions]


def _holds(mask: program.Mask, *, value: bool) -> bool:
    """Whether *mask* is the literal *value*; constructing a mask simplifies the literals in it."""
    return isinstance(mask.root, program.BooleanLiteral) and mask.root.value == value


def _substituted(node: program.Condition, settled: Mapping[program.Condition, bool]) -> program.Condition:
    """*node* rebuilt with each settled atom as a literal, a named condition read as its body."""
    if node in settled:
        return program.BooleanLiteral(settled[node])
    if isinstance(node, program.And):
        return program.And(_substituted(node.left, settled), _substituted(node.right, settled))
    if isinstance(node, program.Or):
        return program.Or(_substituted(node.left, settled), _substituted(node.right, settled))
    if isinstance(node, program.Not):
        return program.Not(_substituted(node.operand, settled))
    if isinstance(node, program.ConditionReference):
        return _substituted(node.body, settled)
    return node


def _regions_specialized(e: program.Expression, settled: Mapping[program.Condition, bool]) -> program.Expression:
    """*e* with each ``cases:`` region specialized, a named expression where it is read."""

    def f(child: program.Expression) -> program.Expression:
        return _regions_specialized(child, settled)

    if isinstance(e, program.Constant | program.ParameterReference | program.VariableReference | program.Dual):
        return e
    if isinstance(e, program.Add | program.Multiply):
        return replace(e, left=f(e.left), right=f(e.right))
    if isinstance(e, program.Divide):
        return replace(e, numerator=f(e.numerator), divisor=f(e.divisor))
    if isinstance(e, program.Power):
        return replace(e, base=f(e.base), exponent=f(e.exponent))
    if isinstance(e, program.Negate | program.Sum | program.Join | program.Translate | program.WindowSum):
        return replace(e, operand=f(e.operand))
    if isinstance(e, program.ExpressionReference):
        return replace(e, body=f(e.body))
    if isinstance(e, program.Cases):
        regions = tuple(
            program.Region(when, f(r.value))
            for r in e.regions
            if not _holds(when := program.Mask(_substituted(r.when.root, settled)), value=False)
        )
        if len(regions) == 1 and _holds(regions[0].when, value=True):
            return regions[0].value
        return replace(e, regions=regions)
    assert_never(e)
