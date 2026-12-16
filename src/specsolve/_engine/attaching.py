"""What a model makes of its data before an entry is built: missing rows filled, the program specialized, assumptions checked.

[`attach`][]'s result is the one way data reaches a build or a read, so every
decision the data makes about the program lives here rather than in each
place that takes a shortcut.
"""

from __future__ import annotations

from dataclasses import fields, replace
from typing import TYPE_CHECKING

import polars as pl
from mathspec import program
from mathspec.program import And, MissingBy, Not, assumption_message, fold

from specsolve._attached import label_product
from specsolve._clock import untimed
from specsolve._collect import collected
from specsolve._engine.conditions import narrowed, settle
from specsolve._engine.scope import Scope
from specsolve._engine.tables import read
from specsolve._messages import coordinate_text, refused_by_message
from specsolve._names import InternalColumn, PublicColumn
from specsolve.errors import DataError

if TYPE_CHECKING:
    from collections.abc import Mapping

    from specsolve._attached import AttachedSources
    from specsolve._clock import Lap


def attach(program: program.Program, data: AttachedSources, lap: Lap = untimed) -> AttachedSources:
    """*data* as *program* reads it: missing rows filled, the program specialized to the data, the assumptions checked.

    A parameter that reads a missing row by a mapping has each such row
    written in at the value its label reads ([`_filled_by`][]). A missing value
    is written in, in label order, so a sum adds its terms in
    one order at every build; a ``missing: 0`` parameter stays sparse unless
    a divisor or a power reads it ([`filled_parameters`][]). Each atom of a
    ``where`` is read once ([`settle`][specsolve._engine.conditions.settle])
    for the assumptions and the build both, and the result holds the program
    [`specialized`][] to it. The assumptions are checked against *program*
    as written. *lap* ends a lap after ``fill``, ``specialize`` and
    ``assumptions``.

    Raises:
        DataError: An ``assumptions:`` entry the data does not hold, or a
            missing row that a ``missing: {by: ...}`` reads as ``refused``.
    """
    parameters, rows, given = dict(data.parameters), dict(data.parameter_rows), dict(data.given)
    for name, p in program.parameters.items():
        if isinstance(p.missing, MissingBy) and name not in given and rows[name] < data.product_size(p.dims):
            table = parameters[name].pipe(collected)
            given[name] = table.select(*p.dims).lazy()
            whole = _filled_by(name, table, p, p.missing, data)
            parameters[name], rows[name] = whole.lazy(), whole.height
    filled = filled_parameters(program)
    for name, p in program.parameters.items():
        if isinstance(p.missing, (str, MissingBy)) or p.missing is None or (p.missing == 0 and name not in filled):
            continue
        if rows[name] < data.product_size(p.dims):
            table = parameters[name].pipe(collected)
            given[name] = table.select(*p.dims).lazy()
            if p.dims:
                product = label_product({d: data.dimensions[d] for d in p.dims})
                whole = product.join(table.lazy(), on=list(p.dims), how='left', maintain_order='left')
                value = pl.col(PublicColumn.VALUE).fill_null(p.missing).cast(table.schema[PublicColumn.VALUE])
                table = whole.select(*p.dims, value).pipe(collected)
            elif not table.height:
                table = pl.DataFrame(
                    {PublicColumn.VALUE: [p.missing]}, schema={PublicColumn.VALUE: table.schema[PublicColumn.VALUE]}
                )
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
        fails = Not(assumption.holds.root)
        failing = fold(fails if assumption.where is None else And(fails, assumption.where.root))
        dims = scope.in_dimension_order(failing.dims)
        if rules_out(assumption.where, attached) or any(not attached.dimensions[d].size for d in dims):
            continue
        in_order = narrowed(scope, dims, failing).sort([InternalColumn.POSITION.of(d) for d in dims])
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
        kept = program.fold(_substituted(entry.where.root, settled))
        return None if _holds(kept, value=True) else program.Mask(kept)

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
    return where is not None and _holds(program.fold(_substituted(where.root, attached.settled)), value=False)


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


def _holds(condition: program.Expression, *, value: bool) -> bool:
    """Whether *condition*, folded, is the literal *value*."""
    return isinstance(condition, program.Constant) and condition.value is value


def _substituted(node: program.Expression, settled: Mapping[program.Expression, bool]) -> program.Expression:
    """*node* rebuilt with each settled atom as a literal, a named condition read as its body."""
    if node in settled:
        return program.Constant(settled[node])
    if isinstance(node, program.And):
        return program.And(_substituted(node.left, settled), _substituted(node.right, settled))
    if isinstance(node, program.Or):
        return program.Or(_substituted(node.left, settled), _substituted(node.right, settled))
    if isinstance(node, program.Not):
        return program.Not(_substituted(node.operand, settled))
    if isinstance(node, program.ExpressionReference):
        return _substituted(node.body, settled)
    return node


def _regions_specialized(e: program.Expression, settled: Mapping[program.Expression, bool]) -> program.Expression:
    """*e* with each ``cases:`` region specialized, a named expression where it is read."""
    if isinstance(e, program.Cases):
        regions = tuple(
            program.Region(program.Mask(when), _regions_specialized(r.value, settled))
            for r in e.regions
            if not _holds(when := program.fold(_substituted(r.when.root, settled)), value=False)
        )
        if len(regions) == 1 and _holds(regions[0].when.root, value=True):
            return regions[0].value
        return replace(e, regions=regions)
    children = {
        f.name: _regions_specialized(value, settled)
        for f in fields(e)
        if isinstance(value := getattr(e, f.name), program.Expression)
    }
    return replace(e, **children) if children else e  # pyrefly: ignore[bad-argument-type] each field keeps its node type


def _filled_by(
    name: str, table: pl.DataFrame, p: program.Parameter, m: MissingBy, data: AttachedSources
) -> pl.DataFrame:
    """*table* with each coordinate it has no row at read by the label the mapping ``column`` gives it.

    A label that reads a number, ``true`` or ``false`` gets a row of that
    value. One that reads ``absent`` gets none, so the parameter is absent
    there as under ``missing: absent``
    ([`Scope.absent`][specsolve._engine.scope.Scope.absent]). A coordinate
    the dimension table gives no label reads ``otherwise``.
    The rows it writes follow the data's, a label at a time, in the order the
    product of the parameter's dimensions first reaches each.

    Raises:
        DataError: A coordinate that reads ``refused``, naming it and its label.
    """
    view = data.program.dimension_tables[m.by].view(p.dims)
    keys = [view.dim(role) for role in view.key]
    labels = read(data.tables, m.by, [*view.key, m.column]).select(
        *(pl.col(role).alias(dim) for role, dim in zip(view.key, keys, strict=True)),
        pl.col(m.column).cast(pl.String).alias(InternalColumn.LABEL),
    )
    gaps = (
        label_product({d: data.dimensions[d] for d in p.dims})
        .join(table.lazy().select(*p.dims), on=list(p.dims), how='anti', maintain_order='left')
        .join(labels, on=keys, how='left', maintain_order='left')
        .pipe(collected)
    )
    label = pl.col(InternalColumn.LABEL)
    parts = [table]
    for at in gaps.partition_by(InternalColumn.LABEL, maintain_order=True):
        label_of = at.get_column(InternalColumn.LABEL)[0]
        reading = m.fill.get(label_of, m.otherwise)
        if reading == 'refused':
            refused = gaps.filter(label.is_null() if label_of is None else label == label_of)
            first = coordinate_text(refused.select(*p.dims).row(0, named=True))
            raise DataError(refused_by_message(name, m.by, m.column, first, label_of, refused.height))
        if reading != 'absent':
            value = pl.lit(reading, dtype=table.schema[PublicColumn.VALUE]).alias(PublicColumn.VALUE)
            parts.append(at.select(*p.dims, value))
    return pl.concat(parts)
