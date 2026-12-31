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
from mathspec.program import MissingBy, assumption_message

from specsolve._attached import label_product
from specsolve._clock import untimed
from specsolve._collect import collected
from specsolve._engine.conditions import narrowed, settle
from specsolve._engine.scope import Scope, join_on
from specsolve._engine.tables import read
from specsolve._messages import coordinate_text, missing_row_message, refused_by_message
from specsolve._names import InternalColumn, PublicColumn
from specsolve.errors import DataError

if TYPE_CHECKING:
    from collections.abc import Mapping

    from specsolve._attached import AttachedSources
    from specsolve._clock import Lap


def attach(program: program.Program, data: AttachedSources, lap: Lap = untimed) -> AttachedSources:
    """*data* as *program* reads it: missing rows filled, the program specialized to the data, the assumptions checked.

    A missing value is written in, in label order, so a sum adds its terms in
    one order at every build ([`_whole`][]); a ``missing: 0`` parameter stays
    sparse unless a divisor or a power reads it ([`filled_parameters`][]). Each atom of a
    ``where`` is read once ([`settle`][specsolve._engine.conditions.settle])
    for the assumptions and the build both, and the result holds the program
    [`specialized`][] to it. The assumptions are checked against *program*
    as written. A parameter with a ``where:`` is limited to it first
    ([`_limited`][]), and *program* reads it as ``absent`` elsewhere from then
    on. *lap* ends a lap after ``fill``, ``specialize`` and ``assumptions``.

    Raises:
        DataError: An ``assumptions:`` entry the data does not hold, or a
            missing row that ``missing: {by: ...}`` reads as ``refused`` or
            that a parameter with a ``where:`` refuses.
    """
    parameters, rows, given = dict(data.parameters), dict(data.parameter_rows), dict(data.given)
    filled = filled_parameters(program)
    for name, p in program.parameters.items():
        if (
            p.where is not None
            or name in given
            or not _written_in(p, name in filled)
            or rows[name] >= data.product_size(p.dims)
        ):
            continue
        table = parameters[name].pipe(collected)
        given[name] = table.select(*p.dims).lazy()
        coordinates = label_product({d: data.dimensions[d] for d in p.dims}) if p.dims else pl.LazyFrame()
        whole = _whole(name, table, p, data, coordinates)
        parameters[name], rows[name] = whole.lazy(), whole.height
    attached = replace(data, parameters=parameters, parameter_rows=rows, given=given)
    program, attached = _limited(program, attached)
    lap('attach', 'fill', None)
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
        in_order = narrowed(scope, dims, failing).sort([InternalColumn.POSITION.of(d) for d in dims])
        offending = in_order.head(1).pipe(collected)
        if offending.height:
            row = offending.row(0, named=True)
            at = coordinate_text({d: row[d] for d in dims})
            raise DataError(f'{assumption_message(name, assumption)}' + (f'\n  Not so at {at}' if at else ''))


def specialized_on(compiled: program.Program) -> frozenset[str]:
    """The parameters [`specialized`][] rewrites *compiled* by, or a parameter's ``where:`` reads, so an update of one builds again."""
    limits = [p.where for p in compiled.parameters.values() if p.where is not None]
    return frozenset(name for condition in (*_conditions(compiled), *limits) for name in condition.names_read)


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
    if isinstance(e, program.Cases):
        regions = tuple(
            program.Region(when, _regions_specialized(r.value, settled))
            for r in e.regions
            if not _holds(when := program.Mask(_substituted(r.when.root, settled)), value=False)
        )
        if len(regions) == 1 and _holds(regions[0].when, value=True):
            return regions[0].value
        return replace(e, regions=regions)
    children = {
        f.name: _regions_specialized(value, settled)
        for f in fields(e)
        if isinstance(value := getattr(e, f.name), program.Expression)
    }
    return replace(e, **children) if children else e  # pyrefly: ignore[bad-argument-type] each field keeps its node type


def _limited(program: program.Program, attached: AttachedSources) -> tuple[program.Program, AttachedSources]:
    """*attached* with each parameter that has a ``where:`` over the coordinates it admits, and *program* with it ``absent`` elsewhere.

    A row outside the condition is dropped, and a missing one inside it reads
    as ``missing:`` says. Every value is written in, 0 included, since a row
    left out would read as absent. A condition reads no parameter that has
    one of its own, so all of them read the tables as *attached* holds them.
    One that ``given`` holds was limited by the build it is kept from.

    Raises:
        DataError: A row missing inside the condition that ``missing:`` refuses.
    """
    limited = {name: p for name, p in program.parameters.items() if p.where is not None}
    if not limited:
        return program, attached
    parameters, rows, given = dict(attached.parameters), dict(attached.parameter_rows), dict(attached.given)
    scope = Scope(program, attached, {})
    for name, p in limited.items():
        if name in given:
            continue
        table, admitted = _admitted_rows(scope, name, p)
        given[name] = table.select(*p.dims).lazy()
        if table.height < admitted and p.missing != 'absent':
            in_order = narrowed(scope, p.dims, p.where).sort([InternalColumn.POSITION.of(d) for d in p.dims])
            table = _whole(name, table, p, attached, in_order)
        parameters[name], rows[name] = table.lazy(), table.height
    entries = {name: replace(p, missing='absent', where=None) for name, p in limited.items()}
    return (
        replace(program, parameters={**program.parameters, **entries}),
        replace(attached, parameters=parameters, parameter_rows=rows, given=given),
    )


def _admitted_rows(scope: Scope, name: str, p: program.Parameter) -> tuple[pl.DataFrame, int]:
    """The rows of *p* that its ``where:`` admits, and how many coordinates it admits.

    The condition is read over its own dimensions alone, so a sparse table
    over a large product is not joined to that product.
    """
    assert p.where is not None, f"parameter '{name}' has no where:"
    on = tuple(d for d in p.dims if d in p.where.dims)
    admitted = narrowed(scope, on, p.where).pipe(collected)
    table = join_on(scope.attached.parameters[name], admitted.lazy(), on, 'semi', maintain_order='left')
    others = scope.attached.product_size(d for d in p.dims if d not in on)
    return table.select(*p.dims, PublicColumn.VALUE).pipe(collected), admitted.height * others


def _written_in(p: program.Parameter, read_as_a_number: bool) -> bool:
    """Whether attaching writes in a missing row of *p*: under a value, or ``missing: {by: ...}``.

    A ``0`` is written in only where *read_as_a_number*, as a divisor or a power
    reads it; elsewhere a sparse ``0`` reads as the same model.
    """
    if isinstance(p.missing, MissingBy):
        return True
    if isinstance(p.missing, str) or p.missing is None:
        return False
    return p.missing != 0 or read_as_a_number


def _whole(
    name: str, table: pl.DataFrame, p: program.Parameter, data: AttachedSources, coordinates: pl.LazyFrame
) -> pl.DataFrame:
    """*table* with a row at each of *coordinates* a value stands in for, in their order.

    A parameter over no dimension has one value and no coordinate to join, so
    *coordinates* is not read for it.

    Under ``missing: {by: ...}`` a coordinate reads the value its label is
    given ([`_by_label`][]), and one that reads ``absent`` keeps no row, so
    the parameter is absent there as under ``missing: absent``
    ([`Scope.absent`][specsolve._engine.scope.Scope.absent]).

    Raises:
        DataError: A coordinate that reads as ``refused``, naming it, and its
            label under ``missing: {by: ...}``.
    """
    dtype = table.schema[PublicColumn.VALUE]
    if not p.dims:
        if p.missing == 'refused':
            raise DataError(missing_row_message('parameter', name, 'its one coordinate', 1))
        return pl.DataFrame({PublicColumn.VALUE: [p.missing]}, schema={PublicColumn.VALUE: dtype})
    whole = coordinates.join(table.lazy(), on=list(p.dims), how='left', maintain_order='left').pipe(collected)
    if p.missing == 'refused':
        gaps = whole.filter(pl.col(PublicColumn.VALUE).is_null()).select(*p.dims)
        raise DataError(missing_row_message('parameter', name, coordinate_text(gaps.row(0, named=True)), gaps.height))
    if isinstance(p.missing, MissingBy):
        whole, fill = _by_label(name, whole, p, p.missing, data)
    else:
        fill = pl.lit(p.missing)
    return whole.select(*p.dims, pl.col(PublicColumn.VALUE).fill_null(fill).cast(dtype))


def _by_label(
    name: str, whole: pl.DataFrame, p: program.Parameter, m: MissingBy, data: AttachedSources
) -> tuple[pl.DataFrame, pl.Expr]:
    """*whole* less the missing rows that read ``absent``, and what each other missing row reads.

    A missing row reads what ``fill`` gives the label the mapping ``column``
    gives its coordinate, and ``otherwise`` at a label ``fill`` does not name
    or at a coordinate the dimension table gives no label.

    Raises:
        DataError: A missing row that reads ``refused``, naming the first and its label.
    """
    view = data.program.dimension_tables[m.by].view(p.dims)
    keys = [view.dim(role) for role in view.key]
    labels = read(data.tables, m.by, [*view.key, m.column]).select(
        *(pl.col(role).alias(dim) for role, dim in zip(view.key, keys, strict=True)),
        pl.col(m.column).cast(pl.String).alias(InternalColumn.LABEL),
    )
    whole = whole.join(labels.pipe(collected), on=keys, how='left', maintain_order='left')
    label, missing = pl.col(InternalColumn.LABEL), pl.col(PublicColumn.VALUE).is_null()

    def reads(reading: str) -> pl.Expr:
        named = label.is_in([of for of, r in m.fill.items() if r == reading]).fill_null(value=False)
        return named | ~label.is_in(list(m.fill)).fill_null(value=False) if m.otherwise == reading else named

    if (refused := whole.filter(missing & reads('refused'))).height:
        first = refused.row(0, named=True)
        count = refused.filter(label.eq_missing(first[InternalColumn.LABEL])).height
        at = coordinate_text({d: first[d] for d in p.dims})
        raise DataError(refused_by_message(name, m.by, m.column, at, first[InternalColumn.LABEL], count))
    values = {of: r for of, r in m.fill.items() if r not in {'absent', 'refused'}}
    otherwise = None if m.otherwise in {'absent', 'refused'} else m.otherwise
    dtype = whole.schema[PublicColumn.VALUE]
    fill = label.replace_strict(values, default=pl.lit(otherwise, dtype=dtype), return_dtype=dtype)
    return whole.filter(~(missing & reads('absent'))), fill
