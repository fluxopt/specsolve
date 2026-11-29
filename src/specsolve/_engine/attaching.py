"""What a model makes of its data before an entry is built: missing rows filled, the program specialized, assumptions held.

[`encoded`][specsolve._encoding.encoded] has put every table in its
dimensions' types and held it to what the spec declares; [`attach`][] is what
needs the program's expressions and conditions. Its result is the one way data
reaches a build or a read.
"""

from __future__ import annotations

import math
from dataclasses import fields, is_dataclass, replace
from typing import TYPE_CHECKING

import polars as pl
from mathspec import program as program_module

from specsolve._attached import label_product
from specsolve._clock import untimed
from specsolve._collect import collected
from specsolve._engine.assumptions import check_assumptions
from specsolve._engine.conditions import narrowed
from specsolve._engine.coverage import divisors_of
from specsolve._engine.scope import Scope, reads_as_zero
from specsolve._engine.specialize import settle, specialized
from specsolve._messages import coordinate_text, missing_row_message, negative_window_message
from specsolve._names import VALUE
from specsolve.errors import DataError, SpecsolveError

if TYPE_CHECKING:
    from collections.abc import Mapping

    from mathspec import program

    from specsolve._attached import AttachedSources, Dimension
    from specsolve._clock import Lap


def attach(program: program.Program, data: AttachedSources, lap: Lap = untimed) -> AttachedSources:
    """*data* as *program* reads it: missing rows filled, the program specialized to the data, the assumptions held.

    A parameter with a ``where:`` keeps its rows where the condition holds
    and reads as absent elsewhere ([`_within_where`][]). A parameter that
    declares a value for a missing row has it written in where a divisor
    reads it. Every atom of a ``where`` is then read once
    ([`settle`][]), for the assumptions and the build both, and the program is
    rewritten with what that settled ([`specialized`][]): the result holds
    that program, which is the one a build reads. The assumptions are checked
    last, against *program* as it is written.

    Args:
        program: The compiled spec.
        data: Its sources, as [`encoded`][specsolve._encoding.encoded] returns them.
        lap: Ends a lap of ``attach`` after each step: ``fill``,
            ``specialize`` and ``assumptions``.

    Raises:
        DataError: An ``assumptions:`` entry the data does not hold.
    """
    program, data = _within_where(program, data)
    parameters = dict(data.parameters)
    rows = dict(data.parameter_rows)
    given: dict[str, pl.LazyFrame] = {}
    filled = filled_parameters(program)
    for name, p in program.parameters.items():
        if isinstance(p.missing, str) or p.missing is None or (reads_as_zero(p.missing) and name not in filled):
            continue
        if rows[name] < math.prod(data.dimensions[d].size for d in p.dims):
            table = parameters[name].pipe(collected)
            given[name] = table.select(*p.dims).lazy()
            whole = _filled(table, p.dims, p.missing, data.dimensions)
            parameters[name], rows[name] = whole.lazy(), whole.height
    lap('attach', 'fill', None)
    attached = replace(data, parameters=parameters, parameter_rows=rows, given=given)
    attached = replace(attached, settled=settle(program, attached))
    attached = replace(attached, program=specialized(program, attached))
    lap('attach', 'specialize', None)
    check_assumptions(program, attached)
    lap('attach', 'assumptions', None)
    return attached


def _within_where(declared: program.Program, data: AttachedSources) -> tuple[program.Program, AttachedSources]:
    """*declared* and *data* with each parameter's ``where:`` written into its rows.

    Where the condition is false the parameter is absent, and its rows there
    are dropped; ``missing:`` applies where it holds: a missing row there is
    refused, filled with the value, or left absent. The program returned
    declares each such parameter ``missing: absent`` with no ``where:``, so
    nothing after this step reads a parameter's condition. A condition that
    reads another conditioned parameter reads it once that one is written.

    Raises:
        DataError: A ``missing: refused`` parameter short of a row where its
            condition holds.
        SpecsolveError: Parameters whose conditions read each other.
    """
    pending = {name: p.where for name, p in declared.parameters.items() if p.where is not None}
    if not pending:
        return declared, data
    parameters, rows = dict(data.parameters), dict(data.parameter_rows)
    entries = dict(declared.parameters)
    while pending:
        ready = [name for name, where in pending.items() if not _parameters_in(where) & pending.keys()]
        if not ready:
            raise SpecsolveError(
                f'the conditions of the parameters {sorted(pending)} read each other, so none can be read first.'
            )
        for name in ready:
            del pending[name]
            entry = declared.parameters[name]
            scope = Scope(
                replace(declared, parameters=entries), replace(data, parameters=parameters, parameter_rows=rows), {}
            )
            held = narrowed(scope, entry.dims, entry.where).select(*entry.dims).pipe(collected) if entry.dims else None
            table = _held_where(name, entry, parameters[name].pipe(collected), held)
            parameters[name], rows[name] = table.lazy(), table.height
            entries[name] = replace(entry, where=None, missing='absent')
    return replace(declared, parameters=entries), replace(data, parameters=parameters, parameter_rows=rows)


def _held_where(name: str, entry: program.Parameter, table: pl.DataFrame, held: pl.DataFrame | None) -> pl.DataFrame:
    """*table* cut to the coordinates *held* where its condition holds, with ``missing:`` applied there.

    *held* is ``None`` for a parameter over no dimension, whose condition is
    then read off its one row and the parameters the condition reads.
    """
    dims = list(entry.dims)
    if held is None:
        return table
    kept = table.join(held, on=dims, how='semi')
    if entry.missing == 'absent':
        return kept
    lacking = held.join(kept, on=dims, how='anti')
    if not lacking.height:
        return kept
    if entry.missing == 'refused':
        raise DataError(
            missing_row_message('parameter', name, coordinate_text(lacking.row(0, named=True)), lacking.height - 1)
        )
    filled = held.join(kept, on=dims, how='left').with_columns(pl.col(VALUE).fill_null(entry.missing))
    return filled.select(*dims, pl.col(VALUE).cast(table.schema[VALUE]))


def _parameters_in(mask: program.Mask) -> set[str]:
    """The parameters a condition reads, wherever they stand in it."""
    found, stack = set(), [mask]
    while stack:
        node = stack.pop()
        if isinstance(node, program_module.ParameterDefined | program_module.ParameterComparison):
            found.add(node.name)
        if is_dataclass(node) and not isinstance(node, type):
            stack.extend(getattr(node, f.name) for f in fields(node))
        elif isinstance(node, (tuple, list)):
            stack.extend(node)
    return found


def filled_parameters(declared: program.Program) -> frozenset[str]:
    """The parameters read under a divisor anywhere in *declared*.

    A ``missing: 0`` row of one is filled rather than left sparse: a sparse
    zero is no contribution to a term, but under a divisor it is the number
    divided by, as in ``x / (1 + d)``. A bound fills its own read instead.
    """
    named = (e.expression for e in declared.expressions.values())
    return program_module.parameters_of(*divisors_of(*declared.roots, *named))


def refuse_a_negative_window(data: AttachedSources, name: str) -> None:
    """Refuse parameter *name*, the window of a ``sum_back``, where a row holds a negative width.

    Raises:
        DataError: Naming *name* and each negative width it holds.
    """
    negative = data.parameters[name].filter(pl.col(VALUE) < 0).select(pl.col(VALUE).unique().sort()).pipe(collected)
    if negative.height:
        raise DataError(negative_window_message(name, negative[VALUE].to_list()))


def _filled(
    table: pl.DataFrame, dims: tuple[str, ...], value: bool | float, dimensions: Mapping[str, Dimension]
) -> pl.DataFrame:
    """*table* with a row at every coordinate of *dims*, *value* where the data has none.

    The rows come back in label order, so a sum over them adds its terms in
    the same order at every build.
    """
    if not dims:
        return table if table.height else pl.DataFrame({VALUE: [value]}, schema={VALUE: table.schema[VALUE]})
    product = label_product({d: dimensions[d] for d in dims})
    filled = product.join(table.lazy(), on=list(dims), how='left', maintain_order='left').with_columns(
        pl.col(VALUE).fill_null(value)
    )
    return filled.select(*dims, pl.col(VALUE).cast(table.schema[VALUE])).pipe(collected)
