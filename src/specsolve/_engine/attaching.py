"""What a model makes of its data before an entry is built: missing rows filled, the program specialized, assumptions checked.

[`encoded`][specsolve._encoding.encoded] has put every table in its
dimensions' types and shaped it to what the spec declares; [`attach`][] is what
needs the program's expressions and conditions. Its result is the one way data
reaches a build or a read.
"""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

import polars as pl
from mathspec import program as program_module
from mathspec.program import MissingBy

from specsolve._attached import label_product
from specsolve._clock import untimed
from specsolve._collect import collected
from specsolve._engine.assumptions import check_assumptions
from specsolve._engine.coverage import divisors_of
from specsolve._engine.scope import reads_as_zero
from specsolve._engine.specialize import settle, specialized
from specsolve._messages import negative_window_message
from specsolve._names import PublicColumn
from specsolve.errors import DataError

if TYPE_CHECKING:
    from collections.abc import Mapping

    from mathspec import program

    from specsolve._attached import AttachedSources, Dimension
    from specsolve._clock import Lap


def attach(program: program.Program, data: AttachedSources, lap: Lap = untimed) -> AttachedSources:
    """*data* as *program* reads it: missing rows filled, the program specialized to the data, the assumptions checked.

    A parameter that declares a value for a missing row has it written in
    where a divisor or a power reads it; one [`encoded`][specsolve._encoding.encoded]
    kept from an earlier attach is whole already, and keeps the coordinates
    the data gave it. Every atom of a ``where`` is then read once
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
    parameters = dict(data.parameters)
    rows = dict(data.parameter_rows)
    given = dict(data.given)
    filled = filled_parameters(program)
    for name, p in program.parameters.items():
        if (
            isinstance(p.missing, (str, MissingBy))
            or p.missing is None
            or (reads_as_zero(p.missing) and name not in filled)
        ):
            continue
        if rows[name] < data.product_size(p.dims):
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


def filled_parameters(compiled: program.Program) -> frozenset[str]:
    """The parameters read under a divisor or a power anywhere in *compiled*.

    A ``missing: 0`` row of one is filled rather than left sparse: a sparse
    zero is no contribution to a term, but under a divisor it is the number
    divided by, as in ``x / (1 + d)``, and under a power it is a base or an
    exponent, as in ``g ** d``, which reads 1 there. A bound fills its own
    read instead.
    """
    named = tuple(e.expression for e in compiled.expressions.values())
    powers = (node for node in program_module.walk(*compiled.roots, *named) if isinstance(node, program_module.Power))
    return program_module.parameters_of(*divisors_of(*compiled.roots, *named), *powers)


def refuse_a_negative_window(attached: AttachedSources, name: str) -> None:
    """Refuse parameter *name*, the window of a ``sum_back``, where a row holds a negative width.

    Raises:
        DataError: Naming *name* and each negative width it holds.
    """
    negative = (
        attached.parameters[name]
        .filter(pl.col(PublicColumn.VALUE) < 0)
        .select(pl.col(PublicColumn.VALUE).unique().sort())
        .pipe(collected)
    )
    if negative.height:
        raise DataError(negative_window_message(name, negative[PublicColumn.VALUE].to_list()))


def _filled(
    table: pl.DataFrame, dims: tuple[str, ...], value: bool | float, dimensions: Mapping[str, Dimension]
) -> pl.DataFrame:
    """*table* with a row at every coordinate of *dims*, *value* where the data has none.

    The rows come back in label order, so a sum over them adds its terms in
    the same order at every build.
    """
    if not dims:
        return (
            table
            if table.height
            else pl.DataFrame(
                {PublicColumn.VALUE: [value]}, schema={PublicColumn.VALUE: table.schema[PublicColumn.VALUE]}
            )
        )
    product = label_product({d: dimensions[d] for d in dims})
    filled = product.join(table.lazy(), on=list(dims), how='left', maintain_order='left').with_columns(
        pl.col(PublicColumn.VALUE).fill_null(value)
    )
    return filled.select(*dims, pl.col(PublicColumn.VALUE).cast(table.schema[PublicColumn.VALUE])).pipe(collected)
