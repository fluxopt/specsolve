"""A ``where:`` condition as a boolean array over the coordinates it keeps.

The other half of what an entry says: ``builder.py`` builds the thing,
this decides where it exists. A condition, an expression of dtype ``bool``, in, one
``xr.DataArray`` of booleans out, and :func:`as_linopy_mask` puts it in the
shape linopy's ``mask=`` takes. Both lanes read the same node kinds, and
``_engine/conditions.py`` answers each with a polars
expression where this one answers with an array.
"""

from __future__ import annotations

import operator
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any

import numpy as np
import xarray as xr
from mathspec import program

from specsolve._messages import position_out_of_range_message, short_groups_message
from specsolve.errors import DataError
from tests.linopy_lane import absence
from tests.linopy_lane.loader import table_array
from tests.linopy_lane.operators import _grouped, operator_at

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence

    import linopy
    import pandas as pd


#: Where-comparison operators, evaluated element-wise on a DataArray.
_CONDITION_OPS: dict[str, Callable[[Any, Any], Any]] = {
    '==': operator.eq,
    '!=': operator.ne,
    '<': operator.lt,
    '>': operator.gt,
    '<=': operator.le,
    '>=': operator.ge,
}


@dataclass(frozen=True)
class EvaluationContext:
    """Everything evaluating a program node needs beyond the node: the data, the axes, the model, the tables, the program.

    ``tables`` carries each dimension's table, which a condition on a table and
    a grouped operator read instead of the parameter dataset
    (:func:`~tests.linopy_lane.loader.table_array`).
    """

    dataset: xr.Dataset
    master_coords: Mapping[str, pd.Index]
    model: linopy.Model
    tables: Mapping[str, pd.DataFrame]
    program: program.Program
    #: Whether *model* is solved and the program is read at its solution — a
    #: variable is then its ``.solution`` and ``dual(c)`` the constraint's
    #: ``.dual`` — rather than built into it.
    solved: bool = False
    #: How a ``missing: 0`` parameter reads where the data has no row. A
    #: coefficient is zero there, which is what the row multiplies by; the side
    #: of a where comparison is absent there, which is the false the language
    #: states for a comparison over a value that is not supplied.
    absent_parameter: Callable[[Any], Any] = absence.coefficient
    #: Where the data gave a row, for each numeric parameter a declared value
    #: fills elsewhere (:func:`~tests.linopy_lane.loader.given_rows`).
    given: Mapping[str, xr.DataArray] = field(default_factory=dict)

    def absent(self, parameter: str) -> bool:
        """Whether a missing row of *parameter* may read ``absent``, so it stays NaN in every position."""
        missing = self.program.parameters[parameter].missing
        return missing == 'absent' or (isinstance(missing, program.MissingBy) and 'absent' in missing.readings)


def evaluate_where(mask: program.Mask | None, ctx: EvaluationContext) -> xr.DataArray:
    """Evaluate a compiled condition against a parameter dataset.

    Always a boolean DataArray. The case with no condition comes back 0-dimensional, so
    callers combine with ``&``/``|`` without case analysis.
    """
    if mask is None:
        return xr.DataArray(True)

    return _eval_node(mask.root, ctx)


def _eval_node(node: program.Expression, ctx: EvaluationContext) -> xr.DataArray:
    """One condition node as a boolean DataArray.

    Two absences read as exclusion rather than as an answer: a variable's
    coordinate outside its ``where:`` is absent (:func:`absence.present`), and a
    comparison over NaN comes back false.

    **A null mapping value is excluded explicitly rather than by ``fillna``.**
    A partial map arrives as an object array holding ``None``, and numpy
    answers ``None != 'north'`` with *True* rather than with null — so a ``!=``
    would keep exactly the labels that map nowhere.
    """
    dataset, master_coords = ctx.dataset, ctx.master_coords

    def evaluate(child: program.Expression) -> xr.DataArray:
        return _eval_node(child, ctx)

    def table_key(column: program.Column, dims: tuple[str, ...]) -> tuple[str, ...]:
        return ctx.program.dimension_table(column.table, dims).key

    match node:
        case program.Constant(value=value):
            return xr.DataArray(value)
        case program.ParameterReference(name=name) | program.Defined(operand=program.ParameterReference(name=name)):
            defined = _defined(dataset[name], ctx.program.parameters[name].dtype)
            return defined & ctx.given[name] if name in ctx.given else defined
        case program.Defined(operand=program.VariableReference(name=name)):
            return absence.present(ctx.model, name)
        case program.Defined(operand=program.Label(column=program.Column() as column) as label):
            if label.tests_tuples:
                return read_column(ctx, column.table, table_key(column, label.dims), '') > 0
            return read_column(ctx, column.table, table_key(column, label.dims), column.name).notnull()
        case program.Comparison(left=program.ParameterReference(name=name), op=op, right=program.Constant(value=value)):
            arr = dataset[name]
            result = _CONDITION_OPS[op](arr, _as_the_axis_spells_it(arr, value)) & arr.notnull()
            return result.fillna(False).astype(bool)
        case program.Comparison(
            left=program.Label(column=None, dimension=name), op=op, right=program.Constant(value=value)
        ):
            arr = xr.DataArray(master_coords[name], coords={name: master_coords[name]}, dims=[name])
            result = _CONDITION_OPS[op](arr, _as_the_axis_spells_it(arr, value)) & arr.notnull()
            return result.fillna(False).astype(bool)
        case program.Comparison(
            left=program.Label(column=program.Column() as column) as label, op=op, right=program.Constant(value=value)
        ):
            arr = read_column(ctx, column.table, table_key(column, label.dims), column.name)
            return (_CONDITION_OPS[op](arr, value) & arr.notnull()).fillna(value=False).astype(bool)
        case program.Comparison(
            left=program.Label(column=program.Column() as column) as label,
            op=op,
            right=program.Label(column=program.Column() as other_column) as other,
        ):
            left = read_column(ctx, column.table, table_key(column, label.dims), column.name)
            right = read_column(ctx, other_column.table, table_key(other_column, other.dims), other_column.name)
            defined = left.notnull() & right.notnull()
            return (_CONDITION_OPS[op](left, right) & defined).fillna(value=False).astype(bool)
        case program.Comparison(
            left=program.Count(operand=operand, over=over), op=op, right=program.Constant(value=value)
        ):
            admitted = evaluate(operand)
            for dimension in over:
                admitted = _along(admitted, dimension, master_coords)
            return _CONDITION_OPS[op](admitted.sum(list(over)), value).astype(bool)
        case program.Comparison(
            left=program.Position() as position, op=op, right=program.Constant(value=int() | float() as value)
        ):
            return _position(position, op, int(value), ctx)
        case program.Comparison(left=left_side, op=op, right=right_side):
            left, right = (_value(side, ctx) for side in (left_side, right_side))
            defined = left.notnull() & right.notnull()
            return (_CONDITION_OPS[op](left, right) & defined).fillna(value=False).astype(bool)
        case program.Translate(operand=operand, along=along, offset=int() as offset):
            moved = _along(evaluate(operand), along, master_coords)
            return moved.shift({along: offset}, fill_value=False)
        case program.Join(operand=operand, columns=columns):
            return _joined(operand, columns, ctx)
        case program.ExpressionReference(body=body):
            return evaluate(body)
        case program.Not(operand=operand):
            return ~evaluate(operand)
        case program.And(left=left_side, right=right_side):
            return evaluate(left_side) & evaluate(right_side)
        case program.Or(left=left_side, right=right_side):
            return evaluate(left_side) | evaluate(right_side)
    msg = f'{node!r} is no condition'
    raise AssertionError(msg)


def _position(node: program.Position, op: str, position: int, ctx: EvaluationContext) -> xr.DataArray:
    """``position(d) <op> position``, counted inside each group of its partition, or along the whole dimension."""
    labels = ctx.master_coords[node.dimension]
    if node.partition is not None:
        by = node.partition.name
        (column,) = node.partition.grouped
        groups = read_column(ctx, by, node.partition.table.key, column)
        arr = _group_offsets(node.dimension, op, position, by, groups, np.asarray(labels))
        return (_CONDITION_OPS[op](arr, 0) & arr.notnull()).fillna(value=False).astype(bool)
    at = position + len(labels) if position < 0 else position
    if not 0 <= at < len(labels):
        raise DataError(position_out_of_range_message(node.dimension, op, position, at, len(labels)))
    arr = xr.DataArray(np.arange(len(labels)), coords={node.dimension: labels}, dims=[node.dimension])
    return _CONDITION_OPS[op](arr, at).astype(bool)


def _value(side: program.Expression, ctx: EvaluationContext) -> xr.DataArray:
    """One side of a comparison of expressions, as an array of its values.

    The builder's own walk answers, so a translation or a grouping under a
    ``where`` means what it means anywhere else. A parameter reads as absent
    rather than as the zero a coefficient takes, which is the false the
    language states for a comparison over a value that is not supplied.

    A side of numbers alone comes back as one, and is wrapped so both sides
    answer the same questions: ``0.5 <= p_max`` is a comparison of
    expressions like any other.
    """
    # in-function: the builder imports this module
    from tests.linopy_lane.builder import _eval

    value = _eval(side, replace(ctx, absent_parameter=lambda arr: arr))
    return value if isinstance(value, xr.DataArray) else xr.DataArray(value)


def _joined(operand: program.Expression, columns: program.JoinColumns, ctx: EvaluationContext) -> xr.DataArray:
    """Where *operand* holds at the coordinate the table's row reads, for each row of the table.

    The expression ``at`` answers, so the condition is read through the table
    as an array is. A coordinate the table has no row for reads the
    absence ``at`` leaves there, which is false in a condition.
    """
    # in-function: the builder imports this module
    from tests.linopy_lane.builder import _walked_arrays

    held = _eval_node(operand, ctx)
    for dimension in columns.dropped_dims:
        held = _along(held, dimension, ctx.master_coords)
    read = operator_at(held, _walked_arrays(columns, columns.dropped, ctx), into=columns.dropped_dims)
    return read.fillna(value=False).astype(bool)


def _along(arr: xr.DataArray, dimension: str, master_coords: Mapping[str, pd.Index]) -> xr.DataArray:
    """*arr* carrying *dimension*, broadcast over its labels where it does not.

    A condition reading none of the dimension's own data answers the same at
    every coordinate of it, and counting or shifting along an axis the array
    has never seen would otherwise drop the reduction the node *is*.
    """
    return arr if dimension in arr.dims else arr.expand_dims({dimension: master_coords[dimension]})


def _defined(arr: xr.DataArray, dtype: str) -> xr.DataArray:
    """What a bare parameter name in a ``where`` asks: the entry picks the reading.

    A ``bool`` is its own answer — a coordinate the data has no row for is false,
    the array having widened to float to hold the NaN — a ``str`` is defined
    wherever the data has a row, and a number has to be finite as well.
    """
    if dtype == 'bool':
        return arr.fillna(False).astype(bool)
    if dtype == 'str':
        return arr.notnull()
    return arr.notnull() & np.isfinite(arr)


def _group_offsets(
    name: str, op: str, position: int, by: str, groups: xr.DataArray, labels: np.ndarray
) -> xr.DataArray:
    """Each coordinate's distance from the boundary of *its own* group.

    Zero marks the coordinate the position names, so every comparator reads the
    same as it does ungrouped. ``nan`` where the table sends a coordinate
    nowhere: in no group, so no group's boundary.

    Raises:
        DataError: If any group is shorter than the position names, which would
            leave that group's rows unseeded and the model quietly unanchored.
    """
    partition = _grouped(name, labels, groups)
    needed = position + 1 if position >= 0 else -position
    short = sorted(str(g) for g, n in zip(partition.names, partition.counts, strict=True) if n < needed)
    if short:
        raise DataError(short_groups_message(name, by, op, position, short))
    target = position if position >= 0 else partition.size + position
    return partition.within.where(partition.grouped) - target


def read_column(ctx: EvaluationContext, name: str, key: Sequence[str], column: str) -> xr.DataArray:
    """Column *column* of table *name* over the dimensions *key* names; ``''`` for where the table has a row."""
    return table_array(ctx.tables, ctx.master_coords, name, key, column)


def as_linopy_mask(mask: xr.DataArray) -> xr.DataArray | None:
    """Convert an evaluated ``where:`` condition to linopy's ``mask=`` argument.

    linopy expects ``None`` for "no mask"; a 0-d True mask means exactly
    that. Everything else (including 0-d False) passes through.
    """
    if mask.ndim == 0 and bool(mask):
        return None
    return mask


def _as_the_axis_spells_it(arr: Any, value: Any) -> Any:
    """A where literal in the spelling the axis it is compared against uses.

    A quoted ISO date resolves to a ``datetime.date`` (the where rules), and a
    temporal axis arrives as ``datetime64`` — numpy compares the two by
    raising, so the axis decides, a literal carrying no dtype of its own.
    """
    if getattr(arr, 'dtype', None) is not None and arr.dtype.kind == 'M':
        return np.datetime64(value)
    return value
