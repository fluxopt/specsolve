"""A ``where:`` condition as a boolean array over the coordinates it keeps.

The other half of what an entry says: ``builder.py`` builds the thing,
this decides where it exists. A :class:`~mathspec.program.Condition` in, one
``xr.DataArray`` of booleans out, and :func:`as_linopy_mask` puts it in the
shape linopy's ``mask=`` takes. Both lanes read the same node kinds, and
``_engine/conditions.py`` answers each with a polars
expression where this one answers with an array.
"""

from __future__ import annotations

import operator
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any, assert_never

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


def _eval_node(node: program.Condition, ctx: EvaluationContext) -> xr.DataArray:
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

    def evaluate(child: program.Condition) -> xr.DataArray:
        return _eval_node(child, ctx)

    if isinstance(node, program.BooleanLiteral):
        return xr.DataArray(node.value)

    if isinstance(node, program.ParameterDefined):
        defined = _defined(dataset[node.name], ctx.program.parameters[node.name].dtype)
        return defined & ctx.given[node.name] if node.name in ctx.given else defined

    if isinstance(node, program.VariableDefined):
        return absence.present(ctx.model, node.name)

    if isinstance(node, (program.ParameterComparison, program.DimensionComparison)):
        if isinstance(node, program.ParameterComparison):
            arr = dataset[node.name]
        else:
            arr = xr.DataArray(
                master_coords[node.name],
                coords={node.name: master_coords[node.name]},
                dims=[node.name],
            )

        result = _CONDITION_OPS[node.op](arr, _as_the_axis_spells_it(arr, node.value)) & arr.notnull()
        return result.fillna(False).astype(bool)

    if isinstance(node, program.ExpressionComparison):
        left, right = (_value(side, ctx) for side in (node.left, node.right))
        defined = left.notnull() & right.notnull()
        return (_CONDITION_OPS[node.op](left, right) & defined).fillna(value=False).astype(bool)

    if isinstance(node, program.CountComparison):
        admitted = evaluate(node.condition.root)
        for dimension in node.over:
            admitted = _along(admitted, dimension, master_coords)
        return _CONDITION_OPS[node.op](admitted.sum(list(node.over)), node.value).astype(bool)

    if isinstance(node, program.TranslatedCondition):
        operand = _along(evaluate(node.operand.root), node.along, master_coords)
        return operand.shift({node.along: node.offset}, fill_value=False)

    if isinstance(node, program.JoinedCondition):
        return _joined(node, ctx)

    if isinstance(node, program.DimensionPosition):
        labels = master_coords[node.name]
        if node.partition is not None:
            by = node.partition.name
            (column,) = node.partition.grouped
            arr = _group_offsets(node, by, read_column(ctx, by, node.partition.table.key, column), np.asarray(labels))
            return (_CONDITION_OPS[node.op](arr, 0) & arr.notnull()).fillna(value=False).astype(bool)
        at = node.position + len(labels) if node.position < 0 else node.position
        if not 0 <= at < len(labels):
            raise DataError(position_out_of_range_message(node.name, node.op, node.position, at, len(labels)))
        arr = xr.DataArray(np.arange(len(labels)), coords={node.name: labels}, dims=[node.name])
        return _CONDITION_OPS[node.op](arr, at).astype(bool)

    if isinstance(node, program.DimensionTableComparison):
        arr = read_column(ctx, node.name, ctx.program.dimension_table(node.name, node.dims).key, node.column)
        return (_CONDITION_OPS[node.op](arr, node.value) & arr.notnull()).fillna(value=False).astype(bool)

    if isinstance(node, program.DimensionTablePairComparison):
        left = read_column(ctx, node.name, ctx.program.dimension_table(node.name, node.dims).key, node.column)
        right = read_column(ctx, node.other, ctx.program.dimension_table(node.other, node.dims).key, node.other_column)
        defined = left.notnull() & right.notnull()
        return (_CONDITION_OPS[node.op](left, right) & defined).fillna(value=False).astype(bool)

    if isinstance(node, program.DimensionTableDefined):
        key = ctx.program.dimension_table(node.name, node.dims).key
        if node.column is None:
            return read_column(ctx, node.name, key, '') > 0
        return read_column(ctx, node.name, key, node.column).notnull()

    if isinstance(node, program.ConditionReference):
        return evaluate(node.body)

    if isinstance(node, program.Not):
        return ~evaluate(node.operand)

    if isinstance(node, program.And):
        return evaluate(node.left) & evaluate(node.right)

    if isinstance(node, program.Or):
        return evaluate(node.left) | evaluate(node.right)

    assert_never(node)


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


def _joined(node: program.JoinedCondition, ctx: EvaluationContext) -> xr.DataArray:
    """Where the operand holds at the coordinate the table's row reads, for each row of the table.

    The expression ``at`` answers, so the condition is read through the table
    as an array is. A coordinate the table has no row for reads the
    absence ``at`` leaves there, which is false in a condition.
    """
    # in-function: the builder imports this module
    from tests.linopy_lane.builder import _walked_arrays

    columns = node.columns
    operand = _eval_node(node.operand.root, ctx)
    for dimension in columns.dropped_dims:
        operand = _along(operand, dimension, ctx.master_coords)
    read = operator_at(operand, _walked_arrays(columns, columns.dropped, ctx), into=columns.dropped_dims)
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


def _group_offsets(node: program.DimensionPosition, by: str, groups: xr.DataArray, labels: np.ndarray) -> xr.DataArray:
    """Each coordinate's distance from the boundary of *its own* group.

    Zero marks the coordinate the position names, so every comparator reads the
    same as it does ungrouped. ``nan`` where the table sends a coordinate
    nowhere: in no group, so no group's boundary.

    Raises:
        DataError: If any group is shorter than the position names, which would
            leave that group's rows unseeded and the model quietly unanchored.
    """
    partition = _grouped(node.name, labels, groups)
    needed = node.position + 1 if node.position >= 0 else -node.position
    short = sorted(str(g) for g, n in zip(partition.names, partition.counts, strict=True) if n < needed)
    if short:
        raise DataError(short_groups_message(node.name, by, node.op, node.position, short))
    target = node.position if node.position >= 0 else partition.size + node.position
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
