"""A ``where:`` condition as a boolean array over the coordinates it keeps, where ``_engine/conditions.py`` answers with polars."""

from __future__ import annotations

import operator
from dataclasses import dataclass, field, replace
from functools import reduce
from typing import TYPE_CHECKING, Any, assert_never

import numpy as np
import xarray as xr
from mathspec import program

from specsolve._messages import position_out_of_range_message, short_groups_message
from specsolve.errors import DataError
from tests.linopy_lane import absence
from tests.linopy_lane.operators import _grouped, operator_at

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

    import linopy
    import pandas as pd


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
    """Everything evaluating a program node needs beyond the node; ``relations`` holds one array per value column."""

    dataset: xr.Dataset
    master_coords: Mapping[str, pd.Index]
    model: linopy.Model
    relations: Mapping[tuple[str, str], xr.DataArray]
    program: program.Program
    #: Whether the program is read at *model*'s solution, a variable as its ``.solution``, rather than built into it.
    solved: bool = False
    #: How a ``missing: 0`` parameter reads where it has no row: zero in a coefficient, absent beside a comparison.
    absent_parameter: Callable[[Any], Any] = absence.coefficient
    #: :func:`~tests.linopy_lane.loader.given_rows`' answer.
    given: Mapping[str, xr.DataArray] = field(default_factory=dict)

    def absent(self, parameter: str) -> bool:
        """Whether *parameter* declares ``missing: absent``, so a missing row stays NaN in every position."""
        return self.program.parameters[parameter].missing == 'absent'


def evaluate_where(mask: program.Mask | None, ctx: EvaluationContext) -> xr.DataArray:
    """A compiled condition as a boolean array; no condition is a 0-dimensional true, which combines like any other."""
    if mask is None:
        return xr.DataArray(True)
    return _eval_node(mask.root, ctx)


def _eval_node(node: program.Condition, ctx: EvaluationContext) -> xr.DataArray:
    """One condition node as a boolean array, a comparison over an absence false.

    A null relation value is excluded explicitly rather than by ``fillna``: numpy answers ``None != 'north'`` with
    true, so a ``!=`` would keep exactly the labels that map nowhere.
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
        arr = (
            dataset[node.name]
            if isinstance(node, program.ParameterComparison)
            else xr.DataArray(master_coords[node.name], coords={node.name: master_coords[node.name]}, dims=[node.name])
        )
        return _compared(node.op, arr, _as_the_axis_spells_it(arr, node.value))
    if isinstance(node, program.ExpressionComparison):
        return _compared(node.op, _value(node.left, ctx), _value(node.right, ctx))
    if isinstance(node, program.CountComparison):
        admitted = _along(evaluate(node.condition.root), node.over, master_coords)
        return _CONDITION_OPS[node.op](admitted.sum(node.over), node.value).astype(bool)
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
            arr = _group_offsets(node, by, bound_relation(by, column, ctx.relations), np.asarray(labels))
            return _compared(node.op, arr, 0)
        at = node.position + len(labels) if node.position < 0 else node.position
        if not 0 <= at < len(labels):
            raise DataError(position_out_of_range_message(node.name, node.op, node.position, at, len(labels)))
        arr = xr.DataArray(np.arange(len(labels)), coords={node.name: labels}, dims=[node.name])
        return _CONDITION_OPS[node.op](arr, at).astype(bool)
    if isinstance(node, program.RelationComparison):
        return _compared(node.op, bound_relation(node.name, node.column, ctx.relations), node.value)
    if isinstance(node, program.RelationPairComparison):
        left = bound_relation(node.name, node.column, ctx.relations)
        return _compared(node.op, left, bound_relation(node.other, node.other_column, ctx.relations))
    if isinstance(node, program.RelationDefined):
        return _relation_has_a_row(node, ctx)
    if isinstance(node, program.ConditionReference):
        return evaluate(node.body)
    if isinstance(node, program.Not):
        return ~evaluate(node.operand)
    if isinstance(node, program.And):
        return evaluate(node.left) & evaluate(node.right)
    if isinstance(node, program.Or):
        return evaluate(node.left) | evaluate(node.right)
    assert_never(node)


def _compared(op: str, left: xr.DataArray, right: Any) -> xr.DataArray:
    """``left op right``, false wherever either side is absent."""
    defined = left.notnull() & right.notnull() if isinstance(right, xr.DataArray) else left.notnull()
    return (_CONDITION_OPS[op](left, right) & defined).fillna(value=False).astype(bool)


def _value(side: program.Expression, ctx: EvaluationContext) -> xr.DataArray:
    """One side of a comparison of expressions, by the builder's own walk, a missing parameter row absent."""
    from tests.linopy_lane.builder import _eval  # in-function: the builder imports this module

    value = _eval(side, replace(ctx, absent_parameter=lambda arr: arr))
    return value if isinstance(value, xr.DataArray) else xr.DataArray(value)


def _joined(node: program.JoinedCondition, ctx: EvaluationContext) -> xr.DataArray:
    """Where the operand holds at the coordinate each row of the relation reads, as ``at`` reads an array."""
    columns = node.columns
    operand = _eval_node(node.operand.root, ctx)
    for dimension in columns.dropped_dims:
        operand = _along(operand, dimension, ctx.master_coords)
    read = operator_at(operand, walked_arrays(columns, columns.dropped, ctx), into=columns.dropped_dims)
    return read.fillna(value=False).astype(bool)


def _along(arr: xr.DataArray, dimension: str, master_coords: Mapping[str, pd.Index]) -> xr.DataArray:
    """*arr* carrying *dimension*, broadcast over its labels, so a count or a shift along it has an axis to act on."""
    return arr if dimension in arr.dims else arr.expand_dims({dimension: master_coords[dimension]})


def _defined(arr: xr.DataArray, dtype: str) -> xr.DataArray:
    """What a bare parameter name asks: a ``bool`` is its own answer, a ``str`` has a row, and a number is finite."""
    if dtype == 'bool':
        return arr.fillna(False).astype(bool)
    if dtype == 'str':
        return arr.notnull()
    return arr.notnull() & np.isfinite(arr)


def _group_offsets(node: program.DimensionPosition, by: str, groups: xr.DataArray, labels: np.ndarray) -> xr.DataArray:
    """Each coordinate's distance from the position named in *its own* group, ``nan`` where it is in no group.

    Raises:
        DataError: If any group is shorter than the position names.
    """
    partition = _grouped(node.name, labels, groups)
    needed = node.position + 1 if node.position >= 0 else -node.position
    short = sorted(str(g) for g, n in zip(partition.names, partition.counts, strict=True) if n < needed)
    if short:
        raise DataError(short_groups_message(node.name, by, node.op, node.position, short))
    target = node.position if node.position >= 0 else partition.size + node.position
    return partition.within.where(partition.grouped) - target


def _relation_has_a_row(node: program.RelationDefined, ctx: EvaluationContext) -> xr.DataArray:
    """Where the relation holds a row: some value column is not null, or a bare relation's membership is set."""
    relation = ctx.program.relations[node.name]
    if not relation.values:
        membership = bound_relation(node.name, '', ctx.relations)
        return membership.rename({role: relation.dim(role) for role in relation.key if relation.dim(role) != role}) > 0
    return reduce(
        operator.or_, (bound_relation(node.name, column, ctx.relations).notnull() for column in relation.values)
    )


def bound_relation(name: str, column: str, relations: Mapping[tuple[str, str], xr.DataArray]) -> xr.DataArray:
    """One value column of a map as an array over the dimensions its key names."""
    try:
        return relations[name, column]
    except KeyError:
        msg = f"relation '{name}' has no attached values. Pass it under key '{name}' as a table of the rows it holds."
        raise DataError(msg) from None


def walked_arrays(columns: program.JoinColumns, roles: tuple[str, ...], ctx: EvaluationContext) -> tuple[Any, ...]:
    """The relation's value columns *roles* as arrays over the dimensions its key names, in the order given."""
    return tuple(bound_relation(columns.name, role, ctx.relations) for role in roles)


def as_linopy_mask(mask: xr.DataArray) -> xr.DataArray | None:
    """A condition as linopy's ``mask=``: a 0-dimensional true is ``None``, and everything else passes through."""
    if mask.ndim == 0 and bool(mask):
        return None
    return mask


def _as_the_axis_spells_it(arr: Any, value: Any) -> Any:
    """A literal as the axis spells it: a quoted ISO date is a ``datetime.date``, and numpy compares it to ``datetime64`` by raising."""
    if getattr(arr, 'dtype', None) is not None and arr.dtype.kind == 'M':
        return np.datetime64(value)
    return value
