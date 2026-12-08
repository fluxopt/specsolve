"""The crossing into pandas and xarray: the tables ``tidy_sources`` returns as this lane's arrays.

Of a relation this lane builds the **single-valued map**: each value column read at the key is one dense array over
the key's dimensions. :func:`refuse_relations_the_lane_does_not_build` turns the other shapes away before any data.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
import polars as pl
import xarray as xr
from mathspec import program as _program

from specsolve._inputs import to_pandas
from specsolve._messages import coordinate_text, missing_row_message
from specsolve.errors import DataError, SpecsolveError

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator, Mapping, Sequence

    from mathspec import program


class OracleCannotBuildError(SpecsolveError):
    """The language accepts the spec and this lane cannot build it."""


def refuse_relations_the_lane_does_not_build(program: program.Program) -> None:
    """Refuse a partition grouped by a map keyed on more than the dimension it walks, or by more than one column."""
    for node in _partitioning(program):
        assert node.partition is not None, '_partitioning yields only the nodes that carry one'
        if node.partition.joined:
            raise OracleCannotBuildError(
                _relation_shape_message(
                    f"a partition by '{node.partition.name}' groups by a map keyed by {list(node.partition.relation.key)}, "
                    f'and this lane groups a shift, sum_back or position by a map keyed by the dimension it '
                    f'walks alone'
                )
            )
        if len(node.partition.grouped) != 1:
            raise OracleCannotBuildError(
                _relation_shape_message(
                    f"a partition by '{node.partition.name}' groups by {list(node.partition.grouped)}, and this "
                    f'lane groups a shift, sum_back or position by one column'
                )
            )


def _relation_shape_message(what: str) -> str:
    return (
        f'the linopy lane builds the single-valued map — one value column read at the key — '
        f'and {what}. The language accepts it and the relational '
        f'lane builds it, so this is a limit of the lane rather than of the spec. Build it with '
        f'sps.build()/sps.solve() instead.'
    )


def _partitioning(
    program: program.Program,
) -> Iterator[program.Translate | program.WindowSum | program.DimensionPosition]:
    """Every node that groups by a relation: an operator in an expression, and a ``position(by=)`` in a condition."""
    bodies = (*program.roots, *(e.expression for e in program.expressions.values()))
    for node in _program.walk(*bodies):
        if isinstance(node, (_program.Translate, _program.WindowSum)) and node.partition is not None:
            yield node
        if isinstance(node, _program.Cases):
            for region in node.regions:
                yield from _positions(region.when)
    for declaration in (*program.variables.values(), *program.constraints.values()):
        yield from _positions(declaration.where)


def _positions(mask: program.Mask | None) -> Iterator[program.DimensionPosition]:
    """The grouped positions one condition tests, or nothing."""
    if mask is None:
        return
    for atom in mask.atoms:
        if isinstance(atom, _program.DimensionPosition) and atom.partition is not None:
            yield atom


def dimension_coords(
    program: program.Program,
    tidy: Mapping[str, pl.DataFrame],
) -> tuple[dict[str, pd.Index], dict[tuple[str, str], xr.DataArray]]:
    """Every dimension's labels, and each relation's value columns as arrays by relation and column name.

    Raises:
        DataError: A relation that refuses a missing row has none at some combination of its key's labels.
    """
    master = {d: pd.Index(to_pandas(tidy[d].select(d))[d], name=d) for d in program.dimensions}
    for name, relation in program.relations.items():
        if relation.missing == 'refused':
            key = relation.key or relation.roles
            _refuse_a_missing_row('relation', name, tidy[name].select(*key).unique(), key, relation.dim, tidy)
    return master, _relation_arrays(program, tidy, master)


def _refuse_a_missing_row(
    kind: str,
    name: str,
    rows: pl.DataFrame,
    columns: tuple[str, ...],
    dim: Callable[[str], str],
    tidy: Mapping[str, pl.DataFrame],
) -> None:
    """Refuse *rows* short of a combination of *columns*' labels, naming the first in the product's order, as the other lane does."""
    if not columns:
        return
    labels = [tidy[dim(column)].select(pl.col(dim(column)).alias(column)) for column in columns]
    product = labels[0]
    for table in labels[1:]:
        product = product.join(table, how='cross')
    schema = product.schema
    held = rows.select(pl.col(column).cast(schema[column]) for column in columns)
    gaps = product.join(held, on=list(columns), how='anti')
    if gaps.height:
        raise DataError(missing_row_message(kind, name, coordinate_text(gaps.row(0, named=True)), gaps.height))


def _relation_arrays(
    program: program.Program,
    tidy: Mapping[str, pl.DataFrame],
    master: Mapping[str, pd.Index],
) -> dict[tuple[str, str], xr.DataArray]:
    """Each value column as a dense array over its key's dimensions, a key the relation leaves out a null: "in no group"."""
    out: dict[tuple[str, str], xr.DataArray] = {}
    for name, relation in program.relations.items():
        dims = [relation.dim(role) for role in relation.key]
        table = to_pandas(tidy[name])
        keys = [table[role].to_numpy() for role in relation.key]
        keyed = pd.Index(keys[0], name=dims[0]) if len(dims) == 1 else pd.MultiIndex.from_arrays(keys, names=dims)
        index = pd.MultiIndex.from_product([master[d] for d in dims], names=dims) if len(dims) > 1 else master[dims[0]]
        shape = tuple(len(master[d]) for d in dims)
        coords = {d: master[d] for d in dims}
        for value in relation.values:
            padded = pd.Series(table[value].to_numpy(), index=keyed).reindex(index)
            out[name, value] = xr.DataArray(padded.to_numpy().reshape(shape), dims=dims, coords=coords, name=name)
        if not relation.values:
            out[name, ''] = _membership(relation, table, master)
    return out


def _membership(relation: Any, table: pd.DataFrame, master: Mapping[str, pd.Index]) -> xr.DataArray:
    """A bare relation as one where its rows are and zero elsewhere, over its key's roles, as two may share a dimension."""
    roles = list(relation.key)
    index = pd.MultiIndex.from_product([master[relation.dim(role)] for role in roles], names=roles)
    held = pd.MultiIndex.from_arrays([table[role].to_numpy() for role in roles], names=roles)
    shape = tuple(len(master[relation.dim(role)]) for role in roles)
    coords = {role: master[relation.dim(role)].rename(role) for role in roles}
    return xr.DataArray(index.isin(held).astype(float).reshape(shape), dims=roles, coords=coords)


def load_parameters(
    program: program.Program,
    tidy: Mapping[str, pl.DataFrame],
    master_coords: Mapping[str, pd.Index],
) -> xr.Dataset:
    """Every parameter reindexed onto the master coordinates, a missing row read as its declared value, false or NaN.

    Raises:
        DataError: A parameter that refuses a missing row has none at some coordinate of its dimensions.
    """
    arrays: dict[str, xr.DataArray] = {}
    for pname, pdef in program.parameters.items():
        table = tidy[pname]
        if not pdef.dims and table.is_empty():
            arrays[pname] = xr.DataArray(_fill(pdef, pdef.dtype == 'bool'))
            continue
        arr = _from_tidy(table, pdef.dims)
        if pdef.dims:
            if pdef.missing == 'refused':
                _refuse_a_missing_row('parameter', pname, tidy[pname], pdef.dims, lambda d: d, tidy)
            arr = _onto(arr, {d: master_coords[d] for d in pdef.dims}, pdef)
        arrays[pname] = arr
    return xr.Dataset(arrays)


def given_rows(
    program: program.Program, tidy: Mapping[str, pl.DataFrame], master_coords: Mapping[str, pd.Index]
) -> dict[str, xr.DataArray]:
    """Where the data gave a row, for each numeric parameter a value fills elsewhere: what a bare name in a ``where`` asks."""
    given: dict[str, xr.DataArray] = {}
    for pname, pdef in program.parameters.items():
        if pdef.dtype == 'bool' or isinstance(pdef.missing, str) or pdef.missing is None:
            continue
        product = math.prod(len(master_coords[d]) for d in pdef.dims)
        if tidy[pname].height < product:
            if not pdef.dims:
                given[pname] = xr.DataArray(False)
                continue
            held = _from_tidy(tidy[pname], pdef.dims).reindex({d: master_coords[d] for d in pdef.dims})
            given[pname] = held.notnull()
    return given


def _onto(arr: xr.DataArray, onto: Mapping[str, pd.Index], pdef: program.Parameter) -> xr.DataArray:
    """*arr* over the master coordinates, a label the data never names and a NaN combination both read as :func:`_fill` says."""
    flag = pdef.dtype == 'bool'
    fill = _fill(pdef, flag)
    arr = arr.reindex(onto, fill_value=fill).fillna(fill)
    return arr.astype(bool) if flag else arr


def _fill(pdef: program.Parameter, flag: bool) -> Any:
    """What a reindex writes where the data has no row: the declared value, false for a flag, NaN otherwise."""
    if not isinstance(pdef.missing, str) and pdef.missing is not None:
        return pdef.missing
    return False if flag else np.nan


def _from_tidy(table: pl.DataFrame, dims: Sequence[str]) -> xr.DataArray:
    """A tidy ``(dims…, value)`` table as an array; with no dimensions it keeps its dtype, as a ``bool`` must."""
    if not dims:
        return xr.DataArray(table['value'].to_numpy()[0])
    columns = [table[d].to_numpy() for d in dims]
    index = (
        pd.Index(columns[0], name=dims[0]) if len(dims) == 1 else pd.MultiIndex.from_arrays(columns, names=list(dims))
    )
    return xr.DataArray.from_series(pd.Series(table['value'].to_numpy(), index=index))
