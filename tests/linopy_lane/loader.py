"""The crossing into pandas and xarray: the tables ``tidy_sources`` returns as this lane's arrays.

A dimension's table is keyed by the dimension, or in its flat view by its
members. What this lane builds of it is the **single-valued map**: one
column read at the key, so the map is one dense array over the key's
dimensions and a join is an ``assign_coords`` and a ``groupby``, or a
vectorised ``sel``. Each column is its own array, since a call names the
column it joins to.
:func:`refuse_tables_the_lane_does_not_build` turns the rest away before
the lane reads any data, naming the relational lane, which builds every shape the language
admits.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
import polars as pl
import xarray as xr
from mathspec import program as _program

from specsolve._answer.result import tidy_to_pandas
from specsolve._messages import coordinate_text, missing_row_message, refused_by_message
from specsolve._sources import labels_of
from specsolve.errors import DataError, SpecsolveError

if TYPE_CHECKING:
    from collections.abc import Iterator, Mapping, Sequence

    from mathspec import program


class OracleCannotBuildError(SpecsolveError):
    """The language accepts the spec and this lane cannot build it."""


def refuse_tables_the_lane_does_not_build(program: program.Program) -> None:
    """Refuse a table shape this lane does not build, before any data is read.

    Raises:
        OracleCannotBuildError: A partition grouped by a map keyed on more than the
            dimension it joins on or by more than one column.
    """
    for node in _partitioning(program):
        assert node.partition is not None, '_partitioning yields only the nodes that carry one'
        if node.partition.joined:
            raise OracleCannotBuildError(
                _table_shape_message(
                    f"a partition by '{node.partition.name}' groups by a map keyed by {list(node.partition.table.key)}, "
                    f'and this lane groups a shift, sum_back or position by a map keyed by the dimension it '
                    f'joins on alone'
                )
            )
        if len(node.partition.grouped) != 1:
            raise OracleCannotBuildError(
                _table_shape_message(
                    f"a partition by '{node.partition.name}' groups by {list(node.partition.grouped)}, and this "
                    f'lane groups a shift, sum_back or position by one column'
                )
            )


def _table_shape_message(what: str) -> str:
    return (
        f'the linopy lane builds the single-valued map — one value column read at the key — '
        f'and {what}. The language accepts it and the relational '
        f'lane builds it, so this is a limit of the lane rather than of the spec. Build it with '
        f'sps.build()/sps.solve() instead.'
    )


def _partitioning(
    program: program.Program,
) -> Iterator[program.Translate | program.WindowSum | program.Position]:
    """Every node that groups by a table: an operator in an expression, and a ``position(by=)`` in a condition."""
    bodies = (*program.roots, *(e.expression for e in program.expressions.values()))
    for node in _program.walk(*bodies):
        if isinstance(node, (_program.Translate, _program.WindowSum)) and node.partition is not None:
            yield node
        if isinstance(node, _program.Cases):
            for region in node.regions:
                yield from _positions(region.when)
    for declaration in (*program.variables.values(), *program.constraints.values()):
        yield from _positions(declaration.where)


def _positions(mask: program.Mask | None) -> Iterator[program.Position]:
    """The grouped positions one condition tests, or nothing."""
    if mask is None:
        return
    for atom in mask.atoms:
        match atom:
            case _program.Comparison(left=_program.Position(partition=_program.Partition()) as position):
                yield position


def dimension_coords(
    program: program.Program,
    tidy: Mapping[str, pl.DataFrame],
) -> tuple[dict[str, pd.Index], dict[str, pd.DataFrame]]:
    """Every dimension's labels, and each dimension's table, one row per label and one column per column.

    *tidy* is :func:`~specsolve._sources.tidy_sources`' output, so every index and
    map has been read and checked; what happens here is the conversion. A
    mapping that gives a label none holds a null there.

    Raises:
        DataError: A mapping, or the tuples of a dimension, that refuses a
            missing row and has none at some label.
    """
    master = {
        d: pd.Index(tidy_to_pandas(labels_of(program, tidy, d).to_frame())[d], name=d) for d in program.dimensions
    }
    tables: dict[str, pd.DataFrame] = {}
    for name in program.dimension_tables:
        declared = program.dimensions[name]
        rows = labels_of(program, tidy, name).to_frame()
        if declared.alias is not None:
            rows = rows.with_columns(pl.col(name).alias(declared.alias))
        if declared.over:
            if declared.missing == 'refused':
                _refuse_a_missing_row('dimension', name, tidy[name], declared.over, program, tidy)
            rows = pl.concat([rows, tidy[name].select(*declared.over)], how='horizontal')
        key = list(declared.over or (name,))
        for mapping in program.mappings_of(name):
            rows = rows.join(tidy[f'{name}.{mapping}'], on=key, how='left', maintain_order='left')
            if (
                mapping not in program.dimension_tables[name].partial
                and (gaps := rows.filter(pl.col(mapping).is_null())).height
            ):
                first = coordinate_text(gaps.select(key).row(0, named=True))
                raise DataError(missing_row_message('mapping', f'{name}.{mapping}', first, gaps.height))
        tables[name] = tidy_to_pandas(rows)
    return master, tables


def table_array(
    tables: Mapping[str, pd.DataFrame], master: Mapping[str, pd.Index], name: str, key: Sequence[str], column: str
) -> xr.DataArray:
    """Column *column* of table *name* as an array over the dimensions *key* names, padded to their product.

    **The padding happens here**: an array is dense by construction, and
    linopy's ``groupby`` wants one aligned to the dimensions' coordinates — so
    a key the table leaves out, or a label a mapping gives none, becomes a
    null, which every reader on this lane treats as "in no group". With
    *column* ``''`` the array is one where the table has a row and zero
    elsewhere.
    """
    table = tables[name]
    dims = list(key)
    keyed = (
        pd.Index(table[dims[0]].to_numpy(), name=dims[0])
        if len(dims) == 1
        else pd.MultiIndex.from_arrays([table[d].to_numpy() for d in dims], names=dims)
    )
    index = pd.MultiIndex.from_product([master[d] for d in dims], names=dims) if len(dims) > 1 else master[dims[0]]
    shape = tuple(len(master[d]) for d in dims)
    coords = {d: master[d] for d in dims}
    if column == '':
        return xr.DataArray(index.isin(keyed).astype(float).reshape(shape), dims=dims, coords=coords, name=name)
    padded = pd.Series(table[column].to_numpy(), index=keyed).reindex(index)
    return xr.DataArray(padded.to_numpy().reshape(shape), dims=dims, coords=coords, name=name)


def _refuse_a_missing_row(
    kind: str,
    name: str,
    rows: pl.DataFrame,
    columns: tuple[str, ...],
    program: program.Program,
    tidy: Mapping[str, pl.DataFrame],
) -> None:
    """Refuse *rows* that hold no row at some combination of *columns*' labels, naming the first.

    The first in the order of the labels' product, read off the tidy tables
    with the relational lane's own joins, so both lanes name one coordinate.
    """
    if not columns:
        return
    labels = [labels_of(program, tidy, column).to_frame() for column in columns]
    product = labels[0]
    for table in labels[1:]:
        product = product.join(table, how='cross')
    schema = product.schema
    held = rows.select(pl.col(column).cast(schema[column]) for column in columns)
    gaps = product.join(held, on=list(columns), how='anti')
    if gaps.height:
        raise DataError(missing_row_message(kind, name, coordinate_text(gaps.row(0, named=True)), gaps.height))


def load_parameters(
    program: program.Program,
    tidy: Mapping[str, pl.DataFrame],
    master_coords: Mapping[str, pd.Index],
    tables: Mapping[str, pd.DataFrame],
) -> xr.Dataset:
    """Every declared parameter as the dataset this lane builds against, its ``missing:`` applied.

    *tidy* is :func:`~specsolve._sources.tidy_sources`' output — one checked
    ``(dims…, value)`` table per parameter — so what is left is the crossing
    into xarray, and what a missing row reads as. A value fills it; ``absent``
    and ``neutral`` leave it NaN, which each position reads in its own way
    (:mod:`~tests.linopy_lane.absence`); a ``bool`` short of a row reads false
    there unless its value says otherwise.

    Returns:
        One DataArray per parameter, reindexed onto the master coordinates.

    Raises:
        DataError: A parameter that refuses a missing row has none at some
            coordinate of its dimensions.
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
                _refuse_a_missing_row('parameter', pname, tidy[pname], pdef.dims, program, tidy)
            onto = {d: master_coords[d] for d in pdef.dims}
            if isinstance(pdef.missing, _program.MissingBy):
                arr = _read_by(program, pname, arr.reindex(onto), pdef.missing, tables, master_coords)
            else:
                arr = _onto(arr, onto, pdef)
        arrays[pname] = arr
    return xr.Dataset(arrays)


def given_rows(
    program: program.Program, tidy: Mapping[str, pl.DataFrame], master_coords: Mapping[str, pd.Index]
) -> dict[str, xr.DataArray]:
    """Where the data gave a row, for each numeric parameter that a value fills where it gave none.

    What a bare numeric name in a ``where`` asks whatever the ``missing:``:
    the fill is a value to read, and not a row the data holds.
    """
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
    """*arr* over the master coordinates, every coordinate the data has no row for read as :func:`_fill` says.

    A row can be missing in two ways: a label the data never names, which the
    reindex adds, and over two dimensions or more a combination of labels it
    does name, which the array already holds as a NaN. The fill reaches both.
    """
    flag = pdef.dtype == 'bool'
    fill = _fill(pdef, flag)
    arr = arr.reindex(onto, fill_value=fill).fillna(fill)
    return arr.astype(bool) if flag else arr


def _read_by(
    program: program.Program,
    name: str,
    arr: xr.DataArray,
    missing: program.MissingBy,
    tables: Mapping[str, pd.DataFrame],
    master: Mapping[str, pd.Index],
) -> xr.DataArray:
    """*arr* with each coordinate it has no value at read by the label its ``missing: {by: ...}`` column gives it.

    The label is the column read as an array over the dimension table's key, so it lines up with *arr* by
    dimension name. A value fills the coordinate, ``absent`` leaves it NaN (false for a flag), and ``refused``
    is raised at the first such coordinate in row-major order.

    Raises:
        DataError: A coordinate whose label reads ``refused``.
    """
    dims = [str(d) for d in arr.dims]
    view = program.dimension_tables[missing.by].view(dims)
    labels = table_array(tables, master, missing.by, view.key, missing.column)

    def reading(label: object) -> object:
        return missing.fill.get(label, missing.otherwise) if isinstance(label, str) else missing.otherwise

    def valued(read: object) -> bool:
        return not isinstance(read, str)

    readings = xr.apply_ufunc(np.vectorize(reading, otypes=[object]), labels).broadcast_like(arr)
    gap = arr.isnull()
    refused = (gap & (readings == 'refused')).transpose(*dims)
    if bool(refused.any()):
        at = np.argwhere(refused.to_numpy())[0]
        coordinate: dict[str, object] = {d: master[d][i] for d, i in zip(dims, at, strict=True)}
        first = labels.sel({str(d): coordinate[str(d)] for d in labels.dims}).item()
        label = first if isinstance(first, str) else None
        same = int((refused & (labels == label if label is not None else labels.isnull())).sum())
        raise DataError(refused_by_message(name, missing.by, missing.column, coordinate_text(coordinate), label, same))
    written = gap & xr.apply_ufunc(np.vectorize(valued, otypes=[bool]), readings)
    filled = arr.where(~written, readings.where(written))
    if program.parameters[name].dtype == 'bool':
        return filled.fillna(False).astype(bool)
    return filled.astype(float)


def _fill(pdef: program.Parameter, flag: bool) -> Any:
    """What a reindex writes where the data has no row: the declared value, false for a flag, NaN otherwise."""
    if not isinstance(pdef.missing, str) and pdef.missing is not None:
        return pdef.missing
    return False if flag else np.nan


def _from_tidy(table: pl.DataFrame, dims: Sequence[str]) -> xr.DataArray:
    """A tidy ``(dims…, value)`` table as an array.

    A value with no dimensions keeps the dtype it arrived with, as a column does — a
    ``bool`` cast to ``0.0`` would read as *defined* under a bare ``where``.
    """
    if not dims:
        return xr.DataArray(table['value'].to_numpy()[0])
    columns = [tidy_to_pandas(table.select(d))[d] for d in dims]
    index = (
        pd.Index(columns[0], name=dims[0]) if len(dims) == 1 else pd.MultiIndex.from_arrays(columns, names=list(dims))
    )
    return xr.DataArray.from_series(pd.Series(table['value'].to_numpy(), index=index))
