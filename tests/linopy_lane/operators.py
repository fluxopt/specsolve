"""Eager evaluation of the language's built-in operators on values: an ``xr.DataArray``, or a linopy term.

Nothing here reads the program or the model: ``builder.py`` evaluates the operands and the keywords, and calls in.
"""

from __future__ import annotations

import operator
from dataclasses import dataclass
from functools import reduce
from typing import TYPE_CHECKING, Any

import numpy as np
import xarray as xr

from tests.linopy_lane import absence

if TYPE_CHECKING:
    from collections.abc import Callable, Hashable, Mapping

    import pandas as pd


def operator_sum(array: Any, over: str) -> Any:
    """Sum *array* over *over*, building directly the sum linopy cannot take beside an empty dimension."""
    if not isinstance(array, xr.DataArray) and any(not array.sizes[dim] for dim in array.coord_dims if dim != over):
        return _empty_sum(array, over)
    return array.sum(over)


def _empty_sum(array: Any, over: str) -> Any:
    """*over* reduced beside an empty dimension, as the constant zero linopy's reshape cannot infer (PyPSA/linopy#906)."""
    from linopy.expressions import LinearExpression

    kept = [dim for dim in array.coord_dims if dim != over]
    zeros = xr.DataArray(
        np.zeros([array.sizes[dim] for dim in kept]),
        coords={dim: array.indexes[dim] for dim in kept},
        dims=kept,
    )
    return LinearExpression.from_constant(array.model, zeros)


def operator_grouped_sum(
    array: Any,
    mappings: tuple[Any, ...],
    *,
    into: tuple[str, ...],
    joined: tuple[str, ...] = (),
    labels: Mapping[str, pd.Index],
) -> Any:
    """Sum *array* through a relation, ``sum(p, over=generator, by=gen_bus[bus])``, producing dimensions *into*.

    *mappings* are the walked columns' values over the key's dimensions; a null puts its key in no group, so the operand
    is made absent there, as linopy refuses to group by NaN. *joined* names the key's other dimensions, which are group
    keys too, and the result is reindexed onto *labels*, as a groupby yields only the labels a key points at and v1
    aligns on order.
    """
    if any(not len(labels[target]) for target in into):
        return _into_nothing(array, mappings, into=into, joined=joined, labels=labels)
    mappings = _renamed(mappings, into)
    present = _present(mappings)
    if not bool(present.all()):
        array = array.where(present)
        mappings = tuple(m.fillna(labels[t][0]) for m, t in zip(mappings, into, strict=True))
    attached = array.assign_coords({t: (m.dims, m.to_numpy()) for t, m in zip(into, mappings, strict=True)})
    groups = (*into, *joined)
    summed = attached.groupby(list(groups)).sum()
    return _reindexed(summed, into=groups, labels=labels)


def _into_nothing(
    array: Any,
    mappings: tuple[Any, ...],
    *,
    into: tuple[str, ...],
    joined: tuple[str, ...],
    labels: Mapping[str, pd.Index],
) -> Any:
    """A grouped sum onto a dimension with no labels: zero over the dimensions kept, with no label to stand in for a null."""
    from linopy.expressions import LinearExpression

    walked = {dim for mapping in mappings for dim in mapping.dims} - set(joined)
    dims = array.dims if isinstance(array, xr.DataArray) else array.coord_dims
    kept = [dim for dim in dims if dim not in walked]
    zeros = xr.DataArray(
        np.zeros([array.sizes[dim] for dim in kept] + [0] * len(into)),
        coords={**{dim: array.indexes[dim] for dim in kept}, **{target: labels[target] for target in into}},
        dims=[*kept, *into],
    )
    return zeros if isinstance(array, xr.DataArray) else LinearExpression.from_constant(array.model, zeros)


def operator_at(array: Any, mappings: tuple[Any, ...], *, into: tuple[str, ...]) -> Any:
    """Read *array* through a relation, ``at(on, by=component[bus])``, the adjoint of a group, by vectorised selection.

    A null value reads nothing and its row is absent: a label stands in for the selection and the result is made absent
    again there. The coordinates come back as the fine labels, and the labels read are dropped, so a term that carries
    the read dimension meets no coordinate of the same name with other values.
    """
    mappings = _renamed(mappings, into)
    present = _present(mappings)
    fine = {str(d): mappings[0].coords[d] for d in mappings[0].dims}
    read = [t for t in into if t not in fine]
    if bool(present.all()):
        return _dropped(array.sel(dict(zip(into, mappings, strict=True))).assign_coords(fine), read)

    for t in into:
        if not array.sizes[t]:
            array = array.reindex({t: [_STAND_IN]})
    stood_in = tuple(m.fillna(array.coords[t].to_numpy()[0]) for m, t in zip(mappings, into, strict=True))
    picked = _dropped(array.sel(dict(zip(into, stood_in, strict=True))).assign_coords(fine), read)
    return picked.where(present)


def _dropped(array: Any, names: list[str]) -> Any:
    """*array* without the coordinates *names*, a ``Variable`` as an expression, which is what drops one."""
    if not names:
        return array
    return (array.to_linexpr() if hasattr(array, 'to_linexpr') else array).drop_vars(names)


#: The label a dimension with no labels takes for :func:`operator_at`, which reads it only at
#: coordinates the result then leaves absent: with no label to read, every read is absent.
_STAND_IN = '__no label__'


@dataclass(frozen=True)
class _Edge:
    """One ``edge=`` policy: cyclic, a fill, or absent (``fill=None``, no wrap)."""

    wrap: bool
    fill: float | None


def operator_shift(array: Any, *, over: str, offset: Any, wrap: bool, fill: float | None, by: Any = None) -> Any:
    """Translate *array* along *over*, the value at *t - offset*: ``shift(soc, along=snapshot, offset=1)``.

    *wrap* vacates nothing, *fill* is what a vacated position takes, and otherwise it is **absent**, as v1's own ``shift``
    answers. An *offset* array, a parameter that differs per entity, is a gather (:func:`_gather_by_offset`).
    """
    edge = _Edge(wrap, fill)
    if by is not None:
        groups = _grouped(over, np.asarray(array.indexes[over]), by)
        return _absent_where_unread(
            _per_group(offset, by), lambda amount: _gather_in_groups(array, over, amount, groups=groups, edge=edge)
        )
    if isinstance(offset, xr.DataArray) and offset.ndim:
        return _absent_where_unread(offset, lambda amount: _gather_by_offset(array, over, amount, edge=edge))
    amount: dict[Hashable, int] = {over: int(offset)}
    if wrap:
        return array.roll(amount, roll_coords=False) if isinstance(array, xr.DataArray) else array.roll(amount)
    if isinstance(array, xr.DataArray):
        return array.shift(amount, fill_value=fill if fill is not None else np.nan)
    shifted = array.shift(amount)
    return shifted if fill is None else absence.vacated(shifted, array, over, _off_the_axis(array, over, offset), fill)


def operator_sum_back(array: Any, *, over: str, within: Any, wrap: bool, by: Any = None) -> Any:
    """Sum *array* over the trailing window from *t - within + 1* through *t*: ``sum_back(x, along=t, window=w)``.

    A sum of scalar gathers, one per lag of the widest window the data asks for. A position the window cannot reach, or
    an absent coordinate in it, contributes a zero, never an absence; a coordinate with no window — in no group under
    ``by=``, or at a NaN width — is absent.
    """
    within = _per_group(within, by) if by is not None else within
    asked = _widest(within)
    widest = max(1, min(asked, int(array.sizes[over])))
    probe = _Edge(wrap=wrap, fill=None)
    groups = _grouped(over, np.asarray(array.indexes[over]), by) if by is not None else None
    terms: list[Any] = []
    for lag in range(widest):
        lagged = (
            _gather_in_groups(array, over, lag, groups=groups, edge=probe)
            if groups is not None
            else _gather_by_offset(array, over, lag, edge=probe)
        )
        term = absence.filled(lagged, 0.0)
        if isinstance(within, xr.DataArray):
            term = term.where(within > lag, 0)
        terms.append(term)
    merged = _merged(terms)
    defined = groups.grouped if groups is not None else None
    if isinstance(within, xr.DataArray):
        defined = within.notnull() if defined is None else defined & within.notnull()
    return merged if defined is None or bool(defined.all()) else merged.where(defined)


def _widest(within: Any) -> int:
    """The widest window the data asks for, a coordinate with no width skipped, which bounds how many lags are gathered."""
    if not isinstance(within, xr.DataArray):
        return int(within)
    widths = np.asarray(within, dtype=float)
    return 0 if bool(np.isnan(widths).all()) else int(np.nanmax(widths))


def _merged(terms: list[Any]) -> Any:
    """The sum of *terms*, which all share one set of coordinates."""
    if isinstance(terms[0], xr.DataArray):
        return reduce(operator.add, terms)
    from linopy import merge

    return merge(terms)


def _renamed(mappings: tuple[Any, ...], into: tuple[str, ...]) -> tuple[Any, ...]:
    """*mappings* renamed to the dimensions they target, so the group's own name is the dimension that comes out."""
    return tuple(mapping.rename(target) for mapping, target in zip(mappings, into, strict=True))


def _present(mappings: tuple[Any, ...]) -> Any:
    """The labels every mapping has a value for, as a boolean over their dimension."""
    keep = mappings[0].notnull()
    for mapping in mappings[1:]:
        keep = keep & mapping.notnull()
    return keep


def _reindexed(summed: Any, *, into: tuple[str, ...], labels: Mapping[str, pd.Index]) -> Any:
    """*summed* over exactly the declared labels, a group no key reaches holding the empty sum, 0, rather than absence."""
    return summed.reindex({d: labels[d] for d in into}).fillna(0.0)


def _gather_by_offset(array: Any, over: str, offset: Any, *, edge: _Edge) -> Any:
    """Translate *array* along *over* by an offset per entity: a gather, each position reading a source of its own.

    By label, as linopy passes labels through; an out-of-range source is clipped onto the axis and emptied again, so the
    edge means what it does for a scalar shift.
    """
    card = int(array.sizes[over])
    labels = np.asarray(array.indexes[over])
    position = xr.DataArray(np.arange(card), coords={over: labels}, dims=[over])
    source = (position - offset).astype(int)

    def gathered(positions: Any) -> Any:
        """Pick each position's source, then put the original labels back — the indexer carries no coordinate."""
        picked = array.sel({over: _labelled(labels, positions, over)})
        return picked.assign_coords({over: labels})

    if edge.wrap:
        return gathered(source % card)
    inside = ((source >= 0) & (source < card)).assign_coords({over: labels})
    moved = gathered(source.clip(0, card - 1)).where(inside)
    return moved if edge.fill is None else absence.vacated(moved, array, over, ~inside, edge.fill)


def _absent_where_unread(offset: Any, gather: Callable[[Any], Any]) -> Any:
    """*gather* at *offset*, absent wherever *offset* is NaN, whatever the edge, rather than read as off the axis."""
    if not isinstance(offset, xr.DataArray) or bool(offset.notnull().all()):
        return gather(offset)
    return gather(offset.fillna(0)).where(offset.notnull())


def _per_group(offset: Any, groups: Any) -> Any:
    """*offset* at every coordinate, where it is declared over the group's own dimension, read through the relation."""
    target = getattr(groups, 'name', None)
    if not isinstance(offset, xr.DataArray) or target not in offset.dims:
        return offset
    return operator_at(offset, (groups,), into=(str(target),))


@dataclass(frozen=True)
class _Groups:
    """How one relation partitions an axis, computed once per operand and shared across a window's lags."""

    labels: np.ndarray
    grouped: xr.DataArray
    belongs: xr.DataArray
    within: xr.DataArray
    size: xr.DataArray
    roster: np.ndarray
    names: tuple[object, ...]
    counts: tuple[int, ...]


def _grouped(over: str, labels: np.ndarray, groups: Any) -> _Groups:
    """The partition *groups* makes of the axis *over*; a coordinate in no group has ``within`` 0, ``size`` 1."""
    keys = np.asarray(groups.sel({over: labels}).values, dtype=object)

    peers: dict[object, list[int]] = {}
    within = np.zeros(len(labels), dtype=int)
    grouped = np.zeros(len(labels), dtype=bool)
    for k, key in enumerate(keys):
        if absence.unmapped(key):
            continue
        grouped[k] = True
        beside = peers.setdefault(key, [])
        within[k] = len(beside)
        beside.append(k)

    order = {key: g for g, key in enumerate(peers)}
    widest = max((len(beside) for beside in peers.values()), default=1)
    roster = np.zeros((max(len(peers), 1), widest), dtype=int)
    for key, beside in peers.items():
        roster[order[key], : len(beside)] = beside
    belongs = np.array([order.get(key, 0) for key in keys], dtype=int)
    span = np.array([len(peers[key]) if held else 1 for key, held in zip(keys, grouped, strict=True)], dtype=int)

    def on_axis(values: np.ndarray) -> xr.DataArray:
        return xr.DataArray(values, coords={over: labels}, dims=[over])

    return _Groups(
        labels,
        on_axis(grouped),
        on_axis(belongs),
        on_axis(within),
        on_axis(span),
        roster,
        tuple(peers),
        tuple(len(beside) for beside in peers.values()),
    )


def _gather_in_groups(array: Any, over: str, offset: Any, *, groups: _Groups, edge: _Edge) -> Any:
    """Translate *array* inside each group *groups* makes, by a source position computed per group.

    A coordinate in no group reaches nothing, which is not reaching off a group's edge: only the second is filled.
    """
    reached = groups.within - offset
    if edge.wrap:
        reached = reached % groups.size
    inside = groups.grouped & (reached >= 0) & (reached < groups.size)

    def peer(group: Any, position: Any) -> Any:
        """The label position sitting at *position* of the group at *group*."""
        return groups.roster[group, position]

    source = xr.apply_ufunc(peer, groups.belongs, reached.where(inside, 0).astype(int))
    labels = groups.labels
    gathered = array.sel({over: _labelled(labels, source, over)}).assign_coords({over: labels}).where(inside)
    if edge.fill is None:
        return gathered
    return absence.vacated(gathered, array, over, groups.grouped & ~inside, edge.fill)


def _off_the_axis(array: Any, over: str, offset: float) -> Any:
    """Which positions along *over* a scalar shift of *offset* leaves vacated, off either end."""
    labels = np.asarray(array.indexes[over])
    source = xr.DataArray(np.arange(len(labels)), coords={over: labels}, dims=[over]) - int(offset)
    return (source < 0) | (source >= len(labels))


def _labelled(labels: Any, positions: Any, over: str) -> Any:
    """*positions* as the labels they stand for, with no coordinates, which xarray would read as a size conflict."""
    return xr.DataArray(labels[positions.transpose(*positions.dims).values], dims=positions.dims)
