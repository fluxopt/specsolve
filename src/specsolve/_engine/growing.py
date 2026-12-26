"""The labels a dimension gained, built alone and taken into the standing build: what a cut or a column more makes of a model.

Where each label of a dimension stands alone, one more leaves every row and
column there was as it was. A model of the same spec over the added labels then
holds everything that is new: the rows and columns over them, and their
coefficients in the rows there were ([`grown`][]).
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

import numpy as np
import polars as pl
from mathspec import program

from specsolve._attached import Dimension, Relabelling, at_labels
from specsolve._collect import collected, in_memory
from specsolve._engine.assembly import renumbered
from specsolve._engine.attaching import nodes_in
from specsolve._engine.terms import Presence
from specsolve._names import InternalColumn

if TYPE_CHECKING:
    from collections.abc import Mapping

    from specsolve._attached import AttachedSources
    from specsolve._engine.assembly import BuiltModel, Measured
    from specsolve._engine.conditions import Placement
    from specsolve._sinks.tables import Ints, SinkTables


def growable_dimensions(compiled: program.Program) -> tuple[str, ...]:
    """The dimensions of *compiled* a label more of which leaves every row and column there was as it was ([`_stands_alone`][])."""
    return tuple(d for d in compiled.dimensions if _stands_alone(compiled, d))


def _stands_alone(compiled: program.Program, dimension: str) -> bool:
    """Whether a label more of *dimension* leaves every row and column of *compiled* there was as it was.

    An entry over it reads its own label alone. Any other reads it under a sum
    alone, each term of which has a variable over it, so an added label brings
    columns and no other number. What reads the order or the number of the
    labels, or reaches them through another dimension, is refused.
    """
    declared, tables, own = compiled.dimensions[dimension], compiled.dimension_tables, (dimension, dimension)
    if (
        declared.ordered
        or declared.over
        or any(d == dimension for name, t in tables.items() for column, d in t.columns if (name, column) != own)
    ):
        return False

    def carries(node: program.Expression) -> bool:
        """Whether each term of *node* has a variable over the dimension in it."""
        match node:
            case program.VariableReference():
                return dimension in node.dims
            case program.Multiply():
                return any(map(carries, program.children(node)))
            case program.Divide():
                return carries(node.numerator)
            case (
                program.Add()
                | program.Negate()
                | program.Sum()
                | program.Join(fill=None)
                | program.Cases()
                | program.ExpressionReference()
            ):
                return all(map(carries, program.children(node)))
        return False

    def adds_columns_alone(entry: object, dims: tuple[str, ...]) -> bool:
        for node in nodes_in(entry):
            if isinstance(node, program.CountComparison) and dimension in node.over:
                return False
            over_it = isinstance(node, program.Sum) and any(axis.dimension == dimension for axis in node.over)
            if over_it and (dimension in dims or not carries(node.operand)):
                return False
        return dimension not in dims[1:]

    entries = [*compiled.variables.values(), *compiled.constraints.values()]
    return (
        not compiled.sos
        and all(adds_columns_alone(entry, entry.dims) for entry in entries)
        and all(adds_columns_alone(p.where, ()) for p in compiled.parameters.values())
        and adds_columns_alone((compiled.objective, tuple(compiled.assumptions.values())), ())
    )


@in_memory()
def grown(standing: BuiltModel, added: BuiltModel, dimension: str) -> BuiltModel | None:
    """*standing* with the labels of *dimension* in *added*, which is the same spec over them and nothing else over it.

    What *standing* measured takes what *added* did. ``None``, with that as it
    was, where a condition the data settled in *standing* is another one in
    *added*, or where a table of pairs would have to be renumbered.
    """
    was, new, plan = standing.tables, added.tables, added.attached.plan
    assert plan is not None, 'the data of a built model is attached'
    atoms = {atom for condition, _ in plan.conditions for atom in condition.atoms}
    settled = added.attached.settled
    if any(settled.get(atom) != holds for atom, holds in standing.attached.settled.items() if atom in atoms):
        return None
    if was.qmatrix.height or new.qmatrix.height:
        return None
    over = {dimension} | {
        name
        for named in (standing.attached.program.parameters, standing.variables, standing.constraints)
        for name, entry in named.items()
        if dimension in entry.dims
    }
    columns = _MergedIndices.of(standing.variables, added.variables, dimension)
    rows = _MergedIndices.of(standing.constraints, added.constraints, dimension)
    if columns.at.size and (was.quad.height or new.quad.height):
        return None
    tables = _tables(was, new, columns, rows)
    joined = _JoinedLabels.of(standing.attached.dimensions[dimension], added.attached.dimensions[dimension])
    attached = _attached(standing.attached, added.attached, joined)
    _measure(standing.measured, added.measured, tables, attached, dimension)
    return replace(
        standing,
        attached=attached,
        variables=_placed(standing.variables, added.variables, InternalColumn.COL, joined),
        constraints=_placed(standing.constraints, added.constraints, InternalColumn.ROW, joined),
        tables=tables,
        maps={
            key: entry_map.at_columns(columns.of_standing)
            for key, entry_map in standing.maps.items()
            if standing.reads[key].structure_stands(over, over) and not (key[0] == 'objective' and columns.at.size)
        },
    )


@dataclass(frozen=True)
class _MergedIndices:
    """The indices there were and the added ones, in one order: each entry's added ones follow its own."""

    #: How many there were.
    size: int
    #: For each added index, the one there was that it comes before.
    at: Ints
    #: The merged index of each index of the added labels' own build, whether it is new or was there.
    of_added: Ints
    #: Whether each of those is new.
    is_new: np.ndarray[tuple[int], np.dtype[np.bool_]]

    @classmethod
    def of(cls, was: Mapping[str, Placement], added: Mapping[str, Placement], dimension: str) -> _MergedIndices:
        """The merge of two builds' entries, where one that is not over *dimension* has the same coordinates in both."""
        total = sum(p.height for p in added.values())
        places, is_new = np.empty(total, dtype=np.int64), np.empty(total, dtype=np.bool_)
        for name, placement in added.items():
            own, there = slice(placement.start, placement.start + placement.height), was[name]
            is_new[own] = dimension in placement.dims
            if dimension in placement.dims:
                places[own] = there.start + there.height
            else:
                assert placement.height == there.height, f'{name} reads {dimension} in a sum alone, which moves no row'
                places[own] = np.arange(there.start, there.start + there.height)
        at = places[is_new]
        places = places + np.searchsorted(at, places, side='right')
        places[is_new] = at + np.arange(at.size)
        return cls(sum(p.height for p in was.values()), at, places, is_new)

    @property
    def height(self) -> int:
        """How many there are now."""
        return self.size + self.at.size

    def of_standing(self, index: Ints) -> Ints:
        """The merged index of each *index* there was."""
        return index + np.searchsorted(self.at, index, side='right') if self.at.size else index

    def table(self, was: pl.DataFrame, added: pl.DataFrame) -> pl.DataFrame:
        """The rows of *was*, one per index there was, and the new ones of *added*, one per index of its build, in the merged order."""
        return _inserted(was, self.at, _taken(added, np.flatnonzero(self.is_new))) if self.at.size else was


def _inserted(was: pl.DataFrame, at: Ints, added: pl.DataFrame) -> pl.DataFrame:
    """*was* with each row of *added* before the row there at its place in *at*, which ascends."""
    stacked = was.clone().extend(added)
    if not at.size or at[0] == was.height:
        return stacked
    return stacked[np.insert(np.arange(was.height), at, was.height + np.arange(at.size))]


def _taken(table: pl.DataFrame, at: Ints) -> pl.DataFrame:
    """The rows of *table* at *at*, which ascends: *table* itself where that is all of them."""
    return table if at.size == table.height else table[at]


def _numbered(table: pl.DataFrame, index: InternalColumn, numbers: Ints) -> pl.DataFrame:
    """*table* with *numbers* as its column *index*, in the type that has.

    A query over a table of a few rows costs ten times what this does (#2513),
    and an update that adds a cut would be made of them.
    """
    at = table.get_column_index(index)
    return table.clone().replace_column(at, pl.Series(index, numbers).cast(table.dtypes[at]))


def _tables(was: SinkTables, new: SinkTables, columns: _MergedIndices, rows: _MergedIndices) -> SinkTables:
    """The sink tables of both builds in the merged orders of their *columns* and *rows*."""

    def entries(tables: SinkTables) -> tuple[Ints, Ints]:
        height = np.diff(tables.row_starts)
        return np.repeat(np.arange(height.size), height), tables.matrix[InternalColumn.COL].to_numpy().astype(np.int64)

    old_row, old_col = (merge.of_standing(index) for merge, index in zip((rows, columns), entries(was), strict=True))
    row, col = entries(new)
    kept = np.flatnonzero(rows.is_new[row] | columns.is_new[col])
    row, col = rows.of_added[row[kept]], columns.of_added[col[kept]]
    at = np.searchsorted(old_row * columns.height + old_col, row * columns.height + col)
    matrix = _inserted(
        _numbered(was.matrix, InternalColumn.COL, old_col) if columns.at.size else was.matrix,
        at,
        _numbered(_taken(new.matrix, kept), InternalColumn.COL, col),
    )
    sizes = np.bincount(old_row, minlength=rows.height) + np.bincount(row, minlength=rows.height)
    return replace(
        was,
        cols=columns.table(was.cols, new.cols),
        obj=_costs(was, new, columns),
        rows=_numbered(rows.table(was.rows, new.rows), InternalColumn.ROW, np.arange(rows.height)),
        matrix=matrix,
        row_starts=np.concatenate([np.zeros(1, dtype=np.int64), sizes.cumsum()]),
        column_count=columns.height,
        row_count=rows.height,
    )


def _costs(was: SinkTables, new: SinkTables, columns: _MergedIndices) -> pl.DataFrame:
    """``obj`` of both builds in the merged order of their *columns*."""
    if not columns.at.size:
        return was.obj
    index = InternalColumn.COL
    there = columns.of_standing(was.obj[index].to_numpy().astype(np.int64))
    col = new.obj[index].to_numpy()
    kept = np.flatnonzero(columns.is_new[col])
    return _numbered(was.obj, index, there).extend(_numbered(_taken(new.obj, kept), index, columns.of_added[col[kept]]))


@dataclass(frozen=True)
class _JoinedLabels:
    """The labels a dimension had and the added ones after them."""

    now: Dimension
    #: Where each of the two went, by which their columns are recoded into the type of them all.
    moves: tuple[Relabelling, Relabelling]

    @classmethod
    def of(cls, was: Dimension, added: Dimension) -> _JoinedLabels:
        """The dimension *was* with the labels of *added*."""
        had, more = (d.labels if d.encoding is None else d.labels.cast(pl.String) for d in (was, added))
        now = Dimension.of(was.name, had.clone().extend(more))
        return cls(
            now,
            (
                Relabelling(was.labels, now.labels.head(was.size)),
                Relabelling(added.labels, now.labels.slice(was.size)),
            ),
        )

    def rows(self, was: pl.LazyFrame, added: pl.LazyFrame) -> pl.DataFrame:
        """*was* and the rows of *added* after it."""
        tables = (was.pipe(collected), added.pipe(collected))
        if self.now.encoding is not None:
            tables = tuple(at_labels(t, {self.now.name: move}) for t, move in zip(tables, self.moves, strict=True))
        return tables[0].clone().extend(tables[1])


def _attached(was: AttachedSources, added: AttachedSources, joined: _JoinedLabels) -> AttachedSources:
    """The data of both builds, which differ in the labels of one dimension and in what is over it."""
    dimension = joined.now.name
    over = [name for name, p in was.program.parameters.items() if dimension in p.dims]
    parameters = {name: joined.rows(was.parameters[name], added.parameters[name]) for name in over}
    given = {
        name: joined.rows(_given(was, name), _given(added, name)).lazy()
        for name in over
        if name in was.given or name in added.given
    }
    tables = dict(was.tables)
    if dimension in tables:
        tables[dimension] = joined.rows(was.tables[dimension], added.tables[dimension]).lazy()
    return replace(
        was,
        dimensions={**was.dimensions, dimension: joined.now},
        tables=tables,
        parameters={**was.parameters, **{name: table.lazy() for name, table in parameters.items()}},
        parameter_rows={**was.parameter_rows, **{name: table.height for name, table in parameters.items()}},
        given={**was.given, **given},
        change=None,
    )


def _given(attached: AttachedSources, name: str) -> pl.LazyFrame:
    """The coordinates parameter *name* has a row at in the data."""
    dims = attached.program.parameters[name].dims
    return attached.given.get(name, attached.parameters[name].select(*dims))


def _placed(
    was: Mapping[str, Placement], added: Mapping[str, Placement], index: InternalColumn, joined: _JoinedLabels
) -> dict[str, Placement]:
    """Each entry where the merged order has it, one over the joined dimension with its added coordinates after its own."""
    placed: dict[str, Placement] = {}
    start = 0
    for name, placement in was.items():
        if joined.now.name in placement.dims:
            table = joined.rows(placement.table, added[name].table)
            table = _numbered(table, index, np.arange(start, start + table.height))
            dense = placement.dense and added[name].dense
            present = None if dense else Presence(table.lazy(), placement.dims)
            placed[name] = replace(placement, table=table.lazy(), start=start, height=table.height, present=present)
        else:
            placed[name] = renumbered(placement, index, start)
        start += placed[name].height
    return placed


def _measure(
    measured: Measured, added: Measured, tables: SinkTables, attached: AttachedSources, dimension: str
) -> None:
    """Take into *measured* what a build of both would have measured, each entry in the order the program declares it."""
    compiled = attached.program
    for name, count in added.omitted.items():
        if dimension in compiled.constraints[name].dims:
            measured.omitted[name] = measured.omitted.get(name, 0) + count
    measured.omitted = {name: measured.omitted[name] for name in compiled.constraints if name in measured.omitted}
    measured.sparse = attached.sparse_parameters()
    rows, columns = compiled.constraints, compiled.variables
    measured.coefficients = {n: _widest(measured.coefficients.get(n), added.coefficients.get(n)) for n in rows}
    measured.constant = {n: _widest(measured.constant.get(n), added.constant.get(n)) for n in rows}
    measured.bounds = {n: _widest(measured.bounds.get(n), added.bounds.get(n)) for n in columns}
    measured.objective_range = _widest(measured.objective_range, added.objective_range)
    measured.columns, measured.rows, measured.nonzeros = tables.column_count, tables.row_count, tables.matrix.height


def _widest(was: tuple[float, float] | None, added: tuple[float, float] | None) -> tuple[float, float] | None:
    """The range that covers both."""
    if was is None or added is None:
        return was or added
    return min(was[0], added[0]), max(was[1], added[1])
