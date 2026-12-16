"""A solve's ``lazy=`` hook: the incumbent handed to the caller, and the rows it returns built into rows a solver adds.

The caller returns rows of the model's own tables, never a row of the
matrix, so the engine builds them as it builds every row: the model is built
again with them appended, and the rows that build gained are the lazy rows.
A solver adds rows during its search and nothing else, so a build that
changes a column, the objective or a row it already had is refused.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np
import polars as pl

from specsolve._answer import SolveStatus
from specsolve._collect import collected
from specsolve._names import InternalColumn, PublicColumn
from specsolve._sinks.solver import LazyRows, SolveAnswer
from specsolve._sources import refuse_unknown_sources
from specsolve.errors import SpecsolveError

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

    from mathspec.program import Program

    from specsolve._answer.result import Result
    from specsolve._clock import Clock
    from specsolve._engine.assembly import BuiltModel
    from specsolve._engine.conditions import Placement
    from specsolve._inputs import Source
    from specsolve._sinks.tables import SinkTables


@dataclass
class Lazy:
    """One solve's ``lazy=`` hook, between the solver's search and the caller.

    Each call reads the incumbent off the build the solve was handed, so the
    columns must stay as they were, and compares the new build with the last
    one, so a row is added once. The solve's clock laps each step of a call:
    reading the incumbent as ``readback``, building again as ``tidy``,
    ``attach`` and ``build``. The hook's own time is on no lap, so a model it
    solves is timed once, on that model's clock.
    """

    program: Program
    #: The build the solve was handed, whose columns every later build must keep.
    standing: BuiltModel
    hook: Callable[[Result], Mapping[str, Source]]
    #: The model built again from tidy tables, lapped on *clock*.
    build: Callable[[Mapping[str, pl.DataFrame]], BuiltModel]
    #: An incumbent read as a [`Result`][] of *standing*.
    read: Callable[[SolveAnswer], Result]
    #: The tidy tables with every row returned so far appended.
    grown: dict[str, pl.DataFrame]
    clock: Clock
    last: BuiltModel | None = None
    #: Per constraint, the coordinates of each row added, in the order added.
    added: dict[str, list[pl.DataFrame]] = field(default_factory=dict)

    def __call__(self, primal: np.ndarray, objective: float, bound: float | None) -> LazyRows | None:
        """The rows the hook returns at this incumbent, or ``None`` where it returns none.

        An incumbent carries no output, so its activity, which a solver's
        callback does not give, is never read and is left ``nan``.

        Raises:
            DataError: A returned name the spec does not declare, or rows
                attaching refuses, as a repeated coordinate.
            SpecsolveError: Rows that would change a column, the objective, a
                row the model has, or add a quadratic row.
        """
        self.clock.lap('solve')
        tables = self.standing.tables
        incumbent = self.read(
            SolveAnswer(
                SolveStatus('suboptimal', 'an incumbent the search has not accepted yet'),
                objective,
                pl.Series(PublicColumn.VALUE, primal, dtype=pl.Float64),
                None,
                pl.Series(PublicColumn.VALUE, np.full(tables.row_count, np.nan)),
                dual_bound=bound,
            )
        )
        self.clock.lap('readback')
        returned = self.hook(incumbent)
        self.clock.start()
        if not returned:
            return None
        refuse_unknown_sources(self.program, returned)
        grown = {**self.grown, **{name: _appended(self.grown[name], rows, name) for name, rows in returned.items()}}
        built = self.build(grown)
        _refuse_other_columns(self.standing, built)
        rows = self._new_rows(self.last or self.standing, built)
        self.grown, self.last = grown, built
        self.clock.lap('build')
        return rows

    def coordinates(self) -> dict[str, pl.DataFrame]:
        """Per constraint the solve added a row to, the coordinates of each, in the order added."""
        return {name: pl.concat(found) for name, found in self.added.items()}

    def _new_rows(self, before: BuiltModel, after: BuiltModel) -> LazyRows:
        """The rows *after* has and *before* had not, once each row *before* had is the same in *after*."""
        rows: list[pl.Series] = []
        for name, placement in after.constraints.items():
            was, now = _keyed(before.tables, before.constraints[name]), _keyed(after.tables, placement)
            keys = [column for column in now[0].columns if column not in _ROW_CONTENT]
            kept = [table.join(was[0].select(keys), on=keys, how='semi') for table in now]
            if any(not _same(left, right) for left, right in zip(was, kept, strict=True)):
                raise SpecsolveError(
                    f"the rows lazy= returned at an incumbent change constraint '{name}''s rows already in the "
                    f'model, and a solver only adds rows during its search. Return rows of parameters that only '
                    f'new coordinates of a constraint read, and labels of a dimension only that constraint is over.'
                )
            new = now[0].join(was[0].select(keys), on=keys, how='anti').sort(InternalColumn.ROW)
            if new.height == 0:
                continue
            if (new[InternalColumn.ROW] >= after.tables.linear_row_count).any():
                raise SpecsolveError(
                    f"the rows lazy= returned at an incumbent add rows to quadratic constraint '{name}', and a "
                    f'solver adds only a linear row during its search.'
                )
            self.added.setdefault(name, []).append(new.select(keys))
            rows.append(new[InternalColumn.ROW])
        return _csr(after.tables, pl.concat(rows).sort().to_numpy() if rows else np.empty(0, dtype=np.int64))


_ROW_CONTENT = frozenset({InternalColumn.ROW, InternalColumn.SENSE, InternalColumn.CONSTANT})


def _appended(table: pl.DataFrame, rows: Source, name: str) -> pl.DataFrame:
    """*rows* below tidy *table*: a table matched by column name, or a sequence of a dimension's labels."""
    given = rows if isinstance(rows, pl.DataFrame) else pl.DataFrame({name: list(rows)})  # pyrefly: ignore[bad-argument-type] — a dimension's labels are a sequence
    return pl.concat([table, given], how='diagonal_relaxed')


def _refuse_other_columns(standing: BuiltModel, built: BuiltModel) -> None:
    """Refuse *built* where a column, a bound or the objective differs from *standing*'s: the incumbent is read off *standing*.

    A set is over a variable's columns, so it moves only where they do.
    """
    was, now = standing.tables, built.tables
    changed = []
    if was.column_count != now.column_count or any(
        not collected(standing.variables[name].table).equals(collected(placement.table))
        for name, placement in built.variables.items()
    ):
        changed.append('the columns')
    else:
        before, after = was.dense_columns(float('inf')), now.dense_columns(float('inf'))
        if (
            any(
                not np.array_equal(getattr(before, part), getattr(after, part))
                for part in ('lb', 'ub', 'cost', 'integral')
            )
            or was.objective_constant != now.objective_constant
            or not _sorted(was.quad).equals(_sorted(now.quad))
        ):
            changed.append('the bounds or the objective')
    if changed:
        raise SpecsolveError(
            f'the rows lazy= returned at an incumbent change {" and ".join(changed)}, and a solver only adds rows '
            f'during its search. Return rows of parameters that only a constraint reads, and labels of a '
            f'dimension no variable is over.'
        )


def _sorted(table: pl.DataFrame) -> pl.DataFrame:
    """*table* in the order of all its columns, for a table with no order contract."""
    return table.sort(table.columns)


def _keyed(tables: SinkTables, placement: Placement) -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame]:
    """One constraint's rows, coefficients and quadratic coefficients, each keyed by coordinate rather than row index.

    The first holds ``ROW`` too, which is where the constraint's rows are in
    this build and not part of what a row is.
    """
    lo, hi = placement.start, placement.start + placement.height
    index = collected(placement.table)
    in_block = pl.col(InternalColumn.ROW).is_between(lo, hi, closed='left')
    rows = index.join(tables.rows.filter(in_block), on=InternalColumn.ROW, how='left')
    matrix = index.join(tables.matrix_chunk(lo, hi), on=InternalColumn.ROW).drop(InternalColumn.ROW)
    quadratic = index.join(tables.qmatrix.filter(in_block), on=InternalColumn.ROW).drop(InternalColumn.ROW)
    return rows, matrix, quadratic


def _same(was: pl.DataFrame, now: pl.DataFrame) -> bool:
    """Whether two keyed tables of one constraint hold the same content, ``ROW`` aside.

    A number is compared within 1e-12 relative, as
    [`keeps`][specsolve._sinks.solver.Solver.keeps] compares one: a
    coefficient summed in another order moves in its last bits.
    """
    if was.height != now.height:
        return False
    content = [column for column in was.columns if column != InternalColumn.ROW]
    numbers = [column for column in content if was.schema[column].is_float()]
    keys = [column for column in content if column not in numbers]
    left, right = was.select(content).sort(keys), now.select(content).sort(keys)
    return left.select(keys).equals(right.select(keys)) and all(
        np.allclose(left[column].to_numpy(), right[column].to_numpy(), rtol=1e-12, atol=0.0, equal_nan=True)
        for column in numbers
    )


def _csr(tables: SinkTables, at: np.ndarray) -> LazyRows:
    """Rows *at* of *tables*, sorted, as [`LazyRows`][]."""
    starts = tables.row_starts
    spans = [np.arange(starts[row], starts[row + 1]) for row in at]
    taken = np.concatenate(spans) if spans else np.empty(0, dtype=np.int64)
    dense = tables.dense_rows(float('inf'))
    return LazyRows(
        starts=np.concatenate([[0], np.cumsum([span.size for span in spans])]).astype(np.int64),
        cols=tables.matrix[InternalColumn.COL].to_numpy()[taken],
        coefficients=tables.matrix[InternalColumn.COEFFICIENT].to_numpy()[taken],
        sense=dense.sense[at],
        constant=dense.constant[at],
    )
