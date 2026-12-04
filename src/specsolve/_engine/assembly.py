"""One build: every entry into rows of the model tables a sink drains.

[`build`][] is the whole of it. The variable and constraint index tables fill
during a build, because an entry built later reads what earlier ones produced.
"""

from __future__ import annotations

import math
import threading
from concurrent.futures import Future, ThreadPoolExecutor
from contextvars import copy_context
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, ParamSpec, TypeVar, get_args

import numpy as np
import polars as pl
from mathspec import program

from specsolve import _sinks as sinks
from specsolve._answer.result import Diagnostics
from specsolve._collect import collected, in_memory
from specsolve._engine import coverage, indices
from specsolve._engine.queries import QueryBuilder
from specsolve._engine.scope import Scope, join_on
from specsolve._engine.specialize import is_empty
from specsolve._engine.terms import Term, presences_of
from specsolve._names import COEFF, COL, COL_2, COL_L, COL_R, CONSTANT, ROW
from specsolve._sinks.tables import SENSE

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

    from mathspec.program import ObjectiveSense
    from polars._typing import PolarsDataType

    from specsolve._attached import AttachedSources
    from specsolve._clock import Lap, Step


#: The most columns or rows a model may reach for its build to collect in memory.
IN_MEMORY_REACH = 250_000

_Built = TypeVar('_Built')
_Args = ParamSpec('_Args')

#: One constraint's ``rows``, its share of the matrix, and its quadratic share.
#: How many constraints, and the objective, build at once. Each also runs its
#: queries on polars' own pool, and on four cores eight keep it busier than four.
_WORKERS = 8

#: A constraint's ``rows``, its share of the matrix, its quadratic share, and how
#: many rows it holds, all numbered from zero.
_ConstraintShare = tuple[pl.DataFrame, pl.DataFrame | None, pl.DataFrame | None, int]

#: A constraint's share laid out by row, as [`Assembly._laid_out`][] leaves it:
#: its ``rows``, its matrix's columns and coefficients in row order, each row's
#: first coefficient and one past the last, its quadratic share, and its height.
_LaidOut = tuple[pl.DataFrame, pl.DataFrame, np.ndarray[tuple[int, ...], np.dtype[np.int64]], pl.DataFrame | None, int]

#: The tables a sink reads, as schemas.
_COLS = ('lb', 'ub', 'vtype')
_OBJ = (COL, COEFF)
_BY_ROW = (COL, COEFF)
_QUAD = (COL_L, COL_R, COEFF)
_ROWS = (ROW, 'sense', 'rhs')
_MATRIX = (ROW, COL, COEFF)
_QMATRIX = (ROW, COL_L, COL_R, COEFF)
_SOS = ('set', 'type', COL, 'weight')

#: The dtype of each of those columns. ``COL``, ``set`` and ``weight`` are the
#: solver's ``Int32``; a row index stays ``Int64``, a position in the full
#: coordinate product, which can pass 2^31.
_DTYPES = {
    COL: pl.Int32, ROW: pl.Int64,
    'lb': pl.Float64, 'ub': pl.Float64, 'rhs': pl.Float64, COEFF: pl.Float64,
    'sense': SENSE, 'vtype': pl.Enum(get_args(program.VariableDomain)),
    'set': pl.Int32, 'type': pl.UInt8, 'weight': pl.Int32,
    COL_L: pl.Int32, COL_R: pl.Int32,
}  # fmt: skip


@dataclass
class Measured:
    """What one build measured about itself, and a rebuild replaces wholesale.

    It outlives ``close()``, so it holds counts and small tables, never a read
    of the model. Most of it is written as measured, so a build that raises
    still reports what it got to.
    """

    #: ``name -> (coordinates, rows)`` for each parameter attached short of the
    #: coordinates its dimensions reach.
    sparse: dict[str, tuple[int, int]] = field(default_factory=dict)
    #: ``name -> rows not built``, because every term they had vanished.
    omitted: dict[str, int] = field(default_factory=dict)
    #: ``name -> (smallest, largest)`` coefficient magnitude, per constraint.
    coefficients: dict[str, tuple[float, float]] = field(default_factory=dict)
    #: ``name -> (smallest, largest)`` bound magnitude, per variable.
    bounds: dict[str, tuple[float, float]] = field(default_factory=dict)
    #: ``name -> (smallest, largest)`` right-hand-side magnitude, per
    #: constraint, over the rows that survived.
    rhs: dict[str, tuple[float, float]] = field(default_factory=dict)
    objective_range: tuple[float, float] | None = None
    columns: int = 0
    rows: int = 0
    nonzeros: int = 0

    def diagnostics(self) -> Diagnostics:
        """What the build did that the answer does not show, as the tables a caller reads."""
        return Diagnostics(
            omissions=_per_name('constraint', self.omitted, rows_not_built=pl.UInt32),
            coefficient_range=_per_name('constraint', self.coefficients, smallest=pl.Float64, largest=pl.Float64),
            bound_range=_per_name('variable', self.bounds, smallest=pl.Float64, largest=pl.Float64),
            rhs_range=_per_name('constraint', self.rhs, smallest=pl.Float64, largest=pl.Float64),
            sparse_parameters=_per_name(
                'parameter',
                {name: (reach, rows, reach - rows) for name, (reach, rows) in self.sparse.items()},
                coordinates=pl.UInt64,
                rows=pl.UInt64,
                missing=pl.UInt64,
            ),
            objective_range=self.objective_range,
        )


def _per_name(kind: str, measured: Mapping[str, object], **columns: PolarsDataType) -> pl.DataFrame:
    """One [`Diagnostics`][specsolve._answer.result.Diagnostics] table: a row per name in *measured*, in build order.

    *kind* names the first column, and the remaining *columns* carry each
    value in order — a scalar for one column, a tuple for several.
    """
    names = list(measured)
    values = [v if isinstance(v, tuple) else (v,) for v in measured.values()]
    schema = {kind: pl.String, **columns}
    return pl.DataFrame(
        {kind: names, **{column: [v[i] for v in values] for i, column in enumerate(columns)}}, schema=schema
    )


@dataclass(frozen=True)
class BuiltModel:
    """One build's product: the tables a sink drains, and what reads it back."""

    program: program.Program
    attached: AttachedSources
    #: One [`Indexed`][specsolve._engine.indices.Indexed] per
    #: entry, one map per index space: a variable and a constraint may share a name.
    variables: dict[str, indices.Indexed]
    constraints: dict[str, indices.Indexed]
    tables: sinks.SinkTables


def build(attached: AttachedSources, measured: Measured, lap: Lap) -> BuiltModel:
    """Build every entry of the program *attached* holds into the model tables.

    That program is the one [`attach`][specsolve._engine.attaching.attach]
    specialized to what the data settled, and the model this returns holds it.
    A build that raises returns no model rather than half of one.

    Args:
        attached: The data and its program, as [`attach`][specsolve._engine.attaching.attach] returns them.
        measured: Where the build writes what it measures about itself, as it
            measures it, so a build that raises still reports what it got to.
        lap: Ends a lap of ``build`` at each step, one per entry.
    """
    measured.sparse = short_parameters(attached.program, attached)
    return Assembly(attached.program, attached, measured, lap).run()


class Assembly:
    """One build in progress: the mutable half, discarded once [`run`][] has frozen it."""

    def __init__(
        self,
        program: program.Program,
        attached: AttachedSources,
        measured: Measured,
        lap: Lap,
    ) -> None:
        """Start a build of *program*, the one *attached* holds."""
        self.program = program
        self.lap = lap
        self.attached = attached
        self.measured = measured
        self.variables: dict[str, indices.Indexed] = {}
        self.constraints: dict[str, indices.Indexed] = {}
        self.scope = Scope(program, attached, self.variables)
        self.builder = QueryBuilder(self.scope, builds=True)
        self.n_cols = 0
        self.n_rows = 0
        self.n_nonzeros = 0
        #: How many special-ordered sets have been numbered, contiguous ``0..n-1`` across the model.
        self.n_sets = 0
        self.quad: pl.DataFrame | None = None
        self.obj_const = 0.0
        self.obj_sense: ObjectiveSense | None = None
        self._empty_tables = {}
        self._empty_tables_lock = threading.Lock()

    def run(self) -> BuiltModel:
        """Build every entry, then freeze what they produced.

        Quadratic constraints build last, so their rows are a contiguous tail
        a sink takes as a slice; the sort is stable, so file order survives in
        each half. The matrix and ``rows`` leave in ``(row, col)`` order, as
        ``SinkTables`` promises its sinks. A build whose [`_reach`][] is at most
        [`IN_MEMORY_REACH`][] collects [`in_memory`][].

        The constraints and the objective build at once, [`_WORKERS`][] at a
        time, once every variable holds its columns: each constraint numbers
        its rows from zero and lays its matrix out by row ([`_laid_out`][]),
        and [`_numbered`][] moves them, in order, to follow the rows before
        them. A build that raises raises the first error in
        that order, as one entry after another would.
        """
        with in_memory(self._reach() <= IN_MEMORY_REACH):
            cols = [
                self._timed('variable', name, self._build_variable, name, v)
                for name, v in self.program.variables.items()
            ]
            sets = [
                self._timed('sos', name, self._build_sos, s, self.program.variables[s.variable])
                for name, s in self.program.sos.items()
            ]
            ordered = sorted(self.program.constraints.items(), key=lambda item: declares_quadratic(item[1]))
            o = self.program.objective
            pool = ThreadPoolExecutor(max_workers=_WORKERS)
            try:
                shares = [pool.submit(copy_context().run, self._laid_out, name, c) for name, c in ordered]
                pending = None if o is None else pool.submit(copy_context().run, self._build_objective, o)
                built = [
                    self._timed('constraint', name, self._numbered, name, share)
                    for (name, _), share in zip(ordered, shares, strict=True)
                ]
                objective = None if pending is None else self._timed('objective', None, pending.result)
            finally:
                pool.shutdown(cancel_futures=True)

        matrix = _stack([m for _, m, _, _ in built], _BY_ROW).rechunk()
        matrix_starts = np.concatenate([*(s for _, _, s, _ in built), np.array([matrix.height], dtype=np.int64)])
        self.lap('build', 'matrix', None)
        self.measured.columns = self.n_cols
        self.measured.rows = self.n_rows
        self.measured.nonzeros = matrix.height
        tables = sinks.SinkTables(
            cols=_stack(cols, _COLS),
            obj=_stack([objective] if objective is not None else [], _OBJ),
            quad=_stack([] if self.quad is None else [self.quad], _QUAD),
            qmatrix=indices.in_position_order(_stack([q for _, _, _, q in built if q is not None], _QMATRIX), ROW),
            rows=indices.in_position_order(_stack([r for r, _, _, _ in built], _ROWS), ROW),
            matrix=matrix,
            sos=_stack(sets, _SOS),
            row_starts=matrix_starts,
            column_count=self.n_cols,
            row_count=self.n_rows,
            objective_sense=self.obj_sense,
            objective_constant=self.obj_const,
        )
        model = BuiltModel(self.program, self.attached, self.variables, self.constraints, tables)
        self.lap('build', 'sink_tables', None)
        return model

    def _timed(
        self, step: Step, entry: str | None, build: Callable[_Args, _Built], *args: _Args.args, **kwargs: _Args.kwargs
    ) -> _Built:
        """*build* on *args*, then a lap of the build as *step* of *entry*, even if it raises.

        A variable's or a set's seconds are its own. A constraint and the
        objective build at once ([`run`][]), and their laps are taken in order
        as each is handed over, so their seconds are how long the build waited
        for it after the one before it.
        """
        try:
            return build(*args, **kwargs)
        finally:
            self.lap('build', step, entry)

    def _numbered(
        self, name: str, share: Future[_LaidOut]
    ) -> tuple[pl.DataFrame, pl.DataFrame, np.ndarray[tuple[int, ...], np.dtype[np.int64]], pl.DataFrame | None]:
        """Constraint *name*'s *share*, its rows moved from zero to follow the rows numbered before it.

        Its row starts move past the coefficients before it, and lose the
        one past its last, which is the next share's first. Called in
        [`run`][]'s order, so it also moves what the build measured of *name*
        behind the constraints before it: a measurement is written as its
        constraint finishes, and the diagnostics list them in build order.
        """
        rows, matrix, starts, qmatrix, height = share.result()
        offset, held = self.n_rows, self.constraints[name]
        self.n_rows = offset + height
        starts = starts[:-1] + self.n_nonzeros
        self.n_nonzeros += matrix.height
        _to_the_end(self.measured.omitted, name)
        _to_the_end(self.measured.coefficients, name)
        _to_the_end(self.measured.rhs, name)
        if not offset:
            return rows, matrix, starts, qmatrix
        moved = pl.col(ROW) + offset
        self.constraints[name] = indices.Indexed(held.table.with_columns(moved), offset, held.height)
        return rows.with_columns(moved), matrix, starts, None if qmatrix is None else qmatrix.with_columns(moved)

    def _laid_out(self, name: str, c: program.Constraint) -> _LaidOut:
        """Constraint *name* built, its matrix share laid out by row where it was built.

        A share's row starts need nothing from another share, so each worker
        finds its own, and the matrix ``ROW`` column never leaves it. The
        share is in row order as [`_matrix_share`][] leaves it.
        """
        rows, matrix, qmatrix, height = self._build_constraint(name, c)
        if matrix is None:
            return rows, _stack([], _BY_ROW), np.zeros(height + 1, dtype=np.int64), qmatrix, height
        return rows, matrix.select(COL, COEFF), _row_starts(matrix, height), qmatrix, height

    def _reach(self) -> int:
        """The columns or the rows the model would have with no ``where``, whichever is more: known before the build.

        A constraint over dimensions no variable spans has more rows than there are
        columns, so the rows count too.
        """
        sizes = {d: held.size for d, held in self.attached.dimensions.items()}
        return max(
            sum(math.prod(sizes[d] for d in declared.dims) for declared in entries.values())
            for entries in (self.program.variables, self.program.constraints)
        )

    def _matrix_share(
        self, tables: list[pl.LazyFrame], name: str, *expressions: program.Expression
    ) -> tuple[pl.DataFrame, pl.Series]:
        """One constraint's share: in ``(row, col)`` order, repeated cells summed.

        The stack is sorted in the query that joins its terms, not once it is
        collected, on one integer ordered as ``(row, col)`` is while the row and
        column counts multiply under 2^63; [`_collapsed`][] probes the order
        either way and sorts what arrives out of it.

        Returns:
            The share, and the rows that had any term, read before the prune: a
            row whose every coefficient is zero is not a row with no terms.
        """
        cell = pl.col(ROW) * self.n_cols + pl.col(COL).cast(pl.Int64)
        stacked = pl.concat(tables).sort(cell).pipe(collected)
        coverage.refuse_null_coefficients(stacked, name, *expressions)
        share, dropped = _collapsed(stacked, (ROW, COL), ordered=True)
        return share, stacked.get_column(ROW).unique() if dropped else _ordered_rows(share)

    # ------------------------------------------------------------------
    # entries
    # ------------------------------------------------------------------

    def _build_variable(self, name: str, v: program.Variable) -> pl.DataFrame:
        """One variable's indexed table, and its share of ``cols``.

        The share leaves in index order: ``cols`` carries no ``COL``, so a row's
        position is its solver column index. The bounds are collected in memory:
        they are parameters looked up onto column indices already in memory, and polars
        2.0's streaming engine runs that ordered join 4.6 to 5.5 times slower
        than its in-memory one on the nodal benchmark at sizes m and l (#1857).
        """
        start = self.n_cols
        if is_empty(v, self.attached):
            indexed = self._empty_table(v.dims, COL)
        else:
            indexed = indices.table(self.scope, v.dims, v.where, COL, start)
        self.n_cols = start + indexed.height
        self.variables[name] = indices.Indexed(indexed.lazy(), start, indexed.height)
        if not indexed.height:
            return _stack([], _COLS)

        lb, ub = pl.col('lb').cast(pl.Float64), pl.col('ub').cast(pl.Float64)
        if v.domain != 'continuous':
            lb, ub = _whole(lb, lb.ceil()), _whole(ub, ub.floor())
        with in_memory():
            bounds = self.builder.bounds(indexed.lazy(), name, v).select(COL, lb.alias('lb'), ub.alias('ub'))
            bounded = indices.in_position_order(bounds.pipe(collected), COL)
        cols = bounded.select('lb', 'ub', pl.lit(v.domain, dtype=_DTYPES['vtype']).alias('vtype'))

        if (spread := _magnitude_range(bounded, 'lb', 'ub')) is not None:
            self.measured.bounds[name] = spread
        return cols

    def _build_sos(self, s: program.Sos, v: program.Variable) -> pl.DataFrame:
        """One entry's sets as ``(set, type, col, weight)``, over *v*.

        A set and a weight are the two halves of a coordinate's row-major
        position, split at the ``along`` dimension; a variable with a condition
        renumbers the sets contiguously. The stream leaves grouped by set and
        ascending in weight, so a sink reads a set's edges off the neighbouring
        row.
        """
        held = self.variables[s.variable]
        sizes = {d: held.size for d, held in self.scope.data.dimensions.items()}
        stride = math.prod(sizes[d] for d in v.dims[v.dims.index(s.along) + 1 :])
        span = sizes[s.along] * stride

        if v.where is None:
            table = pl.select(pl.int_range(held.height, dtype=pl.Int64).alias('#position')).lazy()
            place, col = pl.col('#position'), (pl.col('#position') + held.start)
        else:
            table = held.table
            place, col = self.scope.row_major(v.dims, self.scope.position_of), pl.col(COL)
        placed = table.select(
            ((place // span) * stride + place % stride).alias('#set position'),
            ((place // stride) % sizes[s.along] + 1).cast(_DTYPES['weight']).alias('weight'),
            col.cast(_DTYPES[COL]).alias(COL),
        ).pipe(collected)

        position = pl.col('#set position')
        grouped = placed if placed.get_column('#set position').is_sorted() else placed.sort('#set position', 'weight')
        contiguous = position if v.where is None else (position != position.shift(1)).fill_null(True).cum_sum() - 1
        built = grouped.select(
            (contiguous + self.n_sets).cast(_DTYPES['set']).alias('set'),
            pl.lit(s.sos_type, dtype=_DTYPES['type']).alias('type'),
            COL,
            'weight',
        )
        if built.height:
            self.n_sets = built.item(-1, 'set') + 1
        return built

    def _build_constraint(self, name: str, c: program.Constraint) -> _ConstraintShare:
        """One constraint as its ``rows``, its share of the matrix, its quadratic share, and its height, rows from zero.

        The [`coverage`][] checks run in its table's order, before an aggregate
        can hide a hole. A row is built where either matrix has a term, and the
        entry's index narrows to the rows that survived. A constraint whose
        ``where`` admits no row has no query built. One without a ``where`` is
        indexed only once the presences that narrow it are known, so a sparse
        absence never meets the full product of its dimensions. Its rows leave
        in row order, which the joins of the constant side do not keep: sorted
        here, one entry at a time, the stack of every entry's rows needs no sort.
        """
        if is_empty(c, self.attached):
            return self._without_a_row(name, self._empty_table(c.dims, ROW))
        admitted = None if c.where is None else indices.table(self.scope, c.dims, c.where, ROW, 0)
        if admitted is not None and not admitted.height:
            return self._without_a_row(name, admitted)
        admits = declares_quadratic(c)
        lhs = self.builder.expression(c.lhs, f"constraint '{name}' lhs", admits_quadratic=admits)
        rhs = self.builder.expression(c.rhs, f"constraint '{name}' rhs", admits_quadratic=admits)
        linear = [(p, 1.0) for p in lhs.linear] + [(p, -1.0) for p in rhs.linear]
        quadratic = [(p, 1.0) for p in lhs.quadratic] + [(p, -1.0) for p in rhs.quadratic]
        constant = [(p, 1.0) for p in rhs.constant] + [(p, -1.0) for p in lhs.constant]
        presences = presences_of([p for p, _ in (*linear, *quadratic, *constant)])
        if admitted is None:
            indexed = indices.table(self.scope, c.dims, None, ROW, 0, presences)
        elif presences:
            indexed = indices.narrowed_by(admitted, c.dims, ROW, 0, presences)
        else:
            indexed = admitted
        if presences:
            declared = (
                math.prod(self.attached.dimensions[d].size for d in c.dims) if admitted is None else admitted.height
            )
            if declared > indexed.height:
                self.measured.omitted[name] = self.measured.omitted.get(name, 0) + declared - indexed.height
        table = indexed.lazy()
        self.constraints[name] = indices.Indexed(table, 0, indexed.height)

        subject = f"constraint '{name}'"
        coverage.refuse_null_constants(
            coverage.narrowed_to_rows(table, [p for p, _ in constant]),
            program.parameters_of(*coverage.divisors_of(c.lhs, c.rhs)),
            subject,
        )
        rows = indices.in_position_order(coverage.constant_side(self.scope, table, constant, c, subject), ROW)

        if not linear and not quadratic:
            none = pl.Series(ROW, [], dtype=_DTYPES[ROW])
            rows, _, _, height = self._drop_termless_rows(name, rows, _stack([], _MATRIX), None, none)
            return rows, None, None, height

        tables = []
        dense = c.where is None and not presences
        for p, sign in linear:
            if dense and set(p.dims) == set(c.dims):
                placed = p.table.with_columns(self._dense_row(c.dims).alias(ROW))
            else:
                placed = join_on(table, p.table, p.dims, 'inner')
            tables.append(
                placed.select(
                    ROW,
                    pl.col(COL).cast(_DTYPES[COL]).alias(COL),
                    (sign * pl.col(COEFF)).cast(pl.Float64).alias(COEFF),
                )
            )
        matrix, term_rows = (
            self._matrix_share(tables, subject, c.lhs, c.rhs)
            if tables
            else (_stack([], _MATRIX), pl.Series(ROW, [], dtype=_DTYPES[ROW]))
        )
        qmatrix, quadratic_rows = self._quadratic_share(table, quadratic, name, c)
        if qmatrix is not None:
            term_rows = pl.concat([term_rows, quadratic_rows]).unique()
        rows, matrix, qmatrix, height = self._drop_termless_rows(name, rows, matrix, qmatrix, term_rows)
        spread = _magnitude_range(matrix, COEFF)
        if spread is not None:
            self.measured.coefficients[name] = spread
        if (sides := _magnitude_range(rows, 'rhs')) is not None:
            self.measured.rhs[name] = sides
        return rows, matrix, qmatrix, height

    def _empty_table(self, dims: tuple[str, ...], index: str) -> pl.DataFrame:
        """What an empty entry gets in place of its indexed table: its columns, no rows.

        One per dimensions and index column, shared, since building it is most
        of what such an entry costs. Constraints build at once, so the first
        to ask builds it under a lock and the others wait for it.
        """
        with self._empty_tables_lock:
            if (dims, index) not in self._empty_tables:
                self._empty_tables[dims, index] = indices.nothing(self.scope, dims, index)
            return self._empty_tables[dims, index]

    def _without_a_row(self, name: str, indexed: pl.DataFrame) -> _ConstraintShare:
        """A constraint that holds no row, with no query built for its terms.

        Its terms could only narrow its rows further, so querying them would
        change nothing but the cost: each query planned costs a fixed
        time that an entry without a row never earns back.
        """
        self.constraints[name] = indices.Indexed(indexed.lazy(), 0, 0)
        return _stack([], _ROWS), None, None, 0

    def _dense_row(self, dims: tuple[str, ...]) -> pl.Expr:
        """The row a coordinate lands on in an entry indexed over the whole product of *dims* from zero.

        Such an entry numbers its rows row-major over the positions
        ([`indices.table`][specsolve._engine.indices.table]), so a term
        computes its row from its own coordinate rather than joining the entry's rows.
        [`tidy_sources`][specsolve._sources.tidy_sources] admits no label outside its dimension, so every coordinate a
        term carries is a row of the entry, as the join would find.
        """
        return self.scope.row_major(dims, self.scope.position_of)

    def _quadratic_share(
        self, table: pl.LazyFrame, quadratic: list[tuple[Term, float]], name: str, c: program.Constraint
    ) -> tuple[pl.DataFrame | None, pl.Series]:
        """One constraint's quadratic coefficients as ``(row, col_l, col_r, coeff)``, in that order.

        Pairs are ordered by column index for [`_objective_quadratic`][]'s
        reason.

        Returns:
            The share, ``None`` without a quadratic term, and the rows that had
            any quadratic term, read before the prune as
            [`_matrix_share`][] reads its own.
        """
        if not quadratic:
            return None, pl.Series(ROW, [], dtype=_DTYPES[ROW])
        tables = [
            join_on(table, p.table, p.dims, 'inner').select(
                ROW,
                *_ordered_pair(),
                (sign * pl.col(COEFF)).cast(pl.Float64).alias(COEFF),
            )
            for p, sign in quadratic
        ]
        stacked = pl.concat(tables).pipe(collected)
        coverage.refuse_null_coefficients(stacked, f"constraint '{name}'", c.lhs, c.rhs)
        share, dropped = _collapsed(stacked, (ROW, COL_L, COL_R), ordered=True)
        return share, (stacked if dropped else share).get_column(ROW).unique()

    def _drop_termless_rows(
        self,
        name: str,
        rows: pl.DataFrame,
        matrix: pl.DataFrame,
        qmatrix: pl.DataFrame | None,
        kept: pl.Series,
    ) -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame | None, int]:
        """Rows that kept no variable term are not built, and the entry's rows close up.

        *kept* is read before zeros are pruned, so a row whose every term is
        zero stays: ``0 >= 10`` is infeasible. Survivors renumber from zero,
        because the dual read-back reads an entry's rows by position. Every row either
        share holds is in *kept*, so each of its coefficients moves with its row.
        """
        if kept.len() == rows.height:
            return rows, matrix, qmatrix, rows.height

        surviving = rows.filter(pl.col(ROW).is_in(kept)).sort(ROW)
        renumber = surviving.select(ROW).with_row_index('__new__')
        self.measured.omitted[name] = self.measured.omitted.get(name, 0) + rows.height - surviving.height
        remap = dict(zip(renumber.get_column(ROW), renumber.get_column('__new__'), strict=True))
        rows = surviving.with_columns(pl.col(ROW).replace_strict(remap))
        matrix = matrix.with_columns(pl.col(ROW).replace_strict(remap))
        if qmatrix is not None:
            qmatrix = qmatrix.with_columns(pl.col(ROW).replace_strict(remap))
        kept_table = (
            self.constraints[name].table.filter(pl.col(ROW).is_in(kept)).with_columns(pl.col(ROW).replace_strict(remap))
        )
        self.constraints[name] = indices.Indexed(kept_table, 0, surviving.height)
        return rows, matrix, qmatrix, surviving.height

    def _build_objective(self, o: program.Objective | None) -> pl.DataFrame | None:
        """The objective as ``(col, coeff)``, or ``None`` if it has no terms.

        With no objective declared the sense stays ``min`` and the constant
        ``0``. Rows landing on one column are summed here, because the sink tables'
        scatter keeps only the last write.
        """
        if o is None:
            return None
        terms = self.builder.expression(o.expression, 'objective', admits_quadratic=True)
        coverage.refuse_null_constants(
            [p.table for p in terms.constant], program.parameters_of(*coverage.divisors_of(o.expression)), 'objective'
        )
        for p in terms.constant:
            assert not p.dims, (
                f'objective constant term has dimensions {list(p.dims)} — the language refuses a '
                f'variable-free term of an objective that carries any'
            )
            self.obj_const += p.table.select(pl.col(CONSTANT).sum()).pipe(collected).item() or 0.0
        self.obj_sense = o.sense
        self.quad = self._objective_quadratic(terms.quadratic, o.expression)
        if not terms.linear:
            return None
        tables = [p.table.select(pl.col(COL).cast(_DTYPES[COL]).alias(COL), pl.col(COEFF)) for p in terms.linear]
        stacked = pl.concat(tables).pipe(collected)
        coverage.refuse_null_coefficients(stacked, 'objective', o.expression)
        objective, _ = _collapsed(stacked, (COL,), ordered=False, space=self.n_cols)
        self.measured.objective_range = _magnitude_range(objective, COEFF)
        return objective

    def _objective_quadratic(self, quadratic: tuple[Term, ...], expression: program.Expression) -> pl.DataFrame | None:
        """The objective's quadratic part as ``(col_l, col_r, coeff)``, or ``None``.

        One row per unordered pair, at the coefficient the file wrote, not
        halved; each sink converts. It leaves sorted, because
        [`structure`][specsolve._sinks.tables.SinkTables.structure] hashes it.
        """
        if not quadratic:
            return None
        tables = [p.table.select(*_ordered_pair(), pl.col(COEFF)) for p in quadratic]
        stacked = pl.concat(tables).pipe(collected)
        coverage.refuse_null_coefficients(stacked, 'objective', expression)
        quad, _ = _collapsed(stacked, (COL_L, COL_R), ordered=True)
        return quad


def short_parameters(program: program.Program, attached: AttachedSources) -> dict[str, tuple[int, int]]:
    """Which parameters arrived short, and by how much: ``name -> (reach, rows)``.

    [`tidy_sources`][specsolve._sources.tidy_sources] refuses duplicates and strangers, so a parameter's height is the
    number of coordinates it covers.
    """
    short: dict[str, tuple[int, int]] = {}
    for name, p in program.parameters.items():
        if not p.dims:
            continue
        reach = math.prod(attached.dimensions[d].size for d in p.dims)
        rows = attached.parameter_rows[name]
        if rows < reach:
            short[name] = (reach, rows)
    return short


def declares_quadratic(c: program.Constraint) -> bool:
    """Whether constraint *c* multiplies two variable-carrying operands, either side."""
    return program.is_quadratic(c.lhs) or program.is_quadratic(c.rhs)


def _ordered_pair() -> tuple[pl.Expr, pl.Expr]:
    """A quadratic pair canonicalised by column index, so ``x·y`` and ``y·x`` land in one row."""
    return (
        pl.min_horizontal(COL, COL_2).cast(_DTYPES[COL_L]).alias(COL_L),
        pl.max_horizontal(COL, COL_2).cast(_DTYPES[COL_R]).alias(COL_R),
    )


def _whole(bound: pl.Expr, inward: pl.Expr) -> pl.Expr:
    """An integer column's *bound* as a whole number: the nearest one within 1e-6, else *inward*, its rounding into the range.

    HiGHS answers a fractional bound on an integer column as optimal with no
    feasible values, so every sink is handed whole bounds. The 1e-6 is HiGHS's
    default ``mip_feasibility_tolerance``: a bound that noise put just past a
    whole number keeps that number rather than moving a whole step.
    """
    nearest = bound.round()
    return pl.when((bound - nearest).abs() <= 1e-6).then(nearest).otherwise(inward)


def _magnitude_range(table: pl.DataFrame, *columns: str) -> tuple[float, float] | None:
    """The smallest and largest magnitude across *columns*, or ``None`` where none has one.

    Zero and infinity are dropped, as in the ``Bound`` and ``RHS`` lines a solver prints.
    """
    sides: list[pl.Expr] = []
    for i, column in enumerate(columns):
        value = pl.col(column)
        finite, up, down = value.is_finite(), value > 0, value < 0
        sides += [
            value.filter(finite & up).min().alias(f'#low+{i}'),
            value.filter(finite & up).max().alias(f'#high+{i}'),
            value.filter(finite & down).max().alias(f'#low-{i}'),
            value.filter(finite & down).min().alias(f'#high-{i}'),
        ]
    answered = table.select(sides).row(0, named=True)
    lows = [abs(bound) for name, bound in answered.items() if name.startswith('#low') and bound is not None]
    highs = [abs(bound) for name, bound in answered.items() if name.startswith('#high') and bound is not None]
    return (min(lows), max(highs)) if lows else None


def _collapsed(
    stacked: pl.DataFrame, keys: tuple[str, ...], *, ordered: bool, space: int | None = None
) -> tuple[pl.DataFrame, bool]:
    """*stacked* with repeated *keys* summed and zeros dropped, in key order where *ordered* — and whether a zero went.

    The sort and the aggregate run only when a linear probe says they would
    change something. The stack is rechunked first, because ``shift(1)``
    crosses chunk boundaries that ``is_sorted`` does not. Ordered, the aggregate
    is [`_summed_in_order`][], so the share is sorted once. A cancelling pair
    becomes a zero only at the aggregate, so the prune runs again there.
    Unordered, a repeat is probed over *space*, the contiguous index count.
    """
    pruned = _pruned(stacked.rechunk())
    dropped = pruned.height != stacked.height
    stacked = pruned
    if ordered:
        probes = stacked.select(_in_key_order(keys).all().alias('#ordered'), _tied(keys).any().alias('#repeated'))
        in_order, repeated = probes.row(0)
        if not in_order:
            stacked = _sorted(stacked, keys)
            repeated = stacked.select(_tied(keys).any()).item()
        if not repeated:
            return stacked, dropped
        summed = _summed_in_order(stacked, keys)
    else:
        assert space is not None and len(keys) == 1, 'an unordered probe counts one contiguous integer key'
        if not _repeats_an_index(stacked.get_column(keys[0]), space):
            return stacked, dropped
        summed = stacked.lazy().group_by(*keys).agg(pl.col(COEFF).sum()).pipe(collected)
    share = _pruned(summed)
    return share, dropped or share.height != summed.height


def _summed_in_order(ordered: pl.DataFrame, keys: tuple[str, ...]) -> pl.DataFrame:
    """*ordered*, already in key order, with each run of tied *keys* summed into one row, still in key order.

    The order already holds every repeat beside its first, so the run starts
    are read off neighbouring rows: a group-by would hash them apart again and
    hand them back in no order, for a second sort to undo.
    """
    starts = ordered.select(_tied(keys).not_().fill_null(value=True)).to_series()
    sums = np.add.reduceat(ordered.get_column(COEFF).to_numpy(), starts.arg_true().to_numpy())
    return ordered.select(*keys).filter(starts).with_columns(pl.Series(COEFF, sums, dtype=pl.Float64))


def _tied(keys: tuple[str, ...]) -> pl.Expr:
    """Whether each row carries the same *keys* as the one before it; null on the first row."""
    return pl.all_horizontal([pl.col(k) == pl.col(k).shift(1) for k in keys])


def _sorted(stacked: pl.DataFrame, keys: tuple[str, ...]) -> pl.DataFrame:
    """*stacked* sorted by *keys*, on one integer that orders as they do where one can hold them all.

    The keys are solver indices, never negative, so each is a digit in a base one past
    its largest value.
    """
    largest = stacked.select(pl.col(k).max() for k in keys).row(0)
    if math.prod(value + 1 for value in largest) >= 2**63:
        return stacked.sort(*keys)
    position: pl.Expr = pl.lit(0, dtype=pl.Int64)
    for key, value in zip(keys, largest, strict=True):
        position = position * (value + 1) + pl.col(key).cast(pl.Int64)
    return stacked.sort(position)


def _in_key_order(keys: tuple[str, ...]) -> pl.Expr:
    """Whether each row is at or after the one before it, lexicographically over *keys*."""
    head, *rest = keys
    now, before = pl.col(head), pl.col(head).shift(1)
    if not rest:
        return now >= before
    return (now > before) | ((now == before) & _in_key_order(tuple(rest)))


def _ordered_rows(matrix: pl.DataFrame) -> pl.Series:
    """The distinct ``ROW`` indices of a matrix already ordered by ``ROW``.

    ``set_sorted`` is an assertion, not a check: an unordered column silently
    loses rows, so call it only on what [`_collapsed`][] returned ordered.
    """
    return matrix.get_column(ROW).set_sorted().unique()


def _repeats_an_index(keys: pl.Series, count: int) -> bool:
    """Whether any of *keys* occurs twice, over a contiguous ``0..count-1`` space.

    *count* must exceed every index; a stale one raises out of bounds rather
    than answering wrong.
    """
    seen = np.zeros(count, dtype=bool)
    seen[keys.to_numpy()] = True
    return int(np.count_nonzero(seen)) != keys.len()


def _pruned(matrix: pl.DataFrame) -> pl.DataFrame:
    """*matrix* without its exactly-zero coefficients — unchanged, and not rechunked, when it has none.

    A pruned share no longer says which rows had terms, so
    [`Assembly._matrix_share`][] reads that set before pruning.
    """
    if not matrix.select(pl.col(COEFF).eq(0).any()).item():
        return matrix
    return matrix.filter(pl.col(COEFF) != 0).rechunk()


def _row_starts(ordered: pl.DataFrame, row_count: int) -> np.ndarray[tuple[int, ...], np.dtype[np.int64]]:
    """Each row's first coefficient in the row-ordered *ordered* — CSR's own index.

    *ordered* must ascend in ``ROW``: a row in two runs silently gets wrong
    spans. The search runs on one chunk, since polars searches a column of
    several chunks one chunk at a time.
    """
    rows = ordered.get_column(ROW).cast(pl.Int64).rechunk()
    wanted = pl.int_range(0, row_count + 1, dtype=pl.Int64, eager=True)
    return rows.search_sorted(wanted, side='left').to_numpy().astype(np.int64)


def _to_the_end[V](measured: dict[str, V], name: str) -> None:
    """*name*'s entry of *measured*, if it has one, moved behind every other."""
    if name in measured:
        measured[name] = measured.pop(name)


def _stack(tables: list[pl.DataFrame], columns: tuple[str, ...]) -> pl.DataFrame:
    """Concatenate *tables*, or an empty table of *columns* when there are none."""
    if tables:
        return pl.concat(tables)
    return pl.DataFrame(schema={name: _DTYPES[name] for name in columns})
