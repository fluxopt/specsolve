"""One build: every entry into rows of the model tables a sink drains.

[`build`][] is the whole of it. The variable and constraint index tables fill
during a build, because an entry built later reads what earlier ones produced.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, ParamSpec, TypeVar, get_args

import numpy as np
import polars as pl
from mathspec import program

from specsolve import _sinks as sinks
from specsolve._answer.result import Diagnostics
from specsolve._collect import collected, in_memory
from specsolve._engine import coverage, indices, steps
from specsolve._engine.queries import QueryBuilder
from specsolve._engine.scope import Scope, join_on
from specsolve._engine.specialize import is_empty
from specsolve._engine.terms import Presence, Term, presences_of
from specsolve._names import COEFF, COL, COL_2, COL_L, COL_R, CONSTANT, ROW
from specsolve._sinks.tables import SENSE

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

    from mathspec.program import ObjectiveSense
    from polars._typing import MaintainOrderJoin, PolarsDataType

    from specsolve._attached import AttachedSources
    from specsolve._clock import Lap, Step
    from specsolve._engine.steps import Steps


#: The most columns or rows a model may reach for its build to collect in memory.
IN_MEMORY_REACH = 250_000

_Built = TypeVar('_Built')
_Args = ParamSpec('_Args')

#: One constraint's ``rows``, its share of the matrix, and its quadratic share.
_ConstraintShare = tuple[pl.DataFrame, pl.DataFrame | None, pl.DataFrame | None]
#: A constraint's share with its rows numbered from zero, and how many rows it holds.
_Unplaced = tuple[pl.DataFrame, pl.DataFrame | None, pl.DataFrame | None, int]

#: The tables a sink reads, as schemas.
_COLS = ('lb', 'ub', 'vtype')
_OBJ = (COL, COEFF)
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
        #: How many special-ordered sets have been numbered, contiguous ``0..n-1`` across the model.
        self.n_sets = 0
        self.quad: pl.DataFrame | None = None
        self.obj_const = 0.0
        self.obj_sense: ObjectiveSense | None = None
        self._empty_tables = {}

    def run(self) -> BuiltModel:
        """Build every entry, then freeze what they produced.

        Quadratic constraints build last, so their rows are a contiguous tail
        a sink takes as a slice; the sort is stable, so file order survives in
        each half. The matrix and ``rows`` leave in ``(row, col)`` order, as
        ``SinkTables`` promises its sinks. A build whose [`_reach`][] is at most
        [`IN_MEMORY_REACH`][] collects [`in_memory`][].
        """
        with in_memory(self._reach() <= IN_MEMORY_REACH):
            held = steps.together([self._build_variable(name, v) for name, v in self.program.variables.items()])
            cols = [
                self._timed('variable', name, self._placed_variable, name, share)
                for name, share in zip(self.program.variables, held, strict=True)
            ]
            sets = [
                self._timed('sos', name, self._build_sos, s, self.program.variables[s.variable])
                for name, s in self.program.sos.items()
            ]
            ordered = sorted(self.program.constraints.items(), key=lambda item: declares_quadratic(item[1]))
            o = self.program.objective
            *unplaced, objective = steps.together(
                [*(self._build_constraint(name, c) for name, c in ordered), self._build_objective(o)]
            )
            built = [
                self._timed('constraint', name, self._placed, name, share)
                for (name, _), share in zip(ordered, unplaced, strict=True)
            ]
            if o is not None:
                self.lap('build', 'objective', None)

        stacked = indices.in_position_order(_stack([m for _, m, _ in built if m is not None], _MATRIX), ROW)
        matrix_starts = _row_starts(stacked, self.n_rows)
        matrix = stacked.select(COL, COEFF).rechunk()
        self.lap('build', 'matrix', None)
        self.measured.columns = self.n_cols
        self.measured.rows = self.n_rows
        self.measured.nonzeros = matrix.height
        tables = sinks.SinkTables(
            cols=_stack(cols, _COLS),
            obj=_stack([objective] if objective is not None else [], _OBJ),
            quad=_stack([] if self.quad is None else [self.quad], _QUAD),
            qmatrix=indices.in_position_order(_stack([q for _, _, q in built if q is not None], _QMATRIX), ROW),
            rows=indices.in_position_order(_stack([r for r, _, _ in built], _ROWS), ROW),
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

        Each entry collects its own share before it returns, so the seconds are
        its own and do not move with the order entries build in.
        """
        try:
            return build(*args, **kwargs)
        finally:
            self.lap('build', step, entry)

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

    def _placed(self, name: str, share: _Unplaced) -> _ConstraintShare:
        """Constraint *name*'s *share*, its rows moved from zero to follow the rows placed before it.

        Called in build order, so it also moves what the build measured of
        *name* behind the constraints before it, and the diagnostics list them
        in build order.
        """
        rows, matrix, qmatrix, height = share
        offset, held = self.n_rows, self.constraints[name]
        self.n_rows = offset + height
        for measured in (self.measured.omitted, self.measured.coefficients, self.measured.rhs):
            if name in measured:
                measured[name] = measured.pop(name)
        if not offset:
            return rows, matrix, qmatrix
        moved = pl.col(ROW) + offset
        self.constraints[name] = indices.Indexed(held.table.with_columns(moved), offset, held.height)
        return (
            rows.with_columns(moved),
            None if matrix is None else matrix.with_columns(moved),
            None if qmatrix is None else qmatrix.with_columns(moved),
        )

    # ------------------------------------------------------------------
    # entries
    # ------------------------------------------------------------------

    def _build_variable(self, name: str, v: program.Variable) -> Steps[tuple[pl.DataFrame, pl.DataFrame]]:
        """One variable's indexed table, columns from zero, and its share of ``cols``.

        The share leaves in index order: ``cols`` carries no ``COL``, so a row's
        position is its solver column index. The bounds are collected in memory:
        they are parameters looked up onto column indices already in memory, and polars
        2.0's streaming engine runs that ordered join 4.6 to 5.5 times slower
        than its in-memory one on the nodal benchmark at sizes m and l (#1857).
        """
        if is_empty(v, self.attached):
            indexed = self._empty_table(v.dims, COL)
        else:
            indexed = yield from indices.table_steps(self.scope, v.dims, v.where, COL, 0, small=self._small(v.dims))
        if not indexed.height:
            return indexed, _stack([], _COLS)

        lb, ub = pl.col('lb').cast(pl.Float64), pl.col('ub').cast(pl.Float64)
        if v.domain != 'continuous':
            lb, ub = _whole(lb, lb.ceil()), _whole(ub, ub.floor())
        bounds = self.builder.bounds(indexed.lazy(), name, v).select(COL, lb.alias('lb'), ub.alias('ub'))
        bounded = indices.in_position_order((yield from steps.collect(bounds, small=True)), COL)
        cols = bounded.select('lb', 'ub', pl.lit(v.domain, dtype=_DTYPES['vtype']).alias('vtype'))

        (spread,) = yield from _magnitude_ranges((bounded, ('lb', 'ub')), small=True)
        if spread is not None:
            self.measured.bounds[name] = spread
        return indexed, cols

    def _placed_variable(self, name: str, share: tuple[pl.DataFrame, pl.DataFrame]) -> pl.DataFrame:
        """Variable *name*'s columns moved from zero to follow the columns placed before it, and its ``cols``.

        Called in the program's order, so it also moves the variable's measured
        bounds behind the variables before it.
        """
        indexed, cols = share
        offset = self.n_cols
        self.n_cols = offset + indexed.height
        if offset:
            indexed = indexed.with_columns((pl.col(COL) + offset).set_sorted())
        self.variables[name] = indices.Indexed(indexed.lazy(), offset, indexed.height)
        if name in self.measured.bounds:
            self.measured.bounds[name] = self.measured.bounds.pop(name)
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

    def _build_constraint(self, name: str, c: program.Constraint) -> Steps[_Unplaced]:
        """One constraint as its ``rows``, its share of the matrix, its quadratic share, and its height, rows from zero.

        The [`coverage`][] checks run in its table's order, before an aggregate
        can hide a hole. A row is built where either matrix has a term, and the
        entry's index narrows to the rows that survived. A constraint whose
        ``where`` admits no row has no query built. One without a ``where`` is
        indexed only once the presences that narrow it are known, so a sparse
        absence never meets the full product of its dimensions.
        """
        if is_empty(c, self.attached):
            return self._without_a_row(name, self._empty_table(c.dims, ROW))
        small = self._small(c.dims)
        admitted = (
            None
            if c.where is None
            else (yield from indices.table_steps(self.scope, c.dims, c.where, ROW, 0, small=small))
        )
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
            indexed = yield from indices.table_steps(self.scope, c.dims, None, ROW, 0, presences, small=small)
        elif presences:
            indexed = yield from indices.narrowed_by(admitted, c.dims, ROW, 0, presences, small=small)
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
        divisors = program.parameters_of(*coverage.divisors_of(c.lhs, c.rhs))
        counted = coverage.null_constant_counts(coverage.narrowed_to_rows(table, [p for p, _ in constant]), divisors)
        rows_query, gaps = coverage.constant_side(self.scope, table, constant, c)
        shares = [
            (query, keys)
            for query, keys in (
                (self._linear_query(table, linear, c, presences), (ROW, COL)),
                (self._quadratic_query(table, quadratic), (ROW, COL_L, COL_R)),
            )
            if query is not None
        ]
        small = self._small(c.dims, *(p.dims for p, _ in (*linear, *quadratic)))
        answered = yield from steps.collect_all([*counted, rows_query, *(query for query, _ in shares)], small=small)
        constants, built, stacked = answered[: len(counted)], answered[len(counted)], answered[len(counted) + 1 :]
        coverage.refuse_null_constants(constants, divisors, subject)
        rows = coverage.refuse_uncovered(built, gaps, subject)
        rhs_sides, *read = yield from steps.collect_all(
            [
                rows.lazy().select(_magnitude_sides(('rhs',))),
                *(_share_facts(share.lazy(), keys) for share, (_, keys) in zip(stacked, shares, strict=True)),
            ],
            small=True,
        )
        facts = [answer.row(0, named=True) for answer in read]
        for fact in facts:
            coverage.refuse_null_coefficients(fact, subject, c.lhs, c.rhs)

        if not shares:
            none = pl.Series(ROW, [], dtype=_DTYPES[ROW])
            rows, _, _, height = self._drop_termless_rows(name, rows, _stack([], _MATRIX), None, none)
            return rows, None, None, height

        collapsed = []
        for share, fact, (_, keys) in zip(stacked, facts, shares, strict=True):
            collapsed.append((yield from _collapsed_share(share, fact, keys, small=small)))
        by_keys = {keys: answer for (_, keys), answer in zip(shares, collapsed, strict=True)}
        matrix, rows_with_terms, spread = by_keys.get((ROW, COL), (_stack([], _MATRIX), 0, None))
        qmatrix = by_keys[ROW, COL_L, COL_R][0] if (ROW, COL_L, COL_R) in by_keys else None

        if len(shares) == 1 and rows_with_terms == rows.height:
            height, sides = rows.height, _spread(rhs_sides.row(0, named=True))
        else:
            kept = pl.concat([share.get_column(ROW) for share in stacked]).unique()
            rows, matrix, qmatrix, height = self._drop_termless_rows(name, rows, matrix, qmatrix, kept)
            (sides,) = yield from _magnitude_ranges((rows, ('rhs',)), small=True)
        if spread is not None:
            self.measured.coefficients[name] = spread
        if sides is not None:
            self.measured.rhs[name] = sides
        return rows, matrix, qmatrix, height

    def _small(self, *dims: tuple[str, ...]) -> bool | None:
        """``True`` where no product of *dims* passes [`IN_MEMORY_REACH`][], so its queries suit the in-memory engine.

        ``None`` otherwise, for the engine the build chose. Many small queries
        collected at once pay the streaming engine's fixed cost per query most.
        """
        sizes = self.attached.dimensions
        return all(math.prod(sizes[d].size for d in each) <= IN_MEMORY_REACH for each in dims) or None

    def _linear_query(
        self,
        table: pl.LazyFrame,
        linear: list[tuple[Term, float]],
        c: program.Constraint,
        presences: list[Presence],
    ) -> pl.LazyFrame | None:
        """One constraint's linear terms placed on its rows as ``(row, col, coeff)``, stacked; ``None`` without one.

        Over the whole product of its dimensions a term computes its row
        ([`_dense_row`][]); otherwise it joins *table*, and a single term keeps
        the order of the rows it joins, so its share needs no sort.
        """
        if not linear:
            return None
        tables = []
        carried_order: MaintainOrderJoin | None = 'left_right' if len(linear) == 1 else None
        dense = c.where is None and not presences
        for p, sign in linear:
            if dense and set(p.dims) == set(c.dims):
                placed = p.table.with_columns(self._dense_row(c.dims).alias(ROW))
            else:
                placed = join_on(table, p.table, p.dims, 'inner', maintain_order=carried_order)
            tables.append(
                placed.select(
                    ROW,
                    pl.col(COL).cast(_DTYPES[COL]).alias(COL),
                    (sign * pl.col(COEFF)).cast(pl.Float64).alias(COEFF),
                )
            )
        return pl.concat(tables)

    def _empty_table(self, dims: tuple[str, ...], index: str) -> pl.DataFrame:
        """What an empty entry gets in place of its indexed table: its columns, no rows.

        One per dimensions and index column, shared, since building it is most
        of what such an entry costs.
        """
        if (dims, index) not in self._empty_tables:
            self._empty_tables[dims, index] = indices.nothing(self.scope, dims, index)
        return self._empty_tables[dims, index]

    def _without_a_row(self, name: str, indexed: pl.DataFrame) -> _Unplaced:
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

    def _quadratic_query(self, table: pl.LazyFrame, quadratic: list[tuple[Term, float]]) -> pl.LazyFrame | None:
        """One constraint's quadratic terms as ``(row, col_l, col_r, coeff)``, stacked; ``None`` without one.

        Pairs are ordered by column index for [`_objective_quadratic`][]'s
        reason.
        """
        if not quadratic:
            return None
        return pl.concat(
            [
                join_on(table, p.table, p.dims, 'inner').select(
                    ROW,
                    *_ordered_pair(),
                    (sign * pl.col(COEFF)).cast(pl.Float64).alias(COEFF),
                )
                for p, sign in quadratic
            ]
        )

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

    def _build_objective(self, o: program.Objective | None) -> Steps[pl.DataFrame | None]:
        """The objective as ``(col, coeff)``, or ``None`` if it has no terms.

        With no objective declared the sense stays ``min`` and the constant
        ``0``. Rows landing on one column are summed here, because the sink tables'
        scatter keeps only the last write.
        """
        if o is None:
            return None
        terms = self.builder.expression(o.expression, 'objective', admits_quadratic=True)
        divisors = program.parameters_of(*coverage.divisors_of(o.expression))
        counted = coverage.null_constant_counts([p.table for p in terms.constant], divisors)
        coverage.refuse_null_constants((yield from steps.collect_all(counted)), divisors, 'objective')
        for p in terms.constant:
            assert not p.dims, (
                f'objective constant term has dimensions {list(p.dims)} — the language refuses a '
                f'variable-free term of an objective that carries any'
            )
            self.obj_const += (yield from steps.collect(p.table.select(pl.col(CONSTANT).sum()))).item() or 0.0
        self.obj_sense = o.sense
        self.quad = yield from self._objective_quadratic(terms.quadratic, o.expression)
        if not terms.linear:
            return None
        tables = [p.table.select(pl.col(COL).cast(_DTYPES[COL]).alias(COL), pl.col(COEFF)) for p in terms.linear]
        stacked = yield from steps.collect(pl.concat(tables))
        coverage.refuse_null_coefficients(
            stacked.select(coverage.coefficient_counts()).row(0, named=True), 'objective', o.expression
        )
        objective, _ = yield from _collapsed(stacked, (COL,), ordered=False, space=self.n_cols)
        self.measured.objective_range = yield from _magnitude_range(objective, COEFF)
        return objective

    def _objective_quadratic(
        self, quadratic: tuple[Term, ...], expression: program.Expression
    ) -> Steps[pl.DataFrame | None]:
        """The objective's quadratic part as ``(col_l, col_r, coeff)``, or ``None``.

        One row per unordered pair, at the coefficient the file wrote, not
        halved; each sink converts. It leaves sorted, because
        [`structure`][specsolve._sinks.tables.SinkTables.structure] hashes it.
        """
        if not quadratic:
            return None
        tables = [p.table.select(*_ordered_pair(), pl.col(COEFF)) for p in quadratic]
        stacked = yield from steps.collect(pl.concat(tables))
        coverage.refuse_null_coefficients(
            stacked.select(coverage.coefficient_counts()).row(0, named=True), 'objective', expression
        )
        quad, _ = yield from _collapsed(stacked, (COL_L, COL_R), ordered=True)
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


def _magnitude_range(table: pl.DataFrame, *columns: str) -> Steps[tuple[float, float] | None]:
    """The smallest and largest magnitude across *columns*, or ``None`` where none has one.

    Zero and infinity are dropped, as in the ``Bound`` and ``RHS`` lines a solver prints.
    """
    (spread,) = yield from _magnitude_ranges((table, columns))
    return spread


def _magnitude_ranges(
    *asked: tuple[pl.DataFrame, tuple[str, ...]], small: bool | None = None
) -> Steps[list[tuple[float, float] | None]]:
    """[`_magnitude_range`][] of each ``(table, columns)`` in *asked*, read in one round."""
    answered = yield from steps.collect_all(
        [table.lazy().select(_magnitude_sides(columns)) for table, columns in asked], small=small
    )
    return [_spread(answer.row(0, named=True)) for answer in answered]


def _magnitude_sides(columns: tuple[str, ...]) -> list[pl.Expr]:
    """The four extremes [`_spread`][] reads, per column."""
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
    return sides


def _spread(answered: dict[str, float | None]) -> tuple[float, float] | None:
    """The smallest and largest magnitude among [`_magnitude_sides`][]'s answers, or ``None``."""
    lows = [abs(bound) for name, bound in answered.items() if name.startswith('#low') and bound is not None]
    highs = [abs(bound) for name, bound in answered.items() if name.startswith('#high') and bound is not None]
    return (min(lows), max(highs)) if lows else None


def _share_facts(share: pl.LazyFrame, keys: tuple[str, ...]) -> pl.LazyFrame:
    """One row read off *share* in the pass that collects it: what [`_collapsed_share`][] and the checks decide on.

    [`coverage.coefficient_counts`][specsolve._engine.coverage.coefficient_counts];
    ``#zero``, whether a coefficient is exactly zero; ``#ordered``, whether the
    rows run in key order; ``#repeated``, whether two neighbours share every
    key; ``#row runs``, how many times the first key changes, which counts
    its distinct values where ``#ordered`` holds; ``#max <key>``, each key's
    largest value; and [`_magnitude_sides`][] of its coefficients.
    """
    coeff = pl.col(COEFF)
    head = pl.col(keys[0])
    return share.select(
        *coverage.coefficient_counts(),
        coeff.eq(0).any().alias('#zero'),
        _in_key_order(keys).all().alias('#ordered'),
        pl.all_horizontal([pl.col(k) == pl.col(k).shift(1) for k in keys]).any().alias('#repeated'),
        (head != head.shift(1)).fill_null(True).sum().alias('#row runs'),
        *(pl.col(k).max().alias(f'#max {k}') for k in keys),
        *_magnitude_sides((COEFF,)),
    )


def _collapsed_share(
    share: pl.DataFrame, facts: dict[str, Any], keys: tuple[str, ...], *, small: bool | None
) -> Steps[tuple[pl.DataFrame, int, tuple[float, float] | None]]:
    """*share* in key order, repeated cells summed and zeros dropped, with polars asked only for what *facts* say changes.

    *facts* are [`_share_facts`][] of *share*. An unordered share is sorted
    and read again; a repeat, once in order, is summed; a zero alone is
    filtered out. A repeat that a zero causes is summed too, which leaves the
    same cells.

    Returns:
        The collapsed share; how many distinct rows *share* holds, zeros
        included, since a row whose every coefficient is zero still has terms;
        and the collapsed share's [`_magnitude_range`][].
    """
    coeff = pl.col(COEFF)
    if not facts['#ordered']:
        ordered = _sorted_query(share.lazy(), keys, [facts[f'#max {k}'] for k in keys])
        share = yield from steps.collect(ordered, small=small)
        facts = (yield from steps.collect(_share_facts(share.lazy(), keys), small=True)).row(0, named=True)
    rows_with_terms = int(facts['#row runs'])
    if facts['#repeated']:
        summed = share.lazy().filter(coeff != 0).group_by(*keys).agg(coeff.sum()).sort(*keys).filter(coeff != 0)
        share = yield from steps.collect(summed, small=small)
        (spread,) = yield from _magnitude_ranges((share, (COEFF,)), small=True)
        return share, rows_with_terms, spread
    if facts['#zero']:
        share = yield from steps.collect(share.lazy().filter(coeff != 0), small=small)
    return share, rows_with_terms, _spread(facts)


def _sorted_query(share: pl.LazyFrame, keys: tuple[str, ...], largest: list[int]) -> pl.LazyFrame:
    """*share* sorted by *keys*, on one integer that orders as they do where one can hold them all.

    The keys are solver indices, never negative, so each is a digit in a base
    one past *largest*, its largest value.
    """
    if math.prod(value + 1 for value in largest) >= 2**63:
        return share.sort(*keys)
    position: pl.Expr = pl.lit(0, dtype=pl.Int64)
    for key, value in zip(keys, largest, strict=True):
        position = position * (value + 1) + pl.col(key).cast(pl.Int64)
    return share.sort(position)


def _collapsed(
    stacked: pl.DataFrame, keys: tuple[str, ...], *, ordered: bool, space: int | None = None
) -> Steps[tuple[pl.DataFrame, bool]]:
    """*stacked* with repeated *keys* summed and zeros dropped, in key order where *ordered* — and whether a zero went.

    The sort and the aggregate run only when a linear probe says they would
    change something. The stack is rechunked first, because ``shift(1)``
    crosses chunk boundaries that ``is_sorted`` does not. A cancelling pair
    becomes a zero only at the aggregate, so the prune runs again there.
    Unordered, a repeat is probed over *space*, the contiguous index count.
    """
    pruned = yield from _pruned(stacked.rechunk())
    dropped = pruned.height != stacked.height
    stacked = pruned
    if ordered:
        tied = pl.all_horizontal([pl.col(k) == pl.col(k).shift(1) for k in keys])
        probes = yield from steps.collect(
            stacked.lazy().select(_in_key_order(keys).all().alias('#ordered'), tied.any().alias('#repeated'))
        )
        in_order, repeated = probes.row(0)
        if not in_order:
            stacked = yield from _sorted(stacked, keys)
            repeated = (yield from steps.collect(stacked.lazy().select(tied.any()))).item()
    else:
        assert space is not None and len(keys) == 1, 'an unordered probe counts one contiguous integer key'
        repeated = _repeats_an_index(stacked.get_column(keys[0]), space)
    if not repeated:
        return stacked, dropped
    aggregated = stacked.lazy().group_by(*keys).agg(pl.col(COEFF).sum())
    if ordered:
        aggregated = aggregated.sort(*keys)
    summed = yield from steps.collect(aggregated)
    share = yield from _pruned(summed)
    return share, dropped or share.height != summed.height


def _sorted(stacked: pl.DataFrame, keys: tuple[str, ...]) -> Steps[pl.DataFrame]:
    """*stacked* sorted by *keys*, on one integer that orders as they do where one can hold them all.

    The keys are solver indices, never negative, so each is a digit in a base one past
    its largest value.
    """
    largest = (yield from steps.collect(stacked.lazy().select(pl.col(k).max() for k in keys))).row(0)
    if math.prod(value + 1 for value in largest) >= 2**63:
        return (yield from steps.collect(stacked.lazy().sort(*keys)))
    position: pl.Expr = pl.lit(0, dtype=pl.Int64)
    for key, value in zip(keys, largest, strict=True):
        position = position * (value + 1) + pl.col(key).cast(pl.Int64)
    return (yield from steps.collect(stacked.lazy().sort(position)))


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


def _pruned(matrix: pl.DataFrame) -> Steps[pl.DataFrame]:
    """*matrix* without its exactly-zero coefficients — unchanged, and not rechunked, when it has none.

    A pruned share no longer says which rows had terms, so
    [`Assembly._matrix_share`][] reads that set before pruning.
    """
    if not (yield from steps.collect(matrix.lazy().select(pl.col(COEFF).eq(0).any()))).item():
        return matrix
    return (yield from steps.collect(matrix.lazy().filter(pl.col(COEFF) != 0))).rechunk()


def _row_starts(ordered: pl.DataFrame, row_count: int) -> np.ndarray[tuple[int, ...], np.dtype[np.int64]]:
    """Each row's first coefficient in the row-ordered *ordered* — CSR's own index.

    *ordered* must ascend in ``ROW``: a row in two runs silently gets wrong spans.
    """
    runs = ordered[ROW].rle()
    starts = np.zeros(row_count + 1, dtype=np.int64)
    starts[runs.struct.field('value').to_numpy() + 1] = runs.struct.field('len').to_numpy()
    return np.cumsum(starts, out=starts)


def _stack(tables: list[pl.DataFrame], columns: tuple[str, ...]) -> pl.DataFrame:
    """Concatenate *tables*, or an empty table of *columns* when there are none."""
    if tables:
        return pl.concat(tables)
    return pl.DataFrame(schema={name: _DTYPES[name] for name in columns})
