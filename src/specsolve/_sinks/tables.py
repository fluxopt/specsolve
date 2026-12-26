"""What every sink reads.

The tables and the projections more than one sink needs, so two sinks cannot
disagree about the model they loaded.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from functools import cached_property
from typing import TYPE_CHECKING, Any, get_args

import numpy as np
import polars as pl
from mathspec import program

from specsolve._names import InternalColumn

if TYPE_CHECKING:
    from collections.abc import Iterator, Mapping


#: A solver index array.
type Ints = np.ndarray[tuple[int, ...], np.dtype[np.int64]]
#: A number per column or per row.
type Floats = np.ndarray[tuple[int, ...], np.dtype[np.float64]]

#: ``sense`` as a number, which a solver indexes its own spelling with.
SENSE_CODES: Mapping[program.ConstraintSense, int] = {
    sense: code for code, sense in enumerate(get_args(program.ConstraintSense))
}

#: The dtype of ``rows.sense``, each category's index its [`SENSE_CODES`][] code.
SENSE = pl.Enum(list(SENSE_CODES))

#: The letter MPS and Xpress both spell each [`SENSE_CODES`][] comparison with;
#: a new sense raises here at import.
SENSE_LETTERS: Mapping[str, str] = {sense: {'<=': 'L', '>=': 'G', '==': 'E'}[sense] for sense in SENSE_CODES}

#: Whether a ``cols`` row takes whole values: every domain but ``continuous`` does.
IS_INTEGRAL = pl.col(InternalColumn.DOMAIN) != 'continuous'


@dataclass(frozen=True)
class ColumnVectors:
    """The per-column vectors a solver sink is handed, each as long as the model has columns."""

    lb: Floats
    ub: Floats
    cost: Floats
    integral: np.ndarray[tuple[int, ...], np.dtype[np.bool_]]

    def at(self, index: Ints | slice) -> ColumnVectors:
        """The columns at *index* alone, in its order."""
        return ColumnVectors(self.lb[index], self.ub[index], self.cost[index], self.integral[index])

    def continuing(self, was: ColumnVectors) -> ColumnVectors:
        """These, with the first ones as *was* holds them."""
        new = self.at(slice(was.cost.size, None))
        return ColumnVectors(
            np.concatenate([was.lb, new.lb]),
            np.concatenate([was.ub, new.ub]),
            np.concatenate([was.cost, new.cost]),
            np.concatenate([was.integral, new.integral]),
        )


@dataclass(frozen=True)
class RowVectors:
    """A [`SENSE_CODES`][] byte and a constant, each as long as the model has rows."""

    sense: np.ndarray[tuple[int, ...], np.dtype[np.uint8]]
    constant: Floats

    def at(self, index: Ints | slice) -> RowVectors:
        """The rows at *index* alone, in its order."""
        return RowVectors(self.sense[index], self.constant[index])

    def continuing(self, was: RowVectors) -> RowVectors:
        """These, with the first ones as *was* holds them."""
        return RowVectors(self.sense, np.concatenate([was.constant, self.constant[was.constant.size :]]))


@dataclass(frozen=True)
class Coefficients:
    """Coefficients of a matrix, each with the solver's index of its row and of its column."""

    rows: Ints
    columns: Ints
    values: Floats

    def and_zeros_at(self, dropped: Coefficients) -> Coefficients:
        """These, and a zero in the place of each of *dropped*."""
        return Coefficients(
            np.concatenate([self.rows, dropped.rows]),
            np.concatenate([self.columns, dropped.columns]),
            np.concatenate([self.values, np.zeros(dropped.values.size)]),
        )


@dataclass(frozen=True)
class Compressed:
    """Coefficients by row or by column: number ``i`` owns ``starts[i] : starts[i + 1]`` of *index*, the other side's, and of *values*."""

    starts: Ints
    index: Ints
    values: Floats

    @classmethod
    def by(cls, owner: Ints, index: Ints, values: Floats, first: int, count: int) -> Compressed:
        """Each coefficient at the *owner* it has, one of *count* from *first*, in the order there within one."""
        order = np.argsort(owner, kind='stable')
        return cls(np.searchsorted(owner[order], np.arange(first, first + count + 1)), index[order], values[order])


@dataclass(frozen=True)
class Appended:
    """The columns, then the rows, a solver is to take after the ones it holds, in its own indices."""

    columns: ColumnVectors
    #: The coefficients of the columns in the rows it holds.
    in_columns: Compressed
    rows: RowVectors
    #: The coefficients of the rows, in the added columns too.
    in_rows: Compressed


@dataclass(frozen=True)
class ChangedNumbers:
    """Where a model's numbers differ from the ones a solver holds, each an index vector in the solver's order, and the vectors to read the new ones from."""

    columns: ColumnVectors
    rows: RowVectors
    #: The columns with a new cost.
    costs: Ints
    #: The columns with a new lower or upper bound.
    bounds: Ints
    #: The rows with a new constant.
    constants: Ints
    #: The coefficients that are new, zero for one the model has no more.
    coefficients: Coefficients
    #: How many of them the solver had none for, or has none for after them.
    pattern_changes: int
    #: Whether a coefficient of the quadratic objective is new.
    quadratic: bool


@dataclass(frozen=True)
class Added:
    """What tables hold beside the ones they grew from, which hold the rest in the same order."""

    #: The [`structure`][specsolve._sinks.tables.SinkTables.structure] of those.
    since: object
    #: The columns and the rows they lack, each an index vector in index order.
    columns: Ints
    rows: Ints
    #: The positions in ``matrix`` of the coefficients they lack: those of an added column or row.
    coefficients: Ints


@dataclass(frozen=True)
class SinkTables:
    r"""The built model, as a sink sees it.

    ``cols`` ``(LB, UB, DOMAIN)``, ``obj`` ``(COL, COEFFICIENT)``, ``rows``
    ``(ROW, SENSE, CONSTANT)`` and ``matrix`` in CSR: ``(COL, COEFFICIENT)`` in
    row-major order, each an [`InternalColumn`][specsolve._names.InternalColumn]
    member, row ``r`` owning ``row_starts[r] : row_starts[r + 1]``. ``cols``,
    ``rows`` and ``matrix`` arrive in the solver's own order and ``COL`` and
    ``ROW`` are contiguous ``0..n-1``, so they *are* the solver's indices and
    no sink builds a mapping. **``cols`` carries no ``COL`` and ``matrix`` no
    ``ROW``**: [`matrix_chunk`][] spells them back out. ``obj`` is sparse and
    **carries no order contract**, differing between two builds of one model,
    so a reader scatters it over the column index, as [`dense_columns`][]
    does.

    ``quad`` is the objective's quadratic part, ``(SMALLER_COL, LARGER_COL,
    COEFFICIENT)`` in that order, one row per **unordered pair** of columns:
    the objective contains ``COEFFICIENT · x[SMALLER_COL] · x[LARGER_COL]``
    whole. A Hessian is :math:`\frac12 x^\top Q x`, the LP section is divided
    by two, Gurobi takes :math:`x^\top Q x`, so the conversion belongs to
    whoever loads it.

    ``qmatrix`` is the same form for the rows that carry one, ``(ROW,
    SMALLER_COL, LARGER_COL, COEFFICIENT)``. Its rows are a **contiguous tail**
    of the row indices from [`linear_row_count`][], so a sink holding linear
    and quadratic rows in different objects reads its answer back as two runs.
    A row of the tail may own no pair, where every one it had summed to zero.

    ``sos`` is ``(SOS_SET, SOS_TYPE, COL, SOS_WEIGHT)`` in ``(SOS_SET,
    SOS_WEIGHT)`` order, one row
    per member.
    """

    cols: pl.DataFrame
    obj: pl.DataFrame
    quad: pl.DataFrame
    qmatrix: pl.DataFrame
    rows: pl.DataFrame
    matrix: pl.DataFrame
    sos: pl.DataFrame
    row_starts: Ints
    column_count: int
    row_count: int
    #: ``None`` for a feasibility problem. A sink whose format needs a keyword
    #: picks one at its own edge: over an empty objective every direction agrees.
    objective_sense: program.ObjectiveSense | None
    objective_constant: float
    #: ``None`` for the tables of a build that started from nothing.
    added: Added | None = None
    #: One object for the tables of a build and for those [`with_numbers`][] made of them.
    structure: object = field(default_factory=object, init=False, repr=False, compare=False)

    def with_numbers(self, **new: Any) -> SinkTables:  # pyrefly: ignore[explicit-any] — each is the field's own type
        """These tables with *new* ones in the place of some, which differ from them in numbers alone."""
        tables = replace(self, **new)
        vars(tables).update(structure=self.structure, _integral=self._integral, _senses=self._senses)
        return tables

    def with_coefficients(self, lo: int, hi: int, cells: Ints, coefficients: Floats) -> SinkTables:
        """These tables with *coefficients* as those of the rows ``[lo, hi)``, each where its one of *cells* says, as [`cells`][] numbers them."""
        row, column = np.divmod(cells, self.column_count)
        share = pl.DataFrame([column, coefficients], self.matrix.schema)
        first, last = self.row_starts[[lo, hi]].tolist()
        sizes = np.diff(self.row_starts)
        sizes[lo:hi] = np.bincount(row, minlength=hi - lo)
        tables = self.with_numbers(
            matrix=pl.concat([self.matrix.head(first), share, self.matrix.slice(last)]).rechunk(),
            row_starts=np.concatenate([np.zeros(1, dtype=np.int64), sizes.cumsum()]),
            added=None,
        )
        vars(tables).update(structure=object())
        return tables

    @cached_property
    def has_integral(self) -> bool:
        """Whether a column takes whole values ([`IS_INTEGRAL`][])."""
        return bool(self._integral.any())

    @cached_property
    def _integral(self) -> np.ndarray[tuple[int, ...], np.dtype[np.bool_]]:
        """Whether each column takes whole values ([`IS_INTEGRAL`][])."""
        return self.cols.select(IS_INTEGRAL).to_series().to_numpy()

    @cached_property
    def _senses(self) -> np.ndarray[tuple[int, ...], np.dtype[np.uint8]]:
        """The [`SENSE_CODES`][] byte of each row of ``rows``."""
        return self.rows[InternalColumn.SENSE].to_physical().cast(pl.UInt8).to_numpy()

    @cached_property
    def costs(self) -> Floats:
        """The linear cost of each column, zero where ``obj`` has none."""
        at, numbers = (self.obj[c].to_numpy() for c in (InternalColumn.COL, InternalColumn.COEFFICIENT))
        return _scattered(self.column_count, at, numbers, 0.0)

    @cached_property
    def is_discrete(self) -> bool:
        """Whether the model is discrete: a column is integral, or a set restricts one."""
        return bool(self.sos.height) or self.has_integral

    @cached_property
    def linear_row_count(self) -> int:
        """How many rows a sink may load as linear constraints: where the quadratic tail starts, or every row."""
        return int(self.qmatrix[InternalColumn.ROW][0]) if self.qmatrix.height else self.row_count

    def dense_columns(self, infinity: float) -> ColumnVectors:
        """The column vectors over the column index; a bound beyond *infinity* is absent."""
        return ColumnVectors(
            lb=np.clip(self.cols[InternalColumn.LB].to_numpy(), -infinity, infinity),
            ub=np.clip(self.cols[InternalColumn.UB].to_numpy(), -infinity, infinity),
            cost=self.costs,
            integral=self._integral,
        )

    def dense_rows(self, infinity: float) -> RowVectors:
        """The row vectors over the row index.

        A row absent from ``rows`` gets ``>=`` against ``-infinity``, which
        nothing can fail, rather than an ``== 0`` the model never stated.
        """
        sense, constant = self._senses, self.rows[InternalColumn.CONSTANT].to_numpy()
        if self.rows.height == self.row_count:
            return RowVectors(sense=sense, constant=constant)
        at = self.rows[InternalColumn.ROW].to_numpy()
        return RowVectors(
            sense=_scattered(self.row_count, at, sense, SENSE_CODES['>=']),
            constant=_scattered(self.row_count, at, constant, -infinity),
        )

    def same_structure(self, other: SinkTables) -> bool:
        """Whether *other* differs in nothing but numbers a solver takes in place, so a solver loaded with it may keep its load.

        Bounds, costs, a linear row's constant, its coefficients and which
        columns it has one for, and the quadratic objective's coefficients may
        differ. The counts, each row's comparison, each column's type, every SOS
        member and the pairs and constant of each quadratic constraint may not.
        Every vector compared has an order contract, so two builds of one model
        agree.
        """
        if not _same(self._quadratic_rows, other._quadratic_rows, InternalColumn.CONSTANT):
            return False
        if self.structure is other.structure:
            return True
        pairs = (InternalColumn.SMALLER_COL, InternalColumn.LARGER_COL)
        return (
            (self.column_count, self.row_count) == (other.column_count, other.row_count)
            and self.objective_sense == other.objective_sense
            and _same(self.cols, other.cols, InternalColumn.DOMAIN)
            and _same(self.rows, other.rows, InternalColumn.SENSE)
            and _same(self.quad, other.quad, *pairs)
            and _same(self.sos, other.sos, *self.sos.columns)
            and _same(self.qmatrix, other.qmatrix, *self.qmatrix.columns)
        )

    def same_pattern(self, other: SinkTables) -> bool:
        """Whether ``matrix`` has a coefficient in the rows and columns where *other*'s has one, and nowhere else."""
        return self.structure is other.structure or (
            np.array_equal(self.row_starts, other.row_starts) and _same(self.matrix, other.matrix, InternalColumn.COL)
        )

    @property
    def _quadratic_rows(self) -> pl.DataFrame:
        """The part of ``rows`` a sink may not load as linear constraints."""
        return self.rows.slice(self.linear_row_count)

    def coordinates(self, at: Ints) -> tuple[Ints, Ints]:
        """The row and the column of the coefficients at positions *at* of ``matrix``."""
        return np.searchsorted(self.row_starts, at, side='right') - 1, self.matrix[InternalColumn.COL].to_numpy()[
            at
        ].astype(np.int64)

    def cells(self, lo: int, hi: int) -> Ints:
        """Where each coefficient of the rows ``[lo, hi)`` stands, as one ascending number: its row, counted from *lo*, times the columns there are, plus its column."""
        coefficients, starts = self.row_chunk(lo, hi)
        rows = np.repeat(np.arange(hi - lo, dtype=np.int64), np.diff(starts))
        return rows * self.column_count + coefficients.get_column(InternalColumn.COL).to_numpy()

    def row_chunk(self, lo: int, hi: int) -> tuple[pl.DataFrame, Ints]:
        """Rows ``[lo, hi)`` as a solver's CSR API takes them: the ``(COL, COEFFICIENT)`` coefficients they own, and the starts.

        A start is the offset of a row's coefficients within the chunk, the
        last one the chunk's coefficient count. A row with no coefficients
        takes the next row's offset, and so occupies no span. Sliced by
        ``row_starts``, so nothing is sorted or searched.
        """
        first = int(self.row_starts[lo])
        coefficients = self.matrix.slice(first, int(self.row_starts[hi]) - first)
        return coefficients, self.row_starts[lo : hi + 1] - first

    def matrix_chunk(self, lo: int, hi: int) -> pl.DataFrame:
        """Rows ``[lo, hi)`` of the matrix with their ``InternalColumn.ROW`` indices spelled back out of ``row_starts``."""
        coefficients, starts = self.row_chunk(lo, hi)
        rows = np.repeat(np.arange(lo, hi, dtype=np.int64), np.diff(starts))
        return coefficients.with_columns(pl.Series(InternalColumn.ROW, rows))


def _same(table: pl.DataFrame, other: pl.DataFrame, *columns: str) -> bool:
    """Whether *columns* hold the same in both tables; a table an update left alone is one object."""
    return table is other or all(table[column].equals(other[column]) for column in columns)


def _scattered(count: int, at: Ints, values: Any, absent: Any) -> Any:  # pyrefly: ignore[explicit-any] — the dtype is the model's
    """*values* at the indices *at*, *absent* elsewhere."""
    dense = np.full(count, absent, dtype=values.dtype)
    dense[at] = values
    return dense


def ranges(total: int, budget: int, width: float) -> Iterator[tuple[int, int]]:
    """Half-open ``[lo, hi)`` ranges covering ``[0, total)``, each about ``budget`` elements where one unit weighs ``width``, at least 1."""
    per_chunk = max(1, int(budget // max(1.0, width)))
    for lo in range(0, total, per_chunk):
        yield lo, min(lo + per_chunk, total)
