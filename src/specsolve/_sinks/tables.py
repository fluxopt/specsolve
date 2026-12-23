"""What every sink reads.

The tables and the projections more than one sink needs, so two sinks cannot
disagree about the model they loaded.
"""

from __future__ import annotations

from dataclasses import dataclass, field, fields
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

    def at(self, columns: Ints, held: ColumnVectors | None = None) -> ColumnVectors:
        """The vectors of *columns* alone, in that order; one that is also in *held* is in that order already."""
        now = {f.name: getattr(self, f.name) for f in fields(self)}
        return ColumnVectors(
            **{name: v if held is not None and v is getattr(held, name) else v[columns] for name, v in now.items()}
        )


@dataclass(frozen=True)
class RowVectors:
    """A [`SENSE_CODES`][] byte and a constant, each as long as the model has rows."""

    sense: np.ndarray[tuple[int, ...], np.dtype[np.uint8]]
    constant: Floats

    def at(self, rows: Ints) -> RowVectors:
        """The vectors of *rows* alone, in that order."""
        return RowVectors(self.sense[rows], self.constant[rows])


@dataclass(frozen=True)
class MovedNumbers:
    """Where a model's numbers differ from the ones a solver holds, each an index vector in index order, and the vectors to read the new ones from."""

    columns: ColumnVectors
    rows: RowVectors
    #: The columns with a new cost.
    costs: Ints
    #: The columns with a new lower or upper bound.
    bounds: Ints
    #: The rows with a new constant.
    constants: Ints
    #: The positions in ``matrix`` with a new coefficient.
    coefficients: Ints
    #: Whether a coefficient of the quadratic objective is new.
    quadratic: bool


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
    #: One object for as long as updates leave every index, comparison and type in place.
    pattern: object = field(default_factory=object, compare=False, repr=False)

    @cached_property
    def has_integral(self) -> bool:
        """Whether a column takes whole values ([`IS_INTEGRAL`][])."""
        return bool(self.cols.select(IS_INTEGRAL.any()).item())

    @cached_property
    def is_discrete(self) -> bool:
        """Whether the model is discrete: a column is integral, or a set restricts one."""
        return bool(self.sos.height) or self.has_integral

    @property
    def is_linear(self) -> bool:
        """Whether the model is columns and linear rows alone, with no quadratic part and no set."""
        return not (self.quad.height or self.qmatrix.height or self.sos.height)

    @cached_property
    def linear_row_count(self) -> int:
        """How many rows a sink may load as linear constraints: where the quadratic tail starts, or every row."""
        return int(self.qmatrix[InternalColumn.ROW][0]) if self.qmatrix.height else self.row_count

    def dense_columns(self, infinity: float, like: tuple[SinkTables, ColumnVectors] | None = None) -> ColumnVectors:
        """The column vectors over the column index; a bound beyond *infinity* is absent.

        Each is fresh, but for one that reads a table this shares with the
        tables in *like*, which have its structure: that one is taken from the
        vectors beside them.
        """
        same_cols, same_obj = (False, False) if like is None else (self.cols is like[0].cols, self.obj is like[0].obj)
        had = None if like is None else like[1]
        return ColumnVectors(
            lb=had.lb
            if had is not None and same_cols
            else np.clip(self.cols[InternalColumn.LB].to_numpy(), -infinity, infinity),
            ub=had.ub
            if had is not None and same_cols
            else np.clip(self.cols[InternalColumn.UB].to_numpy(), -infinity, infinity),
            cost=had.cost
            if had is not None and same_obj
            else _scattered(
                self.column_count,
                self.obj[InternalColumn.COL].to_numpy(),
                self.obj[InternalColumn.COEFFICIENT].to_numpy(),
                0.0,
            ),
            integral=had.integral if had is not None else self.cols.select(IS_INTEGRAL).to_series().to_numpy(),
        )

    def dense_rows(self, infinity: float) -> RowVectors:
        """The row vectors over the row index.

        A row absent from ``rows`` gets ``>=`` against ``-infinity``, which
        nothing can fail, rather than an ``== 0`` the model never stated.
        """
        sense = self.rows[InternalColumn.SENSE].to_physical().cast(pl.UInt8).to_numpy()
        constant = self.rows[InternalColumn.CONSTANT].to_numpy()
        if self.rows.height == self.row_count:
            return RowVectors(sense=sense, constant=constant)
        at = self.rows[InternalColumn.ROW].to_numpy()
        return RowVectors(
            sense=_scattered(self.row_count, at, sense, SENSE_CODES['>=']),
            constant=_scattered(self.row_count, at, constant, -infinity),
        )

    def same_structure(self, other: SinkTables) -> bool:
        """Whether *other* differs in nothing but numbers a solver takes in place, so a solver loaded with it may keep its load.

        Bounds, costs, a linear row's coefficients and constant and the
        quadratic objective's coefficients may differ. The counts, the sparsity
        pattern, each row's comparison, each column's type, every SOS member
        and each quadratic constraint whole may not. Every vector compared has
        an order contract, so two builds of one model agree.
        """
        if (self.column_count, self.row_count, self.objective_sense) != (
            other.column_count,
            other.row_count,
            other.objective_sense,
        ):
            return False
        pairs = (InternalColumn.SMALLER_COL, InternalColumn.LARGER_COL)
        if self.pattern is other.pattern and self.qmatrix is other.qmatrix:
            quadratic_rows = _same(self._quadratic_rows, other._quadratic_rows, InternalColumn.CONSTANT)
            return quadratic_rows and _same(self.quad, other.quad, *pairs)
        return (
            _same(self.cols, other.cols, InternalColumn.DOMAIN)
            and _same(self.rows, other.rows, InternalColumn.SENSE)
            and _same(self.quad, other.quad, *pairs)
            and _same(self.sos, other.sos, *self.sos.columns)
            and _same(self.qmatrix, other.qmatrix, *self.qmatrix.columns)
            and np.array_equal(self.row_starts, other.row_starts)
            and _same(self.matrix, other.matrix, InternalColumn.COL)
            and _same(self._quadratic_rows, other._quadratic_rows, InternalColumn.CONSTANT)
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

    def positions(self, rows: Ints) -> tuple[Ints, Ints]:
        """The positions in ``matrix`` of the coefficients of *rows*, row after row in that order, and where each row's start among them."""
        starts = np.concatenate([[0], np.cumsum(np.diff(self.row_starts)[rows])])
        ahead = np.repeat(self.row_starts[rows] - starts[:-1], np.diff(starts))
        return ahead + np.arange(starts[-1]), starts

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


def as_run(indices: Ints) -> Ints | slice:
    """*indices*, ascending and at least one, as a slice where they are consecutive, which numpy reads and writes without a copy."""
    first, last = int(indices[0]), int(indices[-1])
    return slice(first, last + 1) if last - first == indices.size - 1 and (np.diff(indices) == 1).all() else indices
