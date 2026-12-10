"""What every sink reads.

The tables and the projections more than one sink needs, so two sinks cannot
disagree about the model they loaded.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property
from typing import TYPE_CHECKING, Any, get_args

import polars as pl
from mathspec import program

from specsolve._names import InternalColumn

if TYPE_CHECKING:
    from collections.abc import Iterator, Mapping

    import numpy as np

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


@dataclass(frozen=True)
class ColumnVectors:
    """The per-column vectors a solver sink is handed, each as long as the model has columns."""

    lb: Floats
    ub: Floats
    cost: Floats
    integral: np.ndarray[tuple[int, ...], np.dtype[np.bool_]]


@dataclass(frozen=True)
class RowVectors:
    """A [`SENSE_CODES`][] byte and a constant, each as long as the model has rows."""

    sense: np.ndarray[tuple[int, ...], np.dtype[np.uint8]]
    constant: Floats


@dataclass(frozen=True)
class SinkTables:
    r"""The built model, as a sink sees it.

    ``cols`` (lb, ub, vtype), ``obj`` (col, coeff), ``rows`` (row, sense,
    constant) and ``matrix`` in CSR: ``(col, coeff)`` in row-major order, row
    ``r`` owning ``row_starts[r] : row_starts[r + 1]``. ``cols``, ``rows`` and
    ``matrix`` arrive in the solver's own order and ``InternalColumn.COL`` and ``InternalColumn.ROW`` are
    contiguous ``0..n-1``, so they *are* the solver's indices and no sink
    builds a mapping. **``cols`` carries no ``InternalColumn.COL`` and ``matrix`` no
    ``InternalColumn.ROW``**: [`matrix_chunk`][] spells them back out. ``obj`` is sparse and
    **carries no order contract**, differing between two builds of one model,
    so a reader scatters it over the column index, as [`dense_columns`][]
    does.

    ``quad`` is the objective's quadratic part, one row per **unordered pair**
    of columns in ``(col_l, col_r)`` order: the objective contains
    ``coeff · x[col_l] · x[col_r]`` whole. A Hessian is
    :math:`\frac12 x^\top Q x`, the LP section is divided by two, Gurobi takes
    :math:`x^\top Q x`, so the conversion belongs to whoever loads it.

    ``qmatrix`` is the same form for the rows that carry one, ``(row, col_l,
    col_r, coeff)``. Its rows are a **contiguous tail** of the row indices from
    [`linear_row_count`][], so a sink holding linear and quadratic rows in
    different objects reads its answer back as two runs. A row of the tail may
    own no pair, where every one it had summed to zero.

    ``sos`` is ``(set, type, col, weight)`` in ``(set, weight)`` order, one row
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

    @cached_property
    def is_discrete(self) -> bool:
        """Whether the model is discrete: a column is integral, or a set restricts one."""
        return bool(self.sos.height) or bool(
            self.cols.select((pl.col(InternalColumn.DOMAIN) != 'continuous').any()).item()
        )

    @cached_property
    def linear_row_count(self) -> int:
        """How many rows a sink may load as linear constraints: where the quadratic tail starts, or every row."""
        return int(self.qmatrix[InternalColumn.ROW][0]) if self.qmatrix.height else self.row_count

    def dense_columns(self, infinity: float) -> ColumnVectors:
        """The column vectors over the column index, each fresh; a bound beyond *infinity* is absent."""
        import numpy as np

        return ColumnVectors(
            lb=np.clip(self.cols[InternalColumn.LB].to_numpy(), -infinity, infinity),
            ub=np.clip(self.cols[InternalColumn.UB].to_numpy(), -infinity, infinity),
            cost=_scattered(
                self.column_count,
                self.obj[InternalColumn.COL].to_numpy(),
                self.obj[InternalColumn.COEFFICIENT].to_numpy(),
                0.0,
            ),
            integral=(self.cols[InternalColumn.DOMAIN] != 'continuous').to_numpy(),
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

    @cached_property
    def structure(self) -> bytes:
        """A 16-byte digest of everything a re-solve may **not** change, so a model whose digest moved is loaded again.

        Bounds, costs, constants, a linear row's coefficients and the quadratic
        objective's coefficients are pushed
        ([`push`][specsolve._sinks.solver.Solver.push]); a quadratic
        constraint's linear part is the solver's question
        ([`keeps`][specsolve._sinks.solver.Solver.keeps]). The counts, the
        sparsity pattern, each row's comparison, each column's type, every SOS
        member and each quadratic constraint whole are digested. Every vector
        read has an order contract, so two builds of one model agree.
        """
        import hashlib

        import numpy as np

        digest = hashlib.blake2b(
            f'{self.column_count} {self.row_count} {self.objective_sense}'.encode(), digest_size=16
        )
        for vector in (
            self.cols[InternalColumn.DOMAIN].to_physical().to_numpy(),
            self.quad[InternalColumn.SMALLER_COL].to_numpy(),
            self.quad[InternalColumn.LARGER_COL].to_numpy(),
            self.qmatrix[InternalColumn.ROW].to_numpy(),
            self.qmatrix[InternalColumn.SMALLER_COL].to_numpy(),
            self.qmatrix[InternalColumn.LARGER_COL].to_numpy(),
            self.qmatrix[InternalColumn.COEFFICIENT].to_numpy(),
            self.rows.filter(pl.col(InternalColumn.ROW) >= self.linear_row_count)[InternalColumn.CONSTANT].to_numpy(),
            self.rows[InternalColumn.SENSE].to_physical().to_numpy(),
            self.matrix[InternalColumn.COL].to_numpy(),
            self.row_starts,
            *(self.sos[column].to_numpy() for column in self.sos.columns),
        ):
            digest.update(np.ascontiguousarray(vector).data)
        return digest.digest()

    def row_chunk(self, lo: int, hi: int) -> tuple[pl.DataFrame, Ints]:
        """Rows ``[lo, hi)`` as a solver's CSR API takes them: the ``(col, coeff)`` coefficients they own, and the starts.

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
        import numpy as np

        coefficients, starts = self.row_chunk(lo, hi)
        rows = np.repeat(np.arange(lo, hi, dtype=np.int64), np.diff(starts))
        return coefficients.with_columns(pl.Series(InternalColumn.ROW, rows))


def _scattered(count: int, at: Ints, values: Any, absent: Any) -> Any:  # pyrefly: ignore[explicit-any] — the dtype is the model's
    """*values* at the indices *at*, *absent* elsewhere."""
    import numpy as np

    dense = np.full(count, absent, dtype=values.dtype)
    dense[at] = values
    return dense


def ranges(total: int, budget: int, width: float) -> Iterator[tuple[int, int]]:
    """Half-open ``[lo, hi)`` ranges covering ``[0, total)``, each about ``budget`` elements where one unit weighs ``width``, at least 1."""
    per_chunk = max(1, int(budget // max(1.0, width)))
    for lo in range(0, total, per_chunk):
        yield lo, min(lo + per_chunk, total)
