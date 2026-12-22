"""What every sink reads.

The tables and the projections more than one sink needs, so two sinks cannot
disagree about the model they loaded.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from functools import cached_property
from typing import TYPE_CHECKING, Any, get_args

import numpy as np
import polars as pl
from mathspec import program

from specsolve._names import InternalColumn

if TYPE_CHECKING:
    from collections.abc import Iterator, Mapping
    from typing import Self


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

#: The fields of [`SinkTables`][] its digest reads, in its order; ``qmatrix`` and ``sos`` whole.
_STRUCTURAL = ('cols', 'quad', 'qmatrix', 'rows', 'matrix', 'row_starts', 'sos')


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

    @cached_property
    def has_integral(self) -> bool:
        """Whether a column takes whole values ([`IS_INTEGRAL`][])."""
        return bool(self.cols.select(IS_INTEGRAL.any()).item())

    @cached_property
    def is_discrete(self) -> bool:
        """Whether the model is discrete: a column is integral, or a set restricts one."""
        return bool(self.sos.height) or self.has_integral

    @cached_property
    def linear_row_count(self) -> int:
        """How many rows a sink may load as linear constraints: where the quadratic tail starts, or every row."""
        return int(self.qmatrix[InternalColumn.ROW][0]) if self.qmatrix.height else self.row_count

    def dense_columns(self, infinity: float) -> ColumnVectors:
        """The column vectors over the column index, each fresh; a bound beyond *infinity* is absent."""
        lb, ub = self.dense_bounds(infinity)
        return ColumnVectors(
            lb=lb,
            ub=ub,
            cost=self.dense_cost(),
            integral=self.cols.select(IS_INTEGRAL).to_series().to_numpy(),
        )

    def dense_bounds(self, infinity: float) -> tuple[Floats, Floats]:
        """Each column's lower and upper bound, one beyond *infinity* absent."""
        return (
            np.clip(self.cols[InternalColumn.LB].to_numpy(), -infinity, infinity),
            np.clip(self.cols[InternalColumn.UB].to_numpy(), -infinity, infinity),
        )

    def dense_cost(self) -> Floats:
        """Each column's linear cost, zero where the objective has none."""
        return _scattered(
            self.column_count,
            self.obj[InternalColumn.COL].to_numpy(),
            self.obj[InternalColumn.COEFFICIENT].to_numpy(),
            0.0,
        )

    def entries_at(self, at: Ints) -> tuple[Ints, Ints, Floats]:
        """The row, the column and the value of each matrix coefficient *at* names by its place in ``matrix``."""
        return (
            np.searchsorted(self.row_starts, at, side='right') - 1,
            self.matrix[InternalColumn.COL].to_numpy()[at],
            self.matrix[InternalColumn.COEFFICIENT].to_numpy()[at],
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

        digest = hashlib.blake2b(
            f'{self.column_count} {self.row_count} {self.objective_sense}'.encode(), digest_size=16
        )
        for name in _STRUCTURAL:
            for vector in self._structural_vectors(name):
                digest.update(np.ascontiguousarray(vector).data)
        return digest.digest()

    def _structural_vectors(self, name: str) -> tuple[np.ndarray, ...]:
        """Every vector [`structure`][] digests of the field *name*, one of [`_STRUCTURAL`][]."""
        match name:
            case 'cols':
                return (self.cols[InternalColumn.DOMAIN].to_physical().to_numpy(),)
            case 'quad':
                return tuple(self.quad[c].to_numpy() for c in (InternalColumn.SMALLER_COL, InternalColumn.LARGER_COL))
            case 'rows':
                senses = self.rows[InternalColumn.SENSE].to_physical().to_numpy()
                if not self.qmatrix.height:
                    return (senses,)
                tail = self.rows[InternalColumn.ROW].search_sorted(self.linear_row_count, 'left')
                return senses, self.rows[InternalColumn.CONSTANT].slice(tail).to_numpy()
            case 'matrix':
                return (self.matrix[InternalColumn.COL].to_numpy(),)
            case 'row_starts':
                return (self.row_starts,)
            case _:
                table = getattr(self, name)
                return tuple(table[column].to_numpy() for column in table.columns)

    def with_numbers(self, **numbers: Any) -> Self:  # pyrefly: ignore[explicit-any] — each field's own type
        """These tables with *numbers*, by field, in place of their own, and the digest kept where it still holds.

        A [`structure`][] read already is carried over where every vector it
        digests of a new field is equal, so a run of updates hashes one model
        once. The vectors are compared, never assumed: a coefficient that falls
        to zero moves the pattern.
        """
        new = replace(self, **numbers)
        if 'structure' in vars(self) and all(
            np.array_equal(was, now)
            for name in _STRUCTURAL
            if getattr(new, name) is not getattr(self, name)
            for was, now in zip(self._structural_vectors(name), new._structural_vectors(name), strict=True)
        ):
            vars(new)['structure'] = self.structure
        return new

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
