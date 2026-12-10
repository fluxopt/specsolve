"""What every sink reads, and nothing more.

The tables, the scalars a writer needs to size its batching, and the
projections more than one sink needs — the dense column and row vectors, the
matrix a chunk at a time — so two sinks cannot disagree about the model they
loaded.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property
from typing import TYPE_CHECKING, Any, get_args

import polars as pl
from mathspec import program

from specsolve._names import InternalColumn

if TYPE_CHECKING:
    import hashlib
    from collections.abc import Iterator, Mapping

    import numpy as np

#: The arrays a sink hands a solver. ``numpy.typing.NDArray`` leaves the shape
#: parameter ``Any``, and nothing here reads a rank, so these name the dtype
#: and say only that the shape is a tuple of ints.
type Floats = np.ndarray[tuple[int, ...], np.dtype[np.float64]]
type Ints = np.ndarray[tuple[int, ...], np.dtype[np.int64]]
type Bools = np.ndarray[tuple[int, ...], np.dtype[np.bool_]]


@dataclass(frozen=True)
class ColumnVectors:
    """The per-column vectors a solver sink is handed, each as long as the model has columns."""

    lb: Floats
    ub: Floats
    cost: Floats
    integral: Bools


@dataclass(frozen=True)
class RowVectors:
    """A sense code and a constant, each as long as the model has rows."""

    sense: np.ndarray[tuple[int, ...], np.dtype[np.uint8]]
    constant: Floats


@dataclass(frozen=True)
class MatrixChunk:
    """One chunk of rows ``[lo, hi)`` and the coefficients those rows own.

    ``starts`` is the offset of each row's coefficients within the chunk — what a
    solver's matrix API asks for. A row with no coefficients takes the next row's
    offset, and so occupies no span.
    """

    lo: int
    hi: int
    coefficients: pl.DataFrame
    starts: Ints

    @property
    def height(self) -> int:
        """How many rows the chunk spans — coefficients or not."""
        return self.hi - self.lo


#: ``sense`` as a number. The vocabulary is the language's; the order is
#: arbitrary and shared, since a solver indexes its own spelling with these.
SENSE_CODES: Mapping[program.ConstraintSense, int] = {
    sense: code for code, sense in enumerate(get_args(program.ConstraintSense))
}

#: The dtype the ``rows`` table holds a comparison in. Built from
#: [`SENSE_CODES`][] so a category's index *is* its code.
SENSE = pl.Enum(list(SENSE_CODES))

#: The letter MPS and Xpress both spell each [`SENSE_CODES`][] comparison with;
#: a new sense raises here at import.
SENSE_LETTERS: Mapping[str, str] = {sense: {'<=': 'L', '>=': 'G', '==': 'E'}[sense] for sense in SENSE_CODES}

#: Whether a ``cols`` row takes whole values: every domain but ``continuous`` does.
IS_INTEGRAL = pl.col(InternalColumn.DOMAIN) != 'continuous'


@dataclass(frozen=True)
class SinkTables:
    r"""The built model, as a sink sees it.

    ``cols`` ``(LB, UB, DOMAIN)``, ``obj`` ``(COL, COEFFICIENT)``, ``rows``
    ``(ROW, SENSE, CONSTANT)`` and ``matrix`` in CSR: ``(COL, COEFFICIENT)`` in
    row-major order, each an [`InternalColumn`][specsolve._names.InternalColumn] member, with
    ``row_starts[r] : row_starts[r + 1]`` the half-open span row ``r`` owns.
    The objective constant lives outside the tables, having no column to
    attach to.

    ``quad`` is the objective's quadratic part, ``(SMALLER_COL, LARGER_COL,
    COEFFICIENT)`` in that order, one row per **unordered pair** of columns: the
    objective contains ``COEFFICIENT · x[SMALLER_COL] · x[LARGER_COL]``, whole. Three sinks spell that three ways —
    a Hessian is :math:`\frac12 x^\top Q x`, the LP section is divided by two,
    Gurobi takes :math:`x^\top Q x` — so the conversion belongs to whoever
    loads it. Empty for every affine model.

    ``qmatrix`` is the same form for the *rows* that carry one:
    ``(ROW, SMALLER_COL, LARGER_COL, COEFFICIENT)``. Its rows are a **contiguous tail** of the
    row indices, beginning at [`linear_row_count`][] — the engine builds
    quadratic coefficients last — so a sink holding linear and quadratic rows
    in different objects reads its answer back as two runs, not a scatter. A
    row of the tail may own no pair, where every one it had summed to zero.

    ``sos`` is ``(SOS_SET, SOS_TYPE, COL, SOS_WEIGHT)`` in ``(SOS_SET, SOS_WEIGHT)`` order, one row
    per member. A sink may be unable to ingest it, as it may ``quad`` and
    ``qmatrix``: each is a *sink capability*, so a sink without it refuses a
    model that holds a row of that table.

    ``cols``, ``rows`` and ``matrix`` arrive in the solver's own order —
    ``cols`` by column, the other two by row — and ``InternalColumn.COL`` and ``InternalColumn.ROW`` are
    contiguous ``0..n-1``, so they *are* the solver's indices: every dense vector is
    read positionally and no sink builds a mapping. **``cols`` carries no
    ``InternalColumn.COL`` and ``matrix`` no ``InternalColumn.ROW``**: a ``cols`` row's position is its
    index, and a coefficient's row is where it sits between two starts;
    [`matrix_chunk`][] spells them back out. ``obj`` keeps its ``InternalColumn.COL``, being
    sparse, and **carries no order contract**: its row order differs between
    two builds of one model, so anything that reads it must scatter it over the
    column index, as [`dense_columns`][] does.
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
    #: ``None`` where the file declares no objective — a feasibility problem,
    #: which asks whether the constraints can be met and has no direction to
    #: be optimised in. A sink whose format needs a keyword anyway picks one
    #: at its own edge over an empty objective, where every direction agrees.
    objective_sense: program.ObjectiveSense | None
    objective_constant: float

    def _spans(self, budget: int | None) -> Iterator[tuple[int, int]]:
        """The row ranges both chunk readers walk; ``budget=None`` is one span.

        Width is the average row, since a reader pays in nonzeros: 100k rows is
        900k coefficients in one model and 10M in another.
        """
        linear = self.linear_row_count
        if budget is None:
            return iter([(0, linear)])
        return ranges(linear, budget, self.matrix.height / max(1, self.row_count))

    def rows_of(self, entries: Ints) -> Ints:
        """The row each of the matrix's *entries*, by position in ``matrix``, stands in."""
        import numpy as np

        return np.searchsorted(self.row_starts, entries, side='right') - 1

    def _span(self, lo: int, hi: int) -> pl.DataFrame:
        """The coefficients rows ``[lo, hi)`` own.

        Both chunk readers slice through here, so the CSR arithmetic and the
        half-open ``hi`` bound cannot drift between them.
        """
        first = int(self.row_starts[lo])
        return self.matrix.slice(first, int(self.row_starts[hi]) - first)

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
        """The column vectors over the solver's index, ready to hand over unedited.

        *infinity* is the solver's own spelling of an absent bound. A variable
        in no objective term costs zero. Every vector returned is freshly
        produced — nothing aliases the built model.
        """
        prepared = self.cols.select(
            _finite(pl.col(InternalColumn.LB), infinity).alias(InternalColumn.LB),
            _finite(pl.col(InternalColumn.UB), infinity).alias(InternalColumn.UB),
            IS_INTEGRAL.alias(InternalColumn.INTEGRAL),
        )
        return ColumnVectors(
            lb=prepared[InternalColumn.LB].to_numpy(),
            ub=prepared[InternalColumn.UB].to_numpy(),
            cost=self._dense_cost(),
            integral=prepared[InternalColumn.INTEGRAL].to_numpy(),
        )

    def _dense_cost(self) -> np.ndarray[tuple[int, ...], np.dtype[np.float64]]:
        """The objective's linear coefficient per column, zero for a column in no term; ``obj`` is sparse and unordered."""
        return _scattered(
            self.column_count,
            self.obj[InternalColumn.COL].to_numpy(),
            self.obj[InternalColumn.COEFFICIENT].to_numpy(),
            0.0,
        )

    def dense_rows(self, infinity: float) -> RowVectors:
        """The row half of [`dense_columns`][], so a chunk of rows is a slice rather than a search.

        It stops at the sense, a [`SENSE_CODES`][] byte, because that is where
        the solvers part — HiGHS wants ``lower``/``upper``, the others a
        comparison and constant. A row with no coefficient gets a comparison
        nothing can fail (``>=`` against ``-infinity``) rather than the
        ``== 0`` that would be an equality the model never stated.
        """
        sided = self.rows.select(
            InternalColumn.ROW,
            pl.col(InternalColumn.SENSE).to_physical().cast(pl.UInt8).alias(InternalColumn.SENSE_CODE),
            InternalColumn.CONSTANT,
        )
        if sided.height == self.row_count:
            return RowVectors(
                sense=sided[InternalColumn.SENSE_CODE].to_numpy(), constant=sided[InternalColumn.CONSTANT].to_numpy()
            )
        at = sided[InternalColumn.ROW].to_numpy()
        return RowVectors(
            sense=_scattered(self.row_count, at, sided[InternalColumn.SENSE_CODE].to_numpy(), SENSE_CODES['>=']),
            constant=_scattered(self.row_count, at, sided[InternalColumn.CONSTANT].to_numpy(), -infinity),
        )

    @cached_property
    def structure(self) -> bytes:
        """A digest of everything a re-solve may **not** change.

        The question a loaded solver asks of a rebuilt model: may I keep what
        I hold and take the new numbers by value? Bounds, costs and right-hand
        sides go in that way, and so do a linear row's coefficients
        ([`push`][specsolve._sinks.solver.Solver.push]); a quadratic
        constraint's linear part is the solver's own question
        ([`keeps`][specsolve._sinks.solver.Solver.keeps]).
        The counts, which column each coefficient sits in, each row's comparison,
        each column's type, every SOS member, the quadratic objective's
        pattern and each quadratic *constraint* whole — coefficients and
        constant — do not, so a model whose digest moved is loaded
        again. A quadratic objective coefficient that merely changed is pushed.

        Every vector read has an order contract, so two builds of one model
        agree.
        """
        return _digest(
            f'{self.column_count} {self.row_count} {self.objective_sense}'.encode(),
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
        ).digest()

    def sets(self) -> Iterator[tuple[int, pl.Series, pl.Series]]:
        """Each special-ordered set: its type, member columns, and weights, in ``(set, weight)`` order.

        The type is read off the first member, every member carrying the same
        one. Nothing here is pushed on an update: a set is [`structure`][].
        """
        for members in self.sos.partition_by(InternalColumn.SOS_SET, maintain_order=True):
            yield (
                members.item(0, InternalColumn.SOS_TYPE),
                members.get_column(InternalColumn.COL),
                members.get_column(InternalColumn.SOS_WEIGHT),
            )

    def quadratic_rows(self) -> Iterator[tuple[int, pl.DataFrame]]:
        """Each row from [`linear_row_count`][] on, ascending, and the ``(SMALLER_COL, LARGER_COL, COEFFICIENT)`` coefficients it owns.

        One row at a time, since every API that takes a quadratic constraint
        takes one per call. A row of the tail whose every pair summed to zero
        owns none, and is still a row: ``0 >= 4`` is infeasible.
        """
        owned = {
            int(row): coefficients.select(
                InternalColumn.SMALLER_COL, InternalColumn.LARGER_COL, InternalColumn.COEFFICIENT
            )
            for (row,), coefficients in self.qmatrix.group_by(InternalColumn.ROW, maintain_order=True)
        }
        none = self.qmatrix.clear().select(
            InternalColumn.SMALLER_COL, InternalColumn.LARGER_COL, InternalColumn.COEFFICIENT
        )
        for row in range(self.linear_row_count, self.row_count):
            yield row, owned.get(row, none)

    def row_chunks(self, budget: int | None) -> Iterator[MatrixChunk]:
        """Each chunk of rows with the coefficients it owns — every sink's reader.

        A chunk is a ``slice`` by ``row_starts``, so nothing is sorted or
        searched. A sink that needs the ``InternalColumn.ROW`` indices asks
        [`matrix_chunk`][] with the chunk's own range, so its spans and coefficients
        cannot disagree.
        """
        for lo, hi in self._spans(budget):
            yield MatrixChunk(lo, hi, self._span(lo, hi), self.row_starts[lo:hi] - self.row_starts[lo])

    def matrix_chunk(self, lo: int, hi: int) -> pl.DataFrame:
        """Rows ``[lo, hi)`` of the matrix with their ``InternalColumn.ROW`` indices spelled back out of ``row_starts``."""
        import numpy as np

        rows = np.repeat(np.arange(lo, hi, dtype=np.int64), np.diff(self.row_starts[lo : hi + 1]))
        return self._span(lo, hi).with_columns(pl.Series(InternalColumn.ROW, rows))


def _digest(head: bytes, *vectors: np.ndarray) -> hashlib.blake2b:
    """A 16-byte blake2b over *head* and then each of *vectors*' bytes, in the order given."""
    import hashlib

    import numpy as np

    digest = hashlib.blake2b(head, digest_size=16)
    for vector in vectors:
        digest.update(np.ascontiguousarray(vector).data)
    return digest


def _finite(value: pl.Expr, infinity: float) -> pl.Expr:
    """*value* with each infinity as the finite sentinel the asking solver reads as one.

    A ``NaN`` never arrives: [`tidy_sources`][specsolve._sources.tidy_sources] refuses one in a parameter and the schema
    one written in the file.
    """
    return (
        pl.when(value == float('inf'))
        .then(pl.lit(infinity))
        .when(value == float('-inf'))
        .then(pl.lit(-infinity))
        .otherwise(value)
    )


def _scattered(count: int, at: Ints, values: Any, absent: Any) -> Any:  # pyrefly: ignore[explicit-any] — the dtype is the model's
    """*values* written at the solver index each one belongs to, *absent* elsewhere."""
    import numpy as np

    dense = np.full(count, absent, dtype=values.dtype)
    dense[at] = values
    return dense


def ranges(total: int, budget: int, width: float) -> Iterator[tuple[int, int]]:
    """Half-open ``[lo, hi)`` ranges covering ``[0, total)``, each holding about ``budget`` elements.

    One unit costs ``width`` of them, and every caller states it — a row is
    its average nonzeros, a column is one. A ``width`` below 1 is read as 1.
    Empty input yields nothing rather than one empty range.
    """
    per_chunk = max(1, int(budget // max(1.0, width)))
    for lo in range(0, total, per_chunk):
        yield lo, min(lo + per_chunk, total)
