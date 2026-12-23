"""What every sink reads.

The tables and the projections more than one sink needs, so two sinks cannot
disagree about the model they loaded.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from functools import cached_property
from typing import TYPE_CHECKING, Literal, NamedTuple, get_args

import numpy as np
import polars as pl
from mathspec import program

from specsolve._names import InternalColumn

if TYPE_CHECKING:
    from collections.abc import Iterable, Iterator, Mapping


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

#: A vector of [`ModelNumbers`][].
type VectorName = Literal['lb', 'ub', 'cost', 'constant', 'coefficient', 'quadratic', 'objective_constant']

#: The indices at which each vector moved, for the ones that did.
type Changes = dict[VectorName, np.ndarray[tuple[int, ...], np.dtype[np.int32]]]


class Write(NamedTuple):
    """*values* for the vector *vector* at the indices *at*, each index once."""

    vector: VectorName
    at: slice | Ints
    values: Floats


@dataclass(frozen=True, eq=False)
class ModelStructure:
    """What a loaded solver keeps through an update: every index, type and comparison of a model, and none of its numbers.

    An update that moves numbers alone hands the same object on, so a solver
    that holds it has nothing to compare.

    Attributes:
        column_count: How many columns the model has.
        row_count: How many rows it has.
        objective_sense: ``None`` for a feasibility problem. A sink whose
            format needs a keyword picks one at its own edge: over an empty
            objective every direction agrees.
        domains: Each column's domain.
        senses: Each row's comparison, a [`SENSE`][] value.
        row_starts: Row ``r`` owns the matrix coefficients
            ``row_starts[r] : row_starts[r + 1]``.
        matrix_columns: The column of each matrix coefficient, in ``(row, column)`` order.
        quad_pairs: The ``(SMALLER_COL, LARGER_COL)`` of each quadratic
            coefficient of the objective, in that order.
        qmatrix: The quadratic constraints whole, ``(ROW, SMALLER_COL,
            LARGER_COL, COEFFICIENT)``, as no solver takes a number of one in
            place. Their rows are a contiguous tail of the row indices.
        sos: ``(SOS_SET, SOS_TYPE, COL, SOS_WEIGHT)`` in ``(SOS_SET, SOS_WEIGHT)`` order, one row per member.
    """

    column_count: int
    row_count: int
    objective_sense: program.ObjectiveSense | None
    domains: pl.Series
    senses: pl.Series
    row_starts: Ints
    matrix_columns: np.ndarray[tuple[int, ...], np.dtype[np.int32]]
    quad_pairs: pl.DataFrame
    qmatrix: pl.DataFrame
    sos: pl.DataFrame

    @cached_property
    def integral(self) -> np.ndarray[tuple[int, ...], np.dtype[np.bool_]]:
        """Whether each column takes whole values ([`IS_INTEGRAL`][])."""
        return self.domains.to_frame(InternalColumn.DOMAIN).select(IS_INTEGRAL).to_series().to_numpy()

    @cached_property
    def has_integral(self) -> bool:
        """Whether a column takes whole values."""
        return bool(self.integral.any())

    @cached_property
    def is_discrete(self) -> bool:
        """Whether the model is discrete: a column is integral, or a set restricts one."""
        return bool(self.sos.height) or self.has_integral

    @cached_property
    def linear_row_count(self) -> int:
        """How many rows a sink may load as linear constraints: where the quadratic tail starts, or every row."""
        return int(self.qmatrix[InternalColumn.ROW][0]) if self.qmatrix.height else self.row_count

    @cached_property
    def sense_codes(self) -> np.ndarray[tuple[int, ...], np.dtype[np.uint8]]:
        """Each row's comparison as its [`SENSE_CODES`][] byte."""
        return self.senses.to_physical().cast(pl.UInt8).to_numpy()

    def indices_at(self, at: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """The row and the column of each matrix coefficient *at* names by its place in the matrix."""
        return np.searchsorted(self.row_starts, at, side='right') - 1, self.matrix_columns[at]

    @cached_property
    def digest(self) -> bytes:
        """16 bytes that differ between two structures that do, so a solver compares a rebuilt model's with its own without keeping the old one.

        Every vector read has an order contract, so two builds of one model agree.
        """
        import hashlib

        digest = hashlib.blake2b(
            f'{self.column_count} {self.row_count} {self.objective_sense}'.encode(), digest_size=16
        )
        tables = (self.quad_pairs, self.qmatrix, self.sos)
        for vector in (
            self.domains.to_physical().to_numpy(),
            self.sense_codes,
            self.row_starts,
            self.matrix_columns,
            *(column.to_numpy() for table in tables for column in table),
        ):
            digest.update(np.ascontiguousarray(vector).data)
        return digest.digest()


@dataclass(frozen=True, eq=False)
class ModelNumbers:
    r"""What an update may move on a loaded solver, a vector per kind of number, none of them ever written to again.

    A changed vector is a new array and an unchanged one the same object, so
    whoever holds an earlier one may keep reading it, and [`changes_since`][]
    compares only the vectors that are new.

    Attributes:
        lb: Each column's lower bound.
        ub: Each column's upper bound.
        cost: Each column's linear cost.
        constant: What each row is compared with.
        coefficient: Each matrix coefficient, in the order of ``matrix_columns``.
        quadratic: The objective's coefficient on each of ``quad_pairs``,
            whole: the objective contains ``quadratic · x[smaller] · x[larger]``.
            A Hessian is :math:`\frac12 x^\top Q x`, the LP section is divided
            by two and Gurobi takes :math:`x^\top Q x`, so the conversion
            belongs to whoever loads it.
        objective_constant: One number.
    """

    lb: Floats
    ub: Floats
    cost: Floats
    constant: Floats
    coefficient: Floats
    quadratic: Floats
    objective_constant: Floats

    def __post_init__(self) -> None:
        for name in get_args(VectorName.__value__):
            getattr(self, name).flags.writeable = False

    def written(self, writes: Iterable[Write]) -> ModelNumbers:
        """These numbers with each of *writes* in a copy of its vector, one copy however many land there.

        The values are copied too: polars reads a caller's numpy array in
        place, and a caller may write to theirs before the next update.
        """
        new: dict[VectorName, Floats] = {}
        for vector, at, values in writes:
            if vector not in new:
                new[vector] = getattr(self, vector).copy()
            new[vector][at] = values
        return replace(self, **new)

    def changes_since(self, last: ModelNumbers) -> Changes:
        """Where each vector differs from *last*'s, of the same structure; a vector that is the same object is not read."""
        changes: Changes = {}
        for name in get_args(VectorName.__value__):
            now, was = getattr(self, name), getattr(last, name)
            if now is not was and (at := np.flatnonzero(now != was)).size:
                changes[name] = at.astype(np.int32)
        return changes


@dataclass(frozen=True, eq=False)
class SinkTables:
    """The built model, as a sink sees it: its [`ModelStructure`][] and its [`ModelNumbers`][].

    ``cols``, ``rows``, ``matrix``, ``obj`` and ``quad`` are the two side by
    side, as the file writers and a readback join them, each made on its first
    read. A row's position in ``cols`` is its column, and ``matrix`` is in
    ``(row, column)`` order: [`matrix_chunk`][] spells its rows out.
    """

    structure: ModelStructure
    numbers: ModelNumbers

    @property
    def column_count(self) -> int:
        """How many columns the model has."""
        return self.structure.column_count

    @property
    def row_count(self) -> int:
        """How many rows the model has."""
        return self.structure.row_count

    @property
    def objective_sense(self) -> program.ObjectiveSense | None:
        """Which way the objective goes, ``None`` without one."""
        return self.structure.objective_sense

    @property
    def objective_constant(self) -> float:
        """What the objective holds beside its variables."""
        return float(self.numbers.objective_constant[0])

    @property
    def row_starts(self) -> Ints:
        """Where each row's coefficients start in ``matrix``."""
        return self.structure.row_starts

    @property
    def qmatrix(self) -> pl.DataFrame:
        """The quadratic constraints' pairs."""
        return self.structure.qmatrix

    @property
    def sos(self) -> pl.DataFrame:
        """The special-ordered sets' members."""
        return self.structure.sos

    @cached_property
    def cols(self) -> pl.DataFrame:
        """``(LB, UB, DOMAIN)`` per column."""
        n = self.numbers
        return pl.DataFrame(
            {InternalColumn.LB: n.lb, InternalColumn.UB: n.ub, InternalColumn.DOMAIN: self.structure.domains}
        )

    @cached_property
    def rows(self) -> pl.DataFrame:
        """``(ROW, SENSE, CONSTANT)`` per row."""
        return pl.DataFrame(
            {
                InternalColumn.ROW: np.arange(self.row_count, dtype=np.int64),
                InternalColumn.SENSE: self.structure.senses,
                InternalColumn.CONSTANT: self.numbers.constant,
            }
        )

    @cached_property
    def matrix(self) -> pl.DataFrame:
        """``(COL, COEFFICIENT)`` per matrix coefficient."""
        return pl.DataFrame(
            {InternalColumn.COL: self.structure.matrix_columns, InternalColumn.COEFFICIENT: self.numbers.coefficient}
        )

    @cached_property
    def obj(self) -> pl.DataFrame:
        """``(COL, COEFFICIENT)`` per column the objective has a linear cost for."""
        at = np.flatnonzero(self.numbers.cost)
        return pl.DataFrame(
            {InternalColumn.COL: at.astype(np.int32), InternalColumn.COEFFICIENT: self.numbers.cost[at]}
        )

    @cached_property
    def quad(self) -> pl.DataFrame:
        """``(SMALLER_COL, LARGER_COL, COEFFICIENT)`` per unordered pair of the objective."""
        return self.structure.quad_pairs.with_columns(pl.Series(InternalColumn.COEFFICIENT, self.numbers.quadratic))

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


def ranges(total: int, budget: int, width: float) -> Iterator[tuple[int, int]]:
    """Half-open ``[lo, hi)`` ranges covering ``[0, total)``, each about ``budget`` elements where one unit weighs ``width``, at least 1."""
    per_chunk = max(1, int(budget // max(1.0, width)))
    for lo in range(0, total, per_chunk):
        yield lo, min(lo + per_chunk, total)
