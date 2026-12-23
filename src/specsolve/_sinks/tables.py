"""What every sink reads.

The tables and the projections more than one sink needs, so two sinks cannot
disagree about the model they loaded.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property
from typing import TYPE_CHECKING, Any, Literal, get_args

import numpy as np
import polars as pl
from mathspec import program

from specsolve._names import InternalColumn

if TYPE_CHECKING:
    from collections.abc import Iterator, Mapping


#: A solver index array.
type Ints = np.ndarray[tuple[int, ...], np.dtype[np.int64]]
#: Indices as a solver library takes them.
type Indices = np.ndarray[tuple[int, ...], np.dtype[np.int32]]
#: A number per column or per row.
type Floats = np.ndarray[tuple[int, ...], np.dtype[np.float64]]

#: ``sense`` as a number, which a solver indexes its own spelling with.
SENSE_CODES: Mapping[program.ConstraintSense, int] = {
    sense: code for code, sense in enumerate(get_args(program.ConstraintSense))
}

#: The dtype of ``rows.sense``, each category's index its [`SENSE_CODES`][] code.
SENSE = pl.Enum(list(SENSE_CODES))

#: The dtype of ``cols.domain``.
DOMAIN = pl.Enum(get_args(program.VariableDomain))

#: The letter MPS and Xpress both spell each [`SENSE_CODES`][] comparison with;
#: a new sense raises here at import.
SENSE_LETTERS: Mapping[str, str] = {sense: {'<=': 'L', '>=': 'G', '==': 'E'}[sense] for sense in SENSE_CODES}

#: Whether a ``cols`` row takes whole values: every domain but ``continuous`` does.
IS_INTEGRAL = pl.col(InternalColumn.DOMAIN) != 'continuous'


#: A vector of numbers a loaded model holds, which an update may change.
type VectorName = Literal['lb', 'ub', 'cost', 'constant', 'coefficient', 'quadratic', 'objective_constant']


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


@dataclass(frozen=True, eq=False)
class ModelStructure:
    """What an update of numbers keeps, so a model whose structure moved is loaded again.

    The counts, the sparsity pattern, each row's comparison, each column's
    type, every SOS member, and each quadratic constraint whole but for its
    linear part, which is the solver's question
    ([`keeps`][specsolve._sinks.solver.Solver.keeps]). Every vector has an
    order contract, so two builds of one model agree.
    """

    domains: pl.Series
    #: ``(ROW, SENSE)``.
    senses: pl.DataFrame
    matrix_columns: Ints
    row_starts: Ints
    #: ``(SMALLER_COL, LARGER_COL)``.
    pairs: pl.DataFrame
    qmatrix: pl.DataFrame
    sos: pl.DataFrame
    #: The constant of each quadratic row.
    quadratic_constants: Floats
    column_count: int
    row_count: int
    #: ``None`` for a feasibility problem. A sink whose format needs a keyword
    #: picks one at its own edge: over an empty objective every direction agrees.
    objective_sense: program.ObjectiveSense | None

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
    def dense_senses(self) -> np.ndarray[tuple[int, ...], np.dtype[np.uint8]]:
        """The [`SENSE_CODES`][] byte of each row, a row absent from ``senses`` as [`SinkTables.dense_rows`][] has it."""
        codes = self.senses[InternalColumn.SENSE].to_physical().cast(pl.UInt8).to_numpy()
        if self.senses.height == self.row_count:
            return codes
        return scattered(self.row_count, self.senses[InternalColumn.ROW].to_numpy(), codes, SENSE_CODES['>='])

    @cached_property
    def digest(self) -> bytes:
        """A 16-byte digest of all of it: what a solver keeps once a build has let go of the structure it loaded."""
        import hashlib

        digest = hashlib.blake2b(
            f'{self.column_count} {self.row_count} {self.objective_sense}'.encode(), digest_size=16
        )
        for vector in self._vectors():
            digest.update(np.ascontiguousarray(vector).data)
        return digest.digest()

    def same_as(self, other: ModelStructure) -> bool:
        """Whether *other* is the same structure, found out without a digest of either."""
        counts = [(s.column_count, s.row_count, s.objective_sense) for s in (self, other)]
        return counts[0] == counts[1] and all(
            np.array_equal(a, b) for a, b in zip(self._vectors(), other._vectors(), strict=True)
        )

    def _vectors(self) -> list[np.ndarray]:
        return [
            self.domains.to_physical().to_numpy(),
            *(column.to_numpy() for column in (*self.pairs, *self.qmatrix)),
            self.quadratic_constants,
            self.senses[InternalColumn.SENSE].to_physical().to_numpy(),
            self.matrix_columns,
            self.row_starts,
            *(column.to_numpy() for column in self.sos),
        ]


@dataclass(frozen=True, eq=False)
class ModelNumbers:
    """The numbers of a model, a vector each. Never written to: an update puts a new array in place of one, and keeps every other."""

    lb: Floats
    ub: Floats
    cost: Floats
    constant: Floats
    coefficient: Floats
    quadratic: Floats
    #: The objective's constant, alone in its array.
    objective_constant: Floats


@dataclass(frozen=True, eq=False)
class VectorChange:
    """The elements of one vector that moved: each one's index in the whole vector, ascending, and what it is now."""

    at: Indices
    values: Floats


#: What an update moved, vector by vector.
type Changes = Mapping[VectorName, VectorChange]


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

    An update of numbers keeps ``structure`` and puts new ``numbers`` beside
    it. The tables above are spelled out of the two when read.
    """

    structure: ModelStructure
    numbers: ModelNumbers

    @classmethod
    def of(
        cls,
        *,
        cols: pl.DataFrame,
        obj: pl.DataFrame,
        quad: pl.DataFrame,
        qmatrix: pl.DataFrame,
        rows: pl.DataFrame,
        matrix: pl.DataFrame,
        sos: pl.DataFrame,
        row_starts: Ints,
        column_count: int,
        row_count: int,
        objective_sense: program.ObjectiveSense | None,
        objective_constant: float,
    ) -> SinkTables:
        """The tables a build makes, split into structure and numbers, as an update takes them."""
        c = InternalColumn
        constant = rows[c.CONSTANT].to_numpy()
        tail = rows[c.ROW].search_sorted(qmatrix[c.ROW][0], 'left') if qmatrix.height else rows.height
        structure = ModelStructure(
            domains=cols[c.DOMAIN],
            senses=rows.select(c.ROW, c.SENSE),
            matrix_columns=matrix[c.COL].to_numpy(),
            row_starts=row_starts,
            pairs=quad.select(c.SMALLER_COL, c.LARGER_COL),
            qmatrix=qmatrix,
            sos=sos,
            quadratic_constants=constant[tail:],
            column_count=column_count,
            row_count=row_count,
            objective_sense=objective_sense,
        )
        cost = scattered(column_count, obj[c.COL].to_numpy(), obj[c.COEFFICIENT].to_numpy(), 0.0)
        numbers = ModelNumbers(
            lb=cols[c.LB].to_numpy(),
            ub=cols[c.UB].to_numpy(),
            cost=cost,
            constant=constant,
            coefficient=matrix[c.COEFFICIENT].to_numpy(),
            quadratic=quad[c.COEFFICIENT].to_numpy(),
            objective_constant=np.array([objective_constant]),
        )
        return cls(structure, numbers)

    @property
    def column_count(self) -> int:
        return self.structure.column_count

    @property
    def row_count(self) -> int:
        return self.structure.row_count

    @property
    def row_starts(self) -> Ints:
        return self.structure.row_starts

    @property
    def objective_sense(self) -> program.ObjectiveSense | None:
        return self.structure.objective_sense

    @property
    def objective_constant(self) -> float:
        return float(self.numbers.objective_constant[0])

    @property
    def qmatrix(self) -> pl.DataFrame:
        return self.structure.qmatrix

    @property
    def sos(self) -> pl.DataFrame:
        return self.structure.sos

    @property
    def has_integral(self) -> bool:
        return self.structure.has_integral

    @property
    def is_discrete(self) -> bool:
        return self.structure.is_discrete

    @property
    def linear_row_count(self) -> int:
        return self.structure.linear_row_count

    @cached_property
    def cols(self) -> pl.DataFrame:
        n = self.numbers
        return pl.DataFrame(
            {InternalColumn.LB: n.lb, InternalColumn.UB: n.ub, InternalColumn.DOMAIN: self.structure.domains}
        )

    @cached_property
    def obj(self) -> pl.DataFrame:
        at = np.flatnonzero(self.numbers.cost)
        return pl.DataFrame(
            {InternalColumn.COL: at.astype(np.int32), InternalColumn.COEFFICIENT: self.numbers.cost[at]}
        )

    @cached_property
    def rows(self) -> pl.DataFrame:
        return self.structure.senses.with_columns(pl.Series(InternalColumn.CONSTANT, self.numbers.constant))

    @cached_property
    def matrix(self) -> pl.DataFrame:
        return pl.DataFrame(
            {InternalColumn.COL: self.structure.matrix_columns, InternalColumn.COEFFICIENT: self.numbers.coefficient}
        )

    @cached_property
    def quad(self) -> pl.DataFrame:
        return self.structure.pairs.with_columns(pl.Series(InternalColumn.COEFFICIENT, self.numbers.quadratic))

    def dense_columns(self, infinity: float) -> ColumnVectors:
        """The column vectors over the column index; a bound beyond *infinity* is absent."""
        numbers = self.numbers
        return ColumnVectors(
            lb=np.clip(numbers.lb, -infinity, infinity),
            ub=np.clip(numbers.ub, -infinity, infinity),
            cost=numbers.cost,
            integral=self.structure.integral,
        )

    def dense_rows(self, infinity: float) -> RowVectors:
        """The row vectors over the row index.

        A row absent from ``rows`` gets ``>=`` against ``-infinity``, which
        nothing can fail, rather than an ``== 0`` the model never stated.
        """
        constant, senses = self.numbers.constant, self.structure.senses
        if senses.height < self.row_count:
            constant = scattered(self.row_count, senses[InternalColumn.ROW].to_numpy(), constant, -infinity)
        return RowVectors(sense=self.structure.dense_senses, constant=constant)

    def coordinates_of(self, at: Indices) -> tuple[Ints, Ints]:
        """The row and the column of each coefficient *at* names by its position in ``matrix``."""
        return np.searchsorted(self.row_starts, at, side='right') - 1, self.structure.matrix_columns[at]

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


def moved_since(now: ModelNumbers, last: ModelNumbers, vector: VectorName) -> VectorChange:
    """What moved in *vector* between two models of one structure; an array that is the object *last* holds is not read."""
    new, old = getattr(now, vector), getattr(last, vector)
    if new is old:
        return VectorChange(np.empty(0, dtype=np.int32), np.empty(0))
    at = moved_at(new, old) if vector == 'coefficient' else np.flatnonzero(new != old)
    return VectorChange(at.astype(np.int32), new[at])


def moved_at(new: Floats, previous: Floats) -> Ints:
    """Where *new* is more than 1e-12 relative from *previous*: a coefficient summed over rows in another order moves in its last bits."""
    differs = np.flatnonzero(new != previous)
    return differs[~np.isclose(new[differs], previous[differs], rtol=1e-12, atol=0.0)]


def scattered(count: int, at: Ints | Indices, values: Any, absent: Any) -> Any:  # pyrefly: ignore[explicit-any] — the dtype is the model's
    """*values* at the indices *at*, *absent* elsewhere."""
    dense = np.full(count, absent, dtype=values.dtype)
    dense[at] = values
    return dense


def ranges(total: int, budget: int, width: float) -> Iterator[tuple[int, int]]:
    """Half-open ``[lo, hi)`` ranges covering ``[0, total)``, each about ``budget`` elements where one unit weighs ``width``, at least 1."""
    per_chunk = max(1, int(budget // max(1.0, width)))
    for lo in range(0, total, per_chunk):
        yield lo, min(lo + per_chunk, total)
