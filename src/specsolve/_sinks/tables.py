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
    from collections.abc import Iterator, Mapping, Sequence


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
    """Every number an update may change, a vector each, never written to: an update puts a new array in place of one."""

    lb: Floats
    ub: Floats
    cost: Floats
    constant: Floats
    coefficient: Floats
    quadratic: Floats
    objective_constant: float


@dataclass(frozen=True, eq=False)
class VariablePart:
    """One variable's share of the model: its domain and its bounds, a number per column."""

    domains: pl.Series
    lb: Floats
    ub: Floats


@dataclass(frozen=True, eq=False)
class ConstraintStructure:
    """What an update of numbers keeps of one constraint, its rows counted from its own first."""

    senses: pl.DataFrame
    matrix_columns: Ints
    row_starts: Ints

    def same_as(self, other: ConstraintStructure) -> bool:
        """Whether *other* has a coefficient at the same places."""
        return np.array_equal(self.row_starts, other.row_starts) and np.array_equal(
            self.matrix_columns, other.matrix_columns
        )


@dataclass(frozen=True, eq=False)
class ConstraintPart:
    """One constraint's share of the model: its structure, a constant per row and a number per coefficient."""

    structure: ConstraintStructure
    constant: Floats
    coefficient: Floats


@dataclass(frozen=True, eq=False)
class ObjectivePart:
    """The objective: a cost per column, its products of two columns and its constant."""

    cost: Floats
    pairs: pl.DataFrame
    quadratic: Floats
    constant: float


@dataclass(frozen=True, eq=False)
class ModelParts:
    """The model as the entries it is made of, in index order; a part an update leaves alone stays the same object."""

    variables: Mapping[str, VariablePart]
    constraints: Mapping[str, ConstraintPart]
    objective: ObjectivePart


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
    it, and the tables above are spelled out of the two when read.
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
        """The tables a build makes, split into structure and numbers."""
        c = InternalColumn
        constant = rows[c.CONSTANT].to_numpy()
        tail = rows[c.ROW].search_sorted(qmatrix[c.ROW][0], 'left') if qmatrix.height else rows.height
        return cls(
            ModelStructure(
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
            ),
            ModelNumbers(
                lb=cols[c.LB].to_numpy(),
                ub=cols[c.UB].to_numpy(),
                cost=scattered(column_count, obj[c.COL].to_numpy(), obj[c.COEFFICIENT].to_numpy(), 0.0),
                constant=constant,
                coefficient=matrix[c.COEFFICIENT].to_numpy(),
                quadratic=quad[c.COEFFICIENT].to_numpy(),
                objective_constant=objective_constant,
            ),
        )

    def parts(self, variables: Mapping[str, tuple[int, int]], constraints: Mapping[str, tuple[int, int]]) -> ModelParts:
        """The tables cut at the ``(first, past the last)`` index of each entry, every vector a view."""
        s, n = self.structure, self.numbers
        cut = {}
        for name, (lo, hi) in constraints.items():
            first, last = int(s.row_starts[lo]), int(s.row_starts[hi])
            cut[name] = ConstraintPart(
                ConstraintStructure(s.senses[lo:hi], s.matrix_columns[first:last], s.row_starts[lo : hi + 1] - first),
                n.constant[lo:hi],
                n.coefficient[first:last],
            )
        return ModelParts(
            {name: VariablePart(s.domains[lo:hi], n.lb[lo:hi], n.ub[lo:hi]) for name, (lo, hi) in variables.items()},
            cut,
            ObjectivePart(n.cost, s.pairs, n.quadratic, n.objective_constant),
        )

    def with_parts(self, parts: ModelParts, last: ModelParts) -> SinkTables:
        """These, cut into *last*, with *parts* in its place at the same rows and columns.

        A vector no part moved is shared, and so is the structure where no
        coefficient appeared or went and no quadratic row has another constant.
        """
        s, n = self.structure, self.numbers
        now, had = parts.constraints.values(), last.constraints.values()
        if any(a.structure is not b.structure for a, b in zip(now, had, strict=True)):
            counts = np.concatenate([np.diff(part.structure.row_starts) for part in now])
            s = replace(
                s,
                matrix_columns=np.concatenate([part.structure.matrix_columns for part in now]),
                row_starts=np.concatenate([[0], np.cumsum(counts)]),
            )
        if parts.objective.pairs is not last.objective.pairs:
            s = replace(s, pairs=parts.objective.pairs)
        constant = _joined([c.constant for c in now], [c.constant for c in had], n.constant)
        if not np.array_equal(constant[s.linear_row_count :], s.quadratic_constants):
            s = replace(s, quadratic_constants=constant[s.linear_row_count :])
        variables, before = parts.variables.values(), last.variables.values()
        numbers = ModelNumbers(
            lb=_joined([v.lb for v in variables], [v.lb for v in before], n.lb),
            ub=_joined([v.ub for v in variables], [v.ub for v in before], n.ub),
            cost=parts.objective.cost,
            constant=constant,
            coefficient=_joined([c.coefficient for c in now], [c.coefficient for c in had], n.coefficient),
            quadratic=parts.objective.quadratic,
            objective_constant=parts.objective.constant,
        )
        return SinkTables(s, numbers)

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
        return self.numbers.objective_constant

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


def _joined(vectors: Sequence[Floats], last: Sequence[Floats], whole: Floats) -> Floats:
    """*vectors* end to end: *whole*, which is *last* end to end, where none of them is another."""
    return whole if all(a is b for a, b in zip(vectors, last, strict=True)) else np.concatenate(vectors)


def moved_at(new: Floats, previous: Floats) -> Ints:
    """Where *new* is more than 1e-12 relative from *previous*: a coefficient summed over rows in another order moves in its last bits."""
    differs = np.flatnonzero(new != previous)
    return differs[~np.isclose(new[differs], previous[differs], rtol=1e-12, atol=0.0)]


def scattered(count: int, at: Ints, values: Any, absent: Any) -> Any:  # pyrefly: ignore[explicit-any] — the dtype is the model's
    """*values* at the indices *at*, *absent* elsewhere."""
    dense = np.full(count, absent, dtype=values.dtype)
    dense[at] = values
    return dense


def ranges(total: int, budget: int, width: float) -> Iterator[tuple[int, int]]:
    """Half-open ``[lo, hi)`` ranges covering ``[0, total)``, each about ``budget`` elements where one unit weighs ``width``, at least 1."""
    per_chunk = max(1, int(budget // max(1.0, width)))
    for lo in range(0, total, per_chunk):
        yield lo, min(lo + per_chunk, total)
