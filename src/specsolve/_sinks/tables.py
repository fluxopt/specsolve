"""What every sink reads, and what a sink can ingest of it.

The tables and the projections more than one sink needs, so two sinks cannot
disagree about the model they loaded. A sink declares what it can ingest in
one [`Capabilities`][], as shipped rather than as its library could, so a
construct it cannot take is a refusal naming both rather than a ``kError``
from inside a library. Nothing is rewritten at the handoff.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property
from typing import TYPE_CHECKING, Any, Literal, get_args

import polars as pl
from mathspec import program

from specsolve._names import COEFF, COL, COL_L, COL_R, ROW

if TYPE_CHECKING:
    from collections.abc import Collection, Iterator, Mapping

    import numpy as np

#: A solver index array.
type Ints = np.ndarray[tuple[int, ...], np.dtype[np.int64]]

#: ``sense`` as a number, which a solver indexes its own spelling with.
SENSE_CODES: Mapping[program.ConstraintSense, int] = {
    sense: code for code, sense in enumerate(get_args(program.ConstraintSense))
}

#: The dtype of ``rows.sense``, each category's index its [`SENSE_CODES`][] code.
SENSE = pl.Enum(list(SENSE_CODES))

#: What a model may need a sink to have.
Capability = Literal[
    'integrality',
    'sos',
    'quadratic_objective',
    'nonconvex_quadratic_objective',
    'quadratic_constraint',
]

#: Every capability, in the order a refusal names them, as it reads in a sentence.
CAPABILITIES: Mapping[Capability, str] = {
    'integrality': 'binary or integer variables',
    'sos': 'special-ordered sets (`sos:`)',
    'quadratic_objective': 'a quadratic objective',
    'nonconvex_quadratic_objective': 'a nonconvex quadratic objective',
    'quadratic_constraint': 'a quadratic constraint',
}


@dataclass(frozen=True)
class Capabilities:
    """The capabilities one sink takes, and the sets of them it takes separately and refuses together."""

    supports: frozenset[Capability]
    excludes: tuple[frozenset[Capability], ...] = ()

    def missing(self, required: Collection[Capability]) -> list[Capability]:
        """Those of *required* this sink cannot take at all, in [`CAPABILITIES`][] order."""
        return [c for c in CAPABILITIES if c in required and c not in self.supports]

    def excluded(self, required: Collection[Capability]) -> frozenset[Capability] | None:
        """The first set in ``excludes`` that *required* contains, or ``None``."""
        return next((pair for pair in self.excludes if pair <= set(required)), None)


@dataclass(frozen=True)
class SinkTables:
    r"""The built model, as a sink sees it.

    ``cols`` (lb, ub, vtype), ``obj`` (col, coeff), ``rows`` (row, sense,
    constant) and ``matrix`` in CSR: ``(col, coeff)`` in row-major order, row
    ``r`` owning ``row_starts[r] : row_starts[r + 1]``. ``cols``, ``rows`` and
    ``matrix`` arrive in the solver's own order and ``COL`` and ``ROW`` are
    contiguous ``0..n-1``, so they *are* the solver's indices and no sink
    builds a mapping. **``cols`` carries no ``COL`` and ``matrix`` no
    ``ROW``**: [`matrix_chunk`][] spells them back out. ``obj`` is sparse and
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
        return bool(self.sos.height) or bool(self.cols.select((pl.col('vtype') != 'continuous').any()).item())

    @cached_property
    def linear_row_count(self) -> int:
        """How many rows a sink may load as linear constraints: where the quadratic tail starts, or every row."""
        return int(self.qmatrix[ROW][0]) if self.qmatrix.height else self.row_count

    def dense_columns(self, infinity: float) -> tuple[Any, Any, Any, Any]:
        """``(lb, ub, cost, integral)`` over the column index, each fresh; a bound beyond *infinity* is absent."""
        import numpy as np

        return (
            np.clip(self.cols['lb'].to_numpy(), -infinity, infinity),
            np.clip(self.cols['ub'].to_numpy(), -infinity, infinity),
            _scattered(self.column_count, self.obj[COL].to_numpy(), self.obj[COEFF].to_numpy(), 0.0),
            (self.cols['vtype'] != 'continuous').to_numpy(),
        )

    def dense_rows(self, infinity: float) -> tuple[Any, Any]:
        """``(sense, constant)`` over the row index: a [`SENSE_CODES`][] byte and a number.

        A row absent from ``rows`` gets ``>=`` against ``-infinity``, which
        nothing can fail, rather than an ``== 0`` the model never stated.
        """
        sense = self.rows['sense'].to_physical().cast(pl.UInt8).to_numpy()
        constant = self.rows['constant'].to_numpy()
        if self.rows.height == self.row_count:
            return sense, constant
        at = self.rows[ROW].to_numpy()
        return (
            _scattered(self.row_count, at, sense, SENSE_CODES['>=']),
            _scattered(self.row_count, at, constant, -infinity),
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
            self.cols['vtype'].to_physical().to_numpy(),
            self.quad[COL_L].to_numpy(),
            self.quad[COL_R].to_numpy(),
            self.qmatrix[ROW].to_numpy(),
            self.qmatrix[COL_L].to_numpy(),
            self.qmatrix[COL_R].to_numpy(),
            self.qmatrix[COEFF].to_numpy(),
            self.rows.filter(pl.col(ROW) >= self.linear_row_count)['constant'].to_numpy(),
            self.rows['sense'].to_physical().to_numpy(),
            self.matrix[COL].to_numpy(),
            self.row_starts,
            *(self.sos[column].to_numpy() for column in self.sos.columns),
        ):
            digest.update(np.ascontiguousarray(vector).data)
        return digest.digest()

    def matrix_chunk(self, lo: int, hi: int) -> pl.DataFrame:
        """Rows ``[lo, hi)`` of the matrix with their ``ROW`` indices spelled back out of ``row_starts``."""
        import numpy as np

        rows = np.repeat(np.arange(lo, hi, dtype=np.int64), np.diff(self.row_starts[lo : hi + 1]))
        first = int(self.row_starts[lo])
        return self.matrix.slice(first, int(self.row_starts[hi]) - first).with_columns(pl.Series(ROW, rows))


def _scattered(count: int, at: Ints, values: Any, absent: Any) -> Any:  # pyrefly: ignore[explicit-any] — the dtype is the model's
    """*values* at the indices *at*, *absent* elsewhere."""
    import numpy as np

    dense = np.full(count, absent, dtype=values.dtype)
    dense[at] = values
    return dense


def ranges(total: int, budget: int, width: float) -> Iterator[tuple[int, int]]:
    """Half-open ``[lo, hi)`` ranges covering ``[0, total)``, each about ``budget`` elements of ``width`` per unit, at least 1."""
    per_chunk = max(1, int(budget // max(1.0, width)))
    for lo in range(0, total, per_chunk):
        yield lo, min(lo + per_chunk, total)
