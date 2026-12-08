"""What every sink reads, and what a sink can ingest of it.

The tables, the scalars a writer sizes its batching by, and the projections
more than one sink needs, so two sinks cannot disagree about the model they
loaded. A sink declares what it can ingest in one [`Capabilities`][], so a
construct the language says and a sink cannot take is a refusal naming both
rather than a ``kError`` from inside a library:

- A sink takes a construct or it does not; nothing is rewritten at the
  handoff.
- An exclusion is a pair a sink takes separately and refuses together.
- What a model needs is read off the tables by [`required`][], which never
  asks for ``nonconvex_quadratic_objective``: the coefficients' signs decide
  it. A descriptor still records it, the capability probes check it, and the
  sink that meets one at solve time sends the caller to the sinks that list it.
- A descriptor describes the sink as shipped, not the library it wraps.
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

#: A solver index array. ``numpy.typing.NDArray`` leaves the shape ``Any``,
#: and nothing here reads a rank, so this names the dtype alone.
type Ints = np.ndarray[tuple[int, ...], np.dtype[np.int64]]

#: ``sense`` as a number. The vocabulary is the language's; the order is
#: arbitrary and shared, since a solver indexes its own spelling with these.
SENSE_CODES: Mapping[program.ConstraintSense, int] = {
    sense: code for code, sense in enumerate(get_args(program.ConstraintSense))
}

#: The dtype the ``rows`` table holds a comparison in. Built from
#: [`SENSE_CODES`][] so a category's index *is* its code.
SENSE = pl.Enum(list(SENSE_CODES))

#: What a model may need a sink to have.
Capability = Literal[
    'integrality',
    'sos',
    'quadratic_objective',
    'nonconvex_quadratic_objective',
    'quadratic_constraint',
]

ALL_CAPABILITIES: tuple[Capability, ...] = get_args(Capability)

#: How a capability reads in a sentence.
_SPELLED: Mapping[str, str] = {
    'integrality': 'binary or integer variables',
    'sos': 'special-ordered sets (`sos:`)',
    'quadratic_objective': 'a quadratic objective',
    'nonconvex_quadratic_objective': 'a nonconvex quadratic objective',
    'quadratic_constraint': 'a quadratic constraint',
}


@dataclass(frozen=True)
class Capabilities:
    """One sink's answer for every capability, and the pairs it refuses.

    Attributes:
        supports: The capabilities the sink takes; one left out it cannot.
        excludes: Sets of capabilities it has individually and refuses together.
    """

    supports: frozenset[Capability]
    excludes: tuple[frozenset[Capability], ...] = ()

    def missing(self, required: Collection[Capability]) -> list[Capability]:
        """Those of *required* this sink cannot take at all, in [`ALL_CAPABILITIES`][] order."""
        return [c for c in ALL_CAPABILITIES if c in required and c not in self.supports]

    def excluded(self, required: Collection[Capability]) -> frozenset[Capability] | None:
        """The first set in ``excludes`` that *required* contains, or ``None``."""
        return next((pair for pair in self.excludes if pair <= set(required)), None)


def spelled(capabilities: Collection[str]) -> str:
    """Capabilities as a refusal names them."""
    return ', '.join(_SPELLED[c] for c in capabilities)


@dataclass(frozen=True)
class SinkTables:
    r"""The built model, as a sink sees it.

    ``cols`` (lb, ub, vtype), ``obj`` (col, coeff), ``rows`` (row, sense, constant)
    and ``matrix`` in CSR: ``(col, coeff)`` in row-major order, with
    ``row_starts[r] : row_starts[r + 1]`` the half-open span row ``r`` owns.
    The objective constant lives outside the tables, having no column to
    attach to.

    ``quad`` is the objective's quadratic part, in ``(col_l, col_r)`` order,
    one row per **unordered pair** of columns: the objective contains
    ``coeff · x[col_l] · x[col_r]``, whole. Three sinks spell that three ways —
    a Hessian is :math:`\frac12 x^\top Q x`, the LP section is divided by two,
    Gurobi takes :math:`x^\top Q x` — so the conversion belongs to whoever
    loads it. Empty for every affine model.

    ``qmatrix`` is the same form for the *rows* that carry one:
    ``(row, col_l, col_r, coeff)``. Its rows are a **contiguous tail** of the
    row indices, beginning at [`linear_row_count`][] — the engine builds
    quadratic coefficients last — so a sink holding linear and quadratic rows
    in different objects reads its answer back as two runs, not a scatter. A
    row of the tail may own no pair, where every one it had summed to zero.

    ``sos`` is ``(set, type, col, weight)`` in ``(set, weight)`` order, one row
    per member. ``sos``, ``quad`` and ``qmatrix`` are each a capability, so a
    sink without it refuses a model that holds a row of that table.

    ``cols``, ``rows`` and ``matrix`` arrive in the solver's own order —
    ``cols`` by column, the other two by row — and ``COL`` and ``ROW`` are
    contiguous ``0..n-1``, so they *are* the solver's indices: every dense vector is
    read positionally and no sink builds a mapping. **``cols`` carries no
    ``COL`` and ``matrix`` no ``ROW``**: a ``cols`` row's position is its
    index, and a coefficient's row is where it sits between two starts;
    [`matrix_chunk`][] spells them back out. ``obj`` keeps its ``COL``, being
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

    @cached_property
    def is_discrete(self) -> bool:
        """Whether the model is discrete: a column is integral, or a set restricts one."""
        return bool(self.sos.height) or bool(self.cols.select((pl.col('vtype') != 'continuous').any()).item())

    @cached_property
    def linear_row_count(self) -> int:
        """How many rows a sink may load as linear constraints: where the quadratic tail starts, or every row."""
        return int(self.qmatrix[ROW][0]) if self.qmatrix.height else self.row_count

    def dense_columns(self, infinity: float) -> tuple[Any, Any, Any, Any]:
        """``(lb, ub, cost, integral)`` over the solver's column index, each freshly produced.

        *infinity* is the solver's own spelling of an absent bound, and a bound
        beyond it is one. A variable in no objective term costs zero.
        """
        import numpy as np

        return (
            np.clip(self.cols['lb'].to_numpy(), -infinity, infinity),
            np.clip(self.cols['ub'].to_numpy(), -infinity, infinity),
            _scattered(self.column_count, self.obj[COL].to_numpy(), self.obj[COEFF].to_numpy(), 0.0),
            (self.cols['vtype'] != 'continuous').to_numpy(),
        )

    def dense_rows(self, infinity: float) -> tuple[Any, Any]:
        """``(sense, constant)`` over the solver's row index: a [`SENSE_CODES`][] byte and a number.

        The sense is a code because that is where the solvers part — HiGHS
        wants ``lower``/``upper``, the others a comparison and constant. A row
        with no coefficient gets a comparison nothing can fail (``>=`` against
        ``-infinity``) rather than the ``== 0`` that would be an equality the
        model never stated.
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
        """A 16-byte digest of everything a re-solve may **not** change.

        The question a loaded solver asks of a rebuilt model: may I keep what
        I hold and take the new numbers by value? Bounds, costs and constants
        go in that way, and so do a linear row's coefficients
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


def required(tables: SinkTables, /) -> frozenset[Capability]:
    """What the built model in *tables* needs a sink to have.

    Read off what was built rather than what the file declares: a square the
    data prices at zero, an integer variable no column is built for, or a set
    with no members asks for nothing. Convexity never appears.
    """
    needed: set[Capability] = set()
    if (tables.cols['vtype'] != 'continuous').any():
        needed.add('integrality')
    if tables.quad.height:
        needed.add('quadratic_objective')
    if tables.qmatrix.height:
        needed.add('quadratic_constraint')
    if tables.sos.height:
        needed.add('sos')
    return frozenset(needed)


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
