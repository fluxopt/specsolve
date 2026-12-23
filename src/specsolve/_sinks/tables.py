"""What every sink reads.

The tables and the projections more than one sink needs, so two sinks cannot
disagree about the model they loaded.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from functools import cached_property
from typing import TYPE_CHECKING, Any, Literal, get_args

import numpy as np
import polars as pl
from mathspec import program

from specsolve._names import InternalColumn

if TYPE_CHECKING:
    from collections.abc import Collection, Iterator, Mapping, Sequence

    from polars._typing import PolarsDataType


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

#: Each vector as the arrays of the parts it runs over, in index order.
type PartVectors = Mapping[VectorName, Sequence[Floats]]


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
    """The parts' numbers end to end, a vector each, as a load, a writer and a reader of one row take them."""

    lb: Floats
    ub: Floats
    cost: Floats
    constant: Floats
    coefficient: Floats
    quadratic: Floats


@dataclass(frozen=True, eq=False)
class VectorChange:
    """The elements of one vector that moved: each one's index in the whole vector, ascending, and what it is now."""

    at: Indices
    values: Floats


#: What an update moved, vector by vector.
type Changes = Mapping[VectorName, VectorChange]


@dataclass(frozen=True, eq=False)
class VariablePart:
    """One variable's share of the model: its domain and its bounds, a number per column."""

    domains: pl.Series
    lb: Floats
    ub: Floats


@dataclass(frozen=True, eq=False)
class ConstraintStructure:
    """What an update of numbers keeps of one constraint, its rows counted from its own first."""

    #: A comparison per row.
    senses: pl.Series
    matrix_columns: Ints
    row_starts: Ints
    #: ``(ROW, SMALLER_COL, LARGER_COL, COEFFICIENT)`` of a quadratic constraint, and ``None`` for a linear one.
    products: pl.DataFrame | None = None

    def renumbered(self, columns: Indices) -> ConstraintStructure:
        """This with column ``c`` as ``columns[c]``."""
        products = self.products
        if products is not None:
            pair = (InternalColumn.SMALLER_COL, InternalColumn.LARGER_COL)
            products = products.with_columns(pl.Series(c, columns[products[c].to_numpy()]) for c in pair)
        return replace(self, matrix_columns=columns[self.matrix_columns], products=products)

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
    #: ``(SOS_SET, SOS_TYPE, COL, SOS_WEIGHT)``, every set's members.
    sos: pl.DataFrame

    def structure(self, objective_sense: program.ObjectiveSense | None) -> ModelStructure:
        """The parts' structures end to end, each numbered from where the one before it ends."""
        c = InternalColumn
        parts = [part.structure for part in self.constraints.values()]
        ends = np.cumsum([0, *(part.senses.len() for part in parts)])
        products = [
            part.products.with_columns(pl.col(c.ROW) + int(start))
            for part, start in zip(parts, ends, strict=False)
            if part.products is not None
        ]
        qmatrix = pl.concat(products) if products else pl.DataFrame(schema=_QMATRIX_SCHEMA)
        row_count = int(ends[-1])
        tail = int(qmatrix[c.ROW][0]) if qmatrix.height else row_count
        domains = [part.domains for part in self.variables.values()]
        senses = pl.concat([part.senses for part in parts]) if parts else pl.Series([], dtype=SENSE)
        coefficients = [np.diff(part.row_starts) for part in parts]
        return ModelStructure(
            domains=pl.concat(domains) if domains else pl.Series([], dtype=DOMAIN),
            senses=pl.DataFrame({c.ROW: pl.int_range(row_count, dtype=pl.Int64, eager=True), c.SENSE: senses}),
            matrix_columns=np.concatenate([np.empty(0, dtype=np.int32), *(part.matrix_columns for part in parts)]),
            row_starts=np.concatenate([[0], np.cumsum(np.concatenate([np.empty(0, dtype=np.int64), *coefficients]))]),
            pairs=self.objective.pairs,
            qmatrix=qmatrix,
            sos=self.sos,
            quadratic_constants=_end_to_end([part.constant for part in self.constraints.values()])[tail:],
            column_count=self.objective.cost.size,
            row_count=row_count,
            objective_sense=objective_sense,
        )

    @property
    def nonzeros(self) -> int:
        """How many linear coefficients the constraints hold."""
        return sum(part.coefficient.size for part in self.constraints.values())

    @cached_property
    def vectors(self) -> PartVectors:
        """The numbers alone, which is what a loaded solver keeps to compare the next ones with: never written to, an update puts a new array in place of one."""
        variables, constraints, objective = self.variables.values(), self.constraints.values(), self.objective
        return {
            'lb': [part.lb for part in variables],
            'ub': [part.ub for part in variables],
            'cost': [objective.cost],
            'constant': [part.constant for part in constraints],
            'coefficient': [part.coefficient for part in constraints],
            'quadratic': [objective.quadratic],
            'objective_constant': [np.array([objective.constant])],
        }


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

    An update of numbers keeps ``structure`` and puts new ``parts`` beside
    it. The tables above are spelled out of the two when read, so an update
    that only sends what moved never joins the parts.
    """

    structure: ModelStructure
    parts: ModelParts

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
        """The tables a build makes, split into structure and numbers, as one variable and one constraint until [`cut_at`][] says which there are."""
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
        parts = ModelParts(
            {'': VariablePart(structure.domains, cols[c.LB].to_numpy(), cols[c.UB].to_numpy())},
            {
                '': ConstraintPart(
                    ConstraintStructure(structure.senses[c.SENSE], structure.matrix_columns, row_starts),
                    constant,
                    matrix[c.COEFFICIENT].to_numpy(),
                )
            },
            ObjectivePart(cost, structure.pairs, quad[c.COEFFICIENT].to_numpy(), objective_constant),
            sos,
        )
        return cls(structure, parts)

    def cut_at(
        self,
        variables: Mapping[str, tuple[int, int]],
        constraints: Mapping[str, tuple[int, int]],
        quadratic: Collection[str],
    ) -> SinkTables:
        """These with a part per entry, cut at each one's ``(first, past the last)`` index: a vector of a part is a view.

        *quadratic* names the constraints with a product of two columns.
        """
        s, n = self.structure, self.numbers
        senses, row = s.senses[InternalColumn.SENSE], pl.col(InternalColumn.ROW)
        cut = {}
        for name, (lo, hi) in constraints.items():
            first, last = int(s.row_starts[lo]), int(s.row_starts[hi])
            cut[name] = ConstraintPart(
                ConstraintStructure(
                    senses[lo:hi],
                    s.matrix_columns[first:last],
                    s.row_starts[lo : hi + 1] - first,
                    s.qmatrix.filter(row.is_between(lo, hi, 'left')).with_columns(row - lo)
                    if name in quadratic
                    else None,
                ),
                n.constant[lo:hi],
                n.coefficient[first:last],
            )
        parts = ModelParts(
            {name: VariablePart(s.domains[lo:hi], n.lb[lo:hi], n.ub[lo:hi]) for name, (lo, hi) in variables.items()},
            cut,
            self.parts.objective,
            s.sos,
        )
        tables = SinkTables(s, parts)
        vars(tables)['numbers'] = n
        return tables

    def with_parts(self, parts: ModelParts) -> SinkTables:
        """These with *parts* in place of their own, at the same rows and columns.

        The structure is shared where no coefficient appeared or went and no
        quadratic row has another constant.
        """
        now, had = parts.constraints.values(), self.parts.constraints.values()
        same = parts.objective.pairs is self.parts.objective.pairs and all(
            a.structure is b.structure and (b.structure.products is None or np.array_equal(a.constant, b.constant))
            for a, b in zip(now, had, strict=True)
        )
        return SinkTables(self.structure if same else parts.structure(self.objective_sense), parts)

    @cached_property
    def numbers(self) -> ModelNumbers:
        """The whole vectors, joined when something first reads one: a load, a writer or a readback of a row."""
        v = self.parts.vectors
        return ModelNumbers(
            lb=_end_to_end(v['lb']),
            ub=_end_to_end(v['ub']),
            cost=_end_to_end(v['cost']),
            constant=_end_to_end(v['constant']),
            coefficient=_end_to_end(v['coefficient']),
            quadratic=_end_to_end(v['quadratic']),
        )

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
        return self.parts.objective.constant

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


#: The columns of a constraint's products, and their types.
_QMATRIX_SCHEMA: Mapping[str, PolarsDataType] = {
    InternalColumn.ROW: pl.Int64,
    InternalColumn.SMALLER_COL: pl.Int32,
    InternalColumn.LARGER_COL: pl.Int32,
    InternalColumn.COEFFICIENT: pl.Float64,
}


def _end_to_end(vectors: Sequence[Floats]) -> Floats:
    """*vectors* as one, which is the only one itself where there is no other."""
    return vectors[0] if len(vectors) == 1 else np.concatenate([np.empty(0), *vectors])


def values_at(vector: Sequence[Floats], at: Indices) -> Floats:
    """The elements the ascending indices *at* name of *vector*, given as the arrays of its parts, which are not joined for it."""
    ends = np.cumsum([part.size for part in vector])
    cuts = np.searchsorted(at, ends)
    return np.concatenate(
        [
            part[at[first:last] - (end - part.size)]
            for part, end, first, last in zip(vector, ends, [0, *cuts], cuts, strict=False)
        ]
    )


def moved_since(now: PartVectors, last: PartVectors, vector: VectorName) -> VectorChange:
    """What moved in *vector* between two models of one structure.

    An array that is the object *last* holds is not read, so the work is that
    of the parts an update made anew. A rebuild may cut the same structure at
    other entries, and then the whole vectors are compared.
    """
    new, old = now[vector], last[vector]
    if [part.size for part in new] != [part.size for part in old]:
        new, old = [_end_to_end(new)], [_end_to_end(old)]
    at: list[Indices] = [np.empty(0, dtype=np.int32)]
    values: list[Floats] = [np.empty(0)]
    start = 0
    for part, was in zip(new, old, strict=True):
        if part is not was:
            moved = moved_at(part, was) if vector == 'coefficient' else np.flatnonzero(part != was)
            at.append((moved + start).astype(np.int32))
            values.append(part[moved])
        start += part.size
    return VectorChange(np.concatenate(at), np.concatenate(values))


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
