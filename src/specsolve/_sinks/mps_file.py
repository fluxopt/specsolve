"""The ``mps_file`` sink: the model as MPS text.

MPS is column-major and the engine's matrix is row-major, so this writer sorts
the matrix by column. The names are the LP writer's — ``x0`` a column, ``c0`` a
row, ``s0`` a set, or the declared names both take — and every section is
written in index order.
"""

from __future__ import annotations

from pathlib import Path
from typing import IO, TYPE_CHECKING

import numpy as np
import polars as pl

from specsolve._names import InternalColumn
from specsolve._sinks.capabilities import Capabilities
from specsolve._sinks.tables import SENSE_CODES, ranges
from specsolve._sinks.text import NUMBERED, Names, append_lines, chunk_key, digits, number

if TYPE_CHECKING:
    from specsolve._sinks.tables import SinkTables


#: What this writer emits. It writes no quadratic extension section, so a
#: quadratic model is refused rather than written without its quadratic part.
MPS_FILE_CAPABILITIES = Capabilities(supports=frozenset({'integrality', 'sos'}))


#: The MPS spelling of each [`SENSE_CODES`][] comparison; a new sense raises here at import.
_MPS_SENSE = {sense: {'<=': 'L', '>=': 'G', '==': 'E'}[sense] for sense in SENSE_CODES}

#: What an integer column is wrapped in; the name field is a constant nothing reads.
_MARKER = "    MARKER 'MARKER' '{}'"

#: Nonzeros per column chunk; it bounds the writer's peak memory, not its speed.
EMIT_BUDGET = 500_000


def write_mps_file(tables: SinkTables, path: str | Path, names: Names = NUMBERED) -> None:
    """Write the model as MPS text, its columns and rows called what *names* calls them."""
    path = Path(path)
    coefficients, starts = _column_major(tables)

    with open(path, 'wb') as f:
        f.write(b'NAME\n')
        if tables.objective_sense == 'maximize':
            f.write(b'OBJSENSE\n    MAX\n')

        f.write(b'ROWS\n N  obj\n')
        append_lines(_row_lines(tables, names), f)

        f.write(b'COLUMNS\n')
        width = tables.matrix.height / max(1, tables.column_count)
        for lo, hi in ranges(tables.column_count, EMIT_BUDGET, width):
            owned = coefficients.slice(int(starts[lo]), int(starts[hi] - starts[lo]))
            append_lines(_column_lines(tables, lo, hi, owned, names), f)

        f.write(b'RHS\n')
        if tables.objective_constant:
            f.write(f'    rhs obj {-tables.objective_constant!r}\n'.encode())
        append_lines(_constant_lines(tables, names), f)

        f.write(b'BOUNDS\n')
        _write_bounds(tables, f, names)

        if tables.sos.height:
            f.write(b'SOS\n')
            append_lines(_set_lines(tables, names), f)

        f.write(b'ENDATA\n')


def _column_major(tables: SinkTables) -> tuple[pl.DataFrame, np.ndarray[tuple[int, ...], np.dtype[np.int64]]]:
    """The matrix in ``(col, row)`` order, and the offsets a column range slices it by."""
    coefficients = tables.matrix_chunk(0, tables.row_count).sort(InternalColumn.COL, InternalColumn.ROW)
    counts = np.bincount(coefficients[InternalColumn.COL].to_numpy(), minlength=tables.column_count)
    return coefficients, np.concatenate(([0], np.cumsum(counts)))


def _row_lines(tables: SinkTables, names: Names) -> pl.LazyFrame:
    """One ``ROWS`` line per constraint row, after the objective's ``N``."""
    return tables.rows.lazy().select(
        pl.concat_str(
            pl.lit(' '),
            pl.col(InternalColumn.SENSE).replace_strict(_MPS_SENSE, return_dtype=pl.String),
            pl.lit('  '),
            names.row(pl.col(InternalColumn.ROW)),
        )
    )


def _constant_lines(tables: SinkTables, names: Names) -> pl.LazyFrame:
    """Each row's constant, in row order."""
    return tables.rows.lazy().select(
        pl.concat_str(
            pl.lit('    rhs '),
            names.row(pl.col(InternalColumn.ROW)),
            pl.lit(' '),
            number(pl.col(InternalColumn.CONSTANT)),
        )
    )


def _column_lines(tables: SinkTables, lo: int, hi: int, coefficients: pl.DataFrame, names: Names) -> pl.LazyFrame:
    """Every ``COLUMNS`` line for columns ``[lo, hi)``, as one sorted table.

    A column's lines take ``slots`` consecutive places in its line order — the integer marker, its
    objective coefficient, each coefficient at its row index, the closing
    marker — so one sort fixes both the column order and the order within a
    column. Every column gets an objective line, coefficient or not: a column
    MPS never names is a column the reader does not have.
    """
    slots = tables.row_count + 3

    def _key(within: pl.Expr) -> pl.Expr:
        return chunk_key(pl.col(InternalColumn.COL), lo, slots, within)

    columns = (
        tables.cols.lazy()
        .slice(lo, hi - lo)
        .with_row_index(InternalColumn.COL, offset=lo)
        .with_columns(pl.col(InternalColumn.COL).cast(pl.Int64))
    )
    integral = columns.filter(pl.col(InternalColumn.DOMAIN) != 'continuous')
    name = pl.concat_str(pl.lit('    '), names.column(pl.col(InternalColumn.COL)))
    cost = columns.join(
        tables.obj.lazy().with_columns(pl.col(InternalColumn.COL).cast(pl.Int64)), on=InternalColumn.COL, how='left'
    ).select(
        _key(pl.lit(1, dtype=pl.Int64)),
        pl.concat_str(name, pl.lit(' obj '), number(pl.col(InternalColumn.COEFFICIENT).fill_null(0.0))).alias(
            InternalColumn.LINE
        ),
    )
    terms = (
        coefficients.lazy()
        .with_columns(pl.col(InternalColumn.COL).cast(pl.Int64))
        .select(
            _key(pl.col(InternalColumn.ROW).cast(pl.Int64) + 2),
            pl.concat_str(
                name,
                pl.lit(' '),
                names.row(pl.col(InternalColumn.ROW)),
                pl.lit(' '),
                number(pl.col(InternalColumn.COEFFICIENT)),
            ).alias(InternalColumn.LINE),
        )
    )
    markers = [
        integral.select(_key(pl.lit(at, dtype=pl.Int64)), pl.lit(_MARKER.format(word)).alias(InternalColumn.LINE))
        for at, word in ((0, 'INTORG'), (slots - 1, 'INTEND'))
    ]
    return pl.concat([*markers, cost, terms]).sort(InternalColumn.LINE_ORDER).select(InternalColumn.LINE)


def _write_bounds(tables: SinkTables, f: IO[bytes], names: Names) -> None:
    """Every column's lower bound, then every column's upper.

    A reader given every lower bound does not apply the MPS rule that an ``UP``
    below zero implies an unbounded lower one.
    """
    for keyword, unbounded, column in (('LO', 'MI', InternalColumn.LB), ('UP', 'PL', InternalColumn.UB)):
        name = pl.concat_str(pl.lit(' bnd '), names.column(pl.col(InternalColumn.COL)))
        append_lines(
            tables.cols.lazy()
            .with_row_index(InternalColumn.COL)
            .select(
                pl.when(pl.col(column).is_infinite())
                .then(pl.concat_str(pl.lit(f' {unbounded}'), name))
                .otherwise(pl.concat_str(pl.lit(f' {keyword}'), name, pl.lit(' '), number(pl.col(column))))
            ),
            f,
        )


def _set_lines(tables: SinkTables, names: Names) -> pl.LazyFrame:
    """Each special-ordered set as its header line and one line per member.

    The table arrives grouped by set and ascending in weight, so a member's line
    order is its own index, doubled to leave the header a place before its
    first member.
    """
    members = (
        tables.sos.lazy()
        .with_row_index(InternalColumn.SOS_ORDER)
        .with_columns(pl.col(InternalColumn.SOS_ORDER).cast(pl.Int64))
    )
    headers = (
        members.group_by(InternalColumn.SOS_SET, maintain_order=True)
        .agg(pl.col(InternalColumn.SOS_TYPE).first(), pl.col(InternalColumn.SOS_ORDER).min())
        .select(
            (pl.col(InternalColumn.SOS_ORDER) * 2).alias(InternalColumn.LINE_ORDER),
            pl.concat_str(
                pl.lit(' S'),
                digits(pl.col(InternalColumn.SOS_TYPE)),
                pl.lit(' s'),
                digits(pl.col(InternalColumn.SOS_SET)),
            ).alias(InternalColumn.LINE),
        )
    )
    lines = members.select(
        (pl.col(InternalColumn.SOS_ORDER) * 2 + 1).alias(InternalColumn.LINE_ORDER),
        pl.concat_str(
            pl.lit('    '),
            names.column(pl.col(InternalColumn.COL)),
            pl.lit(' '),
            digits(pl.col(InternalColumn.SOS_WEIGHT)),
        ).alias(InternalColumn.LINE),
    )
    return pl.concat([headers, lines]).sort(InternalColumn.LINE_ORDER).select(InternalColumn.LINE)
