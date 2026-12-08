"""The writers: the model as LP or MPS text.

Every section is a lazy table of lines sunk straight into the open file, in
index order, so a model writes the same bytes twice. Both formats call a
column ``x0``, a row ``c0`` and a set ``s0``, or the declared names both take,
and render a number through [`number`][] and an index through [`digits`][], so
two files describe one model to a reader holding both.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import IO, TYPE_CHECKING, get_args

import numpy as np
import polars as pl
from mathspec import program

from specsolve._collect import collected
from specsolve._names import COEFF, COL, COL_L, COL_R, ROW
from specsolve._sinks.tables import ranges

if TYPE_CHECKING:
    from specsolve._sinks.tables import SinkTables


@dataclass(frozen=True)
class Names:
    """What a file calls each column and row.

    ``None`` numbers them, ``x7`` and ``c3``. A series is indexed by the
    solver's own column or row index, so a writer looks a name up rather than
    joining for it.
    """

    columns: pl.Series | None = None
    rows: pl.Series | None = None

    def column(self, col: pl.Expr) -> pl.Expr:
        """The name of the column *col* indexes."""
        return _named(self.columns, 'x', col)

    def row(self, row: pl.Expr) -> pl.Expr:
        """The name of the row *row* indexes."""
        return _named(self.rows, 'c', row)


#: The names a file carries unless the caller asks for the declared ones.
NUMBERED = Names()

#: Nonzeros per LP constraint chunk; it bounds the writer's peak memory, not its speed.
LP_BUDGET = 2_000_000

#: Nonzeros per MPS column chunk; it bounds the writer's peak memory, not its speed.
MPS_BUDGET = 500_000

#: The LP section each non-continuous domain is listed under; a new domain raises here at import.
_LP_DOMAIN_SECTION = {
    domain: {'binary': 'binary', 'integer': 'general'}[domain]
    for domain in get_args(program.VariableDomain)
    if domain != 'continuous'
}


def write_lp_file(tables: SinkTables, path: str | Path, names: Names = NUMBERED) -> None:
    """Write the model as LP text, its columns and rows called what *names* calls them."""
    with open(Path(path), 'wb') as f:
        f.write((b'max' if tables.objective_sense == 'maximize' else b'min') + b'\n\nobj:\n')
        if tables.objective_constant:
            f.write(f'{tables.objective_constant:+.17g}\n'.encode())
        append_lines(tables.obj.lazy().sort(COL).select(_term(pl.col(COEFF), pl.col(COL), names)), f)
        if tables.quad.height:
            f.write(b'+ [\n')
            append_lines(tables.quad.lazy().select(_pair(pl.col(COEFF) * 2, names)), f)
            f.write(b'] / 2\n')

        f.write(b'\ns.t.\n\n')
        width = tables.matrix.height / max(1, tables.row_count)
        for lo, hi in ranges(tables.linear_row_count, LP_BUDGET, width):
            append_lines(_constraint_lines(tables, lo, hi, names), f)
        if tables.qmatrix.height:
            append_lines(_quadratic_row_lines(tables, names), f)

        f.write(b'\nbounds\n')
        bound = {
            side: pl.when(pl.col(side).is_infinite()).then(pl.lit(infinite)).otherwise(number(pl.col(side)))
            for side, infinite in (('lb', '-infinity'), ('ub', '+infinity'))
        }
        line = pl.concat_str(bound['lb'], pl.lit(' <= '), names.column(pl.col(COL)), pl.lit(' <= '), bound['ub'])
        append_lines(tables.cols.lazy().with_row_index(COL).select(line), f)

        for domain, keyword in _LP_DOMAIN_SECTION.items():
            chosen = tables.cols.lazy().with_row_index(COL).filter(pl.col('vtype') == domain)
            if chosen.select(pl.len()).pipe(collected).item() == 0:
                continue
            f.write(f'\n{keyword}\n'.encode())
            append_lines(chosen.select(names.column(pl.col(COL))), f)

        if tables.sos.height:
            f.write(b'\nsos\n')
            append_lines(_lp_sets(tables, names), f)

        f.write(b'\nend\n')


def _constraint_lines(tables: SinkTables, lo: int, hi: int, names: Names) -> pl.LazyFrame:
    """Every constraint line for rows ``[lo, hi)``, as one sorted table.

    A row's lines occupy ``slots`` consecutive keys — header, placeholder, each
    term at its column index, sense — so one sort fixes both the row order and
    the order within a row. The key is chunk-relative, so it is bounded by a
    chunk's height rather than the model's. The anti-join gives a termless row
    the ``+0 x0`` a parser needs. The terms are sorted although they arrive
    sorted, so the union sort merges runs rather than permuting them.
    """
    slots = tables.cols.height + 3

    def _key(within: pl.Expr) -> pl.Expr:
        return ((pl.col(ROW) - lo) * slots + within).alias('key')

    rows = tables.rows.lazy().filter(pl.col(ROW).is_between(lo, hi, closed='left'))
    matrix = tables.matrix_chunk(lo, hi).lazy()
    header = rows.select(
        _key(pl.lit(0, dtype=pl.Int64)),
        pl.concat_str(names.row(pl.col(ROW)), pl.lit(':').alias('colon')).alias('line'),
    )
    placeholder = rows.join(matrix.select(ROW), on=ROW, how='anti').select(
        _key(pl.lit(1, dtype=pl.Int64)),
        pl.concat_str(pl.lit('+0 '), names.column(pl.lit(0))).alias('line'),
    )
    terms = matrix.sort(ROW, COL).select(
        _key(pl.col(COL).cast(pl.Int64) + 2),
        _term(pl.col(COEFF), pl.col(COL), names).alias('line'),
    )
    footer = rows.select(_key(pl.lit(slots - 1, dtype=pl.Int64)), _footer().alias('line'))
    return pl.concat([header, placeholder, terms, footer]).sort('key').select('line')


def _quadratic_row_lines(tables: SinkTables, names: Names) -> pl.LazyFrame:
    """Every quadratic constraint, ``c7: +1 x0 + [ 2 x0 * x1 ] >= 4``, as one sorted table.

    A line's key is ``(row, part, at)``: ``part`` orders header, linear terms,
    bracket, pairs and footer within a row, and ``at`` orders lines within a
    part — a term by its column, a pair by its place in ``qmatrix``, which
    arrives ordered. Not doubled: the format divides only the objective's
    bracket by two.
    """
    lo = tables.linear_row_count

    def _keyed(table: pl.LazyFrame, part: int, at: pl.Expr, line: pl.Expr) -> pl.LazyFrame:
        return table.select(
            pl.col(ROW).cast(pl.Int64),
            pl.lit(part, dtype=pl.Int64).alias('part'),
            at.cast(pl.Int64).alias('at'),
            line.alias('line'),
        )

    rows = tables.rows.lazy().filter(pl.col(ROW) >= lo)
    coefficients = tables.matrix_chunk(lo, tables.row_count).lazy()
    pairs = tables.qmatrix.lazy().with_row_index('at')
    zero = pl.lit(0)
    return (
        pl.concat(
            [
                _keyed(rows, 0, zero, pl.concat_str(names.row(pl.col(ROW)), pl.lit(':'))),
                _keyed(coefficients, 1, pl.col(COL), _term(pl.col(COEFF), pl.col(COL), names)),
                _keyed(rows, 2, zero, pl.lit('+ [')),
                _keyed(pairs, 3, pl.col('at'), _pair(pl.col(COEFF), names)),
                _keyed(rows, 4, zero, pl.concat_str(pl.lit('] '), _footer())),
            ]
        )
        .sort(ROW, 'part', 'at')
        .select('line')
    )


def _lp_sets(tables: SinkTables, names: Names) -> pl.LazyFrame:
    """Each special-ordered set as one ``s0: S2 :: x3:1 x4:2`` line, in linopy's spelling.

    ``maintain_order`` keeps a set's line the same bytes twice.
    """
    return (
        tables.sos.lazy()
        .group_by('set', maintain_order=True)
        .agg(
            pl.col('type').first(),
            pl.concat_str(names.column(pl.col(COL)), pl.lit(':'), digits(pl.col('weight')))
            .str.join(' ')
            .alias('members'),
        )
        .select(
            pl.concat_str(
                pl.lit('s'),
                digits(pl.col('set')),
                pl.lit(': S'),
                digits(pl.col('type')),
                pl.lit(' :: '),
                pl.col('members'),
            )
        )
    )


def _pair(coeff: pl.Expr, names: Names) -> pl.Expr:
    """One quadratic pair as ``+2 x3 * x7``, or ``x3 ^ 2`` for a squared column: no parser accepts ``x3 * x3``.

    The objective's section is divided by two, so its caller doubles every
    coefficient, on the diagonal and off it alike.
    """
    return pl.concat_str(
        *_signed(coeff),
        pl.lit(' '),
        names.column(pl.col(COL_L)),
        pl.when(pl.col(COL_L) == pl.col(COL_R))
        .then(pl.lit(' ^ 2'))
        .otherwise(pl.concat_str(pl.lit(' * '), names.column(pl.col(COL_R)))),
    )


def _footer() -> pl.Expr:
    """A row's comparison and constant, ``>= 4``, off its ``sense`` and ``constant`` columns."""
    return pl.concat_str(
        pl.col('sense').replace_strict({'<=': '<=', '>=': '>=', '==': '='}, return_dtype=pl.String),
        pl.lit(' '),
        number(pl.col('constant')),
    )


def _term(coeff: pl.Expr, col: pl.Expr, names: Names) -> pl.Expr:
    """One ``+1.5 x7`` term."""
    return pl.concat_str(*_signed(coeff), pl.lit(' '), names.column(col))


def _signed(value: pl.Expr) -> tuple[pl.Expr, pl.Expr]:
    """A coefficient with its sign always explicit, as the LP format needs.

    Zero is spelled out because ``-0.0`` takes the ``+`` arm while the cast
    renders ``-0.0``, giving ``+-0.0``, which no LP parser accepts.
    """
    return (
        pl.when(value >= 0).then(pl.lit('+')).otherwise(pl.lit('')).alias('sign'),
        pl.when(value == 0).then(pl.lit('0.0')).otherwise(number(value)).alias('magnitude'),
    )


def write_mps_file(tables: SinkTables, path: str | Path, names: Names = NUMBERED) -> None:
    """Write the model as MPS text, its columns and rows called what *names* calls them.

    MPS is column-major and the matrix row-major, so the matrix is sorted by
    column once, into the offsets a column range slices it by. A reader given
    every lower bound does not apply the MPS rule that an ``UP`` below zero
    implies an unbounded lower one, so every column's lower bound is written,
    then every column's upper.
    """
    coefficients = tables.matrix_chunk(0, tables.row_count).sort(COL, ROW)
    starts = np.concatenate(([0], np.cumsum(np.bincount(coefficients[COL].to_numpy(), minlength=tables.column_count))))
    row = names.row(pl.col(ROW))
    with open(Path(path), 'wb') as f:
        f.write(b'NAME\n')
        if tables.objective_sense == 'maximize':
            f.write(b'OBJSENSE\n    MAX\n')

        f.write(b'ROWS\n N  obj\n')
        sense = pl.col('sense').replace_strict({'<=': 'L', '>=': 'G', '==': 'E'}, return_dtype=pl.String)
        append_lines(tables.rows.lazy().select(pl.concat_str(pl.lit(' '), sense, pl.lit('  '), row)), f)

        f.write(b'COLUMNS\n')
        width = tables.matrix.height / max(1, tables.column_count)
        for lo, hi in ranges(tables.column_count, MPS_BUDGET, width):
            owned = coefficients.slice(int(starts[lo]), int(starts[hi] - starts[lo]))
            append_lines(_column_lines(tables, lo, hi, owned, names), f)

        f.write(b'RHS\n')
        if tables.objective_constant:
            f.write(f'    rhs obj {-tables.objective_constant!r}\n'.encode())
        constant = pl.concat_str(pl.lit('    rhs '), row, pl.lit(' '), number(pl.col('constant')))
        append_lines(tables.rows.lazy().select(constant), f)

        f.write(b'BOUNDS\n')
        name = pl.concat_str(pl.lit(' bnd '), names.column(pl.col(COL)))
        for keyword, unbounded, side in (('LO', 'MI', 'lb'), ('UP', 'PL', 'ub')):
            bound = (
                pl.when(pl.col(side).is_infinite())
                .then(pl.concat_str(pl.lit(f' {unbounded}'), name))
                .otherwise(pl.concat_str(pl.lit(f' {keyword}'), name, pl.lit(' '), number(pl.col(side))))
            )
            append_lines(tables.cols.lazy().with_row_index(COL).select(bound), f)

        if tables.sos.height:
            f.write(b'SOS\n')
            append_lines(_mps_sets(tables, names), f)

        f.write(b'ENDATA\n')


def _column_lines(tables: SinkTables, lo: int, hi: int, coefficients: pl.DataFrame, names: Names) -> pl.LazyFrame:
    """Every ``COLUMNS`` line for columns ``[lo, hi)``, as one sorted table.

    A column's lines occupy ``slots`` consecutive keys — the integer marker, its
    objective coefficient, each coefficient at its row index, the closing
    marker — so one sort fixes both the column order and the order within a
    column. Every column gets an objective line, coefficient or not: a column
    MPS never names is a column the reader does not have. The marker's name
    field is a constant nothing reads.
    """
    slots = tables.row_count + 3

    def _key(within: pl.Expr) -> pl.Expr:
        return ((pl.col(COL) - lo) * slots + within).alias('key')

    columns = (
        tables.cols.lazy().slice(lo, hi - lo).with_row_index(COL, offset=lo).with_columns(pl.col(COL).cast(pl.Int64))
    )
    integral = columns.filter(pl.col('vtype') != 'continuous')
    name = pl.concat_str(pl.lit('    '), names.column(pl.col(COL)))
    cost = columns.join(tables.obj.lazy().with_columns(pl.col(COL).cast(pl.Int64)), on=COL, how='left').select(
        _key(pl.lit(1, dtype=pl.Int64)),
        pl.concat_str(name, pl.lit(' obj '), number(pl.col(COEFF).fill_null(0.0))).alias('line'),
    )
    terms = (
        coefficients.lazy()
        .with_columns(pl.col(COL).cast(pl.Int64))
        .select(
            _key(pl.col(ROW).cast(pl.Int64) + 2),
            pl.concat_str(name, pl.lit(' '), names.row(pl.col(ROW)), pl.lit(' '), number(pl.col(COEFF))).alias('line'),
        )
    )
    markers = [
        integral.select(_key(pl.lit(at, dtype=pl.Int64)), pl.lit(f"    MARKER 'MARKER' '{word}'").alias('line'))
        for at, word in ((0, 'INTORG'), (slots - 1, 'INTEND'))
    ]
    return pl.concat([*markers, cost, terms]).sort('key').select('line')


def _mps_sets(tables: SinkTables, names: Names) -> pl.LazyFrame:
    """Each special-ordered set as its header line and one line per member.

    The table arrives grouped by set and ascending in weight, so the key is the
    member's own index, doubled to leave the header a key before its first
    member.
    """
    members = tables.sos.lazy().with_row_index('ord').with_columns(pl.col('ord').cast(pl.Int64))
    headers = (
        members.group_by('set', maintain_order=True)
        .agg(pl.col('type').first(), pl.col('ord').min())
        .select(
            (pl.col('ord') * 2).alias('key'),
            pl.concat_str(pl.lit(' S'), digits(pl.col('type')), pl.lit(' s'), digits(pl.col('set'))).alias('line'),
        )
    )
    lines = members.select(
        (pl.col('ord') * 2 + 1).alias('key'),
        pl.concat_str(pl.lit('    '), names.column(pl.col(COL)), pl.lit(' '), digits(pl.col('weight'))).alias('line'),
    )
    return pl.concat([headers, lines]).sort('key').select('line')


def _named(names: pl.Series | None, prefix: str, index: pl.Expr) -> pl.Expr:
    if names is None:
        return pl.concat_str(pl.lit(prefix), digits(index))
    return pl.lit(names).gather(index)


def append_lines(table: pl.LazyFrame, f: IO[bytes]) -> None:
    """Append a one-column table to *f*, one raw line per row.

    Polars writes through the caller's handle, so an ``f.write()`` between two
    calls lands between them. ``maintain_order`` is stated because its default
    is documented as unstable.
    """
    table.sink_csv(f, include_header=False, quote_style='never', maintain_order=True)


def number(value: pl.Expr) -> pl.Expr:
    """A float as text, shortest round-trip, so a solver reads back the double the engine computed."""
    return value.cast(pl.String)


def digits(value: pl.Expr) -> pl.Expr:
    """An index as text — never in scientific notation, whatever its size."""
    return value.cast(pl.Int64).cast(pl.String)
