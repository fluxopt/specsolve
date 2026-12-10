"""The ``lp_file`` sink: the model as LP text.

Every section is a lazy table sunk straight into the open file, in index
order, so a model writes the same bytes twice.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, get_args

import polars as pl
from mathspec import program

from specsolve._collect import collected
from specsolve._names import InternalColumn
from specsolve._sinks.capabilities import Capabilities
from specsolve._sinks.tables import SENSE_CODES
from specsolve._sinks.text import NUMBERED, Names, append_lines, chunk_key, digits, number

if TYPE_CHECKING:
    from specsolve._sinks.tables import SinkTables


#: Every construct the language can reach, quadratic rows included. A reader
#: may still refuse a section: HiGHS's refuses two.
LP_FILE_CAPABILITIES = Capabilities(
    supports=frozenset(
        {'integrality', 'sos', 'quadratic_objective', 'nonconvex_quadratic_objective', 'quadratic_constraint'}
    )
)


#: The LP spelling of each [`SENSE_CODES`][] comparison.
_LP_SENSE = {sense: '=' if sense == '==' else sense for sense in SENSE_CODES}

#: The section each non-continuous domain is listed under; a new domain raises here at import.
_LP_DOMAIN_SECTION = {
    domain: {'binary': 'binary', 'integer': 'general'}[domain]
    for domain in get_args(program.VariableDomain)
    if domain != 'continuous'
}

#: Nonzeros per constraint chunk; it bounds the writer's peak memory, not its speed.
EMIT_BUDGET = 2_000_000


def write_lp_file(tables: SinkTables, path: str | Path, names: Names = NUMBERED) -> None:
    """Write the model as LP text, its columns and rows called what *names* calls them."""
    path = Path(path)
    objective = (
        tables.obj.lazy()
        .sort(InternalColumn.COL)
        .select(_term(pl.col(InternalColumn.COEFFICIENT), pl.col(InternalColumn.COL), names))
    )
    bounds = (
        tables.cols.lazy()
        .with_row_index(InternalColumn.COL)
        .select(
            pl.concat_str(
                _bound(pl.col(InternalColumn.LB), '-infinity'),
                pl.lit(' <= '),
                names.column(pl.col(InternalColumn.COL)),
                pl.lit(' <= '),
                _bound(pl.col(InternalColumn.UB), '+infinity'),
            )
        )
    )

    with open(path, 'wb') as f:
        f.write((b'max' if tables.objective_sense == 'maximize' else b'min') + b'\n\nobj:\n')
        if tables.objective_constant:
            f.write(f'{tables.objective_constant:+.17g}\n'.encode())
        append_lines(objective, f)
        if tables.quad.height:
            f.write(b'+ [\n')
            append_lines(_quadratic_terms(tables, names), f)
            f.write(b'] / 2\n')

        f.write(b'\ns.t.\n\n')
        for chunk in tables.row_chunks(EMIT_BUDGET):
            append_lines(
                _constraint_lines(tables, chunk.lo, chunk.hi, tables.matrix_chunk(chunk.lo, chunk.hi), names), f
            )
        if tables.qmatrix.height:
            append_lines(_quadratic_row_lines(tables, names), f)

        f.write(b'\nbounds\n')
        append_lines(bounds, f)

        for domain, keyword in _LP_DOMAIN_SECTION.items():
            chosen = (
                tables.cols.lazy().with_row_index(InternalColumn.COL).filter(pl.col(InternalColumn.DOMAIN) == domain)
            )
            if chosen.select(pl.len()).pipe(collected).item() == 0:
                continue
            f.write(f'\n{keyword}\n'.encode())
            append_lines(chosen.select(names.column(pl.col(InternalColumn.COL))), f)

        if tables.sos.height:
            f.write(b'\nsos\n')
            append_lines(_set_lines(tables, names), f)

        f.write(b'\nend\n')


def _quadratic_row_lines(tables: SinkTables, names: Names) -> pl.LazyFrame:
    """Every quadratic constraint, ``c7: +1 x0 + [ 2 x0 * x1 ] >= 4``, as one sorted table.

    A line's order is ``(row, part, at)``: ``part`` orders header, linear terms,
    bracket, pairs and footer within a row, and ``at`` orders lines within a
    part — a term by its column, a pair by its place in ``qmatrix``, which
    arrives ordered. Not doubled: the format divides only the objective's
    bracket by two.
    """
    lo = tables.linear_row_count

    def _keyed(table: pl.LazyFrame, part: int, at: pl.Expr, line: pl.Expr) -> pl.LazyFrame:
        return table.select(
            pl.col(InternalColumn.ROW).cast(pl.Int64),
            pl.lit(part, dtype=pl.Int64).alias(InternalColumn.ROW_PART),
            at.cast(pl.Int64).alias(InternalColumn.PART_ORDER),
            line.alias(InternalColumn.LINE),
        )

    rows = tables.rows.lazy().filter(pl.col(InternalColumn.ROW) >= lo)
    coefficients = tables.matrix_chunk(lo, tables.row_count).lazy()
    pairs = tables.qmatrix.lazy().with_row_index(InternalColumn.PART_ORDER)
    zero = pl.lit(0)
    return (
        pl.concat(
            [
                _keyed(rows, 0, zero, pl.concat_str(names.row(pl.col(InternalColumn.ROW)), pl.lit(':'))),
                _keyed(
                    coefficients,
                    1,
                    pl.col(InternalColumn.COL),
                    _term(pl.col(InternalColumn.COEFFICIENT), pl.col(InternalColumn.COL), names),
                ),
                _keyed(rows, 2, zero, pl.lit('+ [')),
                _keyed(pairs, 3, pl.col(InternalColumn.PART_ORDER), _pair(pl.col(InternalColumn.COEFFICIENT), names)),
                _keyed(rows, 4, zero, pl.concat_str(pl.lit('] '), _footer())),
            ]
        )
        .sort(InternalColumn.ROW, InternalColumn.ROW_PART, InternalColumn.PART_ORDER)
        .select(InternalColumn.LINE)
    )


def _quadratic_terms(tables: SinkTables, names: Names) -> pl.LazyFrame:
    """The objective's quadratic part, one ``+2 x3 * x7`` line per pair.

    The format divides the section by two, so every coefficient is doubled, on
    the diagonal and off it alike. A pair arrives ordered, summed and
    deduplicated, so nothing here sorts.
    """
    return tables.quad.lazy().select(_pair(pl.col(InternalColumn.COEFFICIENT) * 2, names))


def _pair(coeff: pl.Expr, names: Names) -> pl.Expr:
    """One quadratic pair as ``+2 x3 * x7``, or ``x3 ^ 2`` for a squared column: no parser accepts ``x3 * x3``."""
    return pl.concat_str(
        *_signed(coeff),
        pl.lit(' '),
        names.column(pl.col(InternalColumn.SMALLER_COL)),
        pl.when(pl.col(InternalColumn.SMALLER_COL) == pl.col(InternalColumn.LARGER_COL))
        .then(pl.lit(' ^ 2'))
        .otherwise(pl.concat_str(pl.lit(' * '), names.column(pl.col(InternalColumn.LARGER_COL)))),
    )


def _set_lines(tables: SinkTables, names: Names) -> pl.LazyFrame:
    """Each special-ordered set as one ``s0: S2 :: x3:1 x4:2`` line, in linopy's spelling.

    ``maintain_order`` keeps a set's line the same bytes twice.
    """
    return (
        tables.sos.lazy()
        .group_by(InternalColumn.SOS_SET, maintain_order=True)
        .agg(
            pl.col(InternalColumn.SOS_TYPE).first(),
            pl.concat_str(
                names.column(pl.col(InternalColumn.COL)), pl.lit(':'), digits(pl.col(InternalColumn.SOS_WEIGHT))
            )
            .str.join(' ')
            .alias(InternalColumn.SOS_MEMBERS),
        )
        .select(
            pl.concat_str(
                pl.lit('s'),
                digits(pl.col(InternalColumn.SOS_SET)),
                pl.lit(': S'),
                digits(pl.col(InternalColumn.SOS_TYPE)),
                pl.lit(' :: '),
                pl.col(InternalColumn.SOS_MEMBERS),
            )
        )
    )


def _constraint_lines(tables: SinkTables, lo: int, hi: int, coefficients: pl.DataFrame, names: Names) -> pl.LazyFrame:
    """Every constraint line for rows ``[lo, hi)``, as one sorted table.

    A row's lines take ``slots`` consecutive places in its line order — header, placeholder, each
    term at its column index, sense — so one sort fixes both the row order and
    the order within a row. The anti-join gives a termless row the ``+0 x0`` a
    parser needs. The terms are sorted although they arrive sorted, so the union
    sort merges runs rather than permuting them.
    """
    slots = tables.cols.height + 3

    def _key(within: pl.Expr) -> pl.Expr:
        return chunk_key(pl.col(InternalColumn.ROW), lo, slots, within)

    rows = tables.rows.lazy().filter(pl.col(InternalColumn.ROW).is_between(lo, hi, closed='left'))
    matrix = coefficients.lazy()
    header = rows.select(
        _key(pl.lit(0, dtype=pl.Int64)),
        pl.concat_str(names.row(pl.col(InternalColumn.ROW)), pl.lit(':')).alias(InternalColumn.LINE),
    )
    placeholder = rows.join(matrix.select(InternalColumn.ROW), on=InternalColumn.ROW, how='anti').select(
        _key(pl.lit(1, dtype=pl.Int64)),
        pl.concat_str(pl.lit('+0 '), names.column(pl.lit(0))).alias(InternalColumn.LINE),
    )
    terms = matrix.sort(InternalColumn.ROW, InternalColumn.COL).select(
        _key(pl.col(InternalColumn.COL).cast(pl.Int64) + 2),
        _term(pl.col(InternalColumn.COEFFICIENT), pl.col(InternalColumn.COL), names).alias(InternalColumn.LINE),
    )
    footer = rows.select(_key(pl.lit(slots - 1, dtype=pl.Int64)), _footer().alias(InternalColumn.LINE))
    return pl.concat([header, placeholder, terms, footer]).sort(InternalColumn.LINE_ORDER).select(InternalColumn.LINE)


def _footer() -> pl.Expr:
    """A row's comparison and constant, ``>= 4``, off its ``sense`` and ``constant`` columns."""
    return pl.concat_str(
        pl.col(InternalColumn.SENSE).replace_strict(_LP_SENSE, return_dtype=pl.String),
        pl.lit(' '),
        number(pl.col(InternalColumn.CONSTANT)),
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
        pl.when(value >= 0).then(pl.lit('+')).otherwise(pl.lit('')),
        pl.when(value == 0).then(pl.lit('0.0')).otherwise(number(value)),
    )


def _bound(value: pl.Expr, infinite: str) -> pl.Expr:
    """A bound, with the LP format's own spelling for an unbounded one."""
    return pl.when(value.is_infinite()).then(pl.lit(infinite)).otherwise(number(value))
