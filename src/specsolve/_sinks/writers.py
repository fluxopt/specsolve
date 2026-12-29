"""The writers: the model as LP or MPS text with its blocks as a ``.dec`` file beside it, or as PIPS-IPM++'s parquet files.

Every section of the text is a lazy table of lines sunk straight into the open file, in
index order, so a model writes the same bytes twice. LP and MPS call a
column ``x0``, a row ``c0`` and a set ``s0``, or the declared names both take,
and render a number through [`number`][] and an index through [`digits`][], so
two files describe one model to a reader holding both.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import IO, TYPE_CHECKING, get_args

import numpy as np
import polars as pl
from mathspec import program

from specsolve import _parquet as parquet
from specsolve._names import InternalColumn
from specsolve._sinks.tables import IS_INTEGRAL, SENSE_CODES, SENSE_LETTERS, ranges, rows_of
from specsolve.errors import SpecsolveError

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

    from specsolve._sinks.tables import Ints, SinkTables


@dataclass(frozen=True)
class Names:
    """What a file calls each column and row: ``None`` numbers them, else a series indexed by the solver's own index."""

    columns: pl.Series | None = None
    rows: pl.Series | None = None

    def column(self, col: pl.Expr) -> pl.Expr:
        """The name of the column *col* indexes."""
        if self.columns is None:
            return pl.concat_str(pl.lit('x'), digits(col))
        return pl.lit(self.columns).gather(col)

    def row(self, row: pl.Expr) -> pl.Expr:
        """The name of the row *row* indexes."""
        if self.rows is None:
            return pl.concat_str(pl.lit('c'), digits(row))
        return pl.lit(self.rows).gather(row)


#: The LP section each non-continuous domain is listed under; a new domain raises here at import.
_LP_DOMAIN_SECTION = {
    domain: {'binary': 'binary', 'integer': 'general'}[domain]
    for domain in get_args(program.VariableDomain)
    if domain != 'continuous'
}


#: The names a file carries unless the caller asks for the declared ones.
NUMBERED = Names()


@dataclass(frozen=True)
class Blocks:
    """The block of each row and each column, indexed by the solver's own index: ``1`` to *count*, and ``0`` for the border."""

    rows: np.ndarray
    columns: np.ndarray
    count: int


def write_lp_file(tables: SinkTables, path: str | Path, names: Names = NUMBERED, blocks: Blocks | None = None) -> None:
    """Write the model as LP text, its columns and rows called what *names* calls them, and *blocks* as a ``.dec`` beside it.

    The constraints go in chunks of about two million nonzeros, which bounds
    the writer's peak memory, not its speed.
    """
    with open(Path(path), 'wb') as f:
        f.write((b'max' if tables.objective_sense == 'maximize' else b'min') + b'\n\nobj:\n')
        if tables.objective_constant:
            f.write(f'{tables.objective_constant:+.17g}\n'.encode())
        append_lines(
            tables.obj.lazy()
            .sort(InternalColumn.COL)
            .select(_term(pl.col(InternalColumn.COEFFICIENT), pl.col(InternalColumn.COL), names)),
            f,
        )
        if tables.quad.height:
            f.write(b'+ [\n')
            append_lines(tables.quad.lazy().select(_pair(pl.col(InternalColumn.COEFFICIENT) * 2, names)), f)
            f.write(b'] / 2\n')

        f.write(b'\ns.t.\n\n')
        width = tables.matrix.height / max(1, tables.row_count)
        for lo, hi in ranges(tables.row_count, 2_000_000, width):
            append_lines(_row_lines(tables, lo, hi, names), f)

        f.write(b'\nbounds\n')
        append_lines(_lp_bound_lines(tables, names), f)

        for domain, keyword in _LP_DOMAIN_SECTION.items():
            if (tables.cols[InternalColumn.DOMAIN] == domain).any():
                f.write(f'\n{keyword}\n'.encode())
                chosen = (
                    tables.cols.lazy()
                    .with_row_index(InternalColumn.COL)
                    .filter(pl.col(InternalColumn.DOMAIN) == domain)
                )
                append_lines(chosen.select(names.column(pl.col(InternalColumn.COL))), f)

        if tables.sos.height:
            f.write(b'\nsos\n')
            append_lines(_lp_set_lines(tables, names), f)

        f.write(b'\nend\n')
    if blocks is not None:
        write_dec_file(Path(path).with_suffix('.dec'), blocks, names)


def _lp_bound_lines(tables: SinkTables, names: Names) -> pl.LazyFrame:
    """The ``bounds`` section: a ``lower <= x0 <= upper`` line per column, an infinite side as ``-infinity`` or ``+infinity``."""
    bound = {
        side: pl.when(pl.col(side).is_infinite()).then(pl.lit(infinite)).otherwise(number(pl.col(side)))
        for side, infinite in ((InternalColumn.LB, '-infinity'), (InternalColumn.UB, '+infinity'))
    }
    line = pl.concat_str(
        bound[InternalColumn.LB],
        pl.lit(' <= '),
        names.column(pl.col(InternalColumn.COL)),
        pl.lit(' <= '),
        bound[InternalColumn.UB],
    )
    return tables.cols.lazy().with_row_index(InternalColumn.COL).select(line)


def _lp_set_lines(tables: SinkTables, names: Names) -> pl.LazyFrame:
    """The ``sos`` section: a ``s0: S1 :: x0:1 x1:2`` line per set, its members in the order they arrive."""
    member = pl.concat_str(
        names.column(pl.col(InternalColumn.COL)), pl.lit(':'), digits(pl.col(InternalColumn.SOS_WEIGHT))
    )
    line = pl.concat_str(
        pl.lit('s'),
        digits(pl.col(InternalColumn.SOS_SET)),
        pl.lit(': S'),
        digits(pl.col(InternalColumn.SOS_TYPE)),
        pl.lit(' :: '),
        InternalColumn.SOS_MEMBERS,
    )
    sets = tables.sos.lazy().group_by(InternalColumn.SOS_SET, maintain_order=True)
    return sets.agg(
        pl.col(InternalColumn.SOS_TYPE).first(), member.str.join(' ').alias(InternalColumn.SOS_MEMBERS)
    ).select(line)


def _row_lines(tables: SinkTables, lo: int, hi: int, names: Names) -> pl.LazyFrame:
    """Every constraint line for rows ``[lo, hi)``, as in ``c7: +1 x0 + [ 2 x0 * x1 ] >= 4``, as one sorted table.

    A row's places in its line order hold its header, placeholder, each term at its column index,
    bracket, each pair at its place in ``qmatrix``, and sense. A termless
    linear row gets the ``+0 x0`` a parser needs. The terms are sorted although
    they arrive sorted, so the union sort merges runs rather than permuting
    them. A pair is not doubled: the format divides only the objective's
    bracket by two.
    """
    width, tail = tables.cols.height, tables.linear_row_count
    stride = width + tables.qmatrix.height + 4
    rows = tables.rows.lazy().filter(pl.col(InternalColumn.ROW).is_between(lo, hi, closed='left'))
    linear, quadratic = rows.filter(pl.col(InternalColumn.ROW) < tail), rows.filter(pl.col(InternalColumn.ROW) >= tail)
    matrix = tables.matrix_chunk(lo, hi).lazy()
    pairs = (
        tables.qmatrix.lazy()
        .with_row_index(InternalColumn.PART_ORDER)
        .filter(pl.col(InternalColumn.ROW).is_between(lo, hi, closed='left'))
    )
    footer = pl.concat_str(
        pl.col(InternalColumn.SENSE).replace_strict({'<=': '<=', '>=': '>=', '==': '='}, return_dtype=pl.String),
        pl.lit(' '),
        number(pl.col(InternalColumn.CONSTANT)),
    )
    return _in_line_order(
        InternalColumn.ROW,
        lo,
        stride,
        [
            _Lines(rows, 0, pl.concat_str(names.row(pl.col(InternalColumn.ROW)), pl.lit(':'))),
            _Lines(
                linear.join(matrix.select(InternalColumn.ROW), on=InternalColumn.ROW, how='anti'),
                1,
                pl.concat_str(pl.lit('+0 '), names.column(pl.lit(0))),
            ),
            _Lines(
                matrix.sort(InternalColumn.ROW, InternalColumn.COL),
                pl.col(InternalColumn.COL).cast(pl.Int64) + 2,
                _term(pl.col(InternalColumn.COEFFICIENT), pl.col(InternalColumn.COL), names),
            ),
            _Lines(quadratic, width + 2, pl.lit('+ [')),
            _Lines(
                pairs,
                pl.col(InternalColumn.PART_ORDER).cast(pl.Int64) + width + 3,
                _pair(pl.col(InternalColumn.COEFFICIENT), names),
            ),
            _Lines(linear, stride - 1, footer),
            _Lines(quadratic, stride - 1, pl.concat_str(pl.lit('] '), footer)),
        ],
    )


def _pair(coeff: pl.Expr, names: Names) -> pl.Expr:
    """One quadratic pair as ``+2 x3 * x7``, or ``+2 x3 ^ 2`` for a squared column: no parser accepts ``x3 * x3``."""
    return pl.concat_str(
        _term(coeff, pl.col(InternalColumn.SMALLER_COL), names),
        pl.when(pl.col(InternalColumn.SMALLER_COL) == pl.col(InternalColumn.LARGER_COL))
        .then(pl.lit(' ^ 2'))
        .otherwise(pl.concat_str(pl.lit(' * '), names.column(pl.col(InternalColumn.LARGER_COL)))),
    )


def _term(coeff: pl.Expr, col: pl.Expr, names: Names) -> pl.Expr:
    """One ``+1.5 x7`` term, its sign always explicit, as the LP format needs.

    Zero is spelled out because ``-0.0`` takes the ``+`` arm while the cast
    renders ``-0.0``, giving ``+-0.0``, which no LP parser accepts.
    """
    return pl.concat_str(
        pl.when(coeff >= 0).then(pl.lit('+')).otherwise(pl.lit('')),
        pl.when(coeff == 0).then(pl.lit('0.0')).otherwise(number(coeff)),
        pl.lit(' '),
        names.column(col),
    )


def write_mps_file(tables: SinkTables, path: str | Path, names: Names = NUMBERED, blocks: Blocks | None = None) -> None:
    """Write the model as MPS text, its columns and rows called what *names* calls them, and *blocks* as a ``.dec`` beside it.

    MPS is column-major and the matrix row-major, so the matrix is sorted by
    column once, into the offsets a column range slices it by; a range holds
    about half a million nonzeros, which bounds the writer's peak memory, not
    its speed. A reader given every lower bound does not apply the MPS rule
    that an ``UP`` below zero implies an unbounded lower one, so every
    column's lower bound is written, then every column's upper. A set's header
    takes the place before its first member, the members arriving grouped by set
    and ascending in weight.
    """
    coefficients = tables.matrix_chunk(0, tables.row_count).sort(InternalColumn.COL, InternalColumn.ROW)
    starts = np.concatenate(
        ([0], np.cumsum(np.bincount(coefficients[InternalColumn.COL].to_numpy(), minlength=tables.column_count)))
    )
    row = names.row(pl.col(InternalColumn.ROW))
    with open(Path(path), 'wb') as f:
        f.write(b'NAME\n')
        if tables.objective_sense == 'maximize':
            f.write(b'OBJSENSE\n    MAX\n')

        f.write(b'ROWS\n N  obj\n')
        sense = pl.col(InternalColumn.SENSE).replace_strict(SENSE_LETTERS, return_dtype=pl.String)
        append_lines(tables.rows.lazy().select(pl.concat_str(pl.lit(' '), sense, pl.lit('  '), row)), f)

        f.write(b'COLUMNS\n')
        width = tables.matrix.height / max(1, tables.column_count)
        for lo, hi in ranges(tables.column_count, 500_000, width):
            owned = coefficients.slice(int(starts[lo]), int(starts[hi] - starts[lo]))
            append_lines(_column_lines(tables, lo, hi, owned, names), f)

        f.write(b'RHS\n')
        if tables.objective_constant:
            f.write(f'    rhs obj {-tables.objective_constant!r}\n'.encode())
        constant = pl.concat_str(pl.lit('    rhs '), row, pl.lit(' '), number(pl.col(InternalColumn.CONSTANT)))
        append_lines(tables.rows.lazy().select(constant), f)

        f.write(b'BOUNDS\n')
        for bounds in _mps_bound_lines(tables, names):
            append_lines(bounds, f)

        if tables.sos.height:
            f.write(b'SOS\n')
            append_lines(_mps_set_lines(tables, names), f)

        f.write(b'ENDATA\n')
    if blocks is not None:
        write_dec_file(Path(path).with_suffix('.dec'), blocks, names)


def _column_lines(tables: SinkTables, lo: int, hi: int, coefficients: pl.DataFrame, names: Names) -> pl.LazyFrame:
    """Every ``COLUMNS`` line for columns ``[lo, hi)``, as one sorted table.

    A column's places in its line order hold the integer marker, its objective coefficient, each
    coefficient at its row index, and the closing marker. Every column gets an
    objective line, coefficient or not: a column MPS never names is a column
    the reader does not have.
    """
    stride = tables.row_count + 3
    columns = (
        tables.cols.lazy()
        .slice(lo, hi - lo)
        .with_row_index(InternalColumn.COL, offset=lo)
        .with_columns(pl.col(InternalColumn.COL).cast(pl.Int32))
    )
    integral = columns.filter(IS_INTEGRAL)
    name = pl.concat_str(pl.lit('    '), names.column(pl.col(InternalColumn.COL)))
    return _in_line_order(
        InternalColumn.COL,
        lo,
        stride,
        [
            _Lines(integral, 0, pl.lit("    MARKER 'MARKER' 'INTORG'")),
            _Lines(
                columns.join(tables.obj.lazy(), on=InternalColumn.COL, how='left'),
                1,
                pl.concat_str(name, pl.lit(' obj '), number(pl.col(InternalColumn.COEFFICIENT).fill_null(0.0))),
            ),
            _Lines(
                coefficients.lazy(),
                pl.col(InternalColumn.ROW).cast(pl.Int64) + 2,
                pl.concat_str(
                    name,
                    pl.lit(' '),
                    names.row(pl.col(InternalColumn.ROW)),
                    pl.lit(' '),
                    number(pl.col(InternalColumn.COEFFICIENT)),
                ),
            ),
            _Lines(integral, stride - 1, pl.lit("    MARKER 'MARKER' 'INTEND'")),
        ],
    )


def _mps_bound_lines(tables: SinkTables, names: Names) -> Iterator[pl.LazyFrame]:
    """The ``BOUNDS`` section: every column's lower bound, then every column's upper, an infinite one as ``MI`` or ``PL``."""
    name = pl.concat_str(pl.lit(' bnd '), names.column(pl.col(InternalColumn.COL)))
    for keyword, unbounded, side in (('LO', 'MI', InternalColumn.LB), ('UP', 'PL', InternalColumn.UB)):
        bound = (
            pl.when(pl.col(side).is_infinite())
            .then(pl.concat_str(pl.lit(f' {unbounded}'), name))
            .otherwise(pl.concat_str(pl.lit(f' {keyword}'), name, pl.lit(' '), number(pl.col(side))))
        )
        yield tables.cols.lazy().with_row_index(InternalColumn.COL).select(bound)


def _mps_set_lines(tables: SinkTables, names: Names) -> pl.LazyFrame:
    """The ``SOS`` section: each set's header, placed before its first member, then its members and their weights."""
    members = tables.sos.lazy().with_row_index(InternalColumn.SOS_ORDER)
    headers = members.group_by(InternalColumn.SOS_SET, maintain_order=True).agg(
        pl.col(InternalColumn.SOS_TYPE).first(), pl.col(InternalColumn.SOS_ORDER).min()
    )
    header = pl.concat_str(
        pl.lit(' S'), digits(pl.col(InternalColumn.SOS_TYPE)), pl.lit(' s'), digits(pl.col(InternalColumn.SOS_SET))
    )
    member = pl.concat_str(
        pl.lit('    '), names.column(pl.col(InternalColumn.COL)), pl.lit(' '), digits(pl.col(InternalColumn.SOS_WEIGHT))
    )
    return _in_line_order(InternalColumn.SOS_ORDER, 0, 2, [_Lines(headers, 0, header), _Lines(members, 1, member)])


def write_dec_file(path: str | Path, blocks: Blocks, names: Names = NUMBERED) -> None:
    """Write *blocks* as GCG's ``.dec`` decomposition of the model file that *names* names alike.

    Every row is listed once, under ``BLOCK k`` or, for the border, under
    ``MASTERCONSS``, and every column once, under ``BLOCKVARS k`` or, for the
    border, ``LINKINGVARS``. A block no row or column falls in keeps its
    header, since ``NBLOCKS`` counts it. ``PRESOLVED 0`` says the names are
    the file's own, before a solver's presolve renames anything.
    """
    with open(Path(path), 'wb') as f:
        f.write(f'PRESOLVED\n0\nNBLOCKS\n{blocks.count}\n'.encode())
        append_lines(_dec_lines(InternalColumn.ROW, blocks.rows, blocks.count, 'MASTERCONSS', 'BLOCK', names.row), f)
        append_lines(
            _dec_lines(InternalColumn.COL, blocks.columns, blocks.count, 'LINKINGVARS', 'BLOCKVARS', names.column), f
        )


def _dec_lines(
    index: str, assigned: np.ndarray, count: int, border: str, block: str, name: Callable[[pl.Expr], pl.Expr]
) -> pl.LazyFrame:
    """One section per block, the border's first: its header, then each index *assigned* to it, by *name*, in index order."""
    headers = pl.LazyFrame({InternalColumn.BLOCK: np.arange(count + 1, dtype=np.int64)})
    header = (
        pl.when(pl.col(InternalColumn.BLOCK) == 0)
        .then(pl.lit(border))
        .otherwise(pl.concat_str(pl.lit(f'{block} '), digits(pl.col(InternalColumn.BLOCK))))
    )
    members = pl.LazyFrame({InternalColumn.BLOCK: assigned.astype(np.int64)}).with_row_index(index)
    return _in_line_order(
        InternalColumn.BLOCK,
        0,
        len(assigned) + 1,
        [_Lines(headers, 0, header), _Lines(members, pl.col(index).cast(pl.Int64) + 1, name(pl.col(index)))],
    )


def write_pips_files(
    tables: SinkTables, path: str | Path, names: Names = NUMBERED, blocks: Blocks | None = None
) -> None:
    """Write the linear model as PIPS-IPM++'s parquet files, version 1 of the format its ``pipsipmpp`` package documents.

    Four tables and a manifest share the stem *path*. A **partition** is that
    format's word for where a row or a column belongs, numbered from the
    border: ``1`` holds the border, ``k + 1`` block ``k``. The rows that tie
    blocks together have the partition after the last block. PIPS minimizes,
    so ``objcoef`` turns a maximized objective, whose costs are written as the
    model has them.

    Raises:
        SpecsolveError: No *blocks*. Nothing is written.
    """
    path = Path(path)
    if blocks is None:
        raise SpecsolveError(
            f'a {path.suffix} file holds a model cut into blocks, and this write gives none. Name a dimension and a '
            f"count, such as blocks=('snapshot', 50)."
        )
    columns, rows = tables.dense_columns(np.inf), tables.dense_rows(np.inf)
    lower = np.where(rows.sense == SENSE_CODES['<='], -np.inf, rows.constant)
    upper = np.where(rows.sense == SENSE_CODES['>='], np.inf, rows.constant)
    linking = blocks.count + 2
    column_partition = blocks.columns + 1
    entry_rows = rows_of(np.diff(tables.row_starts))
    row_partition = _pips_row_partition(tables, entry_rows, blocks)
    minimized = -1.0 if tables.objective_sense == 'maximize' else 1.0
    stated = {
        'format': 'pipsipmpp-flat',
        'version': 1,
        'objcoef': minimized,
        'objconst': minimized * tables.objective_constant,
        'n_blocks': blocks.count + 1,
        'n_rows': tables.row_count,
        'n_cols': tables.column_count,
    }
    parts = {
        'amat': {
            'row': entry_rows.astype(np.uint32),
            'col': tables.matrix[InternalColumn.COL].cast(pl.UInt32),
            'value': tables.matrix[InternalColumn.COEFFICIENT],
        },
        'cols': _named(names.columns)
        | {
            'lower': columns.lb,
            'upper': columns.ub,
            'cost': columns.cost,
            'partition': column_partition.astype(np.uint32),
        },
        'rows': _named(names.rows) | {'lower': lower, 'upper': upper, 'partition': row_partition.astype(np.uint32)},
        'scalar': {key: [value] for key, value in stated.items()}
        | {absent: pl.Series([None], dtype=pl.Int64) for absent in ('objcol', 'objrow')},
    }
    files = {part: f'{path.name}.{part}.parquet' for part in parts}
    for part, table in parts.items():
        parquet.write(pl.DataFrame(table), path.with_name(files[part]))

    equality = lower == upper
    sizes = {
        size: np.bincount(partition, minlength=linking + 1).tolist()
        for size, partition in (
            ('n', column_partition),
            ('my', row_partition[equality]),
            ('mz', row_partition[~equality]),
        )
    }
    listed = [
        {
            'block': partition - 1,
            'partition': partition,
            **{size: counted[partition] for size, counted in sizes.items()},
            'myl': sizes['my'][linking],
            'mzl': sizes['mz'][linking],
            'files': files,
        }
        for partition in range(1, linking)
    ]
    manifest = stated | {
        'layout': 'monolithic',
        'stem': path.name,
        'linking_partitions': [linking],
        'blocks': listed,
    }
    path.with_name(f'{path.name}.manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')


def _pips_row_partition(tables: SinkTables, entry_rows: Ints, blocks: Blocks) -> Ints:
    """Each row's partition, by the blocks of the columns it reads: none is the border, one is that block, more is linking.

    Read off the matrix rather than [`Blocks.rows`][specsolve._sinks.writers.Blocks],
    which puts every row of a constraint that ties the dimension together in
    the border: PIPS solves the linking rows in one system every block waits
    for, so a row that reads one block belongs in that block. A row of a block that reads border columns alone
    belongs to the border, or that block has a row with nothing of its own.
    """
    block = blocks.columns[tables.matrix[InternalColumn.COL].to_numpy()]
    inside = block > 0
    first = np.full(tables.row_count, blocks.count + 1, dtype=np.int64)
    last = np.zeros(tables.row_count, dtype=np.int64)
    np.minimum.at(first, entry_rows[inside], block[inside])
    np.maximum.at(last, entry_rows[inside], block[inside])
    return np.where(last == 0, 1, np.where(first == last, last + 1, blocks.count + 2))


def _named(names: pl.Series | None) -> dict[str, pl.Series]:
    """The ``name`` column of a parquet file, or no column where the file numbers its entries."""
    return {} if names is None else {'name': names}


@dataclass(frozen=True)
class _Lines:
    """One kind of line a unit of a file holds: a line per row of *table*, at *within* inside its unit."""

    table: pl.LazyFrame
    within: pl.Expr | int
    line: pl.Expr


def _in_line_order(index: str, lo: int, stride: int, parts: list[_Lines]) -> pl.LazyFrame:
    """The lines of *parts* in one table sorted by their line order, ``(index - lo) * stride + within``.

    One sort fixes both the order of the units and the order within one, and
    the line order, relative to a chunk's first unit, is bounded by a chunk's height.
    """
    ordered = [
        part.table.select(
            ((pl.col(index).cast(pl.Int64) - lo) * stride + part.within).alias(InternalColumn.LINE_ORDER),
            part.line.alias(InternalColumn.LINE),
        )
        for part in parts
    ]
    return pl.concat(ordered).sort(InternalColumn.LINE_ORDER).select(InternalColumn.LINE)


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
