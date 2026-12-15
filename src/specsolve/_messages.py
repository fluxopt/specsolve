"""The messages two modules raise, written once.

A message raised from one place stays beside its ``raise``. One raised from two
lives here, so the two cannot drift. The engine may import this module: it is a
leaf that knows no YAML, schema or program.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import polars as pl
from mathspec.errors import did_you_mean

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping, Sequence

#: How a datetime label prints: without the ``.000000`` that polars casts a
#: whole second to.
_DATETIME = '%Y-%m-%d %H:%M:%S%.f'


def coordinate_expr(schema: Mapping[str, pl.DataType]) -> pl.Expr:
    """``t=1, g=gas`` per row of a table holding the columns *schema* names, in its order.

    The one way specsolve writes a coordinate, in a printed row and in a
    refusal alike. A missing label writes ``null``, and an empty *schema*
    writes ``''``.
    """
    parts: list[pl.Expr] = []
    for at, (dim, dtype) in enumerate(schema.items()):
        label = pl.col(dim)
        if isinstance(dtype, pl.Datetime):
            label = label.dt.to_string(_DATETIME + ('%:z' if dtype.time_zone else ''))
        parts += [pl.lit(f'{", " if at else ""}{dim}='), label.cast(pl.String).fill_null('null')]
    return pl.concat_str(parts) if parts else pl.lit('')


def coordinate_text(coordinate: Mapping[str, object]) -> str:
    """One coordinate, ``dim: label`` in dimension order, as [`coordinate_expr`][] writes it."""
    if not coordinate:
        return ''
    table = pl.DataFrame([dict(coordinate)])
    return table.select(coordinate_expr(table.schema)).item()


def coordinates_text(dims: Sequence[str], rows: Iterable[Sequence[object]]) -> str:
    """Coordinates as a refusal lists them: ``f=b; f=c``."""
    return '; '.join(coordinate_text(dict(zip(dims, row, strict=True))) for row in rows)


def missing_row_message(kind: str, name: str, coordinate: str, missing: int) -> str:
    """The message for a parameter, a mapping or a dimension's tuples with no row at a coordinate, where the spec refuses that."""
    more = f', and {missing - 1} more coordinates have no row' if missing > 1 else ''
    if kind in ('mapping', 'dimension'):
        ways = f'  Declare `missing: absent` on the {kind}, if a key with no row is meant.'
    else:
        ways = (
            '  Declare `missing: absent`, if the parameter does not exist there.\n'
            '  Declare `missing: 0`, if a missing row contributes nothing.\n'
            '  Declare `missing: <value>`, if a missing row reads as one value.'
        )
    return (
        f"{kind} '{name}' has no row at {coordinate}{more}. The spec does not declare `missing:` "
        f'for it, so a missing row is refused.\n'
        f'  Supply the missing rows, if the data lost them.\n{ways}'
    )


def refused_by_message(name: str, by: str, column: str, coordinate: str, label: str | None, count: int) -> str:
    """The message for a missing row of parameter *name* whose label *label* in column *column* of *by* reads ``refused``."""
    more = f', and {count - 1} more with the same label' if count > 1 else ''
    if label is None:
        where = f"{by} gives no {column} there, so it reads otherwise:, which is 'refused'"
        ways = '  Give the key a label, or set otherwise: to a value or absent.'
    else:
        where = f"its {column} is {label!r}, which missing: reads as 'refused'"
        ways = f'  Give fill: a value or absent for {label!r}.'
    return (
        f"parameter '{name}' has no row at {coordinate}{more}, and {where}.\n"
        f'  Supply the missing rows, if the data lost them.\n{ways}'
    )


def uncovered_constant_message(names: str, missing: int, subject: str) -> str:
    """The message for a constant covering fewer coordinates than its rows."""
    return (
        f"{subject}: parameter '{names}' covers {missing} fewer coordinates than the rows "
        f'built here. A missing row of a `missing: 0` parameter is read as 0, and in a constant that zero is a '
        f'bound rather than an absence — the row still exists, and it binds.\n'
        f'  Supply the missing rows, if the value is what was meant.\n'
        f'  Declare the parameter `missing: absent`, if the row should not exist there.\n'
        f'  Drop the entry, if the spec has no such quantity at all.'
    )


def sparse_divisor_message(name: str, missing: int) -> str:
    """The message for a divisor parameter that is sparse over its dimensions."""
    return (
        f"parameter '{name}' is used as a divisor but covers {missing} fewer "
        f'coordinates than it is indexed over. A missing row means a zero '
        f'coefficient everywhere else, and zero is not a divisor: the term '
        f'would drop and the constraint would silently stop constraining.\n'
        f'  Supply the missing rows, or declare the parameter `missing: absent` to drop those rows.'
    )


def reported_divisor_message(name: str, missing: int) -> str:
    """The message for a divisor parameter a reported expression reads short of a row."""
    return (
        f"parameter '{name}' is used as a divisor but has no row at {missing} of the coordinates "
        f'the expression divides at. A missing row of a `missing: 0` parameter is not absence, so the '
        f'quotient is not dropped there, and there is no number to divide by.\n'
        f'  Supply the missing rows.\n'
        f'  Declare the parameter `missing: absent`, if the quotient has no value there.'
    )


def non_finite_message(divisors: str, count: int) -> str:
    """The message for values that are not finite, where the model divides by *divisors* or reads a value."""
    by = f" where the model divides by '{divisors}'" if divisors else ''
    return (
        f'{count} value(s) are not finite{by}: a divisor is zero there, or a value is infinite, '
        f'and the model needs a finite number.\n'
        f'  Supply finite, non-zero values, or leave the coordinates absent with a where.'
    )


def no_model_behind_this_answer_message() -> str:
    """An expression to read in an answer that has no model behind it."""
    return (
        'this answer has no model behind it, so a quantity the file never named cannot be read from '
        'it: an answer read back off disk carries the values without the model to splice the '
        'expression into. Re-ask with sps.solve(result.spec, result.sources), which reads any '
        'expression; a name the spec declares is readable either way.'
    )


def position_out_of_range_message(name: str, op: str, position: int, at: int, cardinality: int) -> str:
    """A ``position(dim)`` boundary naming no coordinate of the dimension."""
    return (
        f'where: position({name}) {op} {position} names position {at} of '
        f"'{name}', which has {cardinality} coordinate(s). A boundary that "
        f'names no coordinate leaves the rows it was to seed unseeded.'
    )


def short_groups_message(name: str, by: str, op: str, position: int, short: Sequence[str]) -> str:
    """A grouped ``position(dim, by=)`` boundary that some group is too short to reach."""
    return (
        f'where: position({name}, by={by}) {op} {position} names position '
        f'{position} within each group, and {len(short)} of them are shorter than '
        f'that: {list(short[:5])}. A boundary that names no coordinate leaves the rows it '
        f'was to seed unseeded.'
    )


def negative_window_message(name: str, widths: Sequence[int]) -> str:
    """A ``sum_back`` window read from a parameter that holds the negative *widths*, sorted and each once."""
    shown = ', '.join(map(str, widths[:5])) + (' …' if len(widths) > 5 else '')
    return (
        f"parameter '{name}' is the window of a sum_back, and holds {shown}. A window counts positions, "
        f"so it is a whole number of at least 0, and a window of 0 sums nothing. Give every row of '{name}' "
        f'a value of 0 or more.'
    )


def unknown_name_message(kind: str, name: str, known: Iterable[str]) -> str:
    """``unknown <kind> '<name>'``, plus the near miss, or every entry the name prefixes.

    Single-line, so it can open a longer refusal.
    """
    candidates = sorted(known)

    family = [c for c in candidates if c.startswith(f'{name}_')]
    if family:
        return (
            f"unknown {kind} '{name}': no entry has that name, but {len(family)} begin with it — {', '.join(family)}."
        )

    return f"unknown {kind} '{name}'. {did_you_mean(name, candidates)}"
