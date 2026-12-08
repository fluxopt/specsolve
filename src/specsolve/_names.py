"""The column names specsolve writes beside a spec's own; it imports nothing from the package but its errors, so every layer can import it.

Every declared name is refused where it starts with [`RESERVED_PREFIX`][]. A
dimension alone is refused where it is [`VALUE`][], because only a dimension
becomes a column beside it.
"""

from __future__ import annotations

from specsolve.errors import SpecsolveError

#: Reserved in any letter case for the columns specsolve adds.
RESERVED_PREFIX = 'specsolve_'

#: The column an archive adds to every table it holds, naming the run the table came from.
RUN = f'{RESERVED_PREFIX}run'

#: A dimension's labels numbered from 0 in label order.
POSITION = f'{RESERVED_PREFIX}position'

LABEL = f'{RESERVED_PREFIX}label'
ROW = f'{RESERVED_PREFIX}row'
COL = f'{RESERVED_PREFIX}col'
#: The second variable's column of a quadratic term.
COL_2 = f'{RESERVED_PREFIX}col_2'
#: The smaller and the larger column of a quadratic coefficient.
COL_L = f'{RESERVED_PREFIX}col_l'
COL_R = f'{RESERVED_PREFIX}col_r'
COEFF = f'{RESERVED_PREFIX}coeff'
CONSTANT = f'{RESERVED_PREFIX}constant'


def refuse_reserved(name: str, which: str) -> None:
    """Refuse *name*, which *which* describes, where it starts with [`RESERVED_PREFIX`][] in any letter case."""
    if name.casefold().startswith(RESERVED_PREFIX):
        raise SpecsolveError(
            f'{which} starts with {RESERVED_PREFIX!r}, which is reserved in any letter case for the columns '
            f'specsolve adds, so it could collide with one. Rename it.'
        )


#: The numbers beside an entry's dimensions, in a parameter's table and in every table an answer comes back as.
VALUE = 'value'
