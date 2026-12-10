"""The column names specsolve writes beside a spec's own, and the refusals that keep a spec from taking them.

The columns that exist only while a build runs are [`Internal`][]'s, each
named under the same prefix.

There are two rules, and they differ in shape and in reach. Every declared
name is refused where it starts with [`RESERVED_PREFIX`][], which covers every
column specsolve adds under it. A dimension alone is refused where it is
[`VALUE`][], the one whole name, because only a dimension becomes a column
beside it: a parameter or a variable called ``value`` is accepted.
[`as_program`][specsolve._inputs.as_program] applies both, so
[`check`][specsolve._api.check] and every other verb name the collision before
any data is read.

Every module that names one of these columns imports it from here. It imports
nothing from the package but its errors, so every layer can import it.
"""

from __future__ import annotations

import enum

from specsolve.errors import SpecsolveError

#: The prefix reserved, in any letter case, for the columns specsolve adds, so
#: that no name a spec declares can collide with one.
RESERVED_PREFIX = 'specsolve_'


#: The column an archive adds to every table it holds, naming the run the
#: table came from. Read back, a table comes without it.
RUN = f'{RESERVED_PREFIX}run'

#: The column a dimension's table numbers its labels in, from 0 in label order.
POSITION = f'{RESERVED_PREFIX}position'

#: The column a dimension's table holds its labels in, beside [`POSITION`][].
LABEL = f'{RESERVED_PREFIX}label'

#: The column holding a constraint's row index, in its table and in the matrix a sink reads.
ROW = f'{RESERVED_PREFIX}row'

#: The column holding a variable's column index, in its table and in the matrix a sink reads.
COL = f'{RESERVED_PREFIX}col'

#: The second variable's column index of a quadratic term.
COL_2 = f'{RESERVED_PREFIX}col_2'

#: The smaller and the larger column index of a quadratic coefficient.
COL_L = f'{RESERVED_PREFIX}col_l'
COL_R = f'{RESERVED_PREFIX}col_r'

#: The column holding a term's coefficient.
COEFF = f'{RESERVED_PREFIX}coeff'

#: The column holding a constant term's value at a coordinate.
CONSTANT = f'{RESERVED_PREFIX}constant'


@enum.unique
class Internal(enum.StrEnum):
    """Every column a build adds to a table for a while, and drops before a caller can read one.

    A member is the column's whole name where a table holds one at a time;
    [`of`][specsolve._names.Internal.of] names one of several. Each is under
    [`RESERVED_PREFIX`][], so no declared name can take it, and is spelled
    here and nowhere else in the package, so no two meanings share a name.
    """

    UNIT = f'{RESERVED_PREFIX}unit'
    """The one row of the empty product of dimensions: polars holds no table with a row and no columns."""

    PRESENT = f'{RESERVED_PREFIX}present'
    """The one column of a scalar's presence table, with a row where the scalar is present."""

    IN_PRESENCE = f'{RESERVED_PREFIX}in_presence'
    """True where a row is in a presence's own table, before the regions that relax it are read."""

    CLAIMED = f'{RESERVED_PREFIX}claimed'
    """True where a ``cases:`` region claims the coordinate, and null where it does not; one per region."""

    POSITION_OF = f'{RESERVED_PREFIX}position_of'
    """A dimension's position in its declared order, beside the label, for a sort by position."""

    LANDING = f'{RESERVED_PREFIX}landing'
    """A dimension a relation join adds, by its name, until the one the join drops is gone: a self-map adds the one it drops."""

    GROUP = f'{RESERVED_PREFIX}group'
    """One group-making value column of a partition's relation, by its role rather than its dimension.

    A group can read two columns over one dimension, and the operand can carry that dimension itself.
    """

    GROUP_RANK = f'{RESERVED_PREFIX}group_rank'
    """A coordinate's rank inside its group, from 0 in position order."""

    GROUP_SIZE = f'{RESERVED_PREFIX}group_size'
    """How many coordinates the coordinate's group holds."""

    POSITION_IN = f'{RESERVED_PREFIX}position_in'
    """A coordinate's rank inside its group before ``shift`` or ``sum_back`` moves it."""

    POSITION_OUT = f'{RESERVED_PREFIX}position_out'
    """The rank inside the group that ``shift`` or ``sum_back`` moves a coordinate to."""

    OFFSET = f'{RESERVED_PREFIX}offset'
    """A ``shift`` offset a parameter names, read at the coordinate."""

    WIDTH = f'{RESERVED_PREFIX}width'
    """A ``sum_back`` width a parameter names, read at the coordinate."""

    LAG = f'{RESERVED_PREFIX}lag'
    """How many steps back a ``sum_back`` term reaches, one row per step up to the widest."""

    RIGHT_OPERAND = f'{RESERVED_PREFIX}right_operand'
    """The right operand's value while a join holds both operands of a product, a quotient or a power."""

    TERM = f'{RESERVED_PREFIX}term'
    """One constant term's value, numbered among the terms added up at a coordinate."""

    GAP = f'{RESERVED_PREFIX}gap'
    """True where a numbered term owes a value at the coordinate and has none."""

    ZEROS = f'{RESERVED_PREFIX}zeros'
    """How many times a scalar divisor is zero, which is once or never."""

    BOUND = f'{RESERVED_PREFIX}bound'
    """A variable's bound parameter, by its name, read at the variable's coordinates."""

    WHERE_PARAMETER = f'{RESERVED_PREFIX}where_parameter'
    """A parameter a ``where`` reads, by its name, joined onto the condition's table once."""

    WHERE_GIVEN = f'{RESERVED_PREFIX}where_given'
    """True where a ``given:`` parameter a ``where`` tests has a row, by the parameter's name."""

    WHERE_DEFINED = f'{RESERVED_PREFIX}where_defined'
    """True where the variable a ``where`` tests is defined, by the variable's name."""

    WHERE_POSITION = f'{RESERVED_PREFIX}where_position'
    """The position along a dimension a ``where`` compares, by the dimension's name."""

    WHERE_GROUP_OFFSET = f'{RESERVED_PREFIX}where_group_offset'
    """A coordinate's rank inside its group less the rank a ``where`` names, by the dimension and the relation."""

    WHERE_RELATION = f'{RESERVED_PREFIX}where_relation'
    """A relation's value column a ``where`` reads, by the relation and the column; with no column, its presence."""

    WHERE_REDUCTION = f'{RESERVED_PREFIX}where_reduction'
    """What one leaf of a ``where`` reduces its own product to, numbered, since two leaves can reduce one table."""

    SOLUTION = f'{RESERVED_PREFIX}solution'
    """A variable's values at the solution, read back in the order of its coordinates."""

    INDEX_ORDER = f'{RESERVED_PREFIX}index_order'
    """A row's place among the coordinates a read asked for, kept through a join that does not keep order."""

    EXPRESSION_ROW = f'{RESERVED_PREFIX}expression_row'
    """A row's number in an expression read at the solution, which puts the read back in position order."""

    def of(self, *parts: str | int) -> str:
        """This column, one of several in a table, told apart by *parts*: names a spec declares, or a number.

        A space separates them, and no declared name holds one, so two calls
        name one column only where they pass the same member and parts.
        """
        return ' '.join((self, *map(str, parts)))


def refuse_reserved(name: str, which: str) -> None:
    """Refuse *name*, which *which* describes, where it starts with [`RESERVED_PREFIX`][] in any letter case.

    Raises:
        SpecsolveError: A name a column specsolve adds could collide with.
    """
    if name.casefold().startswith(RESERVED_PREFIX):
        raise SpecsolveError(
            f'{which} starts with {RESERVED_PREFIX!r}, which is reserved in any letter case for the columns '
            f'specsolve adds, so it could collide with one. Rename it.'
        )


#: The column that holds the numbers beside an entry's dimensions, in a
#: parameter's table and in every table an answer comes back as. Besides the
#: names under [`RESERVED_PREFIX`][], it is the one name a dimension may not take.
VALUE = 'value'


def refuse_value(name: str, which: str) -> None:
    """Refuse *name*, which *which* describes, where it is [`VALUE`][] in any letter case.

    Raises:
        SpecsolveError: A name the ``value`` column would collide with.
    """
    if name.casefold() == VALUE:
        raise SpecsolveError(
            f'{which} has the name of the column {VALUE!r}, which holds the numbers beside the dimensions '
            f"in a parameter's table and in every table an answer comes back as. Query engines read column "
            f'names without case, so the two columns would collide in any letter case. Rename it.'
        )
