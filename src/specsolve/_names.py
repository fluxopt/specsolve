"""The column names specsolve gives beside a spec's own, and the refusals that keep a spec from taking them.

Every column specsolve names in a table shaped by a spec is a member of one of
two enums. An [`InternalColumn`][] is reserved: it carries [`RESERVED_PREFIX`][],
so no declared name can take it. A caller sees two, each beside names a spec
chose: [`POSITION`][specsolve._names.InternalColumn.POSITION], beside a
dimension's labels in the tables [`tidy`][specsolve._api.tidy] returns and an
archive holds, and [`RUN`][specsolve._names.InternalColumn.RUN], beside every
table's dimensions in an archive. A [`PublicColumn`][] is a plain word a caller writes in a
source table or reads in a table specsolve returns. A report with a fixed
layout, as [`timings`][specsolve._api.Model.timings] or an archive's catalog, names
its columns in its own schema, beside no dimension of a spec's.

There are two rules, and they differ in shape and in reach. Every declared
name is refused where it starts with [`RESERVED_PREFIX`][], which covers every
column specsolve adds under it. A dimension alone is refused where it is
[`PublicColumn.VALUE`][], the one whole name, because only a dimension becomes a column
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


@enum.unique
class InternalColumn(enum.StrEnum):
    """Every column specsolve names itself, each under [`RESERVED_PREFIX`][] so no declared name can take it.

    A member is the column's whole name where a table holds one at a time;
    [`of`][specsolve._names.InternalColumn.of] names one of several. Each is spelled
    here and nowhere else in the package, and ``@enum.unique`` refuses two
    members one value, so no two meanings share a name. Its docstring says
    which tables hold it and how long.
    """

    # ------------------------------------------------------------------
    # a dimension's table
    # ------------------------------------------------------------------

    LABEL = f'{RESERVED_PREFIX}label'
    """A dimension's labels, in its table, beside [`POSITION`][specsolve._names.InternalColumn.POSITION]."""

    POSITION = f'{RESERVED_PREFIX}position'
    """A label's number in its dimension's table, from 0 in label order; [`of`][specsolve._names.InternalColumn.of] the dimension's name, the same number beside that dimension in a product of several."""

    # ------------------------------------------------------------------
    # the sink tables, which every sink reads and nothing public returns
    # ------------------------------------------------------------------

    ROW = f'{RESERVED_PREFIX}row'
    """A constraint's row index, in its table, in the rows and in the matrix a sink reads."""

    COL = f'{RESERVED_PREFIX}col'
    """A variable's column index, in its table and in the matrix a sink reads."""

    SECOND_COL = f'{RESERVED_PREFIX}second_col'
    """The second variable's column index of a quadratic term, whose first is [`COL`][specsolve._names.InternalColumn.COL]."""

    SMALLER_COL = f'{RESERVED_PREFIX}smaller_col'
    """The smaller of a quadratic coefficient's two column indices, so ``x_i·x_j`` and ``x_j·x_i`` land on one entry."""

    LARGER_COL = f'{RESERVED_PREFIX}larger_col'
    """The larger of a quadratic coefficient's two column indices."""

    COEFFICIENT = f'{RESERVED_PREFIX}coefficient'
    """A term's coefficient, in a term's table and in the matrix and the objective a sink reads."""

    CONSTANT = f'{RESERVED_PREFIX}constant'
    """A row's constant, what its terms are compared against: its constant terms moved to the right, in the rows a sink reads."""

    SENSE = f'{RESERVED_PREFIX}sense'
    """A row's comparison, ``<=``, ``>=`` or ``==``, in the rows a sink reads."""

    LB = f'{RESERVED_PREFIX}lb'
    """A column's lower bound, in the columns a sink reads."""

    UB = f'{RESERVED_PREFIX}ub'
    """A column's upper bound, in the columns a sink reads."""

    DOMAIN = f'{RESERVED_PREFIX}domain'
    """A column's domain, ``continuous``, ``integer`` or ``binary``, in the columns a sink reads."""

    SOS_SET = f'{RESERVED_PREFIX}sos_set'
    """The number of the special-ordered set a member belongs to, in the sets a sink reads."""

    SOS_TYPE = f'{RESERVED_PREFIX}sos_type'
    """A set's type, 1 or 2, in the sets a sink reads."""

    SOS_WEIGHT = f'{RESERVED_PREFIX}sos_weight'
    """A member's weight inside its set, which orders the set, in the sets a sink reads."""

    # ------------------------------------------------------------------
    # an archive
    # ------------------------------------------------------------------

    RUN = f'{RESERVED_PREFIX}run'
    """The run a table came from, which an archive adds to every table it holds; read back, a table comes without it.

    Unlike every other member, a file holds it, so its value is part of the archive layout.
    """

    # ------------------------------------------------------------------
    # a build's own, dropped before a caller can read one
    # ------------------------------------------------------------------

    UNIT = f'{RESERVED_PREFIX}unit'
    """The one row of the empty product of dimensions: polars holds no table with a row and no columns."""

    PRESENT = f'{RESERVED_PREFIX}present'
    """The one column of a scalar's presence table, with a row where the scalar is present."""

    IN_PRESENCE = f'{RESERVED_PREFIX}in_presence'
    """True where a row is in a presence's own table, before the regions that relax it are read."""

    IN_REGION = f'{RESERVED_PREFIX}in_region'
    """True where a ``cases:`` region applies at the coordinate, and null where it does not: by the region's number, or bare where one region is read alone."""

    ADDED = f'{RESERVED_PREFIX}added'
    """A dimension a relation join adds, by its name, kept aside until the one the join drops is gone: a self-map adds the one it drops."""

    GROUP = f'{RESERVED_PREFIX}group'
    """One group-making value column of a partition's relation, by its role rather than its dimension.

    A group can read two columns over one dimension, and the operand can carry that dimension itself.
    """

    GROUP_RANK = f'{RESERVED_PREFIX}group_rank'
    """A coordinate's rank inside its group of a partition, from 0 in position order; without one, the dimension is one group."""

    GROUP_SIZE = f'{RESERVED_PREFIX}group_size'
    """How many coordinates the coordinate's group holds, which a wrap reads."""

    RANK_FROM = f'{RESERVED_PREFIX}rank_from'
    """A coordinate's rank inside its group before ``shift`` or ``sum_back`` moves it."""

    RANK_TO = f'{RESERVED_PREFIX}rank_to'
    """The rank inside the group that ``shift`` or ``sum_back`` moves a coordinate to."""

    OFFSET = f'{RESERVED_PREFIX}offset'
    """A ``shift`` offset a parameter names, read at the coordinate."""

    WINDOW = f'{RESERVED_PREFIX}window'
    """A ``sum_back`` ``window=`` a parameter names, read at the coordinate (mathspec's ``SumBack.width``)."""

    LAG = f'{RESERVED_PREFIX}lag'
    """How many steps back a ``sum_back`` term reaches, one row per step up to the widest."""

    RIGHT_OPERAND = f'{RESERVED_PREFIX}right_operand'
    """The right operand's value while a join holds both operands of a product, a quotient or a power."""

    CONSTANT_TERM = f'{RESERVED_PREFIX}constant_term'
    """A constant term's value at a coordinate: bare in one term's table, by the term's number (``.of(i)``) where several are joined side by side."""

    UNCOVERED = f'{RESERVED_PREFIX}uncovered'
    """True where a numbered constant term owes a value at the coordinate and has none, which the missing-data check reports."""

    ZERO_DIVISORS = f'{RESERVED_PREFIX}zero_divisors'
    """How many times a scalar divisor is zero, which is once or never."""

    BOUND_PARAMETER = f'{RESERVED_PREFIX}bound_parameter'
    """A parameter a variable's bound names, as ``bounds: {upper: cap}``, read at the variable's coordinates; numbered, like every column a [`Carrier`][specsolve._engine.conditions.Carrier] attaches."""

    WHERE_PARAMETER = f'{RESERVED_PREFIX}where_parameter'
    """A parameter a ``where`` reads, joined onto the condition's table once; numbered."""

    WHERE_GIVEN = f'{RESERVED_PREFIX}where_given'
    """True where a ``given:`` parameter a ``where`` tests has a row; numbered."""

    WHERE_DEFINED = f'{RESERVED_PREFIX}where_defined'
    """True where the variable a ``where`` tests is defined; numbered."""

    WHERE_POSITION = f'{RESERVED_PREFIX}where_position'
    """The position along a dimension a ``where`` compares; numbered."""

    WHERE_GROUP_OFFSET = f'{RESERVED_PREFIX}where_group_offset'
    """A coordinate's rank inside its group less the rank a ``where`` names; numbered."""

    WHERE_RELATION = f'{RESERVED_PREFIX}where_relation'
    """A relation's value column a ``where`` reads, or with no column its presence; numbered."""

    WHERE_REDUCTION = f'{RESERVED_PREFIX}where_reduction'
    """What one leaf of a ``where`` reduces its own product to; numbered, and never shared, since two leaves can reduce one table."""

    SOLUTION = f'{RESERVED_PREFIX}solution'
    """A variable's values at the solution, read back in the order of its coordinates."""

    INDEX_ORDER = f'{RESERVED_PREFIX}index_order'
    """A coordinate's place in solver index order, kept through a join that does not keep order."""

    EXPRESSION_ROW = f'{RESERVED_PREFIX}expression_row'
    """A row's number in an expression read at the solution, which puts the read back in position order."""

    ENTRY_POSITION = f'{RESERVED_PREFIX}entry_position'
    """A coordinate's row-major position, in its product or among its entry's coordinates, which sorts rows into index order."""

    SOS_KEY = f'{RESERVED_PREFIX}sos_key'
    """Which set a member belongs to, worked out from its row-major position, before the sets are numbered from the last one built."""

    WRITTEN_NAME = f'{RESERVED_PREFIX}written_name'
    """A coordinate's name as a written file spells it, before two coordinates spelled alike are refused."""

    LINE = f'{RESERVED_PREFIX}line'
    """One line of a written file's text, as [`append_lines`][specsolve._sinks.text.append_lines] writes it."""

    LINE_ORDER = f'{RESERVED_PREFIX}line_order'
    """A line's place in its file, which a section's lines are sorted by before they are written."""

    ROW_PART = f'{RESERVED_PREFIX}row_part'
    """Which part of a quadratic row a written line belongs to: header, linear terms, bracket, pairs or footer."""

    PART_ORDER = f'{RESERVED_PREFIX}part_order'
    """A line's place within its part of a quadratic row: a term by its column, a pair by its place among the row's pairs."""

    SOS_MEMBERS = f'{RESERVED_PREFIX}sos_members'
    """A set's members written as one text, ``x3:1 x4:2``, which the set's line is written from."""

    SOS_ORDER = f'{RESERVED_PREFIX}sos_order'
    """A member's place among every set's members, in the order the sets table holds them; its line's order is twice it."""

    INTEGRAL = f'{RESERVED_PREFIX}integral'
    """True where a column's domain is not continuous, as a solver is handed it, one flag per column."""

    SENSE_CODE = f'{RESERVED_PREFIX}sense_code'
    """A row's sense as its [`SENSE_CODES`][specsolve._sinks.tables.SENSE_CODES] byte, as a solver is handed it."""

    SOLVER_COEFFICIENT = f'{RESERVED_PREFIX}solver_coefficient'
    """A coefficient as a solver holds it, twice the model's own on a Hessian's diagonal, which a check of what the solver drops compares."""

    ROW_COUNT = f'{RESERVED_PREFIX}row_count'
    """How many rows share a key: a source's at one coordinate, more than one only where the source repeats it, or a constraint row's terms per variable."""

    # ------------------------------------------------------------------
    # the one row of facts a collect reads off a table it builds
    # ------------------------------------------------------------------

    NULLS = f'{RESERVED_PREFIX}nulls'
    """How many values of a column are null."""

    NON_FINITE = f'{RESERVED_PREFIX}non_finite'
    """How many values of a column are not finite."""

    HAS_ZERO = f'{RESERVED_PREFIX}has_zero'
    """Whether any coefficient of a share is exactly zero."""

    ORDERED = f'{RESERVED_PREFIX}ordered'
    """Whether a table's rows run in key order."""

    REPEATED = f'{RESERVED_PREFIX}repeated'
    """Whether two neighbouring rows share every key."""

    LARGEST = f'{RESERVED_PREFIX}largest'
    """A key's largest value, by the key."""

    LOW = f'{RESERVED_PREFIX}low'
    """The smallest magnitude among values: bare in a summary, of a variable's coefficients in a row or of those a solver drops; in a table's facts, the smallest finite one of a column's values on one side of zero, by the side and the column's number."""

    HIGH = f'{RESERVED_PREFIX}high'
    """The largest magnitude among values, as [`LOW`][specsolve._names.InternalColumn.LOW] is the smallest: bare in a summary, by the side and the column's number in a table's facts."""

    def of(self, *parts: str | int) -> str:
        """This column, one of several in a table, told apart by *parts*: names a spec declares, words or numbers.

        A space separates them, and no part holds one, so two calls name one
        column only where they pass the same member and parts.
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


@enum.unique
class PublicColumn(enum.StrEnum):
    """Every plain-word column a caller writes in a source table or reads in a table specsolve returns.

    These are the columns of a table shaped by a spec: an entry's
    ``(dims…, value)`` and a constraint row's terms. Unlike an [`InternalColumn`][], a member is not reserved: a declared name
    may be one, except that a dimension may not be [`VALUE`][specsolve._names.PublicColumn.VALUE],
    the one that stands beside a caller's dimensions, going in and coming out.
    The others a caller only reads, in tables with no dimensions beside them,
    so nothing can collide with them.
    """

    def __repr__(self) -> str:
        """The plain word, as a caller writes it, so a message listing columns reads ``['g', 'value']``."""
        return repr(self.value)

    VALUE = 'value'
    """The numbers beside an entry's dimensions: written in a source table, a parameter's or a start's, and read in every table an answer comes back as."""

    VARIABLE = 'variable'
    """The variable a term belongs to, in a [`ConstraintRow`][specsolve.types.ConstraintRow]'s terms."""

    COORDINATE = 'coordinate'
    """A term's coordinate as one string, ``t=1, g=gas``, in a [`ConstraintRow`][specsolve.types.ConstraintRow]'s terms."""

    COEFFICIENT = 'coefficient'
    """A term's coefficient, in a [`ConstraintRow`][specsolve.types.ConstraintRow]'s terms."""


def refuse_value(name: str, which: str) -> None:
    """Refuse *name*, which *which* describes, where it is [`PublicColumn.VALUE`][] in any letter case.

    Raises:
        SpecsolveError: A name the ``value`` column would collide with.
    """
    if name.casefold() == PublicColumn.VALUE:
        raise SpecsolveError(
            f'{which} has the name of the column {PublicColumn.VALUE!r}, which holds the numbers beside the dimensions '
            f"in a parameter's table and in every table an answer comes back as. Query engines read column "
            f'names without case, so the two columns would collide in any letter case. Rename it.'
        )
