"""What a spec and its sources may arrive as, how a source is read as a table, and [`as_program`][], the one function every verb compiles a spec through.

A caller's table is read through the Arrow PyCapsule protocol, so neither
pyarrow nor pandas is a dependency; a pandas table is read column by column,
and only when pandas is already imported. [`read_column`][] is the one rule a
sequence or a pandas column becomes a polars column by. An expression the file never named
passes through [`as_program`][] too: [`expression_node`][] splices it into the
spec as a named one. This sits above both lanes because nothing in the engine
or a sink may see the spec as written (docs/development/architecture.md, hard
rule 2).
"""

from __future__ import annotations

import sys
from collections.abc import Collection, Iterable, Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Protocol, cast, runtime_checkable

import numpy as np
import polars as pl
from mathspec import to_spec
from mathspec.program import Program

from specsolve import _parquet as parquet
from specsolve._names import PublicColumn, refuse_reserved, refuse_value
from specsolve.errors import DataError, LanguageError, SpecsolveError

if TYPE_CHECKING:
    from datetime import datetime

    import pandas as pd
    from mathspec.program import Expression
    from mathspec.spec import Spec


#: Not a ``Program``: compiling has no inverse.
type SpecLike = str | Path | Mapping[str, object] | Spec


def as_spec(spec: SpecLike) -> Spec:
    """*spec* as the spec it is, whatever shape it arrived in."""
    if isinstance(spec, Program):
        raise SpecsolveError(
            'a compiled Program is not a spec this takes. Compiling has no inverse, so an answer from one '
            'could not say which document it came back from, and nothing built from one could be archived. '
            'Pass what it was compiled from — a path, a mapping, or mathspec.to_spec() of either, which is '
            'the form worth keeping, since it carries its program. '
            'sps.check() still hands back the Program, for reading.'
        )
    return to_spec(spec)


def as_program(spec: SpecLike) -> Program:
    """*spec* as a program, refusing what this package cannot build or keep apart; every verb compiles through here."""
    program = as_spec(spec).program
    if program.given:
        given = program.given
        read = sorted({*given.parameters, *given.variables, *given.constraints, *given.expressions, *given.conditions})
        raise LanguageError(
            f'this spec reads {", ".join(repr(name) for name in read)} under given:, which another file declares, '
            f'so it is a fragment of a model rather than the whole of one. Compose it with the files that declare '
            f'them first: mathspec.merge([...]) folds each given name into the file that introduces it.'
        )
    if program.piecewise:
        named = ', '.join(f"'{name}'" for name in program.piecewise)
        raise LanguageError(
            f'piecewise: {named} is still a curve, and specsolve builds only the rows a curve is expanded into. '
            f"Expand it first: to_spec(spec).expand('piecewise') keeps every sos: block for a sink that "
            f'takes a set, and to_spec(spec).expand() expands the sets into binaries too.'
        )
    _refuse_case_collisions(program)
    _refuse_reserved_names(program)
    _refuse_a_dimension_named_value(program)
    return program


def mapping_source(subject: str, mapping: str) -> str:
    """The key the rows of *subject*'s *mapping* arrive under in the sources: ``subject.mapping``."""
    return f'{subject}.{mapping}'


def _one_namespace(program: Program) -> tuple[tuple[str, str], ...]:
    """Every entry outside ``constraints:`` as ``(kind, name)``, the namespace in which no two names may be one."""
    return (
        *(('dimension', name) for name in program.dimensions),
        *(
            ('mapping', mapping_source(subject, name))
            for subject in program.dimension_tables
            for name in program.mappings_of(subject)
        ),
        *(('parameter', name) for name in program.parameters),
        *(('variable', name) for name in program.variables),
        *(('named expression', name) for name in program.expressions),
    )


def _refuse_case_collisions(program: Program) -> None:
    """Refuse two entries of one namespace whose names differ only by case: an answer writes each as a file."""
    for namespace in (_one_namespace(program), tuple(('constraint', name) for name in program.constraints)):
        seen: dict[str, tuple[str, str]] = {}
        for kind, name in namespace:
            if (earlier := seen.get(name.casefold())) is not None:
                raise SpecsolveError(
                    f"{kind} '{name}' and {earlier[0]} '{earlier[1]}' differ only by case, and one answer "
                    f'on disk cannot hold both: an entry is written as a file named after it, and a '
                    f'case-insensitive filesystem — a stock macOS volume, a stock Windows one — folds the '
                    f'two into one, so the second overwrites the first and one name comes back carrying '
                    f"the other's values. Tell them apart by a suffix rather than a capital: 'p_rated' "
                    f"beside 'p'."
                )
            seen[name.casefold()] = (kind, name)


def _refuse_reserved_names(program: Program) -> None:
    """Refuse a name that starts with ``specsolve_``, in any letter case, wherever the spec declares it."""
    named_by = (
        *((f"{kind} '{name}'", name) for kind, name in _one_namespace(program)),
        *(
            (f"mapping '{name}' of '{subject}'", name)
            for subject in program.dimension_tables
            for name in program.mappings_of(subject)
        ),
        *((f"constraint '{name}'", name) for name in program.constraints),
        *((f"sos set '{name}'", name) for name in program.sos),
        *((f"assumption '{name}'", name) for name in program.assumptions),
    )
    for which, name in named_by:
        refuse_reserved(name, which)


def _refuse_a_dimension_named_value(program: Program) -> None:
    """Refuse a dimension named ``value`` in any letter case: query engines read column names without case."""
    for name in program.dimensions:
        refuse_value(name, f"dimension '{name}'")


def expression_node(spec: Spec, expression: str | Mapping[str, object]) -> Expression:
    """*expression* as the node it compiles to, spliced into *spec* under a name no section of it declares."""
    written = spec.to_dict()
    taken = {name for section in written.values() if isinstance(section, dict) for name in section}
    name = '_evaluated'
    while name in taken:
        name += '_'
    section = written.get('expressions')
    written['expressions'] = {**section, name: expression} if isinstance(section, dict) else {name: expression}
    return as_program(written).expressions[name].expression


# ---------------------------------------------------------------------------
# a source as a table
# ---------------------------------------------------------------------------


@runtime_checkable
class ArrowTable(Protocol):
    """Any table that exposes the Arrow PyCapsule stream — pyarrow, DuckDB, ibis — read without importing it."""

    def __arrow_c_stream__(self, requested_schema: object = None) -> object: ...


#: The Python type of each dtype a dimension may declare (`mathspec.program.DimensionDtype`).
type Label = int | float | str | datetime

#: Anything a verb takes under one name of ``sources``. A pandas Series is
#: spelled once per dtype because pandas types ``Series`` invariantly.
type Source = (
    str
    | Path
    | pl.DataFrame
    | pl.LazyFrame
    | pd.DataFrame
    | pd.Series[float]
    | pd.Series[int]
    | pd.Series[bool]
    | pd.Series[str]
    | pd.Series[datetime]
    | ArrowTable
    | Mapping[Label, float]
    | Collection[Label]
    | float
)


#: A source as [`as_sources`][specsolve._sources.as_sources] leaves it for every reader after the verb's entry: a
#: path, which stays one until it is read, a table, a positional column, a ``{label: value}`` map, or one number.
type ReadSource = str | Path | pl.LazyFrame | pl.DataFrame | pl.Series | Mapping[Label, float] | float


def is_dense_array(obj: object) -> bool:
    """Whether *obj* is an ``xarray.DataArray``, the one shape recognised and not read."""
    xr = sys.modules.get('xarray')
    return xr is not None and isinstance(obj, xr.DataArray)


def is_pandas_series(obj: object) -> bool:
    """Whether *obj* is a pandas Series, checked only where pandas is already imported."""
    pd = sys.modules.get('pandas')
    return pd is not None and isinstance(obj, pd.Series)


def is_multi_indexed(obj: object) -> bool:
    """Whether *obj* is a pandas Series carrying more than one index level."""
    return is_pandas_series(obj) and cast('pd.Series', obj).index.nlevels > 1


def as_table(source: ReadSource) -> pl.LazyFrame | None:
    """A source already read, as a lazy table, or ``None`` where it is no table; the one place a string is a parquet path."""
    if isinstance(source, (str, Path)):
        parquet.require(f'a source given as the path {str(source)!r}')
        return parquet.scan(source)
    if isinstance(source, pl.LazyFrame):
        return source
    return source.lazy() if isinstance(source, pl.DataFrame) else None


def own_memory(column: pl.Series) -> pl.Series:
    """*column* in memory of its own, since polars may hold a caller's numpy array without a copy.

    A string or a boolean column never shares one, and is handed back as it is.
    The first row is put behind the last and cut off again because polars
    merges two chunks by copying both, and hands one chunk back uncopied.
    """
    if not (column.dtype.is_numeric() or column.dtype.is_temporal() or column.dtype.is_nested()):
        return column
    return pl.concat([column, column.head(1)], rechunk=True).head(len(column))


def _with_own_memory(table: pl.DataFrame, columns: Collection[str]) -> pl.DataFrame:
    """*table* with each of *columns* copied by [`own_memory`][]; one its entry does not read is left where it is."""
    return pl.DataFrame([own_memory(column) if column.name in columns else column for column in table])


def read_table(
    obj: Source, owner: str, columns: Collection[str], members: Mapping[str, Sequence[str]]
) -> pl.LazyFrame | None:
    """A caller's table of any library as a lazy one, or ``None`` for any other shape.

    Its *columns*, and those of *members*, are copied out of the caller's
    memory; a lazy table is a query, and reads that memory when it runs.

    Only [`as_sources`][specsolve._sources.as_sources] and
    [`as_parameter_source`][specsolve._sources.as_parameter_source] read what a
    caller passed; every later reader takes what they leave, through
    [`as_table`][]. A pandas table is read by [`from_pandas`][], which *owner*
    and *members* are for. A polars or pandas Series is no table, whatever
    Arrow interface it exposes: it is a sequence.
    """
    entry = {*columns, *(m for over in members.values() for m in over)}
    if isinstance(obj, pl.LazyFrame):
        return obj
    if isinstance(obj, pl.DataFrame):
        return _with_own_memory(obj, entry).lazy()
    if isinstance(obj, pl.Series):
        return None
    if 'pandas' in sys.modules:
        import pandas as pd

        if isinstance(obj, pd.DataFrame):
            return from_pandas(obj, owner, members)
    if isinstance(obj, ArrowTable):
        try:
            return _with_own_memory(pl.DataFrame(obj), entry).lazy()
        except (TypeError, ValueError, pl.exceptions.PolarsError):
            return None
    return None


def series_to_table(series: pd.Series, dim: str) -> pd.DataFrame:
    """A pandas Series over *dim* with its one index level promoted to a column, named *dim* where the level has no name.

    Renaming a named level would transpose the data when two dimensions share
    a label space.
    """
    return (series.rename_axis(dim) if series.index.name is None else series).rename(PublicColumn.VALUE).reset_index()


def from_pandas(table: pd.DataFrame, owner: str, members: Mapping[str, Sequence[str]]) -> pl.LazyFrame:
    """A pandas table, each column read by [`read_column`][] and named in a refusal as a column of *owner*.

    A column named in *members*, the members of each dimension that has some,
    is read by [`read_tuples`][] where it holds a tuple. pandas names a column
    by any object, and one that is no string is read under its text, so it is an
    undeclared column as in any other table.
    """
    return pl.DataFrame(
        {
            str(name): read_tuples(list(table[name]), name, members[name], owner)
            if name in members and any(isinstance(label, tuple) for label in table[name])
            else read_column(table[name], f'column {name!r} of {owner}')
            for name in table.columns
        }
    ).lazy()


def read_tuples(keys: Collection[object], dim: str, members: Sequence[str], owner: str) -> pl.Series:
    """Labels of *dim*, a dimension with *members*, written as tuples: one struct each, a field read by [`read_column`][].

    A tuple names the members in their order, the order
    [`tidy_to_pandas`][specsolve._answer.result.tidy_to_pandas] gives them back in.

    Raises:
        DataError: A key that is no tuple of one label per member, or a member
            [`read_column`][] refuses.
    """
    tuples: list[tuple[object, ...]] = []
    for key in keys:
        if not isinstance(key, tuple) or len(key) != len(members):
            raise DataError(
                f"{owner} has the key {key!r}, and a label of '{dim}' is one label of each of "
                f'its members {list(members)}. Key it by a tuple of them, in that order.'
            )
        tuples.append(key)
    return pl.DataFrame(
        {
            m: read_column([key[i] for key in tuples], f"member '{m}' of '{dim}' in {owner}")
            for i, m in enumerate(members)
        }
    ).to_struct(dim)


#: The numpy datetime units polars reads; a coarser one is cast to microseconds without loss.
_POLARS_DATETIMES = frozenset({'datetime64[ms]', 'datetime64[us]', 'datetime64[ns]'})


def read_column(values: object, owner: str) -> pl.Series:
    """One column of labels or values, read by the one rule numpy, pandas and plain Python share.

    A missing value is a null, whichever way it was written: ``None``,
    ``NaN``, ``NaT`` or a pandas ``NA``. A numpy array of numbers, booleans,
    strings or datetimes is read off a copy of its buffer, a datetime coarser than a
    millisecond cast to microseconds. A pandas column is read as the numpy
    array it holds, so a categorical as its values. An object array or a plain
    sequence is read strictly, so values of two types are refused rather than
    made one.

    Raises:
        DataError: Values of more than one type, or of a type polars holds only
            as a Python object, such as a pandas ``Period``; *owner* names them.
    """
    if 'pandas' in sys.modules:
        import pandas as pd

        if isinstance(values, (pd.Series, pd.Index)):
            return _numpy_column(values.to_numpy(), owner)
    if isinstance(values, np.ndarray):
        return _numpy_column(values, owner)
    return _objects(list(cast('Iterable[object]', values)), owner)


def _numpy_column(values: np.ndarray, owner: str) -> pl.Series:
    """A one-dimensional numpy array, read off a copy of its buffer unless it holds Python objects."""
    if values.dtype.kind == 'O':
        return _objects(values.tolist(), owner)
    if values.dtype.kind == 'M' and values.dtype.name not in _POLARS_DATETIMES:
        values = values.astype('datetime64[us]')
    return pl.Series(values.copy(), nan_to_null=True)


def _objects(values: list[object], owner: str) -> pl.Series:
    """Python values, each missing one a null, as one column of the type they share."""
    present = [None if _is_missing(v) else v for v in values]
    try:
        read = pl.Series(present, strict=True)
    except (TypeError, pl.exceptions.PolarsError) as mixed:
        kinds = ', '.join(sorted({type(v).__name__ for v in present if v is not None}))
        if any(isinstance(v, tuple) for v in present):
            raise DataError(
                f'{owner} holds tuples, and a column holds numbers, strings or datetimes. A label of a dimension with '
                f'members is a struct of them, which pl.struct(...) packs out of one column per member.'
            ) from mixed
        raise DataError(
            f'{owner} holds values of more than one type ({kinds}), and a column holds one. Convert them to one '
            f'first: pandas .astype(str) for labels, .astype(float) for numbers.'
        ) from mixed
    if read.dtype == pl.Object:
        kind = type(next(v for v in present if v is not None)).__name__
        raise DataError(
            f'{owner} holds {kind} values, which are neither numbers, strings nor datetimes. Convert them first: '
            f'a pandas Period with .dt.to_timestamp().'
        )
    return read


def _is_missing(value: object) -> bool:
    """Whether a Python value is one of the ways pandas and numpy write "no value"."""
    if value is None or (isinstance(value, float) and value != value):
        return True
    pd = sys.modules.get('pandas')
    return pd is not None and (value is pd.NA or value is pd.NaT)
