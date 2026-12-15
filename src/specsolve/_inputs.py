"""What a spec and its sources may arrive as, how a source is read as a table, and [`as_program`][], the one function every verb compiles a spec through.

A caller's table is read through the Arrow PyCapsule protocol, so neither
pyarrow nor pandas is a dependency. A ``pandas.Series`` is unwrapped first, and
only when pandas is already imported. An expression the file never named
passes through [`as_program`][] too: [`expression_node`][] splices it into the
spec as a named one. This sits above both lanes because nothing in the engine
or a sink may see the spec as written (docs/development/architecture.md, hard
rule 2).
"""

from __future__ import annotations

import sys
from collections.abc import Collection, Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Protocol, runtime_checkable

import polars as pl
from mathspec import to_spec
from mathspec.program import Constant, MissingBy, ParameterReference, Program

from specsolve import _parquet as parquet
from specsolve._names import PublicColumn, refuse_reserved, refuse_value
from specsolve.errors import LanguageError, SpecsolveError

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
    _refuse_what_the_engine_lacks(program)
    return program


def _refuse_what_the_engine_lacks(program: Program) -> None:
    """Refuse the constructs the language admits and the engine does not build yet.

    Each would otherwise reach the build and fail there with an internal
    error rather than a sentence naming the entry.
    """
    for name, parameter in program.parameters.items():
        if isinstance(parameter.missing, MissingBy):
            raise LanguageError(
                f"parameter '{name}' reads a missing row by a mapping (missing: {{by: ...}}), which specsolve does not "
                f'build yet. Write the filled rows into its data and keep a plain missing:.'
            )
    if filled := program.footprint.fills:
        named = ', '.join(f"'{name}'" for name in sorted(filled))
        raise LanguageError(
            f'a lookup through {named} fills where it reads nothing (at(x, by=..., missing=...)), which specsolve does '
            f'not build yet. Declare missing: on the parameter it reads, or write the filled rows into its data.'
        )
    for name, variable in program.variables.items():
        for side, bound in (('lower', variable.lower), ('upper', variable.upper)):
            if bound is not None and not isinstance(bound, (Constant, ParameterReference)):
                raise LanguageError(
                    f"variable '{name}' reads its {side} bound through a table, which specsolve does not build yet. "
                    f"Give the bound as a parameter over the variable's dimensions, or write it as a constraint."
                )


def _one_namespace(program: Program) -> tuple[tuple[str, str], ...]:
    """Every entry outside ``constraints:`` as ``(kind, name)``, the namespace in which no two names may be one."""
    return (
        *(('dimension', name) for name in program.dimensions),
        *(
            ('mapping', f'{subject}.{name}')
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


def is_dense_array(obj: object) -> bool:
    """Whether *obj* is an ``xarray.DataArray``, the one shape recognised and not read."""
    xr = sys.modules.get('xarray')
    return xr is not None and isinstance(obj, xr.DataArray)


def is_multi_indexed(obj: object) -> bool:
    """Whether *obj* is a pandas Series carrying more than one index level."""
    if 'pandas' not in sys.modules:
        return False
    import pandas as pd

    return isinstance(obj, pd.Series) and obj.index.nlevels > 1


def as_table(obj: Source, dims: Sequence[str] = ()) -> pl.LazyFrame | None:
    """One source as a lazy table, or ``None`` where it is not table-shaped; the one place a string is a parquet path.

    A pandas Series over one of *dims* has its index promoted to a column,
    named after the dimension where it has no name: renaming a named level
    would transpose the data when two dimensions share a label space. A pandas
    table is read column by column, without pyarrow: an object array through a
    list, so ``nan`` becomes a null rather than a string, and a datetime in a
    unit polars does not read, as ``pd.to_datetime`` gives a date, cast to
    microseconds first.
    """
    if isinstance(obj, (str, Path)):
        parquet.require(f'a source given as the path {str(obj)!r}')
        return parquet.scan(obj)
    if isinstance(obj, pl.LazyFrame):
        return obj
    if isinstance(obj, pl.DataFrame):
        return obj.lazy()
    if 'pandas' in sys.modules:
        import pandas as pd

        if isinstance(obj, pd.Series):
            table = _series_to_table(obj, dims)
            return _from_pandas(table) if table is not None else None
        if isinstance(obj, pd.DataFrame):
            return _from_pandas(obj)
    if isinstance(obj, ArrowTable):
        try:
            return pl.DataFrame(obj).lazy()
        except (TypeError, ValueError, pl.exceptions.PolarsError):
            return None
    return None


def _series_to_table(series: pd.Series, dims: Sequence[str]) -> pd.DataFrame | None:
    """A pandas Series with its one index level promoted to a column, or ``None`` where *dims* is not one dimension."""
    if len(dims) != 1:
        return None
    return (
        (series.rename_axis(dims[0]) if series.index.name is None else series).rename(PublicColumn.VALUE).reset_index()
    )


#: The numpy datetime units polars reads; a coarser one is cast to microseconds without loss.
_POLARS_DATETIMES = frozenset({'datetime64[ms]', 'datetime64[us]', 'datetime64[ns]'})


def _from_pandas(table: pd.DataFrame) -> pl.LazyFrame:
    """A pandas table, column by column, without pyarrow, as [`as_table`][] reads one."""
    columns: dict[str, object] = {}
    for name in table.columns:
        values = table[name].to_numpy()
        if values.dtype == object:
            columns[name] = pl.Series(name, [None if _is_missing(v) else v for v in values], strict=False)
        elif values.dtype.kind == 'M' and values.dtype.name not in _POLARS_DATETIMES:
            columns[name] = values.astype('datetime64[us]')
        else:
            columns[name] = values
    return pl.DataFrame(columns).lazy()


def _is_missing(value: object) -> bool:
    """Whether an object-array element is pandas' rendering of "no value"."""
    return value is None or (isinstance(value, float) and value != value)
