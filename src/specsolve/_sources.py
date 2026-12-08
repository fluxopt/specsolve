"""What every verb takes, and how it is read: a spec through [`as_program`][], its sources through [`tidy_sources`][] and [`encoded`][].

This sits above both lanes because nothing in the engine or a sink may see the
spec as written (docs/development/architecture.md, hard rule 2). A caller's
table is read through the Arrow PyCapsule protocol, and pandas only when it is
already imported, so neither pyarrow nor pandas is a dependency. A source's
shape is checked by [`tidy_sources`][], the one function both lanes read data
through, and its content by [`encoded`][], once each label is in its
dimension's own type.
"""

from __future__ import annotations

import math
import sys
from collections.abc import Collection, Iterable, Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Protocol, cast, runtime_checkable

import polars as pl
import polars.selectors as cs
from mathspec import to_spec
from mathspec.errors import did_you_mean
from mathspec.program import Parameter, Program

from specsolve import _parquet as parquet
from specsolve._answer import ENTRIES
from specsolve._attached import AttachedSources, Dimension, Positions, label_product
from specsolve._clock import untimed
from specsolve._collect import collected, collected_all, in_memory
from specsolve._messages import coordinate_text, coordinates_text, missing_row_message
from specsolve._names import POSITION, VALUE, refuse_reserved
from specsolve._sinks.solver import BASIS_STATUSES
from specsolve.errors import DataError, LanguageError, SpecsolveError

if TYPE_CHECKING:
    from datetime import datetime

    import pandas as pd
    from mathspec.program import Dimension as DeclaredDimension
    from mathspec.program import Expression, Relation
    from mathspec.spec import Spec

    from specsolve._clock import Lap

# ---------------------------------------------------------------------------
# the spec
# ---------------------------------------------------------------------------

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
    flat = (
        *(('dimension', name) for name in program.dimensions),
        *(('relation', name) for name in program.relations),
        *(('parameter', name) for name in program.parameters),
        *(('variable', name) for name in program.variables),
        *(('named expression', name) for name in program.expressions),
    )
    for namespace in (flat, tuple(('constraint', name) for name in program.constraints)):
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
    named_by = (
        *((f"{kind} '{name}'", name) for kind, name in flat),
        *(
            (f"column '{role}' of relation '{relation}'", role)
            for relation, declared in program.relations.items()
            for role, _ in declared.columns
        ),
        *((f"constraint '{name}'", name) for name in program.constraints),
        *((f"sos set '{name}'", name) for name in program.sos),
        *((f"assumption '{name}'", name) for name in program.assumptions),
    )
    for which, name in named_by:
        refuse_reserved(name, which)
    for name in program.dimensions:
        if name.casefold() == VALUE:
            raise SpecsolveError(
                f"dimension '{name}' has the name of the column {VALUE!r}, which holds the numbers beside the "
                f"dimensions in a parameter's table and in every table an answer comes back as. Query engines "
                f'read column names without case, so the two columns would collide in any letter case. Rename it.'
            )
    return program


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
            if len(dims) != 1:
                return None
            obj = (obj.rename_axis(dims[0]) if obj.index.name is None else obj).rename(VALUE).reset_index()
        if isinstance(obj, pd.DataFrame):
            columns: dict[str, object] = {}
            for name in obj.columns:
                values = obj[name].to_numpy()
                if values.dtype == object:
                    kept = [None if v is None or (isinstance(v, float) and v != v) else v for v in values]
                    columns[name] = pl.Series(name, kept, strict=False)
                elif values.dtype.kind == 'M' and values.dtype.name not in {
                    'datetime64[ms]',
                    'datetime64[us]',
                    'datetime64[ns]',
                }:
                    columns[name] = values.astype('datetime64[us]')
                else:
                    columns[name] = values
            return pl.DataFrame(columns).lazy()
    if isinstance(obj, ArrowTable):
        try:
            return pl.DataFrame(obj).lazy()
        except (TypeError, ValueError, pl.exceptions.PolarsError):
            return None
    return None


# ---------------------------------------------------------------------------
# shape: each source read into its tidy table
# ---------------------------------------------------------------------------


def attachable(program: Program) -> dict[str, Parameter | DeclaredDimension | Relation]:
    """Every name data may be attached to, in one flat namespace."""
    return {**program.parameters, **program.dimensions, **program.relations}


def refuse_unknown_sources(program: Program, data: Mapping[str, object]) -> None:
    """Refuse a key of *data* that names nothing *program* declares data for."""
    known = attachable(program)
    if not (unknown := sorted(set(data) - set(known))):
        return
    lead = f'source key {unknown[0]!r} names' if len(unknown) == 1 else f'source keys {unknown} name'
    raise DataError(
        f'{lead} neither a parameter, a dimension nor a relation this spec declares. '
        f'{did_you_mean(unknown[0], known, label="Declared")} Pass only what the '
        f'spec takes — a table carrying more than that is filtered here, not attached.'
    )


@in_memory()
def tidy_sources(
    program: Program,
    data: Mapping[str, Source],
    lap: Lap = untimed,
    last: Mapping[str, pl.DataFrame] | None = None,
    kept: Collection[str] = (),
) -> dict[str, pl.DataFrame]:
    """Read the caller's ``sources`` into the tables both lanes build against, as [`tidy`][specsolve._api.tidy] returns them.

    Every read holds one table whole, so it runs on polars' in-memory engine.
    A parameter in *kept* is taken from *last* unread, with no lap. The
    parameters' lazy shaping runs before the first parameter's check, and is in
    its lap.
    """
    refuse_unknown_sources(program, data)
    for name, relation in program.relations.items():
        if name not in data:
            rows = f'one row per {list(relation.key)} it maps' if relation.values else 'one row per tuple it relates'
            raise DataError(
                f"no data provided for relation '{name}'. Pass it under key '{name}' as a table with "
                f'columns {list(relation.roles)} — {rows}, and no row for one it does not.'
            )
    for dim in program.dimensions:
        if dim in data:
            _refuse_a_relation_on_the_labels(program, dim, data[dim])
    data = _read_paths_at_once(program, {name: source for name, source in data.items() if name not in kept})
    lap('tidy', 'read', None)
    sources: dict[str, pl.DataFrame] = {}
    labels_by_dimension: dict[str, pl.Series] = {}
    for dim, declared in program.dimensions.items():
        if dim in data:
            sources[dim] = _labels_table(data[dim], dim, declared.dtype)
            labels_by_dimension[dim] = sources[dim][dim]
            lap('tidy', 'shape', dim)
    for name, relation in program.relations.items():
        sources[name] = _read_relation(data[name], name, relation, labels_by_dimension)
        lap('tidy', 'shape', name)
    for dim in program.dimensions:
        if dim not in sources and (authors := sorted(f'sources[{name!r}]' for name in _relations_over(program, dim))):
            raise DataError(
                f"dimension '{dim}' has its maps ({', '.join(authors)}) but no labels of its own, so nothing says "
                f'which of its labels exist. A relation is a table over the dimension, not the dimension '
                f"itself — it may omit labels, and its row order is arbitrary. Pass the labels of '{dim}' "
                f"under key '{dim}': every relation column over it is checked against them, and a label no "
                f'row mentions is unmapped.'
            )

    shaped: dict[str, pl.LazyFrame] = {}
    for name, p in program.parameters.items():
        if name in kept:
            continue
        if name not in data:
            raise DataError(f"no data provided for parameter '{name}'")
        shaped[name] = parameter_table(name, p, data[name], sources)
    for name, p in program.parameters.items():
        if name in kept:
            sources[name] = (last or {})[name]
            continue
        sources[name] = checked_parameter(name, p, shaped[name], labels_by_dimension)
        lap('tidy', 'shape', name)

    for dim in program.dimensions:
        if dim not in sources:
            raise DataError(_no_labels_message(dim))
    lap('tidy', 'shape', None)
    return sources


def _read_paths_at_once(program: Program, data: Mapping[str, Source]) -> dict[str, Source]:
    """*data* with every parquet path read in one concurrent pass, since a file costs a fixed time however small.

    A file short of a column its entry reads stays a path, so the reader that
    names the missing column refuses it.
    """
    wanted = (
        {name: [name] for name in program.dimensions}
        | {name: list(relation.roles) for name, relation in program.relations.items()}
        | {name: [*p.dims, VALUE] for name, p in program.parameters.items()}
    )
    scans: dict[str, pl.LazyFrame] = {}
    for name, source in data.items():
        if (
            isinstance(source, (str, Path))
            and (table := as_table(source)) is not None
            and set(wanted[name]) <= set(table.collect_schema().names())
        ):
            scans[name] = table.select(wanted[name])
    return {**data, **dict(zip(scans, collected_all(scans.values()), strict=True))}


def _no_labels_message(dim: str) -> str:
    return (
        f"dimension '{dim}' has no labels: pass them under key '{dim}' — a table "
        f'carrying that column, a parquet path, or a bare sequence of them. Its labels are what '
        f'say which coordinates exist, and without them a mistyped label is indistinguishable from '
        f'a new one.'
    )


#: The polars types each declared dtype names.
_COLUMNS: Mapping[str, tuple[type[pl.DataType], ...]] = {
    'float': (pl.Float32, pl.Float64),
    'int': (pl.Int8, pl.Int16, pl.Int32, pl.Int64, pl.Int128, pl.UInt8, pl.UInt16, pl.UInt32, pl.UInt64, pl.UInt128),
    'bool': (pl.Boolean,),
    'str': (pl.String, pl.Categorical, pl.Enum),
    'datetime': (pl.Datetime,),
}

_DECLARED: dict[str, pl.DataType] = {
    'int': pl.Int64(),
    'float': pl.Float64(),
    'str': pl.String(),
    'datetime': pl.Datetime('us'),
}


def declared_dtype_of(column: pl.DataType) -> str | None:
    """The declared dtype a polars column is, whatever its width, encoding, unit or time zone."""
    return next((name for name, types in _COLUMNS.items() if column in types), None)


def _labels_table(source: Source, dim: str, dtype: str) -> pl.DataFrame:
    """One dimension as ``(dim, specsolve_position)``: its labels in the order they arrived, each beside its row.

    Strings come back as plain ``String``, since a ``Categorical`` or an
    ``Enum`` of the caller's neither joins nor compares with another encoding.
    No labels take the declared dtype, since a ``Null`` key joins nothing.
    """
    table = as_table(source, (dim,))
    given_as_table = table is not None
    if table is None:
        try:
            labels = list(cast('Iterable[Label]', source))
            table = pl.LazyFrame({dim: labels}) if labels else pl.LazyFrame(schema={dim: _DECLARED[dtype]})
        except (TypeError, pl.exceptions.PolarsError) as exc:
            raise DataError(
                f"dimension '{dim}': cannot read labels out of "
                f'{type(source).__name__} — pass a sequence of labels, a table '
                f'polars can read with a {dim!r} column, or a parquet path'
            ) from exc
    available = table.collect_schema().names()
    if dim not in available:
        raise DataError(
            f"the labels of dimension '{dim}' are a table without a '{dim}' column (has "
            f'{list(available)}). The label column is named after the dimension.'
        )
    labels = in_microseconds(
        table.select(dim).pipe(collected),
        f"the labels table of dimension '{dim}'",
        (dim,) if dtype == 'datetime' else (),
    )
    if nulls := labels[dim].null_count():
        raise DataError(
            f"the labels of dimension '{dim}' hold a null ({nulls} row(s)). A coordinate is a label, and a "
            'null names none. Drop it: polars .drop_nulls(), pandas .dropna().'
        )
    given = labels.schema[dim]
    if declared_dtype_of(given) == dtype:
        labels = labels.with_columns(pl.col(dim).cast(pl.String)) if dtype == 'str' else labels
    elif labels.height == 0:
        labels = labels.with_columns(pl.col(dim).cast(_DECLARED[dtype]))
    else:
        own = declared_dtype_of(given) if declared_dtype_of(given) in _DECLARED else None
        own = own or ('datetime' if given == pl.Date else None)
        instead = f'Declare `dtype: {own}` for labels of that type, or convert' if own else 'Convert'
        raise DataError(
            f"the labels of dimension '{dim}' are {given}, and the spec declares `dtype: {dtype}`"
            f'{" (`str` unless it says otherwise)" if dtype == "str" else ""}. {instead} the labels to '
            f'{_DECLARED[dtype]} before attaching.'
        )
    if twice := labels[dim].filter(labels[dim].is_duplicated()).unique(maintain_order=True).to_list():
        shown = ', '.join(repr(label) for label in twice[:5]) + (' …' if len(twice) > 5 else '')
        rewrite = (
            f'Pass the label column alone, each label once: table.select({dim!r}).unique(maintain_order=True)'
            if given_as_table
            else 'Pass each label once: list(dict.fromkeys(labels))'
        )
        raise DataError(
            f"the labels of dimension '{dim}' hold {len(twice)} label(s) more than once: {shown}. A dimension's "
            f"labels list each label once, and a label's row is the position `shift` counts. {rewrite} keeps the "
            f'first occurrence of each.'
        )
    return labels.with_row_index(POSITION).select(dim, pl.col(POSITION).cast(pl.Int64))


def dimension_labels(program: Program, data: Mapping[str, Source], dim: str) -> pl.Series:
    """*dim*'s labels as [`tidy_sources`][] reads them out of *data*, in label order."""
    if dim not in data:
        raise DataError(_no_labels_message(dim))
    _refuse_a_relation_on_the_labels(program, dim, data[dim])
    return _labels_table(data[dim], dim, program.dimensions[dim].dtype)[dim]


def _refuse_a_relation_on_the_labels(program: Program, dim: str, source: Source) -> None:
    """Refuse labels of *dim* that carry a column named for a relation over *dim*."""
    table = as_table(source, (dim,))
    carried = frozenset(table.collect_schema().names()) if table is not None else frozenset()
    for name in _relations_over(program, dim):
        if name in carried:
            raise DataError(
                f"the labels table of dimension '{dim}' carries a '{name}' column, and '{name}' "
                f"is a relation with a column over '{dim}'. A relation is supplied under its own key, not "
                f'beside the labels of a dimension it runs over: pass it as sources[{name!r}], a table of '
                f'the rows it holds.'
            )


def _relations_over(program: Program, dim: str) -> tuple[str, ...]:
    """The relations with a column over *dim*, in entry order."""
    return tuple(name for name, lk in program.relations.items() if any(over == dim for _, over in lk.columns))


def in_microseconds(table: pl.DataFrame, owner: str, midnight: Collection[str] = ()) -> pl.DataFrame:
    """*table* with its datetime columns in microseconds, so a join never meets two units; *owner* names it in a refusal.

    A date in a *midnight* column, a label of a datetime dimension, becomes
    the microsecond its day starts on. A table with nothing to cast is returned
    with no query run.
    """
    for column, dtype in table.schema.items():
        if isinstance(dtype, pl.Datetime) and dtype.time_unit == 'ns':
            finer = table[column].filter(table[column].to_physical() % 1000 != 0)
            if finer.len():
                raise DataError(
                    f"{owner} holds '{column}' label(s) finer than a microsecond, such as {finer.cast(pl.String)[0]}. "
                    f"Round them before attaching: polars .dt.round('1us'), pandas .dt.round('us')."
                )
    if not any(
        (isinstance(dtype, pl.Datetime) and dtype.time_unit != 'us') or (column in midnight and dtype == pl.Date)
        for column, dtype in table.schema.items()
    ):
        return table
    return table.with_columns(
        cs.datetime().dt.cast_time_unit('us'), (cs.by_name(midnight) & cs.date()).cast(pl.Datetime('us'))
    )


def _as_labels(
    owner: str, table: pl.DataFrame, columns: Collection[tuple[str, str]], labels_by_dimension: Mapping[str, pl.Series]
) -> pl.DataFrame:
    """*table* with each label column, ``(column, dimension)`` in *columns*, of a type its dimension's labels compare with.

    A column follows its dimension's labels rather than its entry, so a date
    beside labels that are dates stays a date. An empty column takes the
    labels' type. A dimension whose labels are not read yet is checked when
    they are.
    """
    listed = {c: labels_by_dimension[dim].dtype for c, dim in columns if dim in labels_by_dimension}
    table = in_microseconds(table, owner, [c for c, dtype in listed.items() if isinstance(dtype, pl.Datetime)])
    casts = []
    for column, dim in columns:
        if column not in listed:
            continue
        given, labels = table.schema[column], listed[column]
        if table.height == 0 or given == pl.Null:
            if given != labels:
                casts.append(pl.col(column).cast(labels))
            continue
        if declared_dtype_of(given) != declared_dtype_of(labels):
            raise DataError(
                f"{owner} holds '{column}' as {given}, and the labels of dimension '{dim}' are {labels}. "
                f'A label compares only with labels of its own type, so a row of another would match '
                f'none of them. Convert the column to theirs before attaching it.'
            )
        if isinstance(given, pl.Datetime) and isinstance(labels, pl.Datetime) and given.time_zone != labels.time_zone:
            raise DataError(
                f"{owner} holds '{column}' in {given.time_zone or 'no time zone'}, and the labels of dimension "
                f"'{dim}' are in {labels.time_zone or 'no time zone'}. Put it on theirs first: polars "
                f'.dt.convert_time_zone, or .dt.replace_time_zone for a column without one.'
            )
    return table.with_columns(casts) if casts else table


def _read_relation(
    source: Source, name: str, relation: Relation, labels_by_dimension: Mapping[str, pl.Series]
) -> pl.DataFrame:
    """One supplied relation as the table both lanes read: one column per declared column, under its own name."""
    roles = list(relation.roles)
    table = as_table(source, tuple(roles))
    if table is None:
        raise DataError(
            f"relation '{name}': cannot adapt {type(source).__name__} to a table — pass any "
            f'table polars can read with columns {roles} (polars, pyarrow, pandas), or a parquet '
            f'path.'
        )
    available = table.collect_schema().names()
    if any(c not in available for c in roles):
        keyed = (
            f'{list(relation.key)} is the key it is single-valued per'
            if relation.values
            else 'it is a bare relation, every column in its key'
        )
        raise DataError(
            f"relation '{name}' must carry a column per column it declares, {roles} (has "
            f'{list(available)}). {keyed}, and every column is over a dimension of its own.'
        )
    rows = _as_labels(f"relation '{name}'", table.select(*roles).pipe(collected), relation.columns, labels_by_dimension)
    nulls = rows.filter(pl.any_horizontal(pl.col(c).is_null() for c in roles))
    if nulls.height:
        columns = [c for c in roles if nulls[c].null_count()]
        where = repr(columns[0]) if len(columns) == 1 else str(columns)
        shown = coordinates_text(roles, nulls.head(5).rows())
        raise DataError(
            f"relation '{name}' carries {nulls.height} row(s) with a null in {where}: {shown}. A relation "
            f'is partial by leaving a row out, not by relating a label to nothing — drop the row and '
            f'the label is unmapped, which is what every operator reading the relation already '
            f'means by it.'
        )
    return rows


def parameter_table(
    name: str, p: Parameter, obj: Source, sources: Mapping[str, pl.DataFrame], kind: str = 'parameter'
) -> pl.LazyFrame:
    """The caller's object for one parameter as a lazy table, whatever shape it took.

    One number keeps its Python type, so an int attaches to an ``int`` entry
    and a bool stays boolean: a condition's truthiness is read off the column
    type.
    """
    dims = p.dims
    xr = sys.modules.get('xarray')
    if xr is not None and isinstance(obj, xr.DataArray):
        raise DataError(
            f"{kind} '{name}': an xarray.DataArray is not a source. specsolve reads tables — "
            f'rows under named columns — and hands arrays back rather than taking them. Pass '
            f'array.to_series().reset_index() for a tidy table, whose columns attach by name. '
            f'Result.to_dataarray() is the way back out.'
        )
    if 'pandas' in sys.modules:
        import pandas as pd

        if isinstance(obj, pd.Series) and obj.index.nlevels > 1:
            raise DataError(
                f"{kind} '{name}': a pandas Series with a MultiIndex is not a source. An index is "
                f'a pandas idea with no counterpart in the tables a build reads, and its depth is a '
                f"second claim about what '{name}' is over. Pass a tidy table carrying {[*dims, VALUE]} — "
                f'series.reset_index() is the whole change.'
            )
    if (table := as_table(obj, dims)) is not None:
        return table
    if isinstance(obj, (bool, int, float)):
        dtype = pl.Boolean if isinstance(obj, bool) else pl.Int64 if isinstance(obj, int) else pl.Float64
        spread = pl.LazyFrame({'__one__': [0]})
        for dim in dims:
            spread = spread.join(pl.LazyFrame({dim: _labels(name, dim, sources, kind)}), how='cross')
        return spread.drop('__one__').with_columns(pl.lit(obj, dtype=dtype).alias(VALUE))
    if isinstance(obj, Collection) and not isinstance(obj, (str, bytes)):
        if len(dims) != 1:
            said = (
                'a dict maps one label to one value'
                if isinstance(obj, Mapping)
                else 'a sequence runs along one dimension'
            )
            raise DataError(
                f"{kind} '{name}': {said}, and '{name}' is over {dims}. Pass a table with columns {[*dims, VALUE]} instead."
            )
        if isinstance(obj, Mapping):
            return pl.LazyFrame({dims[0]: list(obj.keys()), VALUE: list(obj.values())})
        labels, values = _labels(name, dims[0], sources, kind), list(obj)
        if len(values) != len(labels):
            raise DataError(
                f"{kind} '{name}': {len(values)} values against {len(labels)} "
                f"'{dims[0]}' labels. A sequence is positional, so it must have "
                f'one value per label, in label order.'
            )
        return pl.LazyFrame({dims[0]: labels, VALUE: values})
    raise DataError(
        f"{kind} '{name}': cannot adapt {type(obj).__name__} to a tidy "
        f'table — pass any table polars can read with columns '
        f'{[*dims, VALUE]} (polars, pyarrow, pandas), a parquet path, or the '
        f'plain-Python shapes: a dict, a sequence, or one number.'
    )


def _labels(name: str, dim: str, sources: Mapping[str, pl.DataFrame], kind: str) -> list[Label]:
    """*dim*'s labels, in label order, for a shape that has none of its own."""
    source = sources.get(dim)
    if source is None:
        raise DataError(
            f"{kind} '{name}' is written positionally over '{dim}', so it says what the "
            f'values are but not what they are labelled — and nothing else supplies the labels '
            f"of '{dim}'. Pass '{dim}': [...] in sources, or pass '{name}' as a table "
            f"carrying its own '{dim}' column."
        )
    return source[dim].to_list()


def least_value(program: Program, sources: Mapping[str, Source], name: str) -> int:
    """The least value parameter *name*'s source holds, read without any labels; ``0`` where it holds no rows."""
    if name not in sources:
        raise DataError(f"no data provided for parameter '{name}'")
    obj = sources[name]
    if isinstance(obj, (bool, int, float)):
        least = float(obj)
    elif isinstance(obj, Sequence) and not isinstance(obj, (str, bytes)):
        least = min(map(float, obj), default=None)  # pyrefly: ignore[bad-argument-type]  — a parameter's sequence holds numbers; a label sequence is a dimension's
    else:
        least = (
            parameter_table(name, program.parameters[name], obj, {}).select(pl.col(VALUE).min()).pipe(collected).item()
        )
    return 0 if least is None else int(least)


def checked_parameter(
    name: str,
    p: Parameter,
    table: pl.LazyFrame,
    labels_by_dimension: Mapping[str, pl.Series],
    kind: str = 'parameter',
) -> pl.DataFrame:
    """*table* shaped to what its entry claims, collected once: the one model-sized materialisation on the way in.

    Its value type is asked after its gaps, so a column of nothing but nulls,
    which polars types ``Null``, is told it has no values rather than the
    wrong kind.
    """
    wanted = [*p.dims, VALUE]
    available = table.collect_schema().names()
    if missing := set(wanted) - set(available):
        raise DataError(
            f"source for {kind} '{name}' is missing columns {sorted(missing)} "
            f'(need dimensions {list(p.dims)} plus {VALUE!r}; has {available}). Rename them to '
            f'the declared dimensions, or drop the index names to attach positionally.'
        )
    over = [(d, d) for d in p.dims]
    checked = _as_labels(f"{kind} '{name}'", table.select(wanted).pipe(collected), over, labels_by_dimension)
    if not p.dims and (checked.height > 1 or (checked.height == 0 and p.missing == 'refused')):
        raise DataError(
            f"{kind} '{name}' is declared with no dimensions, which means one value "
            f'broadcast everywhere — but its source has {checked.height} rows. '
            f'Declare the dimensions it is indexed by, reduce the source to a single row, or declare '
            f'`missing:` to say what no row means.'
        )
    values = checked.get_column(VALUE)
    if gaps := values.null_count() + (int(values.is_nan().sum()) if values.dtype.is_float() else 0):
        value = pl.col(VALUE)
        gap = value.is_null() | value.is_nan() if values.dtype.is_float() else value.is_null()
        shown = coordinates_text(p.dims, checked.filter(gap).select(p.dims).head(3).rows()) if p.dims else ''
        at = f': {shown}' if shown else ''
        raise DataError(
            f"{kind} '{name}' carries {gaps} row(s) with no value — null or NaN{at}. "
            f'In long form the absence of a value is the absence of the row, and such a row '
            f'says the coordinate exists and denies it in the same breath.\n'
            f'  Drop them     polars .drop_nulls({VALUE!r}).drop_nans({VALUE!r}), pandas .dropna(subset=[{VALUE!r}])\n'
            f'  Supply them   if a number was what was meant'
        )
    arrived = declared_dtype_of(values.dtype)
    if arrived != p.dtype and not (arrived == 'int' and p.dtype == 'float'):
        arrived = arrived or str(values.dtype)
        raise DataError(
            f"{kind} '{name}' is declared '{p.dtype}' and its values arrived as '{arrived}'. "
            f'A declared dtype is a claim about the values, and it is checked here — the file '
            f'says what the column is, or the column is not attached.\n'
            f'  Cast the column to {p.dtype}, if the declared dtype is what you meant\n'
            f'  Or declare what the data has: {{dtype: {arrived}}}'
        )
    return checked


# ---------------------------------------------------------------------------
# content: the tidy tables encoded against their dimensions
# ---------------------------------------------------------------------------


def encoded(
    program: Program,
    tidy: Mapping[str, pl.DataFrame],
    lap: Lap = untimed,
    last: AttachedSources | None = None,
    kept: Collection[str] = (),
) -> AttachedSources:
    """The tidy tables of *program* in its dimensions' own types, refused where they do not fit what it declares.

    A parameter in *kept* is taken from *last* as it left it, filled, and is
    neither encoded nor checked again; its dimensions must hold the labels
    they had in *last*.
    """
    dimensions = {d: Dimension.of(d, tidy[d][d]) for d in program.dimensions}
    relations: dict[str, pl.LazyFrame] = {}
    for name, relation in program.relations.items():
        rows = _in_dimension_types(tidy[name], relation.columns, dimensions)
        lap('attach', 'encode', name)
        _refuse_a_relation_that_does_not_fit(name, relation, tidy[name], rows, dimensions)
        lap('attach', 'content', name)
        relations[name] = rows.lazy()
    parameters: dict[str, pl.LazyFrame] = {}
    rows_of: dict[str, int] = {}
    given: dict[str, pl.LazyFrame] = {}
    for name, p in program.parameters.items():
        if last is not None and name in kept:
            parameters[name], rows_of[name] = last.parameters[name], last.parameter_rows[name]
            if name in last.given:
                given[name] = last.given[name]
            continue
        table = _in_dimension_types(tidy[name], [(d, d) for d in p.dims], dimensions)
        table = table.with_columns(pl.col(VALUE).cast(pl.Float64)) if p.dtype == 'float' else table
        lap('attach', 'encode', name)
        _refuse_unknown_or_repeated_coordinates(name, 'parameter', p.dims, tidy[name], table, dimensions)
        if p.missing == 'refused':
            _refuse_a_missing_row('parameter', name, table, {d: dimensions[d] for d in p.dims})
        lap('attach', 'content', name)
        parameters[name], rows_of[name] = table.lazy(), table.height
    return AttachedSources(
        parameters=parameters,
        dimensions=dimensions,
        relations=relations,
        parameter_rows=rows_of,
        program=program,
        given=given,
    )


def read_start(
    start: Mapping[str, Mapping[str, Source]],
    program: Program,
    tidy: Mapping[str, pl.DataFrame],
    dimensions: Mapping[str, Dimension],
) -> dict[str, dict[str, pl.LazyFrame]]:
    """A ``start=``'s tables, each read and checked as a parameter's source is, over its entry's dimensions.

    The tables come back in the caller's types, not the dimensions'.
    """
    read: dict[str, dict[str, pl.LazyFrame]] = {}
    for reader, tables in start.items():
        per = ENTRIES[reader]
        declared = program.constraints if per == 'constraint' else program.variables
        kind = f'start= under {reader!r} for {per}'
        read[reader] = {}
        for name, obj in tables.items():
            values = Parameter(dims=declared[name].dims, dtype='float' if reader == 'primal' else 'str')
            shaped = parameter_table(name, values, obj, tidy, kind)
            table = checked_parameter(name, values, shaped, {d: tidy[d][d] for d in values.dims if d in tidy}, kind)
            encoded = _in_dimension_types(table, [(d, d) for d in values.dims], dimensions)
            _refuse_unknown_or_repeated_coordinates(name, kind, values.dims, table, encoded, dimensions)
            if reader != 'primal':
                refuse_unknown_statuses(kind, name, table)
            read[reader][name] = table.lazy()
    return read


def refuse_unknown_statuses(kind: str, name: str, table: pl.DataFrame | pl.LazyFrame) -> None:
    """Refuse a basis status outside [`BASIS_STATUSES`][]."""
    statuses = table.lazy().select(pl.col(VALUE).cast(pl.String).unique()).pipe(collected)[VALUE]
    if unknown := sorted(set(statuses.drop_nulls()) - set(BASIS_STATUSES.categories)):
        raise SpecsolveError(
            f"{kind} '{name}' gives the basis status {', '.join(map(repr, unknown))}, and a status is one of "
            f'{", ".join(map(repr, BASIS_STATUSES.categories))}.'
        )


def _in_dimension_types(
    table: pl.DataFrame, columns: Sequence[tuple[str, str]], dimensions: Mapping[str, Dimension]
) -> pl.DataFrame:
    """*table* with each of *columns*, ``(column, dimension)``, cast to its dimension's type; null where a label is none of its."""
    casts = [cast for column, dim in columns if (cast := dimensions[dim].encoded(column)) is not None]
    return table.with_columns(casts) if casts else table


def _refuse_a_relation_that_does_not_fit(
    name: str, relation: Relation, tidy: pl.DataFrame, rows: pl.DataFrame, dimensions: Mapping[str, Dimension]
) -> None:
    """Refuse a relation holding a key twice, a label its column's dimension lacks, or no row where it refuses that.

    *tidy* holds the rows as they arrived, as a refusal shows them, and *rows*
    the same rows encoded. Offenders are python natives, never numpy scalars,
    because the message reprs them.
    """
    key = list(relation.key)
    if tidy.select(key).is_duplicated().any():
        twice = tidy.group_by(key).len().filter(pl.col('len') > 1).sort(key)
        shown = coordinates_text(key, twice.select(key).head(5).rows())
        if relation.values:
            raise DataError(
                f"relation '{name}' maps {twice.height} key(s) more than once: {shown}. "
                f'{key} is the declared key, so each key it maps takes exactly one row.'
            )
        raise DataError(
            f"relation '{name}' relates {twice.height} tuple(s) more than once: {shown}. "
            f'A relation holds each row at most once, so drop the repeats.'
        )
    for role, dim in relation.columns:
        strays = tidy.filter(~rows.select(dimensions[dim].holds(pl.col(role))).to_series())
        if not strays.height:
            continue
        unknown = list(dict.fromkeys(strays[role].to_list()))
        shown = ', '.join(repr(v) for v in unknown[:5]) + (' …' if len(unknown) > 5 else '')
        spelled = [str(x) for x in dimensions[dim].labels.to_list()]
        raise DataError(
            f"relation '{name}' has value(s) in '{role}' that are not '{dim}' labels: {shown}. '{dim}' takes "
            f'its labels from the data here, and they are {spelled[:8]}{" …" if len(spelled) > 8 else ""}. A '
            f'relation relates the labels that exist — a value matching none of them would place its terms '
            f'nowhere, so it is a typo on one side or a label missing from the other.'
        )
    if relation.missing == 'refused':
        wanted = relation.key or relation.roles
        columns = {column: dimensions[relation.dim(column)] for column in wanted}
        _refuse_a_missing_row('relation', name, rows.select(*wanted).unique(), columns)


def _refuse_unknown_or_repeated_coordinates(
    name: str,
    kind: str,
    dims: tuple[str, ...],
    tidy: pl.DataFrame,
    table: pl.DataFrame,
    dimensions: Mapping[str, Dimension],
) -> None:
    """Refuse a table of values that is no function of its dimensions: a label they lack, or a coordinate twice.

    *tidy* holds the rows as they arrived, as a refusal shows them, and *table*
    the same rows encoded.
    """
    if not dims or not table.height:
        return
    for d in dims:
        dimension = dimensions[d]
        known = table.select(dimension.holds(pl.col(d))).to_series()
        if known.all():
            continue
        unknown = tidy.filter(~known)[d].unique().to_list()
        more = f' (and {len(unknown) - 5} more)' if len(unknown) > 5 else ''
        raise DataError(
            f"{kind} '{name}' has label(s) in dimension '{d}' that are not labels "
            f'of it: {", ".join(repr(s) for s in unknown[:5])}{more}.\n'
            f'  {d} has: {sorted(str(k) for k in dimension.labels.to_list())[:10]}\n'
            f'A missing row means no value there, but a label the dimension does not have is a '
            f'typo: its row joins nothing, so the coordinate it was meant for silently reads '
            f'as absent. Fix the label, or add it to the labels of {d}.'
        )
    positions = _coordinate_positions(dims, table, dimensions)
    repeated = table.select(dims).is_duplicated().any() if positions is None else positions.n_unique() < table.height
    if not repeated:
        return
    duplicated = tidy.group_by(dims).agg(pl.len().alias('#rows')).filter(pl.col('#rows') > 1).head(3)
    shown = '; '.join(
        f'{coordinate_text({d: row[d] for d in dims})} ({row["#rows"]} rows)'
        for row in duplicated.iter_rows(named=True)
    )
    raise DataError(
        f"{kind} '{name}' has more than one row for a coordinate: {shown}. "
        f'It holds one value per coordinate, so which value applies is undefined — '
        f'aggregate the source to one row per {list(dims)} before attaching it.'
    )


def _coordinate_positions(
    dims: tuple[str, ...], table: pl.DataFrame, dimensions: Mapping[str, Dimension]
) -> pl.Series | None:
    """Each row's coordinate position, row-major, so counting distinct ones replaces hashing every key column.

    ``None`` asks the caller to hash instead: for one key column, which hashes
    once either way, for a table under 50,000 rows, and where a position cannot
    be formed — a column of another type than its dimension's, a product past
    63 bits.
    """
    if len(dims) < 2 or table.height < 50_000:
        return None
    if any(table.schema[d] != dimensions[d].dtype for d in dims):
        return None
    positions = Positions(dims, tuple(dimensions[d].size for d in dims))
    if positions.size >= 2**63:
        return None
    return table.select(positions.of(lambda d: dimensions[d].position(pl.col(d)))).to_series()


def _refuse_a_missing_row(kind: str, name: str, rows: pl.DataFrame, columns: Mapping[str, Dimension]) -> None:
    """Refuse *rows* that hold no row at some combination of *columns*' labels, naming the first.

    No coordinate has two rows by now, so only a table short of the product
    pays for the anti-join that names a gap.
    """
    if not columns:
        return
    missing = math.prod(dimension.size for dimension in columns.values()) - rows.height
    if missing <= 0:
        return
    gaps = label_product(columns).join(rows.lazy().select(*columns), on=list(columns), how='anti')
    first = gaps.head(1).pipe(collected).row(0, named=True)
    raise DataError(missing_row_message(kind, name, coordinate_text(first), missing))
