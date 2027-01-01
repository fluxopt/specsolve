# The data contract

What `sources` may hold, and what attaching refuses and accepts. `sources`
maps each name a [spec](glossary.md) declares to its numbers.
[Preparing the data](../howto/data.md) gets an instance into these shapes.

## What a parameter accepts

For a parameter declared `dims: [d1, d2]`, the value under its key is one of:

- a **parquet path**;
- a **polars `LazyFrame`**, collected when the data attaches;
- **a table exposing the Arrow PyCapsule protocol** (polars, pandas, pyarrow,
  duckdb) with columns `d1, d2, value`;
- an **`int` or `float`**, one value for every
  [coordinate](glossary.md#the-data) the parameter covers;
- a **`dict`** of label to value, over one dimension;
- a **sequence** (list, tuple, range, iterator, `np.ndarray`, `pd.Index`, a
  polars `Series`) over one dimension, positional against its dimension's
  labels.

**A number, a dict and a sequence are dense**, so declare a constant as
`dims: []`. A sequence carries no labels, so its dimension's labels come from
[another source](#where-coordinates-come-from).

**A `pd.Series` attaches by its index.** An unnamed index attaches to the
declared dimension, and a named one by its name. A name outside the declared
dimensions raises.

**A `pd.Series` with a `MultiIndex` attaches by the names of its levels**, one
per dimension, in any order. Levels with other names are refused.

**An `xr.DataArray` is refused.** Pass `array.to_series()`.

**A sequence and a pandas column are read by one rule.** A missing value is a
null, whether it is written `None`, `NaN`, `NaT` or `pd.NA`. A nullable
pandas column, such as `Int64`, keeps its type, and a `Categorical` is read as
its values. Values of two types in one column are refused rather than
converted, `[1, 2.5]` included: `.astype(float)` or `.astype(str)` says which
was meant.

## Where coordinates come from

**Each dimension's labels are a key in `sources` named after the dimension**:
a table with a column of that name, a parquet path, or a bare sequence of
labels. Other columns of the table are ignored. A `pd.Series` and a `dict` are
refused: each holds labels in two places. Pass `series.to_numpy()` or
`series.index`, and `list(mapping)` for a dict's keys.

**A dimension's labels, and every column over the dimension, are of its declared
`dtype`, `str` unless it declares one.** Another type is refused, and the message
names the fix. [The type of a label](#the-type-of-a-label) lists the types.

**A dimension's labels list each label once, in order.** On a dimension the
spec declares `ordered: true`,
[`shift`](https://mathspec.readthedocs.io/en/latest/reference/language/operators/#shift),
`sum_back`, `position`, a curve and an SOS read that order. A label on two rows is refused:
`table.select('generator').unique(maintain_order=True)` keeps the first row of
each label of a table, and `list(dict.fromkeys(labels))` the first of a bare
sequence.

**A dimension nothing supplies raises.** Attach never reads labels out of the
parameters, so a misspelled label, such as `gsa` for `gas`, is refused by name.

**A dimension with members goes under its own name, and a mapping under
`subject.mapping`**
([the data contract](https://mathspec.readthedocs.io/en/latest/reference/language/mappings/#the-data-contract)).
A dimension with members is a table of its tuples, one column per member. A
mapping is a table keyed by its subject, the subject's column or one column per
member, with one more column named after the mapping, such as `generator.bus`
with the columns `generator` and `bus`. A value matching no label is refused, a
tuple is listed once, and a mapping holds one row per label of its subject. An
alias takes the labels of the dimension it aliases and no source.

**A label of a dimension with members is a struct of its members**, one field
per member, in the order the members sort in. A parameter over the dimension
holds that struct in the dimension's column, or one column per member in its
place. Either is matched by name, and each member read as a column over it is.
A pandas Series with a `MultiIndex` has one level per member. A `dict` is keyed by a tuple of the
members in that order, and a pandas index or column holds the same tuples. A
sequence runs along the tuples in the order the dimension lists them.

**A tuple lists the members in alphabetical order, not in the order `over:`
writes them.** With `trade: {over: [to_bus, from_bus]}`, the key `('A', 'B')`
is from A to B. Where two members have the same type, attaching cannot see that
a tuple is the wrong way round, so use one column per member.

```python
units = pl.DataFrame({'period': [1, 1, 2], 'plant': ['a', 'b', 'a']})
cap = units.with_columns(value=pl.Series([1.0, 2.0, 4.0]))
packed_cap = cap.select(pl.struct('period', 'plant').alias('unit'), 'value')
same_cap = {(1, 'a'): 1.0, (1, 'b'): 2.0, (2, 'a'): 4.0}
also_cap = pd.Series(same_cap.values(), index=list(same_cap))
```

A result holds the same struct, and its pandas table one tuple per label.

## The type of a label

**A `str` label is a `String` wherever you read it.** A dimension's labels
arrive in any width or encoding of its `dtype`. Two types are converted, and
every other label keeps the type it arrived in.

| `dtype` | Labels it takes | Returned as |
|---|---|---|
| `int` | an integer of any width | the integer it arrived as |
| `float` | a float of any width | the float it arrived as |
| `str` | `String`, `Categorical` or `Enum` | `String` |
| `datetime` | a datetime in any unit or time zone, or a date | a `Datetime` in microseconds, in its time zone |

[`tidy`](api.md#specsolve.tidy) returns the labels in that type. So does
every table of a [result](glossary.md), from a solve or from an archive.

- **No `Categorical` and no `Enum` comes back as a label.** Either is read as
  its strings, in the order of its rows, not of its categories. A result
  names a `str` label as a `String`, which joins a `String` column of your
  own.
- **A date is read as the microsecond its day starts on.**
- **A datetime keeps the time zone it arrives in.** A label finer than a
  microsecond is refused.
- **Labels with no rows take the declared type.**

**A column over the dimension stays in the type it arrived in.** A
`Categorical` column of a parameter is the same column in what `tidy`
returns. A datetime column is the exception: it is read in microseconds, and
must be in the time zone of its dimension's labels.

## What attaching refuses and accepts

**A coordinate has a value, or it has no row.** A null, NaN or infinite value
is refused. A value that would be infinite is a row left out, and
`missing: absent` reads it as no limit: a bound side stays open and a
constraint row is dropped.

**A number the model computes is finite:**

| The model reads | The build |
|---|---|
| `x / d` or `h / d`, `d` zero | refuses it: there is no quotient |

A reported quotient by zero is absent
([absence](https://mathspec.readthedocs.io/en/latest/reference/language/absence/)).

### Refused

| What arrives | What the message says |
|---|---|
| a declared parameter with no data | names the parameter |
| a source nothing can be read as a table from | names the shapes that are read |
| a `dims: []` parameter whose source has more than one row | |
| a dict or a sequence for a parameter over more than one dimension | |
| a sequence whose length is not the dimension's | |
| a sequence for a dimension nothing else supplies labels for | names the three ways to supply them |
| a column or a sequence holding values of more than one type | names the types, and the conversion |
| values that are neither numbers, strings nor datetimes, such as a pandas `Period` | names the type, and `.dt.to_timestamp()` |
| a numpy array of more than one dimension | |
| a `pd.Series` or a `dict` as a dimension's labels | names what to pass instead |
| a dimension's labels holding a null, `NaN` or `pd.NA` included | names how to drop it |
| a key naming neither a parameter, a dimension nor a mapping | names the near miss |
| a key naming an alias | names the dimension whose labels it takes |
| a declared mapping with no source | names the `subject.mapping` key |
| a mapping or a dimension with members whose table is short of a column | names the columns it needs |
| a mapping or a dimension with members whose table holds a null | names the rows |
| a labels table carrying a column named after a mapping of that dimension | names the key it belongs under |
| a datetime label finer than a microsecond | names a label, and the rounding |
| a table missing a declared dimension column, or `value` | names the columns needed |
| a dimension's labels, or a column over it, of another type than its `dtype` | names both types, and the `dtype` to declare or the column to convert |
| a label the dimension does not have | names the parameter and the strays |
| a pandas Series with a `MultiIndex` whose levels are not named after the dimensions, or the members of one that has some | names its levels, and the names needed |
| a column over a dimension with members that is not a struct of exactly its members | names the members, and the `pl.struct` that packs them |
| a `dict` key, or a label beside tuples in a pandas index or column, over a dimension with members that is not a tuple of one label per member | names the members, in the order the tuple takes them |
| two rows for one coordinate | |
| a mapping with two rows for one label of its subject | names the labels |
| a dimension with members holding one tuple twice | names the tuples |
| a mapping row for a tuple its dimension does not list | names the tuples |
| a dimension nothing can supply labels for | names both ways to fix it |
| a column that is not the declared `dtype` | names both, and the entry the data would satisfy |
| a parameter, a mapping or a dimension with members with no row at a coordinate, under the default `missing: refused` | names the first such coordinate and how many more have no row ([a missing row](https://mathspec.readthedocs.io/en/latest/reference/language/absence/#missing-on-a-parameter)) |
| a parameter with no row at a coordinate whose label reads `refused` under `missing: {by: ...}` | names the first such coordinate, its label, and how many more share it |
| a `missing: 0` divisor parameter with no row where the spec divides by it | names the parameter and how many rows ([absence](https://mathspec.readthedocs.io/en/latest/reference/language/absence/)) |
| a constant term with no value where its comparison's row is built, from parameters none of which declares a `missing:` value | names the constraint and the parameters |

### Accepted

| What arrives | What happens |
|---|---|
| an undeclared column in a table | ignored |
| a table with no rows whose column over a dimension is of another type | read in the declared type |
| a datetime label in nanoseconds or milliseconds | stored in microseconds |
| a pandas `datetime64[s]` column, which `pd.to_datetime` gives a date | stored in microseconds |
| a row, or none, at a coordinate where the `where:` of its parameter is false | the row is dropped and none is asked for, and `missing:` applies only where the `where:` is true ([`where`](https://mathspec.readthedocs.io/en/latest/reference/language/parameters-variables-constraints/#where)) |
| a coordinate with no row, of a parameter declared `missing: absent`, a value, or `missing: {by: ...}` | read as its `missing:` says ([absence](https://mathspec.readthedocs.io/en/latest/reference/language/absence/)); `diagnostics().sparse_parameters` names the short parameters ([`Diagnostics`](api.md#specsolve.types.Diagnostics)) |
| a value that is readable and wrong | bound as given |

## The tables a solve reads

**[`sps.tidy(spec, sources)`](api.md#specsolve.tidy) returns the tables a solve
attaches**, after every check above:

| Declared | Columns |
|---|---|
| a dimension | `<dim>`: each label once, in position order, so a label's row is its position |
| a parameter | its dimensions, then `value`; a column over a dimension with members holds a struct of the members |
| a dimension with members | one column per member, each tuple once |
| a mapping, as `subject.mapping` | the subject's columns, then one named after the mapping |

An [archive](../howto/archiving.md) holds these tables under `sources/`, and
each goes back into `sources` as it is.

### Column types in an archive

**An archive writes each column as a type that parquet readers agree on**, in
`sources/` and in `answer/`:

| A column that arrives as | is written as |
|---|---|
| `UInt8`, `UInt16` or `UInt32` | `Int64` (a `UInt64` stays, as `Int64` cannot hold it) |
| a timestamp in a time zone other than UTC | the same instant in UTC |

A table read back from an archive attaches as the original did. The sweep that
`solve_over(archive=)` returns has its labels in the time zones of your data, as
it has without an archive. Read from the archive, the same sweep has them in UTC.

### Columns an answer is read by

**specsolve reads each file under `answer/` by the columns it needs, and
ignores any other.** The spec names a table's dimensions, so a column you add
is never taken for one, whatever its name:

| File | Needed columns |
|---|---|
| a table, such as `answer/primal/p.parquet` | its dimensions and `value`, and in a sweep the sweep's key |
| `answer/record.parquet` and `answer/metrics.parquet` | every column specsolve writes |

**A file without a needed column is refused by name:**

```text
LayoutError: 'case/answer/primal/p.parquet' is short of ['value'], which specsolve needs to read this archive. Put the missing column back, or solve the model again and archive it.
```

specsolve checks that the columns are there, not that their values are
unchanged.

**Do not add a column to a file under `sources/`.** There a column can have a
meaning. A file of labels with a column named after a mapping is refused, for
example.

## Growing or replacing the data

**[`update`](api.md#specsolve.types.Model.update) and
[`solve_over`](sweeps.md) attach through the rules above.**

**Do not write into data while a model or its answers are in use.** A model
keeps tables without a copy, so writing into the numpy array under a polars
table changes what [`evaluate`](api.md#specsolve.types.Result.evaluate) reads
and what a save records. A parquet path is read once. Change data through
`update`, or pass a copy.
