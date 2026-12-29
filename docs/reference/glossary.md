# Glossary

The one definition of each word specsolve uses, in its code, its messages and
these pages. The language itself is
[mathspec's](https://mathspec.readthedocs.io/en/latest/reference/language/);
the words for it are defined here, and
[the words this project does not use](#words-this-project-does-not-use) end
the page.

> A **spec** is what you write: the math, with no data. A **model** is a spec
> with your data attached, a `Model` in Python. A **result** is one answer read
> back.

```
spec ──▶ build ──▶ Model ──▶ solve ──▶ Result
 │       (+data)                     (one answer)
 └─────▶ check ──▶ Program
                   (the compiled spec, for reading)
```

## The chain

**Spec**
: The math before any data: a YAML file, a mapping, or a `Spec`. What it may
  contain is
  [the language](https://mathspec.readthedocs.io/en/latest/reference/language/).

**Program**
: What [`check`](api.md#specsolve.check) returns: what the spec compiles to,
  and what a build reads. No function takes one back, so keep the `Spec`.

**Model**
: A spec with data attached: what [`build`](api.md) returns.

**Result**
: One answer read back from a solve:
  [`Result`](api.md#specsolve.types.Result). It owns its tables, so it outlives
  its model.

**Solution**
: The values a solve found: each variable's primal and each row's dual. A
  `Result` holds one solution; a `Sweep` holds one per slice.

**Answer**
: What came back: a `Result` for one solve, a [`Sweep`](#sweeps) for a sweep.

**Archive**
: A spec, its data and its answer, written as one zip or directory by
  `archive=` ([archiving](../howto/archiving.md)). `read_archive` returns the
  answer, which carries the spec and the data.

## The language

**Entry**
: One named item of a spec, under one of its sections: a dimension, a
  parameter, a variable, a constraint, a named expression.

**Dimension**
: A set of labels that entries are indexed over, such as `generator`.

**Label**
: One member of a dimension, such as `wind` in `generator`. A dimension's
  labels arrive in `sources` under its name, in order, each once
  ([where coordinates come from](data.md#where-coordinates-come-from)). A
  `str` label is a `String` in `tidy` and in every result
  ([the type of a label](data.md#the-type-of-a-label)).

**Coordinate**
: One label from each of an entry's dimensions, written as a tuple, such as
  `(wind, 2030-01-01 00:00)` for an entry over `generator` and `snapshot`. A
  variable has one column, and a constraint one row, at each coordinate the
  entry is built at. An entry over no dimensions has exactly one coordinate,
  the empty one. xarray calls a dimension's labels its *coordinates*; here a
  coordinate is one point, never a dimension's labels.

**Parameter**
: An entry the data fills: one number per coordinate of its dimensions.

**Variable**
: An entry the solver decides: one column of the model per coordinate.

**Constraint**
: An entry the solution must hold: one row of the model per coordinate.

**Mapping**
: A named map from the labels of one dimension, its subject, to the labels of
  another, such as the bus each generator sits on, read `generator[bus]`. Its
  rows arrive with the data under `generator.bus`.

**Dimension table**
: The columns a dimension carries beside its own: its members, the dimension
  its alias names, and its mappings. A condition, `at` or `sum(by=)` reads one.

**Condition**
: A true-or-false expression, such as `p_max > 0`.

**`where:`**
: Narrows an entry to the coordinates where its condition is true, and
  leaves the entry absent elsewhere
  ([absence](https://mathspec.readthedocs.io/en/latest/reference/language/absence/)).

**Mask**
: The condition of a `where:`, as it narrows an entry. A condition under
  `when:` or `holds:` narrows no entry, so it is not a mask. In Python a mask
  is a `program.Mask`.

**Absent**
: Holding no value at a coordinate. An absent value is not zero: a `where:`
  leaves an entry absent, and so does a missing row under `missing: absent`.

**Admitted**
: Kept by a condition. A `where:` admits the coordinates where it is true,
  and an entry with no `where:` admits every coordinate of its dimensions. A
  constraint builds a row at each coordinate it admits, except where an
  absent term takes the row, and
  [`Diagnostics.omissions`](api.md#specsolve.types.Diagnostics) counts those.

**Operator**
: A construct built into the language, such as `sum`, `at` or `shift`. A file
  cannot add one ([operators](https://mathspec.readthedocs.io/en/latest/reference/language/operators/)).

**Compile**
: To turn a spec into its program. Every function compiles the spec first, so
  a spec the language refuses is refused before any data is read.

## The functions

**check** · **build** · **solve** · **write**
: `check` validates a spec with no data, and `build` returns a
  [Model](#the-chain). `solve` and `write` build and then solve or write a file
  ([the API](api.md#run-a-spec)).

**evaluate**
: Values an expression with no solver: of a spec with no variables, or of a
  `Result` at its solution.

**update**
: `model.update(sources)` puts new numbers on a built model in place. A change
  to a [structural parameter](#how-it-runs) builds again.

**`read_…`** · **`scan_…`**
: `read_…` reads a saved answer whole. `scan_…` reads each table when asked,
  so the files must outlive the value
  ([reading one too big to hold](../howto/archiving.md#read-one-too-big-to-hold)).

## The data

**Sources**
: The data you attach: a `dict` from each declared name to a table, and from
  each dimension to its labels ([the data contract](data.md)).

**Table**
: A polars `DataFrame` with one column per dimension and a `value` column, one
  row per coordinate.

**Dense**
: Having a row, or a value, at every coordinate of its dimensions, as a
  parameter's table can. A table that is not dense leaves the coordinates it
  has no row for to `missing:`.

**Sparse**
: Not dense: short of a row at one coordinate or more. A build reports the
  parameters attached sparse in
  [`Diagnostics.sparse_parameters`](api.md#specsolve.types.Diagnostics).

**Flag**
: A parameter of `0` and `1` that a `where:` reads, such as `committable`, so
  that the data switches entries on or off.

## How it runs

**Engine**
: Software that attaches data to a spec, builds the model and hands it to a
  solver. specsolve is one.

**attach**
: Fitting sources onto a spec to make a [Model](#the-chain), in `build` and
  `update`.

**Settled**
: An atom of a `where:` that the data makes true at every coordinate, or at
  none, such as a flag that is `1` everywhere. A build drops a settled atom, or
  the entry it empties, without reading it per row.

**Structural parameter**
: A parameter that decides which rows and columns a model has, as one that a
  `where:` or a `cases:` condition reads does. Changing one builds the
  model again; any other parameter only gives numbers, which `update` puts in
  place.

**Sink**
: Where a built model goes: a solver (`highs`, `gurobi`, `xpress`) or a file
  writer (`.lp`, `.mps`, `.pips`).

**Capability**
: One kind of model a sink takes, such as integer variables or a quadratic
  constraint. A model that needs a capability its sink lacks is refused before
  the solve ([what each sink takes](api.md#what-each-sink-takes)).

**Block** · **border**
: `write(..., blocks=(dimension, count))` cuts a dimension's labels into
  blocks of consecutive labels. A row or a column is in the block of its
  label. The border holds what no one block holds: a row that ties the
  dimension together or reads across a block's edge, and a column of a
  variable the dimension does not index
  ([writing a model's blocks](../howto/decomposition-blocks.md)). A `.pips` file
  puts a row in the border only where the row itself reads two blocks, or no
  block at all ([PIPS-IPM++](../howto/pips.md)).

**start**
: What a solve begins from: `'previous'`, the default, or `None`. It never
  changes the optimum ([starting from an earlier answer](../howto/warm-start.md)).

## Sweeps

**Sweep**
: What [`solve_over`](sweeps.md) returns when it solves one spec once per
  slice. It has `Result`'s readers.

**Axis** · **slice** · **key**
: An axis, such as `EachWindow`, says how the sources split. A slice is one
  set of sources, solved as one model, and its key names it in every table.

**Window** · **horizon** · **lookahead**
: `EachWindow` cuts the windowed dimension into windows. A window's horizon is
  the labels it keeps in the answer, its first `horizon=`. Its lookahead is
  the `lookahead=` labels it solves beyond them and drops, which the next
  window solves again. PyPSA's `horizon=` is `horizon + lookahead` here, and
  its `overlap=` is `lookahead`.

**horizon end**
: The last label of a window's horizon. A carry reads the window's solution
  there.

**carry**
: An axis's `carry={parameter: variable}` hands one slice's solution to the
  next as data: the value at a window's horizon end becomes the next window's
  initial condition.

## Words this project does not use

Each word on the left has a word above that means the same, or is vague.
`tests/test_words.py` refuses it in code, messages and pages, and names the
word to write. A plural is refused with its word.

| Not | Write |
| --- | --- |
| `declaration` | entry |
| `predicate` | condition |
| `masked`, `masked out`, `unbuilt` | absent |
| `unmasked` | with no condition |
| `primitive` | operator |
| `lowered`, `lowering`, `lowers` | compiled, compiling, compiles |
| `summand` | a term of a sum |
| `dim`, `dims` | dimension, dimensions; `dims:` is the key |
| `frame` | table, for a polars table; its dimensions, for what an entry is indexed over |
| `consumer` | a tool, or the code that reads it |
| `bind data` | attach data |
| `reject`, `rejected`, `error out` | refuse, refused |
| `normal form` | the canonical form |
| `streaming lane` | relational lane |
| `refill` | splice, for new numbers put into a built model |
| `sayable` | in the language |
| `surface` | the public API |
| `seam`, `tax`, `closure` | the plain thing |
| `handover`, `owned` | horizon end, the window's horizon |
| `matrix entry` | coefficient |
| `slot` | coordinate; position, for where a solver index lands |
| `hole` | gap, for a coordinate with no row or no value |
| `model tables`, `indexed table` | sink tables, index table |
| `door` | the function by name: `tidy_sources`, `as_program` |
| `held sweep`, `spilled sweep` | a sweep in memory, an archived sweep |
| `held` | loaded, for a solver kept between solves; stored, in a file or as a dtype; shaped, to declared columns and dtypes; answered, by a sweep; collected, into memory |

A dimension's labels are its labels, never its index: an index is a solver's
position of a column or a row, or a pandas index.
