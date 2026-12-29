# Glossary

The one definition of each word specsolve adds to
[the language](#the-language), in its code, its messages and these pages.
[The words this project does not use](#words-this-project-does-not-use) end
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

The words of a spec are mathspec's, and
[its glossary](https://mathspec.readthedocs.io/en/latest/reference/glossary/) defines them:
entry, dimension table, label, coordinate, mapping, condition, absence,
operator and compile among them.
[Its language reference](https://mathspec.readthedocs.io/en/latest/reference/language/) defines
each key of the file, such as `parameters:`. specsolve uses two more:

**Mask**
: The condition of a `where:`, as it narrows an entry. A condition under
  `when:` or `holds:` narrows no entry, so it is not a mask. In Python a mask
  is a `program.Mask`.

**Admitted**
: Kept by a condition. A `where:` admits the coordinates where it is true,
  and an entry with no `where:` admits every coordinate of its dimensions. A
  constraint builds a row at each coordinate it admits, except where an
  absent term takes the row, and
  [`Diagnostics.omissions`](api.md#specsolve.types.Diagnostics) counts those.

## The functions

**check** · **build** · **solve** · **write**
: `check` validates a spec with no data, and `build` returns a
  [Model](#the-chain). `solve` and `write` build and then solve or write a file
  ([the API](api.md#run-a-spec)). Each compiles the spec first, so a spec the
  language refuses is refused before any data is read.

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
  writer (`.lp`, `.mps`).

**Capability**
: One kind of model a sink takes, such as integer variables or a quadratic
  constraint. A model that needs a capability its sink lacks is refused before
  the solve ([what each sink takes](api.md#what-each-sink-takes)).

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

Each word on the left has a word above or in mathspec's glossary that means the
same, or is vague.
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
