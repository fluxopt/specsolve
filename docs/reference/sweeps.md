# Sweeps and rolling horizons

`solve_over` runs one [model](glossary.md#the-chain) once per slice and folds
the answers together. A slice is one set of [sources](glossary.md#how-it-runs)
under one key. This page is the reference for its axes, keywords and the `Sweep` it
returns. [A model too large for one solve](../sweep.md) and
[Solving many scenarios](../howto/scenarios.md) show them in use.

## The axes

`over=` takes an axis, which says how the sources split into slices:

| Axis | Slices |
|---|---|
| [`EachLabel`](api.md#specsolve.EachLabel) | one per label of a dimension, such as one per scenario |
| [`EachWindow`](api.md#specsolve.EachWindow) | one per window of consecutive labels of an ordered dimension |

**An axis cuts a dimension that the spec declares.** A slice is the model over
its own labels. So the spec and the sources are the ones a single solve takes,
and one spec solves the labels together or a slice at a time. A dimension with
members is refused, and the message names the members to cut instead.

**An [alias](https://mathspec.readthedocs.io/en/latest/reference/language/dimensions/#alias)
of the dimension is not cut.** Take `vintage: {alias: year}` and a capacity over
`[year, vintage]`. `EachLabel('year')` gives each year its capacity of every
vintage, and `carry={'standing': 'cap'}` hands the next year a `standing` over
`vintage`. The alias itself is refused as an axis, and the message names the
dimension to cut instead.

**`EachLabel` solves each label on its own**, in the order of the labels in the
data. Its answer has the label of the slice in every table, in a column named
after the dimension.

**What a single solve shares between labels, each slice has for itself.** Take a
capacity that is not over `scenario`. A single solve gives one capacity that
serves every scenario. `EachLabel('scenario')` gives each scenario a capacity of
its own.

**`EachWindow` solves windows of consecutive labels.** A window's first
`horizon=` labels are its horizon, which the answer keeps. The `lookahead`
labels after them are solved, then left out of the answer.

**A rule for the first row of a slice is written
`where: "position(snapshot) == 0"`**, since a position counts within the slice.

**A windowed dimension is declared `ordered: true`.** Any other is refused,
since its windows would follow the row order of the data. `EachLabel` needs an
order only where it [carries](#carrying-state-between-slices).

**A datetime axis is stored in microseconds**, as
[a label is](data.md#the-type-of-a-label). A key finer than a
microsecond is refused.

**`horizon=` as a sequence is one horizon per window**, laid end to end.
`lookahead` is one number, whatever the horizons.

```python
sps.EachWindow('snapshot', horizon=[24, 24, 168, 168, 720], lookahead=12)
sps.EachWindow('snapshot', horizon=days_in_each_month, lookahead=48)
```

**A sequence that stops short of the axis is refused:**

```text
DataError: horizon keeps 7 label(s) across 2 window(s), and 'snapshot' has 12 —
the last 5 would be solved by no window. List a horizon for them, or pass an int to
repeat one size to the end.
```

**An axis is also plain data.** `axis.to_dict()` writes it as a mapping, and
`solve_over` takes that mapping in the axis's place. An archive's `axis.json`
holds the same mapping. A mapping with a key the axis does not take, or without
one it needs, is refused, and the message names the keys the axis takes.

```python
axis = sps.EachWindow('snapshot', horizon=24, lookahead=24, carry={'soc_initial': 'soc'})
sps.solve_over('window.yaml', sources, axis.to_dict())
```

**Sources cross a slice in every shape `build` takes.** A parameter, mapping or
dimension with members over the axis is filtered, and so is a parameter over a
dimension with members of which the axis is one, on that member's field. Every other source passes through.

## Reading a sweep

**Every reader returns the answer**, with the names and shapes of
[`Result`](api.md#specsolve.types.Result): `primal`, `dual`, `evaluate`,
`activity`, `reduced_cost`, `slack`, `variable_basis`, `constraint_basis`,
`scan`, `to_pandas`, `to_dataarray` and `to_dataset`. An `EachWindow`
answer is over the real labels of the sliced dimension, each from the window
whose horizon holds it. An `EachLabel` answer is keyed by slice.

**An `EachLabel` answer is keyed by the dimension it cuts**, once, so
`sweep.to_dataarray('p')` over `EachLabel('scenario')` is
`(scenario, generator, snapshot)`. An entry that is not over `scenario` has the
column too, since each slice has its own.

**A sweep holds only the outputs you ask for**, such as
`outputs={'activity', 'reduced_cost'}`. A sweep that did not ask refuses the
reader. A slice with no duals has no reduced costs, and the reader says why. An
archive directory solved with other outputs is refused rather than resumed.

**`per_window=True` reads each window as it was solved**, lookahead rows
included, on every reader:

```python
sweep.primal('soc', per_window=True)  # (snapshot_start, snapshot, value) — every row every window solved
sweep.to_dataarray('balance', 'dual', per_window=True)  # (snapshot_start, snapshot)
```

**A sweep not cut into windows refuses `per_window=True`:**

```text
SpecsolveError: per_window=True reads an EachWindow sweep one window at a time,
and this sweep was not cut into windows: its answer already is one frame per
slice, keyed by 'scenario'. Read it without per_window.
```

**A quantity that is not over the windowed dimension has no answer.**
The reader refuses `sum(p * cost)`, and `to_dataset()` leaves it out. Read it
with `per_window=True`.

**An archive keeps a sweep on disk**, and `sps.read_archive` and
`sps.scan_archive` read it back ([archiving a sweep](#archiving-a-sweep)).
**There is no per-slice reader**: one slice is
`sweep.primal('p').partition_by(sweep.key_name, as_dict=True)`.

| Rule | |
|---|---|
| **duals are keyed, never combined** | A slice with an integer variable contributes no duals, and `sweep.records` says which. |
| **no aggregate objective** | `sweep.records` is keyed by slice, with the objective as one column. |
| **a window's horizon is its first `horizon=` labels** | The rows after them are lookahead. The answer keeps the rows of each window's horizon, and `per_window=True` reads them all. |
| **a slice that did not solve contributes no rows** | `sweep.records` still holds one row per slice, with a null objective where a slice reached none. |
| **a window keys as `<dim>_start`** | Per window, the key column `snapshot_start` holds the label each window began at, beside the window's own `snapshot`. |
| **a window's `key_name=` names the key** | In place of `<dim>_start`. A name that collides with a table column, or starts with `specsolve_`, is refused. An archive holds it with the axis, so the sweep runs again under the same key. |
| **`sweep.metrics` says what each slice took** | One [`Metrics`](api.md#specsolve.types.Metrics) per slice, keyed like `sweep.records`. |
| **on disk, the slice is two text columns** | `slice_axis` holds the key name and `slice` the key as text. |
| **a slice that fails says which slice** | The engine's error carries a note: `in slice 'bad' (3 of 3)`. |
| **memory grows with the answer, unless it is archived** | Each slice's model is released; the tables accumulate unless the sweep is [archived to a directory](#archiving-a-sweep). |

## Archiving a sweep

**`archive=` writes the model, the sources, the axis and the answer**, so the
sweep runs again from the file alone ([archiving](../howto/archiving.md)). A
directory archive takes each slice's tables as the fold goes, so memory stays
at one slice:

```python
sweep = sps.solve_over('window.yaml', sources, sps.EachWindow('snapshot', horizon=24, lookahead=24), archive='runs/')
sweep.scan('soc')  # a LazyFrame: (snapshot, value), the answer
sweep.scan('balance', 'dual', per_window=True).collect()  # the same readers, the same keywords
```

| Rule | |
|---|---|
| **`scan` reads lazily** | `sweep.scan(name, kind='primal')` returns a `LazyFrame` over the files. |
| **one file per slice and name** | `answer/<kind>/<name>/<position>.parquet`, plus `answer/record/` and `answer/metrics/`. |
| **an interrupted sweep resumes** | Run the same call at the same directory. A finished slice is read back, and a slice interrupted part way is solved again. The spec, the axis and the sources the archive holds are not written again, and a resume from other ones is refused, since the slices there were solved from them. |
| **a finished slice keeps its solver and options** | A resume with another `solver_name=` or other `solver_options=` solves only the remaining slices with them, and warns which finished ones it reads back. To solve every slice again, delete `answer/` in the directory first. |
| **a directory holds one sweep** | A different sweep is refused, and so is a directory that holds anything else. To solve from changed data or a changed spec, archive to a new directory, or delete this one first. Where only the data changed, [`reuse=`](#solving-again-from-changed-data) reads the other slices back. |
| **a zip is packed at the end** | A `.zip` archive is written whole once the sweep ends, and the sweep it returns holds its answer in memory. An interrupted one leaves no file, so it is not resumed. |
| **every reader answers off the archive** | `per_window=True` included, since every window is there. A directory a sweep left when it stopped reads back the slices it finished. |
| **the parent writes** | Under `executor=`, workers send their answers back to the parent. |

## Solving again from changed data

**`reuse=` takes an earlier archive of the sweep, and solves only the slices
whose data changed.** Every other slice is read back from it:

```python
axis = sps.EachLabel('scenario')
sps.solve_over('dispatch.yaml', sources, axis, archive='runs/before')

sweep = sps.solve_over('dispatch.yaml', changed, axis, archive='runs/after', reuse='runs/before')
sweep.metrics.filter(pl.col('solves') == 1)['scenario']  # the slices it solved
```

**The new sweep is whole.** It has every slice, and does not need the earlier
archive, which is left as it is. So the two can be compared. `archive=` is
optional, and the earlier archive is a directory or a `.zip`.

| Rule | |
|---|---|
| **a slice's data is what its model is built from** | Its cut of each source, a window's lookahead included, and what the slice before it [carried](#carrying-state-between-slices). Rows given in another order count as changed. |
| **a chain is solved again as far as its state differs** | Under a carry over years, a change in 2040 solves 2040, and 2045 only where 2040 hands on something else. |
| **a new label is solved** | A label that is gone is left out. |
| **a slice is read back however it ended** | One without a solution too, and one that a limit stopped, as a resume reads them back. |
| **a slice with several optima may reach another one** | A slice solved after one that was read back [starts](#starting-slices) from another point than in a sweep that solves them all, as in a resume. Its objective is as good. Under a carry the later slices follow the state it hands on, so their objectives can differ too. |
| **another solver or other options solve every slice** | They are compared as `records` holds them. The value of an option that is `<not recorded>` is not compared, so name one that changes the answer in `also_record=`. |
| **the versions are not compared** | `records` holds the solver, specsolve and mathspec versions that solved each slice. |
| **another spec, axis or `outputs=` is refused** | A slice of one is no slice of the other. |
| **a slice read back took no solve** | Its row of `metrics` has zero `solves` and zero seconds, and `solved_at` in `records` is when it was solved. |

## Carrying state between slices

**An axis's `carry={parameter: variable}` copies one slice's answer into the
next slice's data.** `EachWindow` takes it, and `EachLabel` over a dimension
declared `ordered: true`, since the slices then follow one another.

```python
sweep = sps.solve_over(
    'window.yaml',
    sources,
    sps.EachWindow('snapshot', horizon=24, lookahead=24, carry={'soc_initial': 'soc'}),
)
```

**You name no label.** The row handed on is the window's horizon end, the
last label of its horizon: label 23 of a window keeping 24, not label 47 of
the 48 it solved.

| Rule | |
|---|---|
| **a carry is a copy, never arithmetic** | Accumulation (`existing += built`) is a derived variable in the YAML. |
| **the carry collapses the one dimension the variable has and the parameter does not** | `soc` over `(t, storage)` into `soc_initial` over `(storage)` drops `t`. Same dimensions move the whole table. |
| **a slice carries nothing over the dimension it cuts** | No two slices hold the same labels, so a parameter over that dimension is refused. |
| **that dimension must be the one the axis cuts** | Any other is refused. |
| **a carried value is an initial condition, never a pin** | Write `soc == soc_initial + charge * 0.9 - discharge` where `position(t) == 0`, a window's first row. `soc == soc_initial` drops the first row's dynamics, so the window gets free energy at every horizon end. |
| **the first slice needs a seed** | It takes the parameter from `sources`. A sweep whose sources lack it is refused. |
| **a carry is checked before any source is read** | Two collapsed dimensions, a parameter over more dimensions than the variable, the wrong dimension and no seed all raise first. `check` cannot see a carry, because it is not part of the spec. |
| **a slice that leaves nothing to carry stops the sweep** | The error names the slice and how it terminated. Without a carry, the sweep goes on. |
| **`carry` excludes `executor`** | Slice *i+1* depends on slice *i*, so the call is refused. |

## Building one slice

**[`build_slice`](api.md#specsolve.build_slice) builds the model of one slice**,
as `solve_over` builds it. It takes what the sweep took, and the key of the
slice:

```python
axis = sps.EachWindow('snapshot', horizon=24, lookahead=24, carry={'soc_initial': 'soc'})
model = sps.build_slice('window.yaml', sources, axis, 888)
model.write('window-888.lp')
```

**A carried parameter is a source like any other.** The window above starts
from the `soc_initial` in `sources`, which is the seed of the sweep. Overwrite
it to start the window from another level:

```python
model = sps.build_slice('window.yaml', sources | {'soc_initial': 40.0}, axis, 888)
```

**`sweep=` starts the slice from what that sweep handed it.** Each carried
parameter is then what the slice before left in the sweep, so the model is the
one the sweep solved. A sweep that stopped is read back off its archive:

```python
stopped = sps.scan_archive('runs/')
model = sps.build_slice('window.yaml', sources, axis, stopped.keys[-1], sweep=stopped)
```

| Rule | |
|---|---|
| **a key is where a slice starts** | The label of an `EachLabel` slice, or the first label of an `EachWindow` window. `sweep.keys` lists them. A key that names no slice is refused, and the message names the keys. |
| **`sweep=` reads the slice before** | The first slice has none, so it takes `sources` as given. So does every slice of an axis without a carry. |
| **a slice the sweep never reached is refused** | A carried sweep stops at the first slice that leaves nothing to carry. That slice builds. The slices after it were never built. |
| **the model comes back open** | Close it, or build it in a `with` block, as with [`build`](api.md#specsolve.build). |

## Starting slices

`start=` takes what [`solve`](api.md#specsolve.types.Model.solve) takes, or an
earlier sweep. **A start is cut by the axis, as a source is.**

```python
again = sps.solve_over('dispatch.yaml', new_sources, axis, start=earlier)
cold = sps.solve_over('dispatch.yaml', sources, axis, start=None)
```

| Rule | |
|---|---|
| **an earlier sweep starts each slice from the slice of its key** | Under an executor too. |
| **`'previous'`, the default, starts each slice from the one before** | The first slice, a slice that loads the solver again, and every slice under an `executor` begin from nothing. |
| **a start is checked before a slice is built** | A slice its start leaves no row warns and starts from nothing. |

## Running slices in parallel

**`executor` is any
[`concurrent.futures.Executor`](https://docs.python.org/3/library/concurrent.futures.html#executor-objects)**:
a `submit` that returns a `Future`.

| | Use it when | Notes |
|---|---|---|
| `None` *(default)* | always, until measurement says otherwise | Sequential. |
| `ThreadPoolExecutor` | rarely | Slices contend with polars' own thread pool, and peak memory adds up. |
| `ProcessPoolExecutor` | local parallelism | **Must not use `fork`.** Sources cross as parquet. |
| anything remote | a cluster you already run | dask's `Client`, ray, loky. A path crosses as the path, so the workers must read it; a table crosses as parquet. |

**A forked worker hangs** rather than raising.
[Running a sweep in parallel](../howto/parallel.md) is the recipe.

**Parallel is N × peak.** A four-way pool wants four times the memory of one
slice.

**Pass paths or tables, whichever you have.** A source no slice rewrote is
encoded once. `df.lazy()` pickles larger than the table.

## How a sweep runs

| | |
|---|---|
| **one model, updated per slice** | A serial sweep builds once and [updates](api.md#specsolve.types.Model.update); under `executor=` each slice builds its own. A [remote Gurobi](api.md#specsolve.types.Model.solve) opens one session per serial sweep, and a new one at each slice that loads again. |
| **the model is asked before it is sliced** | An axis is refused where the model ties the slices together, such as by a sum over the dimension, or reads further ahead than a slice sees. |
