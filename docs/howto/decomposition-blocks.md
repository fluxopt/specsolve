# Writing a model's blocks for a decomposition solver

Hand a model to a decomposition solver, such as GCG's Dantzig–Wolfe, with its
blocks marked from the spec rather than guessed from the matrix.
[Decomposing a model](../about/decomposition.md) says which method suits which
model. Every code example runs from the `examples/` folder.

## The whole model

`blocks/storage.yaml` buys energy at a price that changes by snapshot and
stores it to meet a load. The store's size `cap` is chosen once for every
snapshot, and `budget` caps the energy bought over the whole horizon.

??? note "blocks/storage.yaml"

    ```yaml
    --8<-- "examples/blocks/storage.yaml"
    ```

Solve it directly. This objective is the one the written file must reach:

```python exec="true" source="material-block" result="text" session="blocks" workdir="examples"
import polars as pl

import specsolve as sps

snapshots = pl.read_csv('blocks/snapshots.csv')
sources = {
    'snapshot': snapshots['snapshot'],
    'load': snapshots.select('snapshot', value='load'),
    'price': snapshots.select('snapshot', value='price'),
}
whole = sps.solve('blocks/storage.yaml', sources).objective
print(whole)
```

## Cutting the model into blocks

Give [`write`](../reference/api.md#specsolve.types.Model.write) a dimension
and a count with `blocks=`. It cuts the dimension's labels into that many
blocks of consecutive labels. Beside the model file, it writes a `.dec` file
in the format [GCG](https://gcg.or.rwth-aachen.de/) documents in
`reader_dec.h`, with the same row and column names:

```python exec="true" source="material-block" result="text" session="blocks" workdir="examples"
import tempfile
from pathlib import Path

folder = Path(tempfile.mkdtemp())
model = sps.write('blocks/storage.yaml', sources, folder / 'storage.mps', names=True, blocks=('snapshot', 3))
dec = (folder / 'storage.dec').read_text()
print(dec)
```

## The file it writes

**Each block holds two snapshots.** `BLOCK k` lists the rows of block `k`,
and `BLOCKVARS k` its columns. A row or column of a snapshot is in that
snapshot's block.

**The border is everything no one block holds.** `MASTERCONSS` lists its rows
and `LINKINGVARS` its columns. Three things put a row or a column there:

- **A constraint that ties the dimension together.** `budget()` sums `buy`
  over every snapshot. A sum over the dimension and a `shift` that wraps
  around it both put every row of their constraint in the border.
- **A variable the dimension does not index.** `cap()` is one column, and
  every block's `room` row reads it.
- **A row that reads across a block's edge.** `level(2)` reads `soc(1)` in
  the block before it, so `level(2)` and `level(4)` are in the border.
  `level(0)` reads no earlier level, so it stays in block 1.

Every row of a block then reads only that block's columns and the border's.

PIPS-IPM++ reads blocks from files of its own, in place of a `.dec`
([Solving a linear model in parallel with PIPS-IPM++](pips.md)).

## Reading it with GCG

GCG ships on conda-forge as `gcg`. Read the model, then the blocks:

```bash
gcg -c "read storage.mps read storage.dec optimize quit"
```

GCG takes this pair as three blocks, three master rows and one linking
variable, and reaches the objective above.

## Checking against the whole model

The model file beside the `.dec` must solve to the objective of the whole
model, and the `.dec` must list each of its rows and columns once
([the whole model is the oracle](../about/decomposition.md#the-whole-model-is-the-oracle)).
HiGHS reads the file back:

```python exec="true" source="material-block" result="text" session="blocks" workdir="examples"
import highspy

h = highspy.Highs()
h.setOptionValue('output_flag', False)
h.readModel(str(model))
h.run()
print('objective difference:', h.getInfo().objective_function_value - whole)

headers = ('MASTERCONSS', 'BLOCK', 'LINKINGVARS')
listed = [line for line in dec.splitlines()[4:] if not line.startswith(headers)]
lp = h.getLp()
print('each row and column listed once:', sorted(listed) == sorted([*lp.row_names_, *lp.col_names_]))
```

## How long it takes

Each size is a number of snapshots, cut into one block per day of 24. Each
row builds the store once and writes it once, with no solver. `write`
includes cutting the model into blocks, and `.dec MB` is the size of the file
beside the model.

--8<-- "examples/blocks/timings.md"

The blocks add to the write and to nothing else: at 140,160 snapshots in
5,840 blocks, the write takes 1.930 s with the blocks against 1.188 s
without, and the `.dec` holds 7.8 MB. The build takes the same time either
way. No solve is timed, because the decomposition solver runs outside
specsolve, and GCG is not part of this environment.

## What is refused

`write` refuses a request it cannot cut, before it writes either file. A
dimension the spec does not declare, and a count outside one to the number of
labels:

```python exec="true" source="material-block" result="text" session="blocks" workdir="examples"
for blocks in (('snapshots', 3), ('snapshot', 7)):
    try:
        sps.write('blocks/storage.yaml', sources, folder / 'refused.mps', blocks=blocks)
    except sps.errors.SpecsolveError as exc:
        print(exc)
```

A `sos:` set that runs along the dimension has no row for the border to hold.
Cutting `examples/sos.yaml` along `bp` is refused with:

```text
set 'cost_curve' is a set along bp (cut only between whole sets), and a block file has no place for a set two blocks share. Cut along another dimension, or write the sets out: mathspec.to_spec(...).expand() states each as binaries and rows, which a block file places.
```
