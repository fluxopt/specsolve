# Solving a linear model in parallel with PIPS-IPM++

Solve a linear model that takes one solver process too long, and read the
answer back as a [`Result`](../reference/api.md#specsolve.types.Result).
[PIPS-IPM++](https://pips-ipmpp.gitlab.io/) is an interior-point
solver that spreads the blocks of one model over several processes with MPI
(the Message Passing Interface). It solves the whole model at once, so its
answer needs no gap and no loop. It takes no integer variable, `sos:` set or
quadratic term.

## Install PIPS

The [`pipsipmpp`](https://pypi.org/project/pipsipmpp/) package has PIPS built
for Linux on x86-64, from Python 3.12. It also needs MPICH or Open MPI, which
start the processes:

```bash
pip install "pipsipmpp[solver]"
```

## Write the model in blocks

Write to a `.pips` path, and say with `blocks=` which dimension to cut and into
how many blocks of consecutive labels. The store of
[Writing a model's blocks](decomposition-blocks.md#the-whole-model) has six
snapshots, so three blocks hold two each:

```python exec="true" source="material-block" result="text" session="pips" workdir="examples"
import tempfile
from pathlib import Path

import polars as pl

import specsolve as sps

snapshots = pl.read_csv('blocks/snapshots.csv')
sources = {
    'snapshot': snapshots['snapshot'],
    'load': snapshots.select('snapshot', value='load'),
    'price': snapshots.select('snapshot', value='price'),
}
folder = Path(tempfile.mkdtemp())
path = sps.write('blocks/storage.yaml', sources, folder / 'storage.pips', blocks=('snapshot', 3))
print(*sorted(file.name for file in folder.iterdir()), sep='\n')
```

The five files are one model, in version 1 of the
[format `pipsipmpp` documents](https://pips-ipmpp.gitlab.io/pipsipmpppy/parquet.html). Move them together.

## Solve it

Save this as `solve_pips.py` beside the files:

<!-- doctest: skip -->
```python
import pipsipmpp

pipsipmpp.solve_dataset('storage.pips', options={'REGULARIZATION': True}, write_solution=True)
```

Run it on at most as many processes as there are blocks:

```bash
mpirun -n 3 python solve_pips.py
```

- **`write_solution=True` writes the folder `solution/` beside the files.**
  Without it, there is no answer to read back.
- **`REGULARIZATION` keeps the factorisation of each block from being
  singular.** Without it, PIPS stops on this store with `INFOG(1)= -10`, which
  is how its linear solver reports a singular matrix.

## Read the answer back

Build the model from the same spec and sources, in any process, and give
[`read_solution`](../reference/api.md#specsolve.types.Model.read_solution) the
path you wrote to:

<!-- doctest: skip -->
```python
model = sps.build('blocks/storage.yaml', sources)
result = model.read_solution('storage.pips')
print(result.objective)
print(result.primal('cap'))
```

```text
33.00000600892379
shape: (1, 1)
┌──────────┐
│ value    │
│ ---      │
│ f64      │
╞══════════╡
│ 5.999998 │
└──────────┘
```

HiGHS solves the same store to 33. The result has every primal and dual, and
with `outputs=` the activity, the slack and the reduced costs. It has no basis,
because PIPS runs neither simplex nor crossover.

## Choosing the blocks

**Fewer rows and columns between the blocks make a faster solve.** PIPS solves
them in one system that every block waits for. Cut along the dimension that
fewest rows sum over, which is time in most energy models. A level that reads
the snapshot before it adds one such row per cut, and a budget over the whole
horizon adds one in all.

**A row between blocks is found in the data, not in the spec.** A `.dec` file
puts every row of a constraint that wraps around the dimension in the border. A
`.pips` file puts there only the rows that do read two blocks, which for a
wrapped level is one per block.

## What is refused

A model that is not linear is refused, and so is a write that names no blocks:

```python exec="true" source="material-block" result="text" session="pips" workdir="examples"
try:
    sps.write('blocks/storage.yaml', sources, folder / 'refused.pips')
except sps.errors.SpecsolveError as exc:
    print(exc)
```

`read_solution` refuses a solution that is not of this model. PIPS writes no
solution when it finds a model infeasible, and the `solution/` of an earlier
solve stays there. So `read_solution` checks the solution against every row,
every bound and the objective of the model you built. This is the refusal after
the load above is raised by half and only the old solution is there:

```text
the solution of storage.pips in solution does not solve this model: it misses a row, a bound or the objective by a relative 0.3. PIPS writes no solution for a model it finds infeasible and leaves the one before it there, and a limit can stop it before it meets every row. Solve it with pipsipmpp.solve_dataset('storage.pips', write_solution=True), and read the status it returns.
```

All `.pips` models of one folder share its `solution/`, so write each model you
want to keep to a folder of its own.
