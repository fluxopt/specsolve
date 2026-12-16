# Adding cuts while a mixed-integer solve runs

For a modeller whose Benders master has integer decisions: solve the master
once, and add each cut during its branch-and-bound search. [Decomposing a model](../about/decomposition.md) says which
method suits which model. This one needs `gurobi`, and every block runs from
the `examples/` folder.

## The whole model

Capacity comes in whole modules, and dispatch runs over four snapshots.
`instance` draws the data from a seed. Wind is cheap to run and often absent,
and gas is always there and dear to run.

??? note "benders_lazy/monolith.yaml"

    ```yaml
    --8<-- "examples/benders_lazy/monolith.yaml"
    ```

<!-- fmt: off -->
```python exec="true" source="material-block" result="text" session="lazy" workdir="examples"
from dataclasses import dataclass, field

import numpy as np
import polars as pl
from mathspec import to_spec

import specsolve as sps

SUB = to_spec('benders/sub.yaml')
MASTER = to_spec('benders_lazy/master.yaml')
MONOLITH = 'benders_lazy/monolith.yaml'

--8<-- "examples/benders_lazy/run.py:instance"

sources = instance(0)
with sps.solve(MONOLITH, sources) as whole:
    print(f'objective {whole.objective:.2f}')
    print(whole.primal('modules'))
```
<!-- fmt: on -->

## The pieces

??? note "benders_lazy/master.yaml"

    ```yaml
    --8<-- "examples/benders_lazy/master.yaml"
    ```

??? note "benders/sub.yaml"

    ```yaml
    --8<-- "examples/benders/sub.yaml"
    ```

- **The master keeps the modules and the capacity, and has no dispatch.**
  `theta` stands in for what operating the capacity costs. The cut families
  `optimality_cut` and `feasibility_cut` are constraints over `cut` and `fcut`,
  whose labels come from data, and both start empty.
- **The subproblem is the dispatch of
  [the Benders example](https://github.com/fluxopt/specsolve/blob/main/examples/benders/README.md),
  unchanged.** `cap` is the parameter `cap_hat` there, supplied at each
  incumbent.

## The function the search calls

`lazy=` takes a function. The search calls it with each incumbent it finds, as
a [`Result`](../reference/api.md#specsolve.types.Result), and the function
returns the rows that cut the incumbent off. Rows are keyed as sources are: a
new label of `cut` and its rows of `cut_const` and `cut_slope`, or the same for
`fcut`. An empty mapping accepts the incumbent. `Cuts` solves the subproblem at
the incumbent's capacity and reads the cut off its duals, or off its
[`dual_ray`](../reference/api.md#specsolve.types.Result.dual_ray) where no
dispatch exists:

<!-- fmt: off -->
```python exec="true" source="material-block" result="text" session="lazy" workdir="examples"
--8<-- "examples/benders_lazy/run.py:cuts"

zero = sources['generator'].with_columns(value=pl.lit(0.0))
sub = sps.build(SUB, declared(SUB, sources, cap_hat=zero))
master = sps.build(MASTER, declared(MASTER, sources, **EMPTY))
first = master.solve(solver_name='gurobi')
for name, rows in Cuts(sources, sub)(first).items():
    print(name, rows if isinstance(rows, list) else rows.to_dicts())
```
<!-- fmt: on -->

With no cut, the master builds nothing. No dispatch serves the load at zero
capacity, so the function returns a feasibility cut: the capacity, weighted
by the slopes, must reach the constant.

## The solve

The master is solved once, with `lazy=` and a zero gap. Each line is one
incumbent and what the function did with it:

<!-- fmt: off -->
```python exec="true" source="material-block" result="text" session="lazy" workdir="examples"
--8<-- "examples/benders_lazy/run.py:solve"

found = decompose(sources)
report(found)
```
<!-- fmt: on -->

Gurobi offers the empty capacity four times before the first feasibility cut
holds in its search, and each offer is cut off again. The bound stays below
the optimum, and the last incumbent is accepted because `theta` already
covers its operating cost.
[`lazy_rows`](../reference/api.md#specsolve.types.Result.lazy_rows) names the
coordinates of every row added.

## Checking against the whole model

The whole model, solved once above, checks the run
([the whole model is the oracle](../about/decomposition.md#the-whole-model-is-the-oracle)).
The assembled answer is not checked, since the master returns only capacity:

<!-- fmt: off -->
```python exec="true" source="material-block" result="text" session="lazy" workdir="examples"
--8<-- "examples/benders_lazy/run.py:checks"

seen = checked(sources, found)
print(f'objective        {seen.decomposed:.2f} against {seen.truth:.2f}')
print(f'bounds           all at most the optimum: {all(b <= seen.truth + 1e-6 for b in seen.bounds)}')
print(f'upper costs      all at least the optimum: {all(u >= seen.truth - 1e-6 for u in seen.uppers)}')
print(f'the decision     built and operated: {seen.decision:.2f}')
print(f'optimality cuts  {[round(e, 2) for e in seen.estimates]} against {seen.operating:.2f}')
print(f'feasibility cuts slack {[round(s, 2) for s in seen.slacks]}')
```
<!-- fmt: on -->

Every optimality cut estimates at most the true operating cost at the whole
model's capacity, and every feasibility cut leaves that capacity room.
`tests/test_benders_lazy_example.py` runs the same checks over ten seeds.

## What is refused

`lazy=` is refused before the solve on a solver without it, on a model with no
integer variable, and with an archive. Rows that change anything but new rows
are refused at the incumbent that returned them:

<!-- fmt: off -->
```python exec="true" source="material-block" result="text" session="lazy" workdir="examples"
coal = {
    'generator': ['coal'],
    'invest': pl.DataFrame({'generator': ['coal'], 'value': [50.0]}),
    'module': pl.DataFrame({'generator': ['coal'], 'value': [10.0]}),
}
attempts = {
    'highs': lambda: master.solve(lazy=lambda incumbent: {}),
    'no integer': lambda: sps.solve('benders/master.yaml', declared(to_spec('benders/master.yaml'), sources, **EMPTY), solver_name='gurobi', lazy=lambda incumbent: {}),
    'archive': lambda: master.solve(solver_name='gurobi', lazy=lambda incumbent: {}, archive='never-written'),
    'a new column': lambda: master.solve(solver_name='gurobi', lazy=lambda incumbent: coal),
}
for what, attempt in attempts.items():
    try:
        attempt()
    except sps.errors.SpecsolveError as refused:
        print(f'{what}: {refused}\n')
```
<!-- fmt: on -->

## How long it takes

`run.py --timings` solves seed 0 three ways at each number of snapshots. The
three runs are the whole model, the re-solve loop of
[examples/benders](https://github.com/fluxopt/specsolve/blob/main/examples/benders/run.py)
with the same `Cuts`, and one `lazy=` search. Each run's clocks are its
models' [`metrics`](../reference/api.md#specsolve.types.Model.metrics). The
build column also holds each `update` and each build at an incumbent. Rows
and columns are the whole model's, or the subproblem's. The whole model and
the subproblem are solved by HiGHS, and both masters by Gurobi, since
`lazy=` needs it. Every solver runs on one thread.

--8<-- "examples/benders_lazy/timings.md"

Up to 4,000 snapshots the whole model is the fastest, at 0.065 s. The
re-solve loop takes 0.400 s, and one `lazy=` search 0.707 s. Building
takes most of each loop: 0.450 s of the lazy search's 0.707 s, which builds
the master again at each incumbent that returns rows.

## What the loop leaves to you

- **The rows stay in the search.** The build is not changed, so a later
  solve without `lazy=` is the master as built. Pass the rows to
  [`update`](../reference/api.md#specsolve.types.Model.update) to keep them.
- **A cut returned twice is added twice.** The function sees each incumbent,
  and keeps no pool.
- **Each incumbent that returns rows builds the model again**, so specsolve
  can build the rows they add.

The rest is in
[what specsolve leaves to you](../about/decomposition.md#what-specsolve-leaves-to-you).
