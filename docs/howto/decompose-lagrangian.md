# Solving blocks tied by a few rows with Lagrangian decomposition

Solve a model whose blocks would be independent but for a few shared rows,
one block at a time, and get the whole model's optimum back with a bound at
every step. [Decomposing a model](../about/decomposition.md#choosing-a-method)
says which method suits which model.

Every block runs from the `examples/` folder, and the code comes from
`examples/lagrangian/run.py`.

## The whole model

Three regions each meet their own load from their own coal, gas and oil
plant. All three burn gas from one supply, and `shared_gas` is the one row
that sums over regions:

??? note "lagrangian/monolith.yaml"

    ```yaml
    --8<-- "examples/lagrangian/monolith.yaml"
    ```

`instance(seed)` draws costs, capacities, loads and a supply short of what
the regions would burn if gas were not scarce. Solve the whole model once:

```python exec="true" source="material-block" result="text" session="lagrangian" workdir="examples"
from examples.lagrangian.run import instance, solve_whole

sources = instance(seed=0)
truth, shadow = solve_whole(sources)
print(f'{truth:.4f}')
```

This number is the oracle the decomposition has to reach.

## The pieces

[Separability](https://mathspec.readthedocs.io/en/latest/reference/reading/#asking-whether-an-axis-can-be-cut)
names the rows that no single region holds:

```python exec="true" source="material-block" result="text" session="lagrangian" workdir="examples"
import specsolve as sps

print(sps.check('lagrangian/monolith.yaml').separability['region'].linking_rows)
```

The loop prices exactly that row.

??? note "lagrangian/region.yaml"

    ```yaml
    --8<-- "examples/lagrangian/region.yaml"
    ```

`region.yaml` is the whole model without `region` and without `shared_gas`.
The gas a region burns costs it `price` in the objective instead.

??? note "lagrangian/multipliers.yaml"

    ```yaml
    --8<-- "examples/lagrangian/multipliers.yaml"
    ```

`multipliers.yaml` has no counterpart in the whole model. `price` is a
variable here, and each `cut_holds` row is one answer the regions gave.

Each region is one [`EachLabel`](../reference/sweeps.md#the-axes) slice of the
whole model's sources, built once:

<!-- fmt: off -->
```python
--8<-- "examples/lagrangian/run.py:regions"
```
<!-- fmt: on -->

## Updating the multipliers

`priced` puts one price on every region and reads back what they cost and how
far they overdraw the supply. `repriced` adds that answer as a cut and finds
the price where the cuts allow the highest bound:

<!-- fmt: off -->
```python
--8<-- "examples/lagrangian/run.py:priced"
```
<!-- fmt: on -->

<!-- fmt: off -->
```python
--8<-- "examples/lagrangian/run.py:multipliers"
```
<!-- fmt: on -->

One step from a price of zero:

```python exec="true" source="material-block" result="text" session="lagrangian" workdir="examples"
import contextlib

import polars as pl

from examples.lagrangian.run import SNAPSHOTS, Step, multipliers, priced, regions, repriced

price = pl.DataFrame({'snapshot': SNAPSHOTS, 'value': [0.0] * len(SNAPSHOTS)})
with contextlib.ExitStack() as stack:
    blocks, master = regions(stack, sources), multipliers(stack, sources)
    cost, overdraw, _ = priced(blocks, sources, price, 'highs')
    upper, price, _ = repriced(master, [Step(price, cost, float('inf'), cost, overdraw)], 'highs')
print(overdraw)
print(f'upper bound {upper:.4f}')
print(price)
```

Free gas overdraws the supply in every period. One cut says nothing about how
far a price may rise, so the next price is the cap in every period.

## The loop

The loop prices the regions, adds their answer as a cut, and stops when the
two bounds meet. The duals of the cuts weight each step's plan into one plan:

<!-- fmt: off -->
```python
--8<-- "examples/lagrangian/run.py:loop"
```
<!-- fmt: on -->

```python exec="true" source="material-block" result="text" session="lagrangian" workdir="examples"
from examples.lagrangian.run import decompose

run = decompose(sources)
for index, step in enumerate(run.steps):
    print(
        f'{index:2}  lower {step.lower:10.4f}  upper {step.upper:10.4f}  gap {(step.upper - step.lower) / step.upper:.1e}'
    )
```

The bounds meet at the whole model's optimum after 18 steps.

## Checking against the whole model

These are the checks from
[the whole model is the oracle](../about/decomposition.md#the-whole-model-is-the-oracle)
that this method allows. Each prints how far it is from failing:

??? note "the checks, from run.py"

    <!-- fmt: off -->
    ```python
    --8<-- "examples/lagrangian/run.py:checks"
    ```
    <!-- fmt: on -->

```python exec="true" source="material-block" result="text" session="lagrangian" workdir="examples"
from examples.lagrangian.run import TECHS, bound_at, crossing, fixed, worst_cut

print(f'final bounds to the optimum:  {run.steps[-1].lower - truth:.1e}, {run.steps[-1].upper - truth:.1e}')
print(f'worst bound past the optimum: {crossing(run, truth):.1e}')
print(f'bound at the shadow price:    {bound_at(sources, shadow) - truth:.1e}')
print(f'worst cut below the optimum:  {worst_cut(run, truth, shadow):.1e}')
print(f'gas output fixed:             {fixed(sources, run.plan, ["gas"]) - truth:.1e}')
print(f'whole plan fixed:             {fixed(sources, run.plan, TECHS) - truth:.1e}')
```

The decision a multiplier loop makes is a price. The bound at the whole
model's shadow price on `shared_gas` is the optimum, so that price is an
optimal one. The gas output and the whole plan are each fixed in the whole
model as [Fixing a variable](fix-relax-remove.md#fix-a-variable) does, and
both cost the optimum.

## How long it takes

The table times the whole model and the loop on the same instance. Each size
has four times the regions of the one before. Every model runs on one HiGHS thread, and
the loop solves its regions one after another. `build` sums every phase before
the solver runs, the work inside each `update` included. `outside specsolve` is
the loop's own Python: the joins, the cut tables and the weighted plan.

--8<-- "examples/lagrangian/timings.md"

The whole model is faster at every size measured: at 12 regions it takes
0.020 s and the loop 7.650 s. Build is the largest part of the loop, 4.260 s of
the 7.650 s, spent putting each new price on every region with `update`.

## What the loop leaves to you

- **A cap on the price.** The first master has one cut and no bound on
  `price` but the cap. The cap must be at least the optimal price, so it comes
  from the data: here, the dearest plant's cost per unit of gas.
- **The early jumps.** Until enough cuts surround the optimal price, the
  master sends the price to the cap and back. Nothing damps that.
- **Every step's plan.** The weighted plan needs the plan of each step whose
  cut has a weight, so the loop keeps them all.
- **A master built again each step.** A cut is a new row, so the master is
  loaded again each step, while each region keeps one solver.
- **Integer blocks.** With an integer variable in a region, the bound stops
  below the optimum and the weighted plan is no longer integer.
