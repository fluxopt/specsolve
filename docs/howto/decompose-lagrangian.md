# Solving blocks tied by a few rows with Lagrangian decomposition

Solve an integer model whose blocks would be independent but for a few shared
rows, one block at a time, and bracket its optimum with a bound from below and
a feasible plan from above at every step.
[Decomposing a model](../about/decomposition.md#choosing-a-method) says which
method suits which model.

Every block runs from the `examples/` folder, and the code comes from
`examples/lagrangian/run.py`.

## The whole model

Three regions each meet their own load from their own coal, gas and oil
plant. Each plant is on or off in every period. A plant that is on costs its
no-load cost and runs between its minimum and its capacity. All three regions
burn gas from one supply, and `shared_gas` is the one row that sums over
regions:

??? note "lagrangian/monolith.yaml"

    ```yaml
    --8<-- "examples/lagrangian/monolith.yaml"
    ```

`instance(seed)` draws costs, capacities, minimums, loads and a supply short
of what the regions would burn if gas were not scarce. Solve the whole integer
model once, to a gap of zero:

```python exec="true" source="material-block" result="text" session="lagrangian" workdir="examples"
from examples.lagrangian.run import instance, solve_whole

sources = instance(seed=0)
truth = solve_whole(sources)
print(f'{truth:.4f}')
```

This number is the oracle every bound below is checked against.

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
The gas a region burns costs it `price` in the objective instead. Each region
is a small integer program of its own.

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

Every integer program is solved to a gap of zero. A region solved to a gap
reports a cost above its optimum, and the sum would no longer bound anything:

<!-- fmt: off -->
```python
--8<-- "examples/lagrangian/run.py:exact"
```
<!-- fmt: on -->

## Updating the multipliers

`priced` puts one price on every region and reads back what they cost, how
far they overdraw the supply, and which plant they commit. Their cost plus the
price of the overdraw is a lower bound on the whole model's optimum.
`repriced` adds that answer as a cut and finds the price where the cuts allow
the highest bound:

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

The upper bound comes from the commitment. `dispatch` builds the whole model
once, with both bounds of `on` read from two parameters, as
[Fixing a variable](fix-relax-remove.md#fix-a-variable) does. `recovered` fixes
the regions' commitment there and dispatches every plant that is on against
the shared supply:

<!-- fmt: off -->
```python
--8<-- "examples/lagrangian/run.py:recovery"
```
<!-- fmt: on -->

A `binary` variable keeps its bounds of 0 and 1 whatever `bounds:` says, so
`on` becomes continuous in the dispatch model and the two parameters alone
bound it.

One step from a price of zero:

```python exec="true" source="material-block" result="text" session="lagrangian" workdir="examples"
import contextlib

import polars as pl

from examples.lagrangian.run import SNAPSHOTS, Step, dispatch, exact, multipliers, priced, recovered, regions, repriced

price = pl.DataFrame({'snapshot': SNAPSHOTS, 'value': [0.0] * len(SNAPSHOTS)})
with contextlib.ExitStack() as stack:
    blocks, master, whole = regions(stack, sources), multipliers(stack, sources), dispatch(stack, sources)
    cost, overdraw, commitment = priced(blocks, sources, price, 'highs', exact())
    found = recovered(whole, commitment, 'highs', exact())
    step = Step(price, cost, float('inf'), float('inf'), cost, overdraw)
    ceiling, price = repriced(master, [step], 'highs', exact())
print(overdraw)
print(f'lower bound {cost:.4f}, recovered plan {found}, ceiling {ceiling:.4f}')
print(price)
```

Free gas overdraws the supply in every period. With the commitment fixed, the
gas plants that are on cannot all run at their minimum on that supply, so the
first recovery finds no plan. One cut says nothing about how far a price may
rise, so the next price is the cap in every period.

## The loop

The loop prices the regions, recovers a plan from their commitment, adds
their answer as a cut, and stops when the best lower bound reaches the
highest the cuts allow. It keeps the cheapest plan it recovered:

<!-- fmt: off -->
```python
--8<-- "examples/lagrangian/run.py:loop"
```
<!-- fmt: on -->

```python exec="true" source="material-block" result="text" session="lagrangian" workdir="examples"
from examples.lagrangian.run import decompose

run = decompose(sources)
for index, step in enumerate(run.steps):
    print(f'{index:2}  lower {step.lower:10.4f}  upper {step.upper:11.4f}')
```

At step 0 the regions' commitment cannot be dispatched, so the upper bound
starts at infinity. The loop stops after 31 steps with a gap of 3.3%. The lower bound is 2.6%
below the whole model's optimum and the plan 0.8% above it. No price closes
the rest. The lower bound is as good as letting each region mix its integer
plans, part of one and part of another, and with three regions that mixing is
worth a few percent of the cost. The gap shrinks as regions are added, which the
[timings](#how-long-it-takes) show.

## Checking against the whole model

These are the checks from
[the whole model is the oracle](../about/decomposition.md#the-whole-model-is-the-oracle)
that an integer model allows. Each prints how far it is from failing:

??? note "the checks, from run.py"

    <!-- fmt: off -->
    ```python
    --8<-- "examples/lagrangian/run.py:checks"
    ```
    <!-- fmt: on -->

```python exec="true" source="material-block" result="text" session="lagrangian" workdir="examples"
from examples.lagrangian.run import bound_at, crossing, fixed, worst_cut

last = run.steps[-1]
bound = bound_at(sources, last.price)
print(f'final bounds to the optimum:      {last.lower - truth:.4f}, {last.upper - truth:.4f}')
print(f'closest a bound came to crossing: {-crossing(run, truth):.4f}')
print(f'fresh bound to the optimum:       {bound - truth:.4f}')
print(f'worst cut below the fresh bound:  {worst_cut(run, bound, last.price):.1e}')
print(f'commitment fixed, to the upper:   {fixed(sources, {"on": run.plan["on"]}) - last.upper:.1e}')
print(f'whole plan fixed, to the upper:   {fixed(sources, run.plan) - last.upper:.1e}')
```

Every lower bound is at or below the integer optimum, and every recovered plan
at or above it. Regions built afresh and priced at the last price bound the
optimum too, and no cut falls below that bound. The recovered commitment and
the whole recovered plan are each fixed in the whole model, and both cost what
the loop reports. The gap is reported, not checked: a gap above zero is what
the method leaves on an integer model.

## How long it takes

The table times the whole model and the loop on the same instance. Each size
has twice the regions of the one before. Every model runs on one HiGHS thread,
every integer program is solved to a gap of zero, and the loop solves its
regions one after another. `build` sums every phase before the solver runs,
the work inside each `update` included. `outside specsolve` is the loop's own
Python: the joins and the cut tables. `gap` is how far apart the loop's bounds
ended, as a share of its upper bound.

--8<-- "examples/lagrangian/timings.md"

The whole model is faster at every size measured: at 48 regions it takes
0.849 s and the loop 82.228 s. From 6 regions on, the loop stops at its limit
of 60 steps. The gap does not fall steadily as regions are added. At 24
regions the lower bound ends 0.5% below the optimum, but the best plan
recovered costs 49% more than the optimum, so the gap is 33.2%.

## What the loop leaves to you

- **A cap on the price.** The first master has one cut and no bound on
  `price` but the cap. The cap must be at least the optimal price, so it comes
  from the data: here, the dearest plant's cost per unit of gas at its
  minimum, no-load cost included.
- **The early jumps.** Until enough cuts surround the best price, the master
  sends the price to the cap and back. Nothing damps that.
- **The gap.** The loop stops when no price raises the lower bound. What is
  left between the bounds is the integer gap of the instance, and closing it
  takes a branch over the commitment that this loop does not make.
- **A plan from one commitment.** The recovery keeps each region's commitment
  as priced and only re-dispatches. A commitment that burns too much gas at
  its minimums finds no plan, and nothing repairs it.
- **A master built again each step.** A cut is a new row, so the master is
  loaded again each step, while each region and the dispatch model keep one
  solver.
