# Solving a stochastic model by progressive hedging

Split a two-stage stochastic model by scenario, solve each scenario on its
own, and drive their first-stage decisions to agree. Which method suits which
model is in [Decomposing a model](../about/decomposition.md#choosing-a-method).

```python exec="true" session="hedging" workdir="examples"
import random
import re
from pathlib import Path
from typing import NamedTuple

import polars as pl
from mathspec import to_spec

import specsolve as sps

HERE = Path('progressive_hedging')
```

## The whole model

The extensive form builds capacity once and dispatches it in each of three
futures, which differ in their load. Load a future cannot serve is shed at a
high price, so every capacity has a dispatch in every future.

??? note "progressive_hedging/extensive.yaml"

    ```yaml
    --8<-- "examples/progressive_hedging/extensive.yaml"
    ```

`instance` draws the sources from a seed. Seed 0 is the instance on this page:

<!-- fmt: off -->
```python exec="true" source="material-block" result="text" session="hedging" workdir="examples"
--8<-- "examples/progressive_hedging/run.py:instance"
--8<-- "examples/progressive_hedging/run.py:specs"

sources = instance(0)
whole = sps.solve(EXTENSIVE, sources)
print(f'{whole.objective:.2f}')
print(whole.primal('p_nom'))
```
<!-- fmt: on -->

This objective is the answer the loop has to reach.

## The pieces

One piece is one future. It has no `scenario` dimension, so `load` is that
future's load:

??? note "progressive_hedging/scenario.yaml"

    ```yaml
    --8<-- "examples/progressive_hedging/scenario.yaml"
    ```

- **`p_nom` is the future's own copy of the capacity.** Each future builds
  what suits its own load, and the loop pulls the copies together.
- **The objective adds two terms to the future's cost.** `w` prices the copy,
  and `rho / 2 * (p_nom - xbar) * (p_nom - xbar)` pulls it towards the average
  `xbar`. The product is a square of a variable, so the piece has a convex
  quadratic objective.
- **`cost` is the future's cost without the two terms**, declared under
  `expressions:` so an answer reads it by name.

`future` cuts the extensive form's sources to one future. `pinnable` gives the
extensive form two bound parameters on `p_nom`, which
[fix it](fix-relax-remove.md#fix-a-variable) at a capacity the loop chose:

<!-- fmt: off -->
```python exec="true" source="material-block" session="hedging" workdir="examples"
--8<-- "examples/progressive_hedging/run.py:helpers"
```
<!-- fmt: on -->

## Updating the multipliers

An iteration solves every future, averages the copies into `xbar` by
probability, and moves each `w` by `rho` per MW its copy sits away from
`xbar`. `rho` is the capital cost times 0.05 per MW. The first iteration has
no `w` and no proximal term:

<!-- fmt: off -->
```python exec="true" source="material-block" result="text" session="hedging" workdir="examples"
--8<-- "examples/progressive_hedging/run.py:step"

probability = values(sources['probability'])
zero = dict.fromkeys(GENERATORS, 0.0)
alone = {s: sps.solve(SCENARIO, future(sources, s, w=zero, xbar=zero, rho=zero)) for s in probability}
copies = {s: values(alone[s].primal('p_nom')) for s in probability}
xbar = average(copies, probability)
w = priced(dict.fromkeys(probability, zero), penalty(sources), copies, xbar)
print(pl.DataFrame([{'future': s, **copies[s]} for s in probability]))
print('xbar', xbar)
print(pl.DataFrame([{'future': s, **w[s]} for s in probability]))
```
<!-- fmt: on -->

Alone, each future builds for its own peak load: 109 MW in `future_0`,
206 MW in `future_2`. `w` is negative where a copy sits below `xbar`,
which makes capacity cheaper there, and positive where it sits above.

## The loop

`hedge` builds each piece once and puts the next `w` and `xbar` on it with
[`update`](../reference/api.md#specsolve.types.Model.update). Each iteration
also gives two bounds. The lower bound is the probability-weighted optimum of
the futures with the current `w` and no proximal term. The upper bound is the
extensive form with `p_nom` fixed at `xbar`. The loop stops once the copies
agree to 0.05 MW:

<!-- fmt: off -->
```python exec="true" source="material-block" result="text" session="hedging" workdir="examples"
--8<-- "examples/progressive_hedging/run.py:loop"

hedged = hedge(sources)
with pl.Config(tbl_rows=-1, float_precision=4):
    print(hedged.history)
print(hedged.xbar)
```
<!-- fmt: on -->

The upper bound starts high because the first `xbar` has too little capacity
for the load of `future_2`, which sheds at a high price. The gap closes to
0.25% in 24 iterations.

## Checking against the whole model

`oracle` makes the checks of
[the whole model as the oracle](../about/decomposition.md#the-whole-model-is-the-oracle)
that progressive hedging admits. The loop adds no cut, so cut validity is not
one of them. `rows_broken` reads the assembled answer, `xbar` and every
future's dispatch, against each row of the extensive form:

<!-- fmt: off -->
```python exec="true" source="material-block" result="text" session="hedging" workdir="examples"
--8<-- "examples/progressive_hedging/run.py:checks"

for check, distance in oracle(sources, hedged).items():
    print(f'{check:9} {distance:.1e}')
```
<!-- fmt: on -->

The objective and the decision are relative to the optimum, and both are
within 0.1%. No bound crossed the optimum, and the last upper bound is the
cost of `xbar` in the extensive form. The dispatch breaks a capacity row
by 0.03 MW, because a copy still sits that far from `xbar`.

## How long it takes

`python examples/progressive_hedging/run.py --timings` solves the whole model
and runs the loop at a growing number of futures. `build` holds the build work
inside every `update`.

--8<-- "examples/progressive_hedging/timings.md"

The loop does not overtake the whole model at any size in the table. At 4
futures the whole model takes 0.024 s and the loop 3.3 s. Build work inside
`update` is 2.9 s of the loop's 3.3 s, and the solves take 0.1 s.

## What the loop leaves to you

- **`rho` sets the speed.** A small `rho` lets the copies drift apart, and a
  large one holds `xbar` near where it started. The loop here scales the
  capital cost; try a few multiples on data small enough for the whole model.
- **The last digits converge slowly.** The copies agree long before `xbar`
  reaches the optimum, so the loop stops on the copies and the upper bound
  says how far it is.
- **An integer first stage needs Gurobi.** With integer `p_nom`, the proximal
  term makes a piece mixed-integer quadratic, which the HiGHS sink refuses
  ([What each sink takes](../reference/api.md#what-each-sink-takes)). Pass
  `solver_name='gurobi'`.
