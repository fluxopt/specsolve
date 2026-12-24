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

The extensive form builds capacity once, in whole modules, and dispatches it
in each of three futures, which differ in their load. Load a future cannot
serve is shed at a high price, so every choice of modules has a dispatch in
every future. The modules are integer, so the whole model is a mixed-integer
linear program.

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
whole = sps.solve(EXTENSIVE, sources, solver_options={'mip_rel_gap': 0})
print(f'{whole.objective:.2f}')
print(whole.primal('modules'))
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

- **`modules` is the future's own copy of the modules built.** Each future
  builds what suits its own load, and the loop pulls the copies together.
- **The objective adds two terms to the future's cost.** `w` prices the copy,
  and `rho / 2 * (modules - xbar) * (modules - xbar)` pulls it towards the
  average `xbar`. The product is a square of a variable. With integer modules,
  a piece is a mixed-integer quadratic program, which the HiGHS sink refuses
  ([What each sink takes](../reference/api.md#what-each-sink-takes)), so the
  loop solves the pieces on Gurobi.
- **`modules_lo` and `modules_hi` bound the copy.** Writing the same number
  into both [fixes it](fix-relax-remove.md#fix-a-variable), which is how the
  loop prices a choice of modules.
- **`cost` is the future's cost without the two terms**, declared under
  `expressions:` so an answer reads it by name.

`future` cuts the extensive form's sources to one future. `pinnable` gives the
extensive form the same two bound parameters, for the checks:

<!-- fmt: off -->
```python exec="true" source="material-block" session="hedging" workdir="examples"
--8<-- "examples/progressive_hedging/run.py:helpers"
```
<!-- fmt: on -->

## Updating the multipliers

An iteration solves every future, averages the copies into `xbar` by
probability, and moves each `w` by `rho` per module its copy sits away from
`xbar`. `rho` is 0.1 times the cost of one module. The first iteration has no
`w` and no proximal term, so its pieces are linear and HiGHS solves them:

<!-- fmt: off -->
```python exec="true" source="material-block" result="text" session="hedging" workdir="examples"
--8<-- "examples/progressive_hedging/run.py:step"

probability = values(sources['probability'])
zero = dict.fromkeys(GENERATORS, 0.0)
alone = {s: sps.solve(SCENARIO, future(sources, s, w=zero, xbar=zero, rho=zero)) for s in probability}
copies = {s: values(alone[s].primal('modules')) for s in probability}
xbar = average(copies, probability)
w = priced(dict.fromkeys(probability, zero), penalty(sources), copies, xbar)
print(pl.DataFrame([{'future': s, **copies[s]} for s in probability]))
print('xbar', xbar)
print(pl.DataFrame([{'future': s, **w[s]} for s in probability]))
```
<!-- fmt: on -->

Alone, the futures build 5, 7 and 10 base modules, and one peak module each.
`w` is negative where a copy sits below `xbar`, which makes a module cheaper
there, and positive where it sits above.

## The loop

`hedge` builds each piece once and puts the next `w` and `xbar` on it with
[`update`](../reference/api.md#specsolve.types.Model.update). Each iteration
also gives two bounds:

- **The lower bound** is the probability-weighted optimum of the futures with
  the current `w` and no proximal term.
- **The upper bound** is the expected cost of building the rounded `xbar`:
  every future solves with its modules fixed there, and the costs are
  weighted by probability. A rounded `xbar` seen before is not solved again,
  and the whole model is never solved inside the loop.

The loop stops when every future builds the same modules, or after 100
iterations:

<!-- fmt: off -->
```python exec="true" source="material-block" result="text" session="hedging" workdir="examples"
--8<-- "examples/progressive_hedging/run.py:loop"

hedged = hedge(sources)
with pl.Config(tbl_rows=-1, float_precision=4):
    print(hedged.history)
print(hedged.modules)
```
<!-- fmt: on -->

With integer modules, progressive hedging is a heuristic: nothing makes the
copies agree, or agree on the optimum. On seed 0 they agree on 7 base and 7
peak modules after 22 iterations, which is the optimum. The gap between the
bounds is 4.7% there, because the lower bound is weaker over integers.

## Checking against the whole model

`oracle` makes the checks of
[the whole model as the oracle](../about/decomposition.md#the-whole-model-is-the-oracle)
that progressive hedging admits. The loop adds no cut, so cut validity is not
one of them. The assembled answer is the chosen modules and every future's
dispatch at them. `rows_broken` reads it against each row of the extensive
form, and `cost` prices it in the extensive form's objective:

<!-- fmt: off -->
```python exec="true" source="material-block" result="text" session="hedging" workdir="examples"
--8<-- "examples/progressive_hedging/run.py:checks"

for check, distance in oracle(sources, hedged).items():
    print(f'{check:9} {distance:.1e}')
```
<!-- fmt: on -->

The objective and the decision are relative to the optimum, and both are
zero. No bound crossed the optimum, and the assembled answer costs what the
best upper bound says. It breaks no row, because each future's dispatch was
solved with the modules fixed.

## How long it takes

`python examples/progressive_hedging/run.py --timings` solves the whole model
and runs the loop at a growing number of futures. `build` holds the build work
inside every `update`.

--8<-- "examples/progressive_hedging/timings.md"

The loop does not overtake the whole model at any size in the table. The only
integers are the first-stage modules, two of them whatever the number of
futures, so HiGHS solves the whole model in 0.058 s at 32 futures. The loop
takes 111 s there, of which 95.5 s is build work inside `update` and 9.37 s is
Gurobi's solves, with a 0.45% gap. At 8 futures it takes 28.2 s and ends with
a 2.42% gap.

## What the loop leaves to you

- **`rho` sets the speed.** A small `rho` lets the copies drift apart, and a
  large one holds `xbar` near where it started. The loop here scales the
  capital cost; try a few multiples on data small enough for the whole model.
- **The copies may never agree.** Over integers the loop can cycle between
  choices, so it stops at an iteration limit and keeps the best upper bound
  it found. The gap says how far that can be from the optimum.
- **The pieces need a solver that takes integers beside a quadratic
  objective.** Here that is Gurobi.
