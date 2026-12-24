# Solving a model with a quadratic subproblem by generalized Benders

For a modeller whose investment sits above an operation with a convex
quadratic constraint: split the two, and reach the whole model's optimum.
[Decomposing a model](../about/decomposition.md#choosing-a-method) says which
method suits which model. Every block runs from the `examples/` folder.

## The whole model

Two lines run from a hub with cheap energy, each to a town that can also make
its own energy at a higher cost. `cap` is each line's capacity in whole units.
A line built bigger loses less, so the row `losses` multiplies `loss` by `cap`
and bounds it below by the square of `flow`.

??? note "generalized_benders/monolith.yaml"

    ```yaml
    --8<-- "examples/generalized_benders/monolith.yaml"
    ```

`instance(0)` draws the data. Gurobi solves the whole model, since it is
integer and has a quadratic row:

<!-- fmt: off -->
```python exec="true" source="material-block" result="text" session="generalized-benders" workdir="examples"
import polars as pl

import specsolve as sps
from examples.generalized_benders.run import MONOLITH, EXACT, instance

--8<-- "examples/generalized_benders/run.py:whole"

sources = instance(0)
truth, built = whole(sources)
print(f'whole model: {truth:.2f}')
print(built)
```
<!-- fmt: on -->

This objective is the oracle the decomposition has to reach.

## The pieces

The subproblem operates the lines at a capacity the master chose. `cap` is the
parameter `cap_hat` here, and the cost of building is gone. Only the `gurobi`
sink takes its quadratic row, and reading its prices needs
`solver_options={'QCPDual': 1}`.

??? note "generalized_benders/sub.yaml"

    ```yaml
    --8<-- "examples/generalized_benders/sub.yaml"
    ```

The master keeps `cap` and replaces the operation with `theta`. Cuts bound
`theta` below, and each cut is a row of the parameters `cut_const` and
`cut_slope`. The master is linear, so HiGHS solves it.

??? note "generalized_benders/master.yaml"

    ```yaml
    --8<-- "examples/generalized_benders/master.yaml"
    ```

## Reading a cut

A cut is the subproblem's cost at the capacity tried, and its slope in
capacity. Capacity enters two rows of the subproblem, so the slope reads the
[`dual`](../reference/api.md#specsolve.types.Result.dual) of both, and the
`loss` that `cap_hat` multiplies:

<!-- fmt: off -->
```python exec="true" source="material-block" result="text" session="generalized-benders" workdir="examples"
from examples.generalized_benders.run import PRICED, SUB, slice_for

--8<-- "examples/generalized_benders/run.py:cut"

capacity = pl.DataFrame({'line': ['north', 'south'], 'value': [50.0, 50.0]})
tried = slice_for(SUB, sources, cap_hat=capacity)
with sps.solve(SUB, tried, solver_name='gurobi', solver_options=PRICED) as sub:
    slope, here = cut_at(sub, capacity)
    print(f'operating cost at 50 each: {sub.objective:.2f}')
print(slope.sort('line'))
print(sources['invest'])
```
<!-- fmt: on -->

At 50 units each, one more unit of either line saves more in operation than
it costs to build, so the next master builds more.

## The loop

Each step operates the capacity tried, appends its cut and solves the master
again. The master's optimum is a lower bound, and the best capacity tried so
far gives an upper bound:

<!-- fmt: off -->
```python exec="true" source="material-block" result="text" session="generalized-benders" workdir="examples"
from examples.generalized_benders.run import EMPTY, MASTER, Decomposition, Step, appended, built_cost

--8<-- "examples/generalized_benders/run.py:loop"

--8<-- "examples/generalized_benders/run.py:steps"

run = decompose(sources)
show(run)
```
<!-- fmt: on -->

The integer master stops the loop once the bounds meet. The master can run on
Gurobi too, with `decompose(sources, 'gurobi')`.

## Checking against the whole model

[The whole model is the oracle](../about/decomposition.md#the-whole-model-is-the-oracle)
lists the checks. Four apply here. The fifth does not, since the answer is
one capacity and the operation at it, which the third check solves in the
whole model:

<!-- fmt: off -->
```python exec="true" source="material-block" result="text" session="generalized-benders" workdir="examples"
from mathspec import to_spec

--8<-- "examples/generalized_benders/run.py:checks"

slack = 1e-6 * truth
print(f'decomposed {run.steps[-1].upper:.2f}, whole model {truth:.2f}')
print('every bound brackets the whole model:', all(s.lower - slack <= truth <= s.upper + slack for s in run.steps))
print(f'whole model with cap fixed at the decomposed capacity: {pinned(sources, run.capacity):.2f}')
print(f'highest cut at the whole model capacity: {highest_cut(run, built):.2f}')
print(f'operating cost there:                    {operating_cost(sources, built):.2f}')
```
<!-- fmt: on -->

## How long it takes

`python examples/generalized_benders/run.py --timings` solves the whole model
and runs the loop at each number of lines, and splits each run's time by
specsolve's own clocks:

--8<-- "examples/generalized_benders/timings.md"

The loop does not overtake the whole model at any size measured: at 8 lines
the whole model takes 0.087 s and the loop 10.578 s. Building takes 5.759 s of
the loop's time, because each step loads the subproblem into a new Gurobi
model.

## What the loop leaves to you

[What specsolve leaves to you](../about/decomposition.md#what-specsolve-leaves-to-you)
applies to every method. This one adds three things:

- **The subproblem has to be feasible at every capacity.** A solve with a
  quadratic row returns no certificate of infeasibility, so there is no
  feasibility cut. Here each town's own energy keeps the subproblem feasible.
- **The subproblem has to be convex.** A cut is valid only where the
  subproblem's cost is convex in capacity. A nonconvex quadratic row loads
  and solves, but with `QCPDual` set Gurobi refuses it at the solve. mathspec
  refuses any term above degree 2
  ([limits](https://mathspec.readthedocs.io/en/latest/about/limits/#what-mathspec-refuses)).
- **The subproblem loads again at every step.** `cap_hat` multiplies a
  variable in a quadratic row, and a quadratic row is loaded whole, so each
  step starts a new Gurobi model.
