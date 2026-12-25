# Solving a two-stage model with the L-shaped method

For a modeller who buys capacity once, in whole modules, and dispatches it in
each of several scenarios. Solve one small integer master over the capacity
and one linear subproblem per scenario, and reach the optimum of the whole
mixed-integer model.
[Decomposing a model](../about/decomposition.md) says which method suits
which model. Every block runs from the `examples/` folder.

## The whole model

The whole model is `lshaped/whole.yaml`, the port
`ports/pypsa_stochastic.yaml` with capacity bought in modules. `modules` is
an integer, and capacity `p_nom` is the modules times their size. Neither
has a `scenario`, and dispatch `p` has one. The objective weights each
scenario's operating cost by its `probability`.

??? note "lshaped/whole.yaml"

    ```yaml
    --8<-- "examples/lshaped/whole.yaml"
    ```

`instance` draws its data from a seed: scenarios that differ in load and
probability, eight generators with their module sizes, and a first capacity
to try. Solve it whole, with a MIP gap of 0 so that its optimum is exact:

<!-- fmt: off -->
```python exec="true" source="material-block" result="text" session="lshaped" workdir="examples"
from dataclasses import dataclass, field
from typing import Literal

import numpy as np
import polars as pl
from mathspec import to_spec

import specsolve as sps

MONOLITH = 'lshaped/whole.yaml'
SUB = to_spec('lshaped/sub.yaml')
MASTER = to_spec('lshaped/master.yaml')

--8<-- "examples/lshaped/run.py:instance"

sources, start = instance(0)
whole = sps.solve(MONOLITH, sources, solver_options={'mip_rel_gap': 0.0})
print(f'objective {whole.objective:.2f}')
print(f'first capacity to try {start}')
```
<!-- fmt: on -->

## The pieces

??? note "lshaped/sub.yaml"

    ```yaml
    --8<-- "examples/lshaped/sub.yaml"
    ```

??? note "lshaped/master.yaml"

    ```yaml
    --8<-- "examples/lshaped/master.yaml"
    ```

- **The subproblem is one scenario's dispatch.** `p_nom` is the parameter
  `p_nom_hat` here, supplied by the master, and `scenario` is gone.
  [`build_slice`](../reference/sweeps.md#building-one-slice) with
  `EachLabel('scenario')` cuts each scenario's `load` out of the whole
  model's sources.
- **The master is the integer capacity, and one estimate `theta` per
  scenario.** It keeps `modules` and `whole_modules`, and has no dispatch. It
  is the only integer program in the loop. Each optimality cut belongs to one
  scenario through the mapping `cut[scenario]`, and `at()` picks that
  scenario's `theta`. The cuts are rows of parameter tables, so the master
  is built once.

## Reading a cut

Solve each scenario at the first capacity. A scenario that can be served
gives an optimality cut from the duals of `within_capacity`. A scenario that
cannot gives a feasibility cut from
[`dual_ray`](../reference/api.md#specsolve.types.Result.dual_ray):

<!-- fmt: off -->
```python exec="true" source="material-block" result="text" session="lshaped" workdir="examples"
--8<-- "examples/lshaped/run.py:cuts"

loads = sources['load'].partition_by('scenario', as_dict=True, include_key=False)
for scenario, model in subproblems(sources, start).items():
    answer = model.solve()
    if answer.has_primal:
        cut = optimality_cut(scenario, answer, start)
        priced = {g: v for g, v in cut.slope.items() if v}
        print(f'{scenario}  optimality   theta >= {cut.const:.2f} + {priced} . p_nom')
    else:
        cut = feasibility_cut(scenario, answer, loads[(scenario,)])
        print(f'{scenario}  feasibility  {cut.slope} . p_nom <= {cut.const:.2f}')
```
<!-- fmt: on -->

The first capacity, 139 in total, serves `s0`. Its cut says that one more
unit of `g0`, the cheapest to run, saves 520 there. One more unit of `g7`,
the dearest, saves nothing. It cannot serve `s1` or `s2`. Their
feasibility cuts ask for at least 152 and 172 of capacity in total, which are
their peak loads.

## The loop

A step solves every scenario at the master's last capacity, appends the cuts,
and solves the master again. Multi-cut appends one optimality cut per
scenario. Single-cut runs the same master with one label in `scenario`, the
expectation, and appends one cut weighted by probability. Single-cut adds no
optimality cut until every scenario is served.

<!-- fmt: off -->
```python exec="true" source="material-block" result="text" session="lshaped" workdir="examples"
--8<-- "examples/lshaped/run.py:loop"

multi = decompose(sources, start, 'multi')
single = decompose(sources, start, 'single')
report(multi)
report(single)
```
<!-- fmt: on -->

Multi-cut closes the gap in 5 steps and single-cut in 6. At step 0 multi-cut
already has the cut of `s0`, so its lower bound starts at 15294.57 rather
than 12240.00. Multi-cut's master gains three rows a step rather than one.

## Checking against the whole model

This method admits every check in
[the whole model is the oracle](../about/decomposition.md#the-whole-model-is-the-oracle).
Each prints how far it is off:

<!-- fmt: off -->
```python exec="true" source="material-block" result="text" session="lshaped" workdir="examples"
--8<-- "examples/lshaped/run.py:checks"

for run in (multi, single):
    for name, off in check(run, sources).items():
        print(f'{run.cuts}-cut  {name}: off by {off:.1e}')
```
<!-- fmt: on -->

`tests/test_lshaped_example.py` makes the same checks on three seeds with
HiGHS and one with Gurobi.

## How long it takes

`python examples/lshaped/run.py --timings` times the whole model and both
variants of the loop at a ladder of sizes, by specsolve's own clocks, and
writes this table. A size is the number of scenarios. `build` holds every
model's load, tidy, attach, build and handoff, and `outside specsolve` the
cut arithmetic and the joins in `run.py`.

--8<-- "examples/lshaped/timings.md"

The loop does not overtake the whole model at any size measured. At 192
scenarios the whole model takes 2.884 s, multi-cut 17.258 s and single-cut
25.511 s. Building and updating the 193 models takes 8.840 s of multi-cut's
time, and the solver 3.902 s. At 48 scenarios single-cut is the faster
variant, because multi-cut spends 11.136 s in the solver there.

## What the loop leaves to you

The rest is listed in [the hub](../about/decomposition.md#what-specsolve-leaves-to-you).

- **The scenarios are solved one after another.** They are independent
  within a step, so they can run at once.
- **The master grows by one row per scenario per step.** With many
  scenarios, single-cut keeps the master small and takes more steps.
- **The master's MIP gap is 0.** The lower bound is the bound the
  master's search proved, `record.dual_bound`, so it holds at any gap. A
  master stopped at a gap gives a weaker bound, and the bounds can stop
  short of each other.
- **Gurobi gives a feasibility cut only when asked.** `decompose` passes
  `{'InfUnbdInfo': 1}` to it, and HiGHS needs nothing.
- **The first capacity is yours.** A capacity that serves every scenario
  gives an upper bound at the first step.
