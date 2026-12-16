# Solving a two-stage model with the L-shaped method

For a modeller who chooses capacity once and dispatch in each of several
scenarios. Solve one master over the capacity and one subproblem per
scenario, and reach the optimum of the whole model.
[Decomposing a model](../about/decomposition.md) says which method suits
which model. Every block runs from the `examples/` folder.

## The whole model

The whole model is the port `ports/pypsa_stochastic.yaml`. Capacity `p_nom`
has no `scenario`, and dispatch `p` has one. The objective weights each
scenario's operating cost by its `probability`.

??? note "ports/pypsa_stochastic.yaml"

    ```yaml
    --8<-- "examples/ports/pypsa_stochastic.yaml"
    ```

`instance` draws its data from a seed: three scenarios that differ in load
and probability, and a first capacity to try. Solve it whole:

<!-- fmt: off -->
```python exec="true" source="material-block" result="text" session="lshaped" workdir="examples"
from dataclasses import dataclass, field
from typing import Literal

import numpy as np
import polars as pl
from mathspec import to_spec

import specsolve as sps

MONOLITH = 'ports/pypsa_stochastic.yaml'
SUB = to_spec('lshaped/sub.yaml')
MASTER = to_spec('lshaped/master.yaml')

--8<-- "examples/lshaped/run.py:instance"

sources, start = instance(0)
whole = sps.solve(MONOLITH, sources)
print(f'objective {whole.objective:.2f}, first capacity to try {start}')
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
- **The master is the capacity, and one estimate `theta` per scenario.** It
  has no dispatch. Each optimality cut belongs to one scenario through the
  relation `cut_scenario`, and `at()` picks that scenario's `theta`. The cuts
  are rows of parameter tables, so the master is built once.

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
        print(f'{scenario:4}  optimality   theta >= {cut.const:9.2f} + {cut.slope}')
    else:
        cut = feasibility_cut(scenario, answer, loads[(scenario,)])
        print(f'{scenario:4}  feasibility  {cut.slope} . p_nom <= {cut.const:.2f}')
```
<!-- fmt: on -->

The first capacity serves `s0` and `s1`. In both, one more unit of `base`
saves 213 and one more unit of `peak` saves nothing. It cannot serve `s2`,
and the feasibility cut asks for at least 172 of capacity in total, which is
the peak load of `s2`.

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

Multi-cut closes the gap in 4 steps and single-cut in 6. Multi-cut's master
gains three rows a step rather than one.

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

`tests/test_lshaped_example.py` makes the same checks on ten seeds with HiGHS
and three with Gurobi.

## How long it takes

`python examples/lshaped/run.py --timings` times the whole model and both
variants of the loop at a ladder of sizes, by specsolve's own clocks, and
writes this table. A size is the number of scenarios. `build` holds every
model's load, tidy, attach, build and handoff, and `outside specsolve` the
cut arithmetic and the joins in `run.py`.

--8<-- "examples/lshaped/timings.md"

The loop does not overtake the whole model at any size measured. At 12
scenarios the whole model takes 0.020 s and multi-cut 1.014 s. Building the
13 models takes 0.782 s of multi-cut's 1.014 s, and the solver 0.022 s.

## What the loop leaves to you

The rest is listed in [the hub](../about/decomposition.md#what-specsolve-leaves-to-you).

- **The scenarios are solved one after another.** They are independent
  within a step, so they can run at once.
- **The master grows by one row per scenario per step.** With many
  scenarios, single-cut keeps the master small and takes more steps.
- **Gurobi gives a feasibility cut only when asked.** `decompose` passes
  `{'InfUnbdInfo': 1}` to it, and HiGHS needs nothing.
- **The first capacity is yours.** A capacity that serves every scenario
  gives an upper bound at the first step.
