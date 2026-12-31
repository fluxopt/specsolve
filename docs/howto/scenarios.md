# Solving many scenarios

How to solve one model for several sets of data in one call, and read the
answers as one table. The reference is
[Sweeps and rolling horizons](../reference/sweeps.md).

## Declare the scenarios

The spec declares `scenario` as a dimension, and every entry that differs from
one scenario to the next is over it. Take `examples/dispatch.yaml`, which knows
no scenarios. A patch puts them in, for a load that differs:

```python exec="true" source="material-block" result="text" session="scenarios"
import mathspec as ms
import polars as pl

import specsolve as sps

by_scenario = ms.override(
    'examples/dispatch.yaml',
    [
        {
            'dimensions': {'scenario': {'dtype': 'str'}},
            'parameters': {'load': {'dims': ['scenario', 'snapshot']}},
            'variables': {'p': {'dims': ['scenario', 'snapshot', 'generator']}},
            'constraints': {'power_balance': {'dims': ['scenario', 'snapshot']}},
        }
    ],
)
```

The expressions stay as they are. A spec of your own can declare `scenario`
in its file instead.

## Solve each scenario on its own

Give the labels of `scenario`, and one load per scenario.
[`EachLabel`](../reference/api.md#specsolve.EachLabel) solves once for each
label:

```python exec="true" source="material-block" result="text" session="scenarios"
generators = pl.read_csv('examples/tutorial/data/generators.csv')
load = pl.read_csv('examples/tutorial/data/load.csv')
sources = {
    'scenario': ['mild', 'cold'],
    'generator': generators['generator'],
    'snapshot': load['snapshot'],
    'p_max': generators.select('generator', value='p_max'),
    'cost': generators.select('generator', value='cost'),
    'load': pl.concat(
        [
            load.with_columns(scenario=pl.lit('mild')),
            load.with_columns(scenario=pl.lit('cold'), value=1.3 * pl.col('value')),
        ]
    ),
}

scenarios = sps.solve_over(by_scenario, sources, sps.EachLabel('scenario'))
print(scenarios.records.select('scenario', 'objective'))
```

A parameter that is not over `scenario` is the same in every scenario. A
scenario without a solution leaves the others solved.

## Read the answers

Every reader adds the `scenario` column:

```python exec="true" source="material-block" result="text" session="scenarios"
gas = scenarios.primal('p').filter(pl.col('generator') == 'gas')
print(gas.pivot(on='scenario', index='snapshot', values='value'))
```

`records` has one row for each scenario. There is no total objective, and a
scenario with an integer variable has no duals.

## Vary more than one table

Put each parameter that differs over `scenario`. Here gas also costs 80 in the
cold scenario:

```python exec="true" source="material-block" result="text" session="scenarios"
with_costs = ms.override(by_scenario, [{'parameters': {'cost': {'dims': ['scenario', 'generator']}}}])
costs = pl.concat(
    [
        sources['cost'].with_columns(scenario=pl.lit('mild')),
        sources['cost'].with_columns(
            scenario=pl.lit('cold'),
            value=pl.when(pl.col('generator') == 'gas').then(80.0).otherwise(pl.col('value')),
        ),
    ]
)
both = sps.solve_over(with_costs, sources | {'cost': costs}, sps.EachLabel('scenario'))
print(both.records.select('scenario', 'objective'))
```

## Change one scenario

Archive the sweep, and pass that archive as `reuse=` when the data changes. Only
the scenarios whose data changed are solved, and the others are read back:

```python
axis = sps.EachLabel('scenario')
sps.solve_over(by_scenario, sources, axis, archive='runs/before')
sps.solve_over(by_scenario, sources | {'load': new_load}, axis, archive='runs/after', reuse='runs/before')
```

A scenario you add is solved too.
[Solving again from changed data](../reference/sweeps.md#solving-again-from-changed-data)
has the rules.

## Solve the scenarios together

[`solve`](../reference/api.md#specsolve.solve) takes the same spec and the same
sources, and solves all scenarios as one model:

```python exec="true" source="material-block" result="text" session="scenarios"
print(sps.solve(by_scenario, sources).objective, scenarios.records['objective'].sum())
```

Nothing ties these scenarios together, so the two agree. They differ where the
model does:

- **A variable that is not over `scenario`**, such as a capacity, is one for all
  scenarios in `solve`. Solved one by one, each scenario has its own.
- **A constraint that sums over the scenarios**, such as one limit on the
  emissions of all of them, has no meaning for one scenario. `EachLabel` refuses
  the model and names the constraint.

## Take the probabilities out

A spec that solves its scenarios together often weighs the cost of running each
one by its probability, and a capacity they share by nothing:

```yaml
objective:
  expression: sum(capital_cost * p_nom) + sum(probability * cost * p)
```

Solved one by one, a scenario of probability 0.3 pays the whole price of a
capacity and 0.3 of the price of running it. So its answer favours capacity
that is cheap to build and dear to run. Give every scenario the weight 1, and
weigh the results after the solve:

```python
alone = sps.solve_over('stochastic.yaml', sources | {'probability': 1.0}, sps.EachLabel('scenario'))
expected = alone.records.join(probability, on='scenario').select(pl.col('objective').dot('value'))
```

## Solve them in parallel

The scenarios do not depend on each other, so they can run on a pool of
workers. Each worker needs the memory of one scenario.
[Running a sweep in parallel](parallel.md) is the recipe.
