# Change it and solve again

Ask the model from [Your data](tables.md) what-if questions, and let the
solver keep its model between them. Every block runs from the `examples/`
folder. We start from the sources of the last tutorial:

```python exec="true" source="material-block" session="change" workdir="examples"
import polars as pl

import specsolve as sps

generators = pl.read_csv('tutorial/data/generators.csv')
load = pl.read_csv('tutorial/data/load.csv')
sources = {
    'generator': generators['generator'],
    'snapshot': load['snapshot'],
    'p_max': generators.select('generator', value='p_max'),
    'cost': generators.select('generator', value='cost'),
    'load': load,
}
```

## Build once

[`build`](reference/api.md#run-a-spec) keeps the model that `solve` throws
away, so you can solve it more than once:

```python exec="true" source="material-block" result="text" session="change" workdir="examples"
model = sps.build('dispatch.yaml', sources)
print(model.solve().objective)
```

The answer is 10500, as before.

## New numbers

How much would more wind save? `update` puts new numbers on the model the
solver holds. We try four wind capacities:

```python exec="true" source="material-block" result="text" session="change" workdir="examples"
rows = []
for wind in (80.0, 120.0, 160.0, 200.0):
    p_max = pl.DataFrame({'generator': ['wind', 'solar', 'gas'], 'value': [wind, 0.0, 200.0]})
    rows.append({'wind': wind, 'objective': model.update({'p_max': p_max}).solve().objective})

print(pl.DataFrame(rows))
```

Each step of 40 saves less than the one before, because more of the wind is
left over when the load is low.

`diagnostics` counts what the model did:

```python exec="true" source="material-block" result="text" session="change" workdir="examples"
after_numbers = model.metrics()
print(f'{after_numbers.solver_instances} solver instance, {after_numbers.solves} solves')
```

The solver loaded the model once and solved it five times. The answer is the
one a new `solve` gives:

```python exec="true" source="material-block" result="text" session="change" workdir="examples"
fresh = sps.solve('dispatch.yaml', sources | {'p_max': p_max})
print(fresh.objective)
```

## More snapshots

Now solve two days. The `snapshot` labels and the `load` grow to eight rows,
and the capacity goes back to the data:

```python exec="true" source="material-block" result="text" session="change" workdir="examples"
two_days = pl.DataFrame({'snapshot': range(8), 'value': 2 * load['value'].to_list()})

longer = model.update({'snapshot': two_days['snapshot'], 'load': two_days, 'p_max': sources['p_max']}).solve()
after_more = model.metrics()

print(longer.objective)
print(f'{after_more.solver_instances} solver instance, {after_more.solves} solves')
```

Two days cost twice one day. New snapshots add rows and columns, and the
solver takes them into the model it has loaded.

Going back to one day takes rows and columns away, so the solver loads the
model a second time:

```python exec="true" source="material-block" result="text" session="change" workdir="examples"
model.update({'snapshot': load['snapshot'], 'load': load}).solve()
after_fewer = model.metrics()

print(f'{after_fewer.solver_instances} solver instances, {after_fewer.solves} solves')
```

The solve still [carries on from the last](howto/warm-start.md#carry-on-from-the-solve-before).

## Next

In [the next tutorial](sweep.md) you solve a model too large for one solve,
a window at a time.
