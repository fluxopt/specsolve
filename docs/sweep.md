# A model too large for one solve

A model over a year can be too large to solve at once. Solve it a window at a
time instead, and see what that costs. Every block runs from the `examples/`
folder.

## The model

`tutorial/storage.yaml` is the first model with two additions. A generator is
either on or off, and gas cannot run below 50 while it is on. A battery
carries its level from one snapshot to the next.

??? note "tutorial/storage.yaml"

    ```yaml
    --8<-- "examples/tutorial/storage.yaml"
    ```

Solve one day. The sources gain `p_min`, `no_load_cost` and the battery's
level at the start, `soc_initial`:

```python exec="true" source="material-block" result="text" session="horizon" workdir="examples"
import polars as pl

import specsolve as sps

generators = pl.read_csv('tutorial/data/generators.csv')
load = pl.read_csv('tutorial/data/load.csv')
fleet = {'generator': generators['generator']} | {
    name: generators.select('generator', value=name) for name in ('p_max', 'cost', 'p_min', 'no_load_cost')
}

result = sps.solve('tutorial/storage.yaml', fleet | {'snapshot': load['snapshot'], 'load': load, 'soc_initial': 0.0})
print(result.objective)
```

## More snapshots make a larger model

Repeat the day to make more snapshots, and build the model without solving
it. [`diagnostics`](reference/api.md#specsolve.types.Model.diagnostics) gives
its size:

```python exec="true" source="material-block" result="text" session="horizon" workdir="examples"
def span(days: int) -> dict:
    hours = days * load.height
    repeated = pl.DataFrame({'snapshot': range(hours), 'value': days * load['value'].to_list()})
    return fleet | {'snapshot': range(hours), 'load': repeated, 'soc_initial': 0.0}


sizes = []
for days in (1, 3, 30, 365):
    with sps.build('tutorial/storage.yaml', span(days)) as model:
        size = model.metrics()
    sizes.append({'days': days, 'columns': size.columns, 'rows': size.rows})
print(pl.DataFrame(sizes))
```

Each day adds 28 columns and 24 rows. A real model has many more generators
and hours than this one, and its solve gets slower as it grows.

## Window by window

A rolling horizon solves the whole of `snapshot` in windows. Here three days
stand in for a year:

```python exec="true" source="material-block" session="horizon" workdir="examples"
three_days = span(3)
```

[`EachWindow`](reference/sweeps.md#the-axes) cuts `snapshot` into windows of
three hours. Each window is the same model over its own snapshots, so the
spec and the sources are the ones a single solve takes. The battery's first
row is written `position(snapshot) == 0`, which is the first snapshot of each
window. The hours a window keeps are its horizon, and `lookahead=0` means a
window sees only its horizon.
[`carry`](reference/sweeps.md#carrying-state-between-slices) copies `soc` at
the last hour of a window's horizon (its horizon end) into the `soc_initial`
of the next:

```python exec="true" source="material-block" result="text" session="horizon" workdir="examples"
windows = sps.solve_over(
    'tutorial/storage.yaml',
    three_days,
    sps.EachWindow('snapshot', horizon=3, lookahead=0, carry={'soc_initial': 'soc'}),
)
print(windows.metrics.select('snapshot_start', 'columns', 'rows'))
```

Each window has 21 columns, however many snapshots there are.

## What a window cannot see

Solve the three days at once, and compare the cost of the two schedules. The
objective of a window counts only that window, so add up what the windows
kept:

```python exec="true" source="material-block" result="text" session="horizon" workdir="examples"
def schedule_cost(sweep: sps.types.Sweep) -> float:
    output = sweep.primal('p').join(generators, on='generator')
    on = sweep.primal('on').join(generators, on='generator')
    return (output['value'] * output['cost']).sum() + (on['value'] * on['no_load_cost']).sum()


whole = sps.solve('tutorial/storage.yaml', three_days)
print(f'one solve {whole.objective:.1f}, windows {schedule_cost(windows):.1f}')
```

The windows cost 12% more. To see why, look at the battery level at the end of
each window:

```python exec="true" source="material-block" result="text" session="horizon" workdir="examples"
print(windows.primal('soc').filter(pl.col('snapshot') % 3 == 2))
```

Every window ends with the battery empty. A window cannot see the hours after
it, so it spends all the stored energy, and the next window needs gas sooner.

## Lookahead

`lookahead` lets each window see hours after its horizon, and solve them
too. Try none, one and three:

```python exec="true" source="material-block" result="text" session="horizon" workdir="examples"
rows = []
for lookahead in (0, 1, 3):
    sweep = sps.solve_over(
        'tutorial/storage.yaml',
        three_days,
        sps.EachWindow('snapshot', horizon=3, lookahead=lookahead, carry={'soc_initial': 'soc'}),
    )
    rows.append(
        {
            'lookahead': lookahead,
            'columns': sweep.metrics['columns'][0],
            'cost': round(schedule_cost(sweep), 1),
        }
    )
print(pl.DataFrame(rows))
```

One hour of lookahead closes most of the gap, and three hours close all of it.
Each hour also makes every window larger. The lookahead that is enough depends
on the model: here, it is how far ahead the battery has to plan.

## Next

These pages go further:

| | |
|---|---|
| [Sweeps and rolling horizons](reference/sweeps.md) | every axis, `carry`, and how a sweep is read |
| [Making a solve faster](howto/faster.md) | the other ways, and what each one costs |
| [Solving many scenarios](howto/scenarios.md) | one model for several sets of data, in one call |
| [Debugging a wrong answer](howto/debug.md) | when a model solves and the number is wrong |
| [Examples](examples/index.md) | every model in the repository |
| [Refactor without changing the answer](refactor.md) | edit a spec, and let a test say whether it still means the same |
