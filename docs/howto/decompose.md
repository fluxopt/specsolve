# Solving a model by Benders decomposition

How to solve a model as a master and a subproblem, read the answer as you read
any other, and check it against the whole model. The reference is
[`Benders`](../reference/api.md#specsolve.Benders); the split the loop runs on
is mathspec's
[`benders`](https://mathspec.readthedocs.io/en/latest/reference/decomposition/).

The model below chooses the capacity `cap` of each generator once, then
dispatches `p` in every snapshot. It is
[`examples/benders/monolith.yaml`](https://github.com/fluxopt/specsolve/blob/main/examples/benders/monolith.yaml),
with this data:

```python
import mathspec
import polars as pl

import specsolve as sps

snapshots = [0, 1, 2, 3]
generators = ['wind', 'gas']
sources = {
    'snapshot': snapshots,
    'generator': generators,
    'invest': pl.DataFrame({'generator': generators, 'value': [90.0, 30.0]}),
    'cost': pl.DataFrame({'generator': generators, 'value': [0.0, 25.0]}),
    'load': pl.DataFrame({'snapshot': snapshots, 'value': [40.0, 80.0, 55.0, 95.0]}),
    'avail': pl.DataFrame(
        {
            'snapshot': [s for s in snapshots for _ in generators],
            'generator': generators * len(snapshots),
            'value': [0.9, 1.0, 0.2, 1.0, 0.6, 1.0, 0.1, 1.0],
        }
    ),
}
```

## Check the split

Pick the variables the master decides, and look at what each stage holds
before you solve:

```python
split = mathspec.benders('monolith.yaml', ['cap'])
print(sorted(split.master.constraints))
print(sorted(split.sub.constraints))
print(sorted(split.master.parameters))
```

```text
['feasibility_cuts', 'optimality_cuts']
['balance', 'cap_fixing', 'capacity']
['cap_feasibility_slope', 'cap_optimality_slope', 'feasibility_constant', 'invest', 'optimality_constant', 'recourse_lower']
```

Every constraint reads `p`, so all of them stay in the subproblem, and
`cap_fixing` holds `cap` to the value the master proposes. The master holds
the two kinds of cut, whose rows the loop adds as data, and `invest`, the one
parameter its own objective term reads. `mathspec.benders` refuses a split the
cuts do not describe exactly, such as an integer variable left in the
subproblem, before any data is read.

## Solve

Pass a [`Benders`](../reference/api.md#specsolve.Benders) as `decomposition=`:

```python
benders = sps.Benders(first_stage=['cap'], lower_bound=0, max_steps=50)
result = sps.solve('monolith.yaml', sources, decomposition=benders)
print(result.termination_condition, result.objective)
print(result.primal('cap').to_dicts())
```

```text
optimal 9600.0
[{'generator': 'wind', 'value': 0.0}, {'generator': 'gas', 'value': 95.0}]
```

`lower_bound` is a bound the subproblem's objective cannot fall below: `0`
here, because it is a cost. The master starts from it, and a subproblem
objective below it is refused. `max_steps` caps the loop, which answers
`iteration_limit` with the best first stage found if it does not converge.
`solve_over` takes `decomposition=` the same way, one loop per slice.

## Read how it ended

```python
row = result.decomposition_record
print(row.converged, row.steps, row.lower, row.upper, row.gap)
```

```text
True 2 9600.0 9600.0 0.0
```

The loop took a feasibility cut and an optimality cut, and stopped when the
bounds met. The answer has no duals unless you pass `duals='subproblem'`, as a
mixed-integer answer has none.

## Check it against the whole model

```python
whole = sps.solve('monolith.yaml', sources)
print(whole.objective)
print(whole.primal('cap').to_dicts())
```

```text
9600.0
[{'generator': 'wind', 'value': 0.0}, {'generator': 'gas', 'value': 95.0}]
```

The same objective and the same capacity. Solving the whole model is the check
whenever it still fits in memory.

## Archive and run it again

```python
result = sps.solve('monolith.yaml', sources, decomposition=benders, archive='run')
back = sps.read_archive('run')
print(back.decomposition == benders)
print(sps.solve(back.spec, back.sources, decomposition=back.decomposition).objective)
```

```text
True
9600.0
```

The archive is laid out as any other, plus one row of how the loop ran. To run
the master on another solver than the call's, pass `solver_name_master=` and
`solver_options_master=` together;
`back.decomposition_record.solver_master` reads what it ran on.

To see the loop itself, step by step, read
[the hand-written loop](https://github.com/fluxopt/specsolve/blob/main/examples/benders/README.md).
