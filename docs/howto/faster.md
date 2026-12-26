# Making a solve faster

How to solve a model that takes too long, and what each way costs.
[Find where the time goes](timings.md) first, then try the ways in the order
of the table below: the first ones keep the answer, the later ones change it.

## The ways

| Way | Keeps the optimum | What it costs |
|---|---|---|
| [Keep the model loaded](#keep-the-model-loaded) | yes | [some updates](#which-updates-are-fast) build or load again |
| [Start from an earlier answer](#start-from-an-earlier-answer) | yes | can make a solve slower |
| [Build many small models faster](#build-many-small-models-faster) | yes | only below 250,000 columns and rows |
| [Build on one polars thread](#build-on-one-polars-thread) | yes | slows a large model |
| [Accept a gap](#accept-a-gap) | within the gap | the answer is close, not optimal |
| [Relax the integers](#relax-the-integers) | no, a bound | the schedule is fractional |
| [Solve in windows](#solve-in-windows) | no | the windows cannot see past their end |
| [Decompose](#decompose) | within the gap | you write and own the loop |
| [Make the model smaller](#make-the-model-smaller) | no | it answers a different question |

## Keep the model loaded

Build once, then `update` and solve. The solver keeps the model, and the next
solve skips the build:

```python
model = sps.build('dispatch.yaml', sources)
for numbers in steps:
    result = model.update(numbers).solve()
```

[Change it and solve again](../change.md) shows the loop and how to check
that the model stays loaded.

### Which updates are fast

An `update` does only the work its change asks for, one variable, constraint or
objective at a time. The kinds, fastest first:

| The update changes | For example | The build | The solver |
|---|---|---|---|
| **Numbers** | `cap` in `p <= cap * avail` | writes the new numbers in | stays loaded, and takes the numbers that changed |
| **A divisor or a power** | `eff` in `p / eff` | builds the entry again | stays loaded, and takes the numbers that changed |
| **A dimension that gains labels** | a new cut | builds the added rows and columns | stays loaded, and takes what was added |
| **More rows or columns** | `on` in `where: on > 0`, now true at more units | builds the entries it changes | stays loaded, and takes what was added |
| **Fewer or other rows or columns** | `on` in `where: on > 0`, now false at some units | builds the entries it changes | loads the model again |

The first update of a parameter works out how the model's numbers follow from
its values. Every later one only multiplies and adds.

**Two parameters of one update can be multiplied together** where no variable
stands beside them, as in `p <= cap * avail` or `rho * xbar * xbar`. In
`cap * avail * p`, an update of either one is fast and an update of both
builds.

To get a faster kind:

- **Pass the inverse of a divisor.** Write `p * per_eff` for `p / eff`, and
  pass `1 / eff` as `per_eff`.
- **Write a square as a product**, `xbar * xbar` for `xbar ** 2`.
- **List the rows of a table in the order you passed them before.** Rows in
  another order build the entries that read the table.
- **Add labels after the ones there were**, with their rows at the end of each
  table ([`Model.update`](../reference/api.md#specsolve.types.Model.update)).
  Pass those tables in memory: a path or a `LazyFrame` is read whole.
  Only the added rows and columns are built where the dimension is not
  `ordered:`, no other dimension refers to it, each sum over it is of variables
  over it, and the model has no quadratic constraint. Otherwise the entries
  over it are built again, as they are where a parameter over it was passed as
  one number.

A coefficient that becomes zero, as the availability of a solar plant does at
night, is a new number like any other. A window that moves to as many other
labels keeps the solver loaded where the model has the same rows and columns
there. A new coefficient in a quadratic constraint loads the model again, and
so does an added row or column in a model with sets or a quadratic constraint,
and an added column in one with a quadratic objective. An update that adds rows
or columns also loads the model again where a coefficient that was there becomes
zero or stops being zero, or where more than one in 16 changes, and so can the
updates after it. An LP
that is loaded again starts from the basis the last solve ended on, if the
solver left one and the solve has the same solver and options.

To see which kind an update was, read
[the steps of its build](timings.md#the-entry-a-build-spends).

## Start from an earlier answer

Each solve in a loop starts from the one before, by default. That is usually
faster, and on some models much slower, because a solver that carries on skips
its presolve. [Starting from an earlier answer](warm-start.md) has the
measurements and shows how to time both ways.

## Build many small models faster

specsolve builds a model of at most 250,000 columns and 250,000 rows on
polars' in-memory engine. To move the rest of a process onto it too, such as a
sweep of many small models and your own queries:

```python
import polars as pl

pl.Config.set_engine_affinity('in-memory')
```

`POLARS_ENGINE_AFFINITY=in-memory` in the environment does the same, and the
workers of a [parallel sweep](parallel.md) inherit it.

## Build on one polars thread

A small model can build faster on one polars thread, and a large model builds
slower. Polars reads the setting when it is imported, so set it in the
environment, or in `os.environ` before the first import of polars or
specsolve:

```bash
POLARS_MAX_THREADS=1 python solve.py
```

The numbers that follow are rough estimates from one 4-core machine. One
thread saved about a quarter of the build time up to 20,000 variables, and
about a tenth from 100,000 to 200,000. At 1,000,000 variables the build took
half as long again
([#2016](https://github.com/fluxopt/specsolve/pull/2016)). On 2 cores, one
thread saved nothing
([#2017](https://github.com/fluxopt/specsolve/pull/2017)). For the best
setting for your model, time both settings on the machine that runs it, each
in a process of its own.

The workers of a [parallel sweep](parallel.md) inherit the setting. It changes
polars only, and the solver keeps its own threads.

## Accept a gap

A MIP solver proves its answer optimal by closing a gap between the answer and
a bound. Most of the time can go into the last part. Stop at 1%:

```python
result = sps.solve('commitment.yaml', sources, solver_options={'mip_rel_gap': 0.01})
```

The option names are the solver's own; [Choosing a solver](solvers.md) shows
how to pass them. The answer is within 1% of the optimum, and it can be a
different schedule.

The record keeps how close the solve got, also when a time limit stopped it:

```python
result.record.optimality_gap  # 0.0083: within 0.83% of the optimum
result.record.dual_bound  # the bound the solver proved, the constant included
```

`optimality_gap` is `|objective - dual_bound| / |objective|`, one formula for every
solver. Both are `None` where the solver proved no bound:

- a model with no integer variable and no special ordered set, unless Gurobi
  searched it because it is quadratic and not convex
- a HiGHS solve with `solve_relaxation`, which skips the search for integers
- an Xpress solve that a limit stopped before its first solution

On HiGHS and Gurobi, a solve that a limit stopped before its first solution
keeps the bound it proved, and has no gap.

## Relax the integers

Make the integer variables continuous. The model is then an LP, which solves
faster and has prices:

```python
from mathspec import to_spec

relaxed = to_spec('commitment.yaml').to_dict()
relaxed['variables']['on'] |= {'domain': 'continuous', 'bounds': {'lower': 0, 'upper': 1}}
```

The answer is a lower bound on the cost, not a schedule: a generator can be a
third on. To get prices for the integer answer instead, see
[Prices from a MIP](fix-relax-remove.md#prices-from-a-mip).

## Solve in windows

Solve a long run of snapshots one window at a time. Each window stays the
same size, however many snapshots there are:

```python
sweep = sps.solve_over(
    'storage.yaml',
    sources,
    sps.EachWindow('snapshot', horizon=24, lookahead=12, carry={'soc_initial': 'soc'}),
)
```

A window cannot see past its end, so the schedule costs more than one solve.
A lookahead buys that back, and makes each window larger. The windows run one
after the other, because each one starts where the one before stopped.
[A model too large for one solve](../sweep.md) shows both.

## Decompose

A model that is large because of one part, such as dispatch under an
investment choice, can be split into a small master and a large subproblem.
The answer has a gap that you choose, so stop at 1% and the answer is within
1%. specsolve gives no driver for it, so you write the loop.
[The Benders example](https://github.com/fluxopt/specsolve/blob/main/examples/benders/README.md)
is one, checked against the whole model. Append each cut's rows to the tables
the master has: `update` then builds the new cut alone and adds it to the
loaded solver.

## Make the model smaller

Representative days instead of a year, fewer nodes or fewer weather years
make a smaller model. That is a different model: it answers a different
question, and nothing tells you how far its answer is from the one you asked
for.
