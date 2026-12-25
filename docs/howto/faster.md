# Making a solve faster

How to solve a model that takes too long, and what each way costs.
[Find where the time goes](timings.md) first, then try the ways in the order
of the table below: the first ones keep the answer, the later ones change it.

## The ways

| Way | Keeps the optimum | What it costs |
|---|---|---|
| [Keep the model loaded](#keep-the-model-loaded) | yes | only data that leaves every `where:` and label as it was |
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

An `update` that changes which coordinates a `where:` keeps, or adds a label,
builds again. The solver stays loaded where the build only added constraint
rows, such as a new cut, and takes the new rows; any other change of rows or
columns loads it again.
[Change it and solve again](../change.md) shows the loop and how to check
that it stays loaded.

A serial [`solve_over`](../sweep.md) keeps one model loaded for you. Each
slice after the first updates it with the tables the axis cut. A sweep over
labels whose slices have the same rows builds once where that update is a
[linear update](#which-updates-are-fast).

## Which updates are fast

An `update` does as little work as its change allows. The kinds, fastest
first:

| The update | For example | What it does |
|---|---|---|
| **Linear update** | `cap` in `p <= cap * avail` | computes the new numbers, and sends the solver the ones that moved |
| Any other new numbers | `eff` in `p / eff` | builds the model, and puts its numbers on the loaded solver |
| **New labels** | a new cut | computes the rows of the new labels, and adds them to the loaded solver |
| Other new constraint rows | a cut that reads a mapping | builds the model, and adds the rows to the loaded solver |
| Other rows or columns | `on` in `where: on > 0`, or a new column | builds the model, and loads the solver again |

An update of the second kind also loads the solver again where it changes a
coefficient of a quadratic constraint, or where a linear update before it
changed a coefficient.

In a linear update, each number of the model is a base plus a factor times the
new value. The first update of a parameter works out the bases and factors.
Every later one only multiplies and adds.

**Linear means linear in the parameters you pass, together.** The bound
`cap * avail` is linear in `cap` and linear in `avail`, so an update of either
one is a linear update. An update of both at once is not. The variables do not
matter here: a model with integer variables has linear updates too.

The one exception is an objective term with no variable in it. It can multiply
two parameters you pass, or one by itself, as `rho * xbar * xbar` does. Write
`xbar * xbar` there, since `xbar ** 2` is a power.

Two rewrites make an update linear:

- **Pass the inverse of a divisor.** Write `p * per_eff` for `p / eff`, and
  pass `1 / eff` as `per_eff`.
- **Pass a product as one parameter.** Write `p <= limit` for
  `p <= cap * avail`, and pass `cap * avail` as `limit`.

You can also update `cap` and `avail` one after the other. Each update then
works out its bases and factors again. Counted until the solver has the new
numbers, that is faster than a build and slower than a later linear update.

A linear update gives a parameter a value at each row it had. The rows can come
in another order, and whole numbers can replace floats. These updates build:

- a dimension, a mapping, or a parameter with other rows than before
- a parameter with rows left out or filled by `missing:`
- a parameter that a `where:`, a `cases:` condition or an `assumptions:` entry
  reads
- a parameter in a divisor, a power or a quadratic constraint, or one that
  multiplies two variables

An update of new labels adds labels after the last of one dimension, with
the values of the parameters over it at them. Its data is read and checked as
a build reads it, and the rows are computed from the rows the first label
has. So the dimension has a label already, and a new label can only add rows
like the others':

- only parameters and constraints are over the dimension: no variable, no
  mapping and no member
- each constraint over it has a row at every coordinate, and reads the
  dimension at the row's own label, with no shift or window along it
- no `where:`, `cases:` condition, objective or other constraint reads it
- the model is linear in the parameters over it, and has no quadratic
  constraint

Any other new label builds.

A polars `DataFrame`, a column or a number is compared with the one you passed
before, which costs least. A file path, a `LazyFrame` or any other source is
read first.

A linear update can give a number that differs in its last bit from the one a
build gives. To see which kind an update was, look for `linear_update` or
`template` in [the steps of the build](timings.md#the-entry-a-build-spends).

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
is one, checked against the whole model.

## Make the model smaller

Representative days instead of a year, fewer nodes or fewer weather years
make a smaller model. That is a different model: it answers a different
question, and nothing tells you how far its answer is from the one you asked
for.
