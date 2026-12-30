# Making a solve faster

How to solve a model that takes too long, and what each way costs.
[Find where the time goes](timings.md) first, then try the ways in the order
of the table below: the first ones keep the answer, the later ones change it.

## The ways

| Way                                                           | Keeps the optimum | What it costs                                               |
| ------------------------------------------------------------- | ----------------- | ----------------------------------------------------------- |
| [Keep the model loaded](#keep-the-model-loaded)               | yes               | [some updates](#which-updates-are-fast) build or load again |
| [Start from an earlier answer](#start-from-an-earlier-answer) | yes               | can make a solve slower                                     |
| [Build on one polars thread](#build-on-one-polars-thread)     | yes               | slows a large model                                         |
| [Accept a gap](#accept-a-gap)                                 | within the gap    | the answer is close, not optimal                            |
| [Relax the integers](#relax-the-integers)                     | no, a bound       | the schedule is fractional                                  |
| [Solve in windows](#solve-in-windows)                         | no                | the windows cannot see past their end                       |
| [Decompose](#decompose)                                       | within the gap    | you write and own the loop                                  |
| [Make the model smaller](#make-the-model-smaller)             | no                | it answers a different question                             |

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

| The update changes                       | For example                                                                        | The build                                                                                         | The solver                                       |
| ---------------------------------------- | ---------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------- | ------------------------------------------------ |
| **Numbers**                              | `cap` in `p <= cap * avail`, `eff` in `p / eff`, `dev` in `dev ** 2`               | writes the new numbers in                                                                         | stays loaded, and takes the numbers that changed |
| **More, fewer or other rows or columns** | a new cut, or `on` in `where: on > 0`, now true at other units                     | builds the entries it changes                                                                     | loads the model again                            |
| **Which coefficients are zero**          | `avail` in `p <= avail * size`, with `size` a variable, for a solar plant at night | writes the new numbers in where one becomes zero, and builds the entry where one stops being zero | loads the model again                            |

To get a faster kind:

- **List the rows of a table in the order you passed them before**, with the
  same types. Rows in another order build the entries that read the table. They
  can also change the last digits of a coefficient summed over several of them,
  which the solver then takes as a new number. The result stays correct.
- **Pass the values in memory**, as a table, a list, an array or a mapping. The
  file at a path is read again at every update that names it.
- **Keep a parameter that changes often out of `where:` and `assumptions:`.**
  Each change of one checks the ones that read it again.

A bound or a constant at zero is a new number like any other. A cost that
becomes zero is too, and one that stops being zero builds the objective. Only a
coefficient that becomes zero, or stops being zero, loads the model again. So
does a new coefficient in a quadratic constraint.

A window that moves to as many other labels puts each new label in the place of
an old one. The build then leaves alone every entry whose numbers are the same
there, unless a condition compares the labels. The solver stays loaded where the
model has the same rows and columns there, and the same coefficients at zero.
Each label both windows have keeps its place in the basis.

**An LP that is loaded again starts from the basis the last solve ended on**, if
the solver left one and the solve has the same solver and options. A model with
integer variables has no basis, so it begins from nothing.

To see which kind an update was, read
[the steps of its build](timings.md#the-entry-a-build-spends).

## Start from an earlier answer

Each solve in a loop starts from the one before, by default. That is usually
faster, and on some models much slower, because a solver that carries on skips
its presolve. [Starting from an earlier answer](warm-start.md) has the
measurements and shows how to time both ways.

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
the master has: `update` then builds that family of cuts alone, and the next
solve of an LP master starts from the last basis.

## Make the model smaller

Representative days instead of a year, fewer nodes or fewer weather years
make a smaller model. That is a different model: it answers a different
question, and nothing tells you how far its answer is from the one you asked
for.
