# Solving a model with many blocks by column generation

For a modeller whose model chooses among more ways to fill a block than can be
listed. Column generation reaches the LP optimum over all of them and adds only
the ways that pay. Which method suits which model is on
[Decomposing a model](../about/decomposition.md).

Every block runs from the `examples/` folder. The code is
`examples/column_generation/run.py`, which the test suite runs too.

## The whole model

The model is a cutting-stock problem: cut stock rolls 100 wide into the pieces
customers ordered, and use as few rolls as possible. A pattern is one way to cut
a roll, such as `36+36+28`. `master.yaml` chooses how many rolls to cut to each
pattern, so that every item's demand is covered:

??? note "column_generation/master.yaml"

    ```yaml
    --8<-- "examples/column_generation/master.yaml"
    ```

`pattern` takes its labels from data, and `pieces` says how many pieces of each
item a pattern yields. The whole model is this spec over every pattern that
fits on a roll. `instance(0)` draws five items, and `every_pattern` lists the
patterns:

??? note "The instance and the whole model, from run.py"

    <!-- fmt: off -->
    ```python exec="true" source="material-block" session="column-generation" workdir="examples"
    import bisect
    import math
    import random
    from collections.abc import Mapping
    from typing import NamedTuple

    import polars as pl
    from mathspec import to_spec

    import specsolve as sps

    MASTER = to_spec('column_generation/master.yaml')
    PRICING = to_spec('column_generation/pricing.yaml')

    --8<-- "examples/column_generation/run.py:instance"

    --8<-- "examples/column_generation/run.py:whole"
    ```
    <!-- fmt: on -->

```python exec="true" source="material-block" result="text" session="column-generation" workdir="examples"
case = instance(0)
with full_master(case) as whole:
    truth = whole.objective
print(case)
print(f'{len(every_pattern(case))} patterns, LP optimum {truth:.4f}')
```

This LP optimum is the oracle the loop has to reach.

## The pieces

The restricted master is `master.yaml` itself over some of the patterns.
Holding the other patterns at zero rolls is what makes its optimum an upper
bound on the whole model's.

The pricing problem finds the most valuable pattern at the master's duals:

??? note "column_generation/pricing.yaml"

    ```yaml
    --8<-- "examples/column_generation/pricing.yaml"
    ```

`price` is a parameter here, supplied by the master's duals of `cover`, and
`pieces` is the column the master does not have yet. It is an integer
knapsack, solved as a mixed-integer program.

## Pricing a column

`price` puts the duals on the pricing problem and reads the pattern back. Its
reduced cost is one roll less what its pieces are worth at the duals:

<!-- fmt: off -->
```python exec="true" source="material-block" result="text" session="column-generation" workdir="examples"
--8<-- "examples/column_generation/run.py:price"


with sps.solve(MASTER, master_sources(case) | columns(starting_patterns(case))) as first:
    duals = first.dual('cover')
with sps.build(PRICING, pricing_sources(case, duals)) as pricing:
    pattern, reduced_cost = price(pricing, duals)
print(duals)
print(f'{label(pattern)}: reduced cost {reduced_cost:+.4f}')
```
<!-- fmt: on -->

The master starts from one pattern per item. At its duals, `36+36+28` costs a
third of a roll less than its pieces are worth, so adding it reduces the
master's objective.

## The loop

The loop solves the restricted master, prices its duals and adds the pattern
found, until no pattern has a negative reduced cost. A new pattern is a new
label of `pattern` and new rows of `pieces`, passed to
[`update`](../reference/api.md#specsolve.types.Model.update):

<!-- fmt: off -->
```python exec="true" source="material-block" result="text" session="column-generation" workdir="examples"
--8<-- "examples/column_generation/run.py:loop"


run = generate(case)
table = pl.DataFrame([step._asdict() for step in run.steps]).select('restricted', 'bound', 'reduced_cost')
print(table.with_columns(gap=(pl.col('restricted') - pl.col('bound')) / pl.col('restricted')).with_row_index('step'))
```
<!-- fmt: on -->

The restricted objective is the upper bound and Farley's bound the lower. They
meet at the step where no pattern pays.

## Checking against the whole model

The checks are those of
[the whole model is the oracle](../about/decomposition.md#the-whole-model-is-the-oracle).
A column takes the place of a cut, so the cut check becomes two. Every pattern
the loop added fits on a roll. At the last duals, no pattern of the whole model
has a negative reduced cost.

<!-- fmt: off -->
```python exec="true" source="material-block" result="text" session="column-generation" workdir="examples"
--8<-- "examples/column_generation/run.py:checks"


final = run.steps[-1].restricted
print(f'objective: {final:.4f} against {truth:.4f}, {abs(final - truth) / truth:.1e} relative')
print(f'bounds: every upper bound >= the optimum, {all(s.restricted >= truth - 1e-6 for s in run.steps)}')
print(f'bounds: every lower bound <= the optimum, {all(s.bound <= truth + 1e-6 for s in run.steps)}')
with pinned(case, run.rolls) as fixed:
    print(f'decision: the rolls chosen, fixed in the whole model, cost {fixed.objective:.4f}')
    print(f'rows: the rolls chosen meet every row of the whole model, {fixed.has_primal}')
every = every_pattern(case)
print(f'columns: every pattern added fits on a roll, {all(p in every for p in run.patterns)}')
print(f'columns: the least reduced cost at the last duals is {reduced_costs(case, run.duals)["value"].min():+.4f}')
```
<!-- fmt: on -->

## How long it takes

The table compares the whole model with column generation on seed 0, at a
ladder of item counts. The whole model enumerates every pattern and solves
its LP. Above 5,000,000 patterns it is not built, and its row gives the count
instead. Column generation runs the loop to the LP optimum, then solves the
integer plan over the patterns it found. `build` includes the master's
rebuild at every step:

--8<-- "examples/column_generation/timings.md"

The whole model is faster at every size measured: 0.739 s against 16.963 s at
40 items. The solver takes 14.167 s of the loop there, and building 2.446 s.
The whole model grows faster than the loop's master: from 20 to 40 items it
goes from 1,662 patterns to 39,943, and the master from 61 to 148. At 160
items it would have 24,729,018 patterns, and the loop never lists them.

## What the loop leaves to you

**Each step rebuilds the master.** A new pattern renumbers the master's columns,
so `update` builds it again and loads a new solver. The pricing problem changes
only `price`, and keeps its solver:

```python exec="true" source="material-block" result="text" session="column-generation" workdir="examples"
for name, seen in (('master', run.master), ('pricing', run.pricing)):
    print(f'{name}: {seen.solves} solves, {seen.solver_instances} solver instance(s)')
```

[#1677](https://github.com/fluxopt/specsolve/issues/1677) measures that rebuild
(B2) and names what it costs column generation (D1).

**An integer answer is not proven optimal.** The loop proves the LP optimum.
The last restricted master solved with integer rolls gives a plan, and the
integer optimum may need a pattern the LP never priced:

<!-- fmt: off -->
```python exec="true" source="material-block" result="text" session="column-generation" workdir="examples"
--8<-- "examples/column_generation/run.py:integer"


with in_whole_rolls(case, run.patterns) as plan:
    print(f'{plan.objective:.0f} rolls, against at least {math.ceil(final - 1e-6)} by the LP')
```
<!-- fmt: on -->

Here the plan meets the LP's bound, so this plan is optimal. Where it does not,
proving it needs branch-and-price, which runs inside the solver's search
([#1677](https://github.com/fluxopt/specsolve/issues/1677), C1).

**The rest is the same for every method.** Dropping unused columns,
stabilising the duals and a loop that stalls are on
[Decomposing a model](../about/decomposition.md#what-specsolve-leaves-to-you).
