# Column generation, as evidence

This folder shows that the language can express Dantzig–Wolfe decomposition
solved by column generation, and that the loop reaches the right answer. It is
for anyone pricing columns over specsolve, or asking what a driver for it would
cost.

**specsolve ships no decomposition driver.**
[#596](https://github.com/fluxopt/specsolve/issues/596) settled that the loop is
the caller's, and [`run.py`](run.py) writes it out.

## The instance

The cutting-stock problem of Gilmore and Gomory: cut stock rolls 100 wide into
the pieces customers ordered, and use as few rolls as possible. A **pattern** is
one way to cut a roll, such as `36+31+31`. The master chooses how many rolls to
cut to each pattern; a pricing problem finds the next pattern worth adding.

| item | width | demand |
| ---- | ----- | ------ |
| `45` | 45    | 97     |
| `36` | 36    | 610    |
| `31` | 31    | 395    |
| `14` | 14    | 211    |

This is Chvátal's instance, whose LP optimum is 452.25. It was chosen over unit
schedules priced against a demand balance for two reasons. Every pattern that
fits on a roll can be listed, 37 of them, so the oracle is the same master over
all of them. And the pricing problem is the textbook integer knapsack, so the
example has one moving part.

## The master, where a column is data

```yaml
dimensions:
  item: {dtype: str}
  pattern: {dtype: str}
parameters:
  demand: {dims: [item]}
  count:
    dims: [pattern, item]
    missing: 0
variables:
  rolls:
    dims: [pattern]
    bounds: {lower: 0}
constraints:
  cover:
    dims: [item]
    expression: sum(count * rolls, over=pattern) >= demand
objective:
  sense: minimize
  expression: sum(rolls)
```

**`pattern` takes its labels from data.** A pattern is a label of `pattern` and
its rows in `count`, so adding a column appends a label and a few rows, and no
YAML is written. `missing: 0` lets a pattern list only the items it cuts.

The master that holds only some patterns is the **restricted master**. Its LP
objective is an upper bound on the master over every pattern, because it is
that master with the other columns held at zero.

## The pricing problem, where a dual is data

The duals of `cover` value each item. A pattern pays for itself when its pieces
are worth more than the one roll it uses, which is a negative reduced cost
`1 - Σ price · pieces`. The best such pattern is an integer knapsack:

```yaml
dimensions:
  item: {dtype: str}
parameters:
  width: {dims: [item]}
  roll_width: {dims: []}
  price: {dims: [item]}
variables:
  pieces:
    dims: [item]
    domain: integer
    bounds: {lower: 0}
constraints:
  fits:
    dims: []
    expression: sum(width * pieces) <= roll_width
objective:
  sense: maximize
  expression: sum(price * pieces)
```

`price` is the table `dual('cover')` returns, `(item, value)`, passed through
unchanged. The knapsack is a mixed-integer program, and HiGHS solves it.

## The loop

The loop in `run.py`, without the bookkeeping that prints each step:

```python
with (
    sps.build(MASTER, MASTER_SOURCES | columns(patterns)) as master,
    sps.build(PRICING, PRICING_SOURCES | {'price': zero}) as pricing,
):
    for _ in range(limit):
        restricted = master.solve()
        duals = restricted.dual('cover')

        priced = pricing.update({'price': duals}).solve()
        pattern = {item: round(n) for item, n in priced.primal('pieces').iter_rows() if round(n)}
        if 1.0 - priced.objective >= -TOLERANCE:
            break
        patterns.append(pattern)
        master.update(columns(patterns))
```

The loop starts from one pattern per item, as many of that item as fit. It
stops when the best pattern has no negative reduced cost, which proves the
restricted master's LP optimal over every pattern.

Each step also yields Farley's lower bound, the restricted objective divided by
the knapsack's optimum: a roll is worth at most that much at the current duals.
The two bounds meet when the loop stops.

## Running it

```bash
pixi run python examples/column_generation/run.py
```

```text
every pattern that fits: 37, their master LP: 452.2500

  step 0  restricted LP  515.3095  bound  400.7963  adds 36+36+14+14  reduced cost -0.2857
  step 1  restricted LP  485.1667  bound  415.8571  adds 36+31+31     reduced cost -0.1667
  step 2  restricted LP  452.2500  bound  452.2500  no pattern pays

column generation: 452.2500 in 3 steps, 6 of 37 patterns
full master:       452.2500
difference:        0.0e+00 relative
   48.5000 rolls cut to 45+45
  206.2500 rolls cut to 36+36+14+14
  197.5000 rolls cut to 36+31+31

in whole rolls over these patterns: 453, against at least 453 by the LP
the master took 3 solver instance(s) in 3 solves
pricing took 1 solver instance(s) in 3 solves
```

Two priced patterns close the gap. The last restricted master holds 6 of the 37
patterns and reaches the LP over all 37 exactly.

## The check is the undecomposed master

specsolve builds the master over every pattern from the same spec and the same
sources, so that LP is the oracle. `tests/test_column_generation_example.py`
holds the loop to it in four ways:

- **The final objective matches.** The last restricted master equals the full
  master within 1e-6 relative; here the difference is `0.0e+00`.
- **The bounds bracket it at every step.** Each restricted objective is at or
  above the full master's, and each Farley bound at or below it.
- **The decision is optimal and feasible in it.** The full master, with every
  pattern's rolls fixed at the loop's answer and the rest at zero, is feasible
  and costs the optimum. This checks the rolls, not only the number, and holds
  where the optimum is not unique.
- **Every column is valid and none is left to price.** Each pattern pricing
  added is one of the 37 that fit on a roll. At the last duals all 37 have a
  reduced cost of zero or more, and the duals price the demand at the optimum.

## What each step costs

A new pattern is a new label of `pattern`, so `update` renumbers the master's
columns and rebuilds it rather than pushing numbers onto the loaded solver. The
run above shows it: the master took **3 solver instances in 3 solves**, one per
step, while pricing changed only `price` and kept **1 solver instance over 3
solves**.

This is the cost D1 of [#1677](https://github.com/fluxopt/specsolve/issues/1677)
names. Column generation takes many iterations, and each pays the rebuild that
B2 of #1677 measured. This instance needs 3 steps. A real one runs hundreds or
thousands against a master that solves fast, where the rebuild is most of the
bill.

## What the integer plan is

The script solves the last restricted master with `rolls` integer, over the 6
patterns the loop found, and gets 453 rolls. **That is a heuristic, not a proven
optimum**: the integer optimum may need a pattern the LP never priced. Proving
it needs branch-and-price, which runs inside the solver's search and is out of
reach (C1 of [#1677](https://github.com/fluxopt/specsolve/issues/1677)). On this
instance the plan meets the LP's own bound, ⌈452.25⌉ = 453, so here it is
optimal; that is a property of the instance, not of the method.

## What is deliberately absent

Missing is everything that makes column generation survive a real model: dual
stabilisation, several columns per step, column management as the master grows,
and branch-and-price. All of it stays the caller's.
