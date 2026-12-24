# Solving a multi-stage model with SDDP

For a model with many stages and a random input in each, such as a reservoir
under uncertain inflow, this page solves it one stage at a time with
stochastic dual dynamic programming (SDDP) and checks the answer against the
whole model. [Decomposing a model](../about/decomposition.md) says which
method suits which model. Every block runs from the `examples/` folder, and
its code comes from `sddp/run.py`.

## The whole model

A reservoir and a thermal unit meet the load over four stages of three
snapshots. The first stage's inflow is known. Each later stage draws a dry,
normal or wet inflow, with probabilities that do not depend on the stages
before it. Load left unserved costs far more than the thermal unit.

The whole model is one spec over a scenario tree. A `node` is one stage under
one history of inflows, and the mapping `node[parent]` names the node it
follows. A root starts from `level_initial`, and every other node from the
level its parent left.

??? note "sddp/tree.yaml"

    ```yaml
    --8<-- "examples/sddp/tree.yaml"
    ```

`instance` draws the numbers from a seed, and `tree` writes them as the
sources of `tree.yaml`. Its optimum is what the loop has to reach:

<!-- fmt: off -->
```python exec="true" source="material-block" result="text" session="sddp" workdir="examples"
--8<-- "examples/sddp/run.py:imports"
--8<-- "examples/sddp/run.py:data"

STAGE, TREE = to_spec('sddp/stage.yaml'), to_spec('sddp/tree.yaml')
case = instance(0)
with sps.solve(TREE, tree(case, 0, case.level_initial)) as whole:
    truth = whole.objective
print(f'{truth:.4f} over {len(case.outcomes) ** (len(case.load) - 1)} inflow paths')
```
<!-- fmt: on -->

## The pieces

There is one piece, a stage, and each stage of the loop builds it with its own
load.

??? note "sddp/stage.yaml"

    ```yaml
    --8<-- "examples/sddp/stage.yaml"
    ```

It differs from the whole model in three ways:

- **`level_initial` is a parameter**, the level the stage before left, rather
  than the `level_end` of a parent node.
- **`theta` stands in for the stages after it**, and `cost_to_go` bounds it
  from below by cuts. `cut` takes its labels from data, so a cut is a row of
  `cut_const` and `cut_slope`.
- **`outcome` holds every inflow the stage may draw**, weighted by
  `probability`, so one solve is the stage's expected cost.

<!-- fmt: off -->
```python exec="true" source="material-block" result="text" session="sddp" workdir="examples"
--8<-- "examples/sddp/run.py:stage"

print(stage_sources(case, 1)['probability'])
```
<!-- fmt: on -->

## Reading a cut

A cut on stage `t` comes from stage `t + 1` solved from one level. Its
objective is the expected cost from that level, and the duals of `level_open`,
the rows `level_initial` enters, sum to its slope there:

<!-- fmt: off -->
```python exec="true" source="material-block" result="text" session="sddp" workdir="examples"
--8<-- "examples/sddp/run.py:cut"

with sps.build(STAGE, stage_sources(case, 3)) as last:
    for level in (0.0, 50.0, 100.0):
        constant, slope = cut_at(last, level, 'highs')
        print(f'from level {level:5.1f}: theta >= {constant:9.2f} + {slope:7.2f} * level_end')
```
<!-- fmt: on -->

Each slope is what one more unit of water saves the stages after it. The
saving is largest when the reservoir starts empty and shrinks as it fills.

## The loop

Each step draws three inflow paths from a seeded generator. The forward pass
follows each path from the first stage, each stage deciding from its cuts and
handing on the `level_end` of the outcome the path drew. The first stage's
objective is the lower bound. The mean cost of the three paths is an estimate
of the policy's cost, not a bound, so it prints with its standard deviation.
The backward pass then adds one cut to each stage at every level the forward
pass left it at, from the last stage back:

<!-- fmt: off -->
```python exec="true" source="material-block" result="text" session="sddp" workdir="examples"
--8<-- "examples/sddp/run.py:forward"

--8<-- "examples/sddp/run.py:sddp"

run = sddp(case)
```
<!-- fmt: on -->

The loop stops once the lower bound has risen by no more than a millionth over
five steps, or after 200 steps. A step costs the same few solves per stage
however many paths the tree has, so the loop grows with the stages while the
tree grows threefold with each one.

## Checking against the whole model

The checks are the ones
[the whole model is the oracle](../about/decomposition.md#the-whole-model-is-the-oracle)
lists. `true_cost` solves `tree.yaml` over the stages after one, from a given
level. `priced` runs the cuts' policy over every path of this small tree,
which is the exact upper bound the sampled loop does not compute, and `pinned`
holds every variable of `tree.yaml` at that policy's schedule:

<!-- fmt: off -->
```python exec="true" source="material-block" result="text" session="sddp" workdir="examples"
--8<-- "examples/sddp/run.py:checks"

checks(case, run, truth)
```
<!-- fmt: on -->

`tests/test_sddp_example.py` asserts the same checks over several seeds, with
HiGHS and with Gurobi.

## How long it takes

The table times the whole model against the loop on seed 0, with more stages
each row. Above 100,000 nodes the whole model is not built, and its row gives
the node count. `objective` is the whole model's optimum, or the loop's last
lower bound. Each run is timed from its spec to its answer, with HiGHS on one
thread on both sides. `build` sums the phases that build a model, the build
work inside each `update` included; `outside specsolve` is the cut arithmetic
and the Python around it. `python sddp/run.py --timings` writes the table.

--8<-- "examples/sddp/timings.md"

Up to 9 stages the whole model is faster: 1.720 s against 25.952 s. At 11
stages the loop is, with 28.570 s against 43.701 s. The loop spends 19.848 s of
that building, most of it in the `update` before each of its 1,057 solves.

## What the loop leaves to you

These are specific to SDDP. [What specsolve leaves to
you](../about/decomposition.md#what-specsolve-leaves-to-you) lists the rest.

- **An upper bound.** The sampled cost is an estimate. A bound with a
  confidence level needs many more paths, simulated after the loop.
- **The stopping rule.** A lower bound that stalls for five steps can still be
  short of the optimum, which the `objective` column of the table shows.
- **Inflows that depend on the stage before.** The cuts of a stage are shared
  by all its nodes only while each stage's outcomes are independent of the
  ones before. Otherwise the inflow joins `level_end` in the state.
- **Cut selection.** Every backward pass adds a cut per level visited, and the
  stages keep all of them.
