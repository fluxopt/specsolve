# Stochastic expansion, by multi-cut Benders

This folder solves a network expansion under several weather years by multi-cut
Benders, for anyone who wants a decomposition loop over dimensions with members
to start from. It checks the decomposed answer against the extensive form.

## The model

Generators are built in whole modules at a bus, and lines are upgraded in MW.
Then the network is dispatched over a few representative weeks of every weather
year, and load not served is paid at the value of lost load.
[`whole.yaml`](whole.yaml) is that model in one file: the extensive form, which
holds every year at once.

A unit is a bus and a carrier, and a line is a pair of buses. Both are
dimensions with members (`over:`), so a table over `unit` is labelled by a
`(bus, carrier)` pair, and the balance at a bus groups units by their bus:
`sum(p, over=unit, by=unit[bus])`.

## The decomposition

[`sub.yaml`](sub.yaml) is one weather year's dispatch, given the master's
modules and upgrades. They enter as variables fixed by `built == modules_hat`
and `upgraded == upgrade_hat`, so the duals of those two constraints are the
slopes of the cut. [`master.yaml`](master.yaml) chooses modules and upgrades
against one estimate `theta` of each year's operating cost. A cut is labelled by
the year and the step that read it, so `cut` is a dimension with two members,
and `at(theta, by=cut[scenario])` picks the estimate the cut bounds:

```yaml
dimensions:
  bus: {dtype: str}
  to_bus: {alias: bus}
  carrier: {dtype: str}
  scenario: {dtype: str}
  step: {dtype: int}
  unit: {over: [bus, carrier], missing: absent}
  line: {over: [bus, to_bus], missing: absent}
  cut: {over: [scenario, step], missing: absent}
parameters:
  capex: {dims: [unit]}
  module: {dims: [unit]}
  max_modules: {dims: [unit]}
  line_capex: {dims: [line]}
  line_max: {dims: [line]}
  probability: {dims: [scenario]}
  cut_const: {dims: [cut]}
  cut_modules: {dims: [cut, unit]}
  cut_upgrade: {dims: [cut, line]}
variables:
  modules: {dims: [unit], domain: integer, bounds: {lower: 0, upper: max_modules}}
  upgrade: {dims: [line], bounds: {lower: 0, upper: line_max}}
  theta: {dims: [scenario], bounds: {lower: 0}}
constraints:
  optimality:
    dims: [cut]
    expression: >-
      at(theta, by=cut[scenario]) >= cut_const + sum(cut_modules * modules, over=unit)
      + sum(cut_upgrade * upgrade, over=line)
objective:
  sense: minimize
  expression: sum(modules * module * capex) + sum(upgrade * line_capex) + sum(probability * theta)
```

[`run.py`](run.py) builds one subproblem per year and one master, and keeps
them all for the whole run. A step updates each subproblem with the master's
proposal, solves it from its last basis, and reads one cut per year from the
duals. The master gains rows, so each of its updates loads the solver again.
Each subproblem's update moves numbers only:

```python
for scenario, sub in subs.items():
    answer = sub.update({'modules_hat': modules, 'upgrade_hat': upgrade}).solve()
```

The loop has the four parts a real model needs:

- **The master starts as a linear program.** It relaxes `modules` to
  continuous and runs until its gap is 1%, then builds the integer master over
  the cuts gathered so far.
- **A proposal of the linear phase is stabilised.** The subproblems see a point
  halfway between the master's proposal and the best proposal so far.
- **The master starts every solve from nothing**, with `start=None`. Many builds
  cost the relaxed master the same, and a start from its last basis picks others
  among them. At `small`, that gathered fewer cuts, and the integer master over
  them took at least three times as long (#2465).
- **The lower bound of the integer phase is the MIP's dual bound**, so a master
  solved to a relative gap still gives a valid bound.

## Running it

```bash
pixi run python examples/stochastic_expansion/run.py tiny --whole
pixi run python examples/stochastic_expansion/run.py small --steps --seconds
```

The size is `tiny`, `small`, `medium` or `large`: buses, weather years and hours
per year, from 4, 2 and 12 up to 30, 20 and 336. `--whole` also solves the
extensive form, `--steps` prints both bounds at every step and both answers, and
`--seconds` splits the run's time into the subproblems' updates and solves, the
cut readback, and the master's updates and solves. At `tiny` the run prints
[`run.out`](run.out), which ends:

```text
benders and the whole model agree within 0.7%: True
```

Each answer is feasible and within its own gap of the optimum: 0.5% for the
loop and 0.2% for the extensive form's MIP. So the two agree within 0.7%, and
that is all the run prints by default, because the answers within those gaps,
and the steps that reach them, differ from one HiGHS version to the next.
