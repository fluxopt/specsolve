# Refactoring a spec

How to change a spec and prove in a test that it still means the same.
Find your task below. Each one names the check to use and shows what it
prints.

| You want to | Check |
|---|---|
| [rename an entry](#rename-an-entry) | `assert_spec_equal` |
| [merge constraints into one](#merge-constraints-into-one) | `assert_build_equal` |
| [store data in a relation](#store-data-in-a-relation) | `assert_build_equal` |
| [remove an entry that looks redundant](#remove-an-entry-that-looks-redundant) | `assert_answer_equal` |
| [add a cut](#add-a-cut) | `assert_answer_equal` |
| [cut a spec down to one network](#cut-a-spec-down-to-one-network) | `prune`, then `assert_build_equal` |

`assert_spec_equal` compares the two files. `assert_build_equal` compares
the models they build. `assert_answer_equal` compares their optimal
answers. Use the strictest check that your edit should pass.

The two checks with data also run on samples of it. Install the `testing`
extra for them:

```bash
pip install "specsolve[testing]"
```

## The model and its data

The examples use `examples/dispatch.yaml` and the data of
[Your data](../tables.md). Every block runs from the `examples/` folder:

```python exec="true" source="material-block" result="text" session="refactor" workdir="examples"
import polars as pl
from mathspec import rename, to_spec

import specsolve as sps
import specsolve.testing as spt

generators = pl.read_csv('tutorial/data/generators.csv')
load = pl.read_csv('tutorial/data/load.csv')
sources = {
    'generator': generators['generator'],
    'snapshot': load['snapshot'],
    'p_max': generators.select('generator', value='p_max'),
    'cost': generators.select('generator', value='cost'),
    'load': load,
}

OLD = 'dispatch.yaml'
print(sps.solve(OLD, sources).objective)
```

Each new spec below is a mapping, so that the page needs no second file. In
a project, the new spec is the file you edit. The old one is the file on
the main branch.

## Rename an entry

You want clearer names, such as `dispatch` for `p`. Check with
`assert_spec_equal`. Pass each old name and its new name:

```python exec="true" source="material-block" result="text" session="refactor" workdir="examples"
NAMES = {'p': 'dispatch', 'p_max': 'capacity'}
renamed = rename(OLD, NAMES).to_dict()

spt.assert_spec_equal(OLD, renamed, names=NAMES)
print('the same spec')
```

The check needs no data. Here the map forgets `p_max`:

```python exec="true" source="material-block" result="text" session="refactor" workdir="examples"
try:
    spt.assert_spec_equal(OLD, renamed, names={'p': 'dispatch'})
except AssertionError as failure:
    print(failure)
```

The failure is a diff. A `-` line is the old spec, and a `+` line is the new
one. Here `capacity` is new and `p_max` is gone, so `p_max` is missing from
the map.

## Merge constraints into one

You have one constraint per case of a generator, and you want one constraint
for all cases. Here a committable generator is capped by `p_max * on`, and
any other by `p_max`:

```python exec="true" source="material-block" session="refactor" workdir="examples"
SPLIT = """
dimensions:
  snapshot: {dtype: int}
  generator: {}
parameters:
  p_max: {dims: [generator]}
  cost: {dims: [generator]}
  load: {dims: [snapshot]}
  committable: {dims: [generator], dtype: bool}
variables:
  p: {dims: [snapshot, generator], bounds: {lower: 0}}
  on: {dims: [snapshot, generator], where: committable, domain: binary}
constraints:
  power_balance: {dims: [snapshot], expression: 'sum(p, over=generator) == load'}
  upper_committed: {dims: [snapshot, generator], where: committable, expression: 'p <= p_max * on'}
  upper_free: {dims: [snapshot, generator], where: NOT committable, expression: 'p <= p_max'}
objective: {expression: 'sum(p * cost)'}
"""
committable = sources | {'committable': generators.select('generator', value=pl.col('generator') == 'gas')}
```

The new spec names the cap once per case, with `cases:`, and writes one
constraint:

```python exec="true" source="material-block" session="refactor" workdir="examples"
MERGED = SPLIT.replace(
    """  upper_committed: {dims: [snapshot, generator], where: committable, expression: 'p <= p_max * on'}
  upper_free: {dims: [snapshot, generator], where: NOT committable, expression: 'p <= p_max'}
""",
    """  upper: {dims: [snapshot, generator], expression: 'p <= available'}
expressions:
  available:
    dims: [snapshot, generator]
    cases:
      committed: {when: committable, expression: p_max * on}
    otherwise: p_max
""",
)
```

The model should not change. Check with `assert_build_equal`:

```python exec="true" source="material-block" result="text" session="refactor" workdir="examples"
spt.assert_build_equal(SPLIT, MERGED, committable)
print('the same model')
```

The check compares every column by variable and coordinate, and every row
by what it holds: its sense, its terms and their coefficients. So the old
constraint names do not count. A slip shows up row by row. Here the case
tests the wrong generators, `NOT committable`:

```python exec="true" source="material-block" result="text" session="refactor" workdir="examples"
slip = MERGED.replace('when: committable,', 'when: NOT committable,')

try:
    spt.assert_build_equal(SPLIT, slip, committable)
except AssertionError as failure:
    print(failure)
```

Each line is one row. A row that has no match on the other side is paired
with the row of the same constraint and coordinate, where there is one.

## Store data in a relation

You want costs per fuel rather than per generator, so that two gas units
share one price. The new spec maps each generator to its fuel with a
[relation](https://mathspec.readthedocs.io/en/latest/reference/language/relations/):

```python exec="true" source="material-block" session="refactor" workdir="examples"
by_fuel = to_spec(OLD).to_dict()
by_fuel['dimensions']['fuel'] = {}
by_fuel['relations'] = {'fuel_of': {'key': 'generator', 'values': 'fuel'}}
del by_fuel['parameters']['cost']
by_fuel['parameters']['fuel_cost'] = {'dims': ['fuel']}
by_fuel['objective']['expression'] = 'sum(p * at(fuel_cost, by=fuel_of[fuel]))'
```

The data changes shape too. Write a function that turns the old data into
the new:

```python exec="true" source="material-block" session="refactor" workdir="examples"
FUEL = {'wind': 'wind', 'solar': 'sun', 'gas': 'natural gas'}


def per_fuel(old):
    cost = old.pop('cost')
    fuel = pl.col('generator').replace_strict(FUEL)
    return old | {
        'fuel': cost.select(fuel=fuel),
        'fuel_of': cost.select('generator', fuel=fuel),
        'fuel_cost': cost.select(fuel=fuel, value='value'),
    }
```

Pass it as `after_sources=`. The check runs every sample through it too, so
it must be a function rather than a table:

```python exec="true" source="material-block" result="text" session="refactor" workdir="examples"
spt.assert_build_equal(OLD, by_fuel, sources, after_sources=per_fuel)
print('the same model')
```

Each generator here has a fuel of its own. Where two generators share a
fuel, a sample can give them two costs, and one fuel price cannot hold
both. Pass `samples=0` for such data.

## Remove an entry that looks redundant

You want a shorter spec. `p` has `where: p_max > 0`, and its upper bound is
`p_max` anyway. The `where:` looks redundant, so you delete it:

```python exec="true" source="material-block" session="refactor" workdir="examples"
simpler = to_spec(OLD).to_dict()
del simpler['variables']['p']['where']
```

The model changes: solar has no capacity, and it gets columns held at 0. So
check the answer with `assert_answer_equal`. It solves both specs, on your
data and on 20 samples of it:

```python exec="true" source="material-block" result="text" session="refactor" workdir="examples"
try:
    spt.assert_answer_equal(OLD, simpler, sources)
except AssertionError as failure:
    print(failure)
```

The check fails on a sample. A sample is your data with other values, fewer
rows or fewer labels. The check shrinks a failing sample to the smallest
change that still fails, and prints the tables it changed.

Here no generator has any capacity. The old spec then builds no column, so
its balance rows have no terms and are not built. The solver gets an empty
model and says `unknown`. The new spec is infeasible. So the `where:` is not
redundant. Keep it, or delete it on purpose.

## Add a cut

You want to help the solver with a constraint that the optimum meets anyway.
Here the total output must cover 450, which is the total load:

```python exec="true" source="material-block" result="text" session="refactor" workdir="examples"
cut = to_spec(OLD).to_dict()
cut['constraints']['enough'] = {'dims': [], 'expression': 'sum(p) >= 450'}

try:
    spt.assert_answer_equal(OLD, cut, sources)
except AssertionError as failure:
    print(failure)
```

The cut holds for this load only. With less load, the balance keeps the
output below 450, and the new spec has no solution. Write the cut over the
data instead:

```python exec="true" source="material-block" result="text" session="refactor" workdir="examples"
cut['constraints']['enough']['expression'] = 'sum(p) >= sum(load)'

spt.assert_answer_equal(OLD, cut, sources)
print('the same answer')
```

## Cut a spec down to one network

You want a spec that holds only what your network builds. A spec written
for many networks, such as PyPSA's, holds every feature, and your network
uses a few. Call `prune` with the spec and your data. Here no generator is
committable:

```python exec="true" source="material-block" result="text" session="refactor" workdir="examples"
import yaml

uncommitted = sources | {'committable': generators.select('generator', value=pl.lit(False))}
pruned, removed = spt.prune(SPLIT, uncommitted)

print(sorted(removed))
print(yaml.safe_dump(pruned['assumptions'], sort_keys=False))
```

`on` and `upper_committed` build nothing on this data, so `prune` deletes
them. It deletes an entry only for a fact that holds at every row, here
that no generator is committable, and it writes that fact as an
assumption. So the pruned spec refuses a network with a committable
generator, rather than build it without its constraint.

Check that the pruned spec builds the same model. `removed` names what it
deleted:

```python exec="true" source="material-block" result="text" session="refactor" workdir="examples"
spt.assert_build_equal(SPLIT, pruned, uncommitted, removed=removed)
print('the same model')
```

The pruned spec takes the data less the names in `removed`. Write it to a
file with `yaml.safe_dump(pruned)`.

## In a test suite

Each check is an assertion. Call it in a test, once per case of data you
keep:

```python
import pytest

import specsolve.testing as spt


@pytest.mark.parametrize('sources', [one_day, no_wind], ids=['one-day', 'no-wind'])
def test_the_new_spec_keeps_the_answer(sources):
    spt.assert_answer_equal('old/dispatch.yaml', 'dispatch.yaml', sources)
```

## Options

- **`removed=`** names an entry you delete on purpose. Its rows are not
  compared, and its data is not passed to the new spec.
- **`columns=`** says where each column of the old spec stands in the new
  one, where a refactor changes more than names: a function from a variable
  and its coordinates to the new variable and coordinates. Rows need no map,
  since they are matched by what they hold.
- **`observe=`** compares a name or an expression at every coordinate, as
  well as the objective. Observe only what the optimum fixes: two
  generators with the same cost can share the load in any split.
- **`rtol=`** is the tolerance. For a mixed-integer model, set it to at
  least the solver's gap.
- **`samples=`** is the number of samples, 20 by default. `samples=0`
  checks your data alone and needs no extra.
- **`seed=`** picks the samples. The same seed draws the same ones.

## What a sample changes

- **Labels.** A dimension keeps a subset of its labels. An ordered
  dimension keeps a window of them.
- **Values.** A float parameter is scaled from half to double, as a whole
  or row by row, and some rows are set to 0. Integer and boolean values
  stay as given.
- **Rows.** A parameter or a relation whose `missing:` allows it loses
  some rows.

A sample that the old spec refuses is skipped. So is a sample on which
neither spec reaches an optimum. The check fails when it skips more samples
than it compares.

A check also fails when an entry you changed builds nothing on your data.
Such data cannot show the change.
