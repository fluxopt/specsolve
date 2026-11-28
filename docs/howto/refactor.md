# Checking a refactor

How to show in a test that an edited spec still means what the old one meant.
The tutorial [Refactor without changing the answer](../refactor.md) walks
through each check and what it prints.
[`specsolve.testing`](../reference/api.md#check-a-refactor) holds three
checks. Use the strongest one your edit keeps:

| The edit keeps | Check | Needs |
|---|---|---|
| the spec, apart from names and order | `assert_spec_equal` | no data |
| the model the spec builds | `assert_build_equal` | data |
| the answer | `assert_answer_equal` | data and a solver |

Each check renames the old spec first, so its data, `observe=` and every
failure use the new names. The two checks with data also run on samples of
it, which need the `testing` extra:

```bash
pip install "specsolve[testing]"
```

The spec is `examples/dispatch.yaml`.

```python exec="true" source="material-block" session="refactor"
import polars as pl
from mathspec import rename, to_spec

import specsolve.testing as spt

OLD = 'examples/dispatch.yaml'
GENERATORS = ['wind', 'gas']

sources = {
    'generator': pl.DataFrame({'generator': GENERATORS}),
    'snapshot': pl.DataFrame({'snapshot': range(3)}),
    'p_max': pl.DataFrame({'generator': GENERATORS, 'value': [50.0, 200.0]}),
    'cost': pl.DataFrame({'generator': GENERATORS, 'value': [1.0, 50.0]}),
    'load': pl.DataFrame({'snapshot': range(3), 'value': [60.0, 80.0, 40.0]}),
}
```

## Rename entries

Pass each old name and its new name in `names=`. Here `new` stands for the
file the rename produced:

```python exec="true" source="material-block" session="refactor"
NAMES = {'p': 'dispatch', 'p_max': 'capacity'}
new = rename(OLD, NAMES).to_dict()

spt.assert_spec_equal(OLD, new, names=NAMES)
```

The check needs no data. It compares the canonical form of each spec, so
moving an entry or swapping the factors of a product also passes.

## Rewrite an entry

Where the spec changes and the model it builds does not, check the build.
Here the balance is written the other way round:

```python exec="true" source="material-block" session="refactor"
flipped = rename(OLD, NAMES).to_dict()
flipped['constraints']['power_balance']['expression'] = 'load == sum(dispatch, over=generator)'

spt.assert_build_equal(OLD, flipped, sources, names=NAMES)
```

The check matches each column, row and coefficient by its entry and its
coordinate, so solver order does not count. A `>=` row matches the `<=` row
it negates. Where the builds differ, the check lists each difference:

```python exec="true" source="material-block" result="text" session="refactor"
doubled = rename(OLD, NAMES).to_dict()
doubled['objective']['expression'] = 'sum(2 * dispatch * cost)'

try:
    spt.assert_build_equal(OLD, doubled, sources, names=NAMES)
except AssertionError as failure:
    print(failure)
```

Name the entries the edit joins or deletes:

- **`merged=` joins several constraints into one.** `{'cap': ['cap_low', 'cap_high']}`
  compares the rows of both old constraints with the rows of `cap`. Two old
  rows at one coordinate fail.
- **`removed=` deletes an entry.** Its columns and rows are not compared, and
  its source is not passed to the new spec.

## Change the model

Where the model changes and its answer does not, check the answer. Removing a
redundant constraint is an example. Both specs are solved, and both must reach
an optimum. Two infeasible solves fail the check, because they compare
nothing. The objectives must agree:

```python exec="true" source="material-block" session="refactor"
capped = to_spec(OLD).to_dict()
capped['constraints']['cap'] = {'dims': ['snapshot', 'generator'], 'expression': 'p <= p_max'}

spt.assert_answer_equal(capped, OLD, sources)
```

A name or an expression in `observe=` must also agree at every coordinate.
Observe only a quantity that the optimum fixes. A variable whose optimum is
not unique, such as the output of two generators that cost the same, can
differ between two answers with one objective. For a mixed-integer model,
set `rtol=` to at least the solver's relative gap.

## Change the data

Where the edit changes what the data looks like, pass `after_sources=`. It is
a function from the renamed sources to the new spec's sources, and each
sample passes through it too. A mapping works only with `samples=0`:

```python exec="true" source="material-block" session="refactor"
cents = rename(OLD, NAMES).to_dict()
cents['parameters']['cost_cents'] = cents['parameters'].pop('cost')
cents['objective']['expression'] = 'sum(dispatch * cost_cents) / 100'


def in_cents(renamed):
    cost = renamed.pop('cost')
    return renamed | {'cost_cents': cost.with_columns(pl.col('value') * 100)}


spt.assert_answer_equal(OLD, cents, sources, names=NAMES, after_sources=in_cents)
```

## Samples of the data

Both checks with data run on 20 samples of it as well, which Hypothesis
draws:

- **A dimension loses labels.** An ordered dimension keeps a window of its
  labels, and any other dimension a subset.
- **A float parameter changes its values.** It is scaled as a whole, or row
  by row with some rows set to 0, from half to double.
- **A table may lose rows.** A parameter or a relation whose `missing:`
  allows a missing row loses some of them.

Integer and boolean values stay as given. An edit that agrees only on the
data you wrote fails on a sample. Here a cut holds for the given load and no
other:

```python exec="true" source="material-block" result="text" session="refactor"
cut = to_spec(OLD).to_dict()
cut['constraints']['total'] = {'dims': [], 'expression': 'sum(p) >= 180'}

try:
    spt.assert_answer_equal(OLD, cut, sources)
except AssertionError as failure:
    print(failure)
```

Hypothesis shrinks a failing sample to the fewest and smallest changes that
still fail, so the failure names one change and prints the table it
changed. The same `seed=` draws the same samples on every run. Set
`samples=` to draw more, or `samples=0` to check the data alone.

A sample the old spec refuses is skipped, and so is a sample on which
neither spec reaches an optimum. The check fails when it skips more samples
than it compares. A sample the new spec refuses and the old one builds is a
difference.

## Data that exercises the edit

A check fails where an entry the edit changed builds no column or no row on
the data. Such data cannot show the change, so the check would pass on any
edit. An entry also counts as changed where the edit changes a named
expression, a condition, a parameter or a dimension that the entry reads. A
changed description does not count. Choose data that builds each entry you
edit, and parametrize the test over several cases:

```python
@pytest.mark.parametrize('sources', [peak_day, no_wind], ids=['peak', 'no-wind'])
def test_the_refactor_keeps_the_model(sources):
    spt.assert_build_equal('old/dispatch.yaml', 'dispatch.yaml', sources, names=NAMES)
```
