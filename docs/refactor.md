# Refactor without changing the answer

Rename and rewrite the model from [Your data](tables.md), and let a test say
after each edit whether the model still means what it meant. You learn the
three checks in [`specsolve.testing`](reference/api.md#check-a-refactor),
how to read what each one prints, and what its samples of your data find.
Every block runs from the `examples/` folder.

The checks that take data also run on samples of it, which need the
`testing` extra:

```bash
pip install "specsolve[testing]"
```

## The model before

We start from `dispatch.yaml` and the sources of the earlier tutorial. This
file is the old spec, and every edit is compared with it:

```python exec="true" source="material-block" result="text" session="refactor" workdir="examples"
import polars as pl
from mathspec import rename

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

The answer is 10500, as before. Each edit below is a new spec, written as a
mapping so that the page needs no second file. In your own project the new
spec is the file you edit, and the old one is the file on the main branch.

## Rename two entries

`p` and `p_max` are short names. We call them `dispatch` and `capacity`.
`mathspec.rename` writes the renamed spec, and `assert_spec_equal` checks
that the new spec is the old one under the new names:

```python exec="true" source="material-block" result="text" session="refactor" workdir="examples"
NAMES = {'p': 'dispatch', 'p_max': 'capacity'}
renamed = rename(OLD, NAMES).to_dict()

spt.assert_spec_equal(OLD, renamed, names=NAMES)
print('the same spec')
```

The check needs no data. A rename by hand is easy to get wrong, and the
check says where. Here the map leaves out `p_max`, although the file renamed
it:

```python exec="true" source="material-block" result="text" session="refactor" workdir="examples"
try:
    spt.assert_spec_equal(OLD, renamed, names={'p': 'dispatch'})
except AssertionError as failure:
    print(failure)
```

The message is a diff of the two specs, both in the new names. The lines
with `-` are the old spec and the lines with `+` the new one: `capacity` is
new, and `p_max` is gone. Name both, and the check passes again.

## Rewrite the balance

Next we give the supply in each snapshot a name of its own. The spec
changes, so `assert_spec_equal` would fail. The model it builds should not
change, and `assert_build_equal` checks that:

```python exec="true" source="material-block" result="text" session="refactor" workdir="examples"
rewritten = rename(OLD, NAMES).to_dict()
rewritten['expressions'] = {'supply': {'dims': ['snapshot'], 'expression': 'sum(dispatch, over=generator)'}}
rewritten['constraints']['power_balance']['expression'] = 'supply == load'

spt.assert_build_equal(OLD, rewritten, sources, names=NAMES)
print('the same model')
```

The check builds both specs and compares every column, every row and every
coefficient, matched by entry and coordinate. It does so on `sources` and on
20 samples of it. A slip shows up as a list of the differences. Here `==`
became `>=`:

```python exec="true" source="material-block" result="text" session="refactor" workdir="examples"
slip = rename(OLD, NAMES).to_dict()
slip['expressions'] = rewritten['expressions']
slip['constraints']['power_balance']['expression'] = 'supply >= load'

try:
    spt.assert_build_equal(OLD, slip, sources, names=NAMES)
except AssertionError as failure:
    print(failure)
```

Each line names one row or one coefficient. The check reads a `>=` row as
the `<=` row it negates, so the slip shows as a new sense and as every sign
flipped. A `>=` written the other way round, as `load <= supply`, builds the
same rows and passes.

## Simplify the variable

`dispatch` carries `where: capacity > 0`, so a generator with no capacity
has no column. Its upper bound is the capacity, so the `where:` looks
redundant. We delete it:

```python exec="true" source="material-block" result="text" session="refactor" workdir="examples"
everywhere = rename(OLD, NAMES).to_dict()
del everywhere['variables']['dispatch']['where']

try:
    spt.assert_build_equal(OLD, everywhere, sources, names=NAMES)
except AssertionError as failure:
    print(failure)
```

The model is not the same: solar has no capacity, and it now has a column
held at 0 in every snapshot. That is expected, so the build is the wrong
check here. The answer should still be the same, and `assert_answer_equal`
checks that. It solves both specs, on `sources` and on 20 samples:

```python exec="true" source="material-block" result="text" session="refactor" workdir="examples"
try:
    spt.assert_answer_equal(OLD, everywhere, sources, names=NAMES)
except AssertionError as failure:
    print(failure)
```

It fails on a sample, not on your data. A sample is your data with other
values, fewer rows or fewer labels, and a failing one is shrunk to the
smallest change that still fails. This one leaves no generator with any
capacity. Then the old spec builds no column, so its balance rows have no
terms and are not built at all. The solver gets an empty model and reports
`unknown`. The new spec keeps the columns at 0, so its balance cannot be met
and it is infeasible.

So the `where:` was not redundant. It decides what the model does when
nothing can run, and the edit changes that. Keep the `where:`, or delete it
on purpose and say so in the change.

## Add a cut

A cut is a constraint that the optimum meets anyway, added to help the
solver. We add one that the total output covers 450, the total load:

```python exec="true" source="material-block" result="text" session="refactor" workdir="examples"
cut = rename(OLD, NAMES).to_dict()
cut['constraints']['enough'] = {'dims': [], 'expression': 'sum(dispatch) >= 450'}

try:
    spt.assert_answer_equal(OLD, cut, sources, names=NAMES)
except AssertionError as failure:
    print(failure)
```

The cut holds for this load and no other. The sample has less load than
your data. The balance holds the output to the load, so the total output
falls short of 450, and the new spec has no solution. Written over the data
rather than as a number, the cut holds for every sample:

```python exec="true" source="material-block" result="text" session="refactor" workdir="examples"
cut['constraints']['enough']['expression'] = 'sum(dispatch) >= sum(load)'

spt.assert_answer_equal(OLD, cut, sources, names=NAMES)
print('the same answer')
```

## In a test suite

Each check is an assertion, so a test calls it as it stands. The old spec
comes from the main branch, and the test runs on each case of data you
keep:

```python
import pytest

import specsolve.testing as spt

NAMES = {'p': 'dispatch', 'p_max': 'capacity'}


@pytest.mark.parametrize('sources', [one_day, no_wind], ids=['one-day', 'no-wind'])
def test_the_refactor_keeps_the_answer(sources):
    spt.assert_answer_equal('old/dispatch.yaml', 'dispatch.yaml', sources, names=NAMES)
```

The same `seed=` draws the same samples on every run. `samples=` draws more,
and `samples=0` checks your data alone.

## Next

| | |
|---|---|
| [Checking a refactor](howto/refactor.md) | merged and removed entries, data that changes shape, observed quantities |
| [Python API](reference/api.md#check-a-refactor) | every argument of the three checks |
| [Debugging a wrong answer](howto/debug.md) | when a model solves and the number is wrong |
