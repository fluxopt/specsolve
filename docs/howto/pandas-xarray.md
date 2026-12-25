# Reading an answer into pandas or xarray

How to read a [result](../reference/api.md#specsolve.types.Result) into pandas
or xarray. specsolve installs neither library:

```bash
pip install pandas xarray
```

The examples solve [dispatch](../examples/dispatch.md).

## As a pandas table

```python
from pathlib import Path

import specsolve as sps

result = sps.solve(Path('dispatch.yaml'), sources)
print(result.to_pandas('p').head(3))
```

```text
   snapshot generator  value
0         0      wind   60.0
1         0       gas    0.0
2         1      wind   80.0
```

The table has the shape [`primal`](../reference/api.md#specsolve.types.Result.primal)
gives. `kind='dual'` reads a constraint's duals, and `kind='expression'` a
named expression:

```python
print(result.to_pandas('power_balance', kind='dual'))
```

```text
   snapshot  value
0         0   10.0
1         1   50.0
2         2   50.0
3         3   50.0
```

## As a labelled xarray array

```python
print(result.to_dataarray('p'))
```

```text
<xarray.DataArray 'p' (snapshot: 4, generator: 2)> Size: 64B
array([[  0.,  60.],
       [ 40.,  80.],
       [100.,  80.],
       [ 10.,  80.]])
Coordinates:
  * snapshot   (snapshot) int64 32B 0 1 2 3
  * generator  (generator) object 16B 'gas' 'wind'
```

The array is dense. A coordinate that a `where:` removed comes back `NaN`. A
label that no row holds is not on the axis, so `p` has no `solar` column
([`to_dataarray`](../reference/api.md#specsolve.types.Result.to_dataarray)).

## A dimension with members

A label of a
[dimension with members](../reference/data.md#where-coordinates-come-from) is a
struct in polars, and one tuple in pandas and xarray. To select by one member, make the tuples a
`MultiIndex`. For a variable `x` over `unit`, a dimension over `period` and
`plant`:

```python
import pandas as pd
import xarray as xr

x = result.to_dataarray('x')
units = pd.MultiIndex.from_tuples(x.indexes['unit'], names=['period', 'plant'])
x = x.assign_coords(xr.Coordinates.from_pandas_multiindex(units, 'unit'))
x.sel(period=1)
```

Do this on one array at a time. A dataset with a `MultiIndex` level `period`
cannot also hold a variable over `period`.

## Every variable as one xarray dataset

```python
result.to_dataset()  # every variable
result.to_dataset('power_balance', kind='dual')  # the duals you name
```

One call reads one kind. On a large model, name the few you need.

## From a sweep

A [sweep](../reference/sweeps.md) has the same three bridges. The slice key
of a scenario sweep becomes a dimension. A rolling horizon comes back over the
dimension it sliced, or window by window with `per_window=True`:

```python
sweep.to_dataarray('p')  # (scenario, snapshot, generator)
rolling.to_pandas('soc')  # over snapshot
rolling.to_pandas('soc', per_window=True)  # over snapshot_start and snapshot, lookahead included
```
