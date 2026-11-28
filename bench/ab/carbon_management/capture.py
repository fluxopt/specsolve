"""Write the sources of PyPSA's `carbon_management` example that `spec.yaml` reads, as specsolve reads them.

    uv run --python 3.12 --with "pypsa @ git+https://github.com/PyPSA/PyPSA@7f36f24f27ae84e67387dc770620ec6fc989baaf" \\
        python bench/ab/carbon_management/capture.py

The sources are what PyPSA's `feat/mathspec-formulation` branch hands
`linopy.Model.from_spec`, intercepted there. `spec.yaml` is written by hand:
the part of PyPSA's spec this network builds. `README.md` beside this file
names the source, its license and what is changed from it.
"""

from __future__ import annotations

import contextlib
from pathlib import Path

import linopy
import numpy as np
import pandas as pd
import polars as pl
import pypsa
import yaml

HERE = Path(__file__).resolve().parent
ONE_LABEL = ('scenario', 'period')


def captured() -> dict[str, object]:
    """The sources PyPSA builds `carbon_management` from."""
    got = {}

    def grab(spec, sources, **_):
        got['sources'] = sources
        raise _CapturedError

    linopy.Model.from_spec = staticmethod(grab)
    pypsa.options.general.allow_network_requests = True
    with contextlib.suppress(_CapturedError):
        pypsa.examples.carbon_management().optimize.create_model()
    return got['sources']


class _CapturedError(Exception):
    """Raised from the intercepted `from_spec`, so PyPSA builds no linopy model."""


def table(name: str, value: object) -> pl.DataFrame:
    """The source *name* as a table, a DataArray's NaN cells dropped."""
    if isinstance(value, pd.Index):
        return pl.DataFrame({name: _labels(value)})
    if isinstance(value, pd.DataFrame):
        frame = value.reset_index(drop=True)
        out = pl.from_pandas(frame)
        return out.with_columns(pl.Series(c, _labels(frame[c])) for c in out.columns if out.schema[c] == pl.Object)
    grids = np.meshgrid(*(np.arange(len(value.coords[d])) for d in value.dims), indexing='ij')
    columns = [
        pl.Series(d, _labels(value.coords[d].values)).gather(g.ravel()) for d, g in zip(value.dims, grids, strict=True)
    ]
    out = pl.DataFrame([*columns, pl.Series('value', value.values.ravel())])
    return out.filter(pl.col('value').is_not_nan()) if out.schema['value'].is_float() else out


def _labels(values: object) -> np.ndarray | list:
    index = pd.Index(values)
    if index.dtype == object and len(index) and isinstance(index[0], pd.Timestamp):
        return pd.to_datetime(index).to_numpy()
    return index.tolist() if index.dtype == object else index.to_numpy()


def as_declared(frame: pl.DataFrame, dtypes: dict[str, str]) -> pl.DataFrame:
    """*frame* with every column over a dimension cast to that dimension's `dtype`."""
    casts = []
    for column, given in frame.schema.items():
        declared = dtypes.get(column)
        if declared is None:
            continue
        if declared == 'int' and given != pl.Int64:
            casts.append(pl.col(column).cast(pl.Int64))
        elif declared == 'str' and given.is_temporal():
            casts.append(pl.col(column).dt.strftime('%Y-%m-%d %H:%M:%S'))
        elif declared == 'str' and given != pl.String:
            casts.append(pl.col(column).cast(pl.String))
    return frame.with_columns(casts)


def main() -> None:
    sources = captured()
    spec = yaml.safe_load((HERE / 'spec.yaml').read_text())
    dtypes = {name: entry.get('dtype', 'str') for name, entry in spec['dimensions'].items()}
    names = [*spec['dimensions'], *spec['relations'], *spec['parameters']]
    folder = HERE / 'sources'
    folder.mkdir(exist_ok=True)
    for stale in folder.glob('*.parquet'):
        stale.unlink()
    for name in names:
        frame = table(name, sources[name]).drop(ONE_LABEL, strict=False)
        as_declared(frame, dtypes).write_parquet(
            folder / f'{name}.parquet', compression='zstd', compression_level=22, statistics=False
        )
    print(f'{len(names)} of the {len(sources)} sources')


if __name__ == '__main__':
    main()
