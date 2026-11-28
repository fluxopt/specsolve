"""Write PyPSA's `carbon_management` example as `spec.yaml` reads it: every component under one dimension `name`.

    uv run --python 3.12 --with "pypsa @ git+https://github.com/PyPSA/PyPSA@7f36f24f27ae84e67387dc770620ec6fc989baaf" \\
        python bench/ab/carbon_management/capture.py

The sources are what PyPSA's `feat/mathspec-formulation` branch hands
`linopy.Model.from_spec`, intercepted there. `spec.yaml` is written by hand.
`README.md` beside this file names the source, its license and what is changed
from it.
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
COMPONENTS = ('Generator', 'Line', 'Link', 'Load', 'StorageUnit', 'Store')

#: Each parameter of `spec.yaml` over `name`, and the PyPSA attribute it holds for each component that has one.
ATTRIBUTES = {
    'capital_cost': dict.fromkeys(('Generator', 'Line', 'Link', 'Store'), 'capital_cost'),
    'marginal_cost': dict.fromkeys(('Generator', 'Link', 'StorageUnit', 'Store'), 'marginal_cost'),
    'given_capacity': {
        'Generator': 'p_nom',
        'Line': 's_nom',
        'Link': 'p_nom',
        'StorageUnit': 'p_nom',
        'Store': 'e_nom',
    },
    'extendable': {
        'Generator': 'p_nom_extendable',
        'Line': 's_nom_extendable',
        'Link': 'p_nom_extendable',
        'StorageUnit': 'p_nom_extendable',
        'Store': 'e_nom_extendable',
    },
    'capacity_min': {'Generator': 'p_nom_min', 'Line': 's_nom_min', 'Link': 'p_nom_min', 'Store': 'e_nom_min'},
    'capacity_max': {'Generator': 'p_nom_max', 'Line': 's_nom_max', 'Link': 'p_nom_max', 'Store': 'e_nom_max'},
    'p_max_pu': {'Generator': 'p_max_pu', 'Line': 's_max_pu', 'Link': 'p_max_pu', 'StorageUnit': 'p_max_pu'},
    'p_min_pu': dict.fromkeys(('Generator', 'Link', 'StorageUnit'), 'p_min_pu'),
    'efficiency': {'Link': 'efficiency'},
    'cycle_reactance': {'Line': 'cycle_weight'},
    'volume_weight': dict.fromkeys(('Line', 'Link'), 'volume_weight'),
    'operational_limit_weight': dict.fromkeys(('Generator', 'Store'), 'operational_limit_weight'),
    'primary_energy_weight': {'Store': 'primary_energy_weight'},
    'demand': {'Load': 'p_set'},
    'max_hours': {'StorageUnit': 'max_hours'},
    'cyclic': {'StorageUnit': 'cyclic_state_of_charge', 'Store': 'e_cyclic'},
    'e_initial': {'StorageUnit': 'state_of_charge_initial', 'Store': 'e_initial'},
    'e_min_pu': {'Store': 'e_min_pu'},
    'e_max_pu': {'Store': 'e_max_pu'},
    **{
        a: dict.fromkeys(('StorageUnit', 'Store'), a)
        for a in ('efficiency_dispatch', 'efficiency_store', 'inflow', 'retention')
    },
}

#: The sources `spec.yaml` reads as PyPSA hands them over, each under the name it reads it by.
KEPT = {
    'attached': 'Bus_attached',
    'constant': 'GlobalConstraint_constant',
    'sense': 'GlobalConstraint_sense',
    **{d: d for d in ('bus', 'cycle', 'global_constraint', 'snapshot')},
}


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


def labelled(frame: pl.DataFrame) -> pl.DataFrame:
    """*frame* without its one-label columns, `port` as `Int64` and every other label as a string, a datetime as `YYYY-MM-DD HH:MM:SS`."""
    frame = frame.drop(ONE_LABEL, strict=False)
    casts = []
    for column, given in frame.schema.items():
        if column == 'value':
            continue
        if column == 'port':
            casts.append(pl.col(column).cast(pl.Int64))
        elif given.is_temporal():
            casts.append(pl.col(column).dt.strftime('%Y-%m-%d %H:%M:%S'))
        elif given != pl.String:
            casts.append(pl.col(column).cast(pl.String))
    return frame.with_columns(casts)


def unified(sources: dict[str, pl.DataFrame]) -> dict[str, pl.DataFrame]:
    """*sources*, one table per component and attribute, as tables over `name`.

    A component's labels clash with another's, so each takes its component's
    name and a space in front. A line and a link draw their `p` at port 0,
    their `bus0`, and a line delivers it at port 1: `sign` is -1 and 1 there.
    Every other component meets its bus at port 0 with its own `sign`.
    """

    def named(component: str, frame: pl.DataFrame) -> pl.DataFrame:
        prefixed = pl.lit(f'{component} ') + pl.col(component)
        return frame.with_columns(prefixed.alias(component)).rename({component: 'name'})

    def at_port(frame: pl.DataFrame, port: int) -> pl.DataFrame:
        return frame.with_columns(port=pl.lit(port, pl.Int64)).select('name', 'port', pl.exclude('name', 'port'))

    out = {name: sources[source] for name, source in KEPT.items()}
    out['port'] = pl.concat([pl.DataFrame({'port': [0]}), sources['port']])
    out['name'] = pl.concat(named(c, sources[c]) for c in COMPONENTS)
    out['component'] = pl.concat(named(c, sources[c].with_columns(value=pl.lit(c))) for c in COMPONENTS)
    for attribute, held in ATTRIBUTES.items():
        out[attribute] = pl.concat(named(c, sources[f'{c}_{a}']) for c, a in held.items())
    on_one_bus = ('Generator', 'Load', 'StorageUnit', 'Store')
    out['port_bus'] = pl.concat(
        [
            *(at_port(named(c, sources[f'{c}_bus']), 0) for c in on_one_bus),
            at_port(named('Line', sources['Line_bus0']), 0),
            at_port(named('Line', sources['Line_bus1']), 1),
            at_port(named('Link', sources['Link_bus0']), 0),
            named('Link', sources['Link_port_bus']),
        ]
    )
    lines, links = named('Line', sources['Line']), named('Link', sources['Link'])
    out['sign'] = pl.concat(
        [
            *(at_port(named(c, sources[f'{c}_sign']), 0) for c in on_one_bus),
            at_port(lines.with_columns(value=pl.lit(-1.0)), 0),
            at_port(lines.with_columns(value=pl.lit(1.0)), 1),
            at_port(links.with_columns(value=pl.lit(-1.0)), 0),
        ]
    )
    return out


def main() -> None:
    sources = {name: labelled(table(name, value)) for name, value in captured().items()}
    tables = unified(sources)
    spec = yaml.safe_load((HERE / 'spec.yaml').read_text())
    names = [*spec['dimensions'], *spec['relations'], *spec['parameters']]
    folder = HERE / 'sources'
    folder.mkdir(exist_ok=True)
    for stale in folder.glob('*.parquet'):
        stale.unlink()
    for name in names:
        tables[name].write_parquet(
            folder / f'{name}.parquet', compression='zstd', compression_level=22, statistics=False
        )
    print(f'{len(names)} tables from {len(sources)} sources')


if __name__ == '__main__':
    main()
