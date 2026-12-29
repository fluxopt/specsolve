# SPDX-FileCopyrightText: mathspec Contributors
#
# SPDX-License-Identifier: MIT

"""The prep layer: a PyPSA network as the tables the example specs declare.

Every parameter the files mark "data prep" is computed here, beside the plain
renames — the prep half of how specsolve builds the corpus's specs, shown on
the ladder page beside the tables it produces. `parity.py` is the caller and
cuts the tables to what each spec declares; nothing here imports mathspec
or specsolve — the mapping is pure PyPSA-and-pandas, handed over as polars tables.

Sparseness is meaning: a table row left out is an absent value on the other
side, so the sparse tables here (`*_set` pins, ramp limits, weights, the
limits PyPSA leaves infinite) drop their empty rows instead of shipping fills.

A table PyPSA keeps once for every scenario is written once, without a
``scenario`` column; `parity.py` spreads it over the scenarios a spec reads it
by. A plain run is one scenario and one period, each labelled here.
"""

from __future__ import annotations

import itertools
import math
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
import polars as pl
from pypsa.descriptors import get_switchable_as_dense

if TYPE_CHECKING:
    import pypsa

#: PyPSA component -> the dimension the file declares for it.
DIM = {
    'Generator': 'generator',
    'Link': 'link',
    'Process': 'process',
    'Load': 'load',
    'StorageUnit': 'storage_unit',
    'Store': 'store',
    'Line': 'line',
    'Transformer': 'transformer',
    'GlobalConstraint': 'global_constraint',
}

#: The one scenario of a network that declares none.
PLAIN_SCENARIO = 'base'

#: The one investment period of a network that declares none.
PLAIN_PERIOD = 0

#: The components whose build is a decision, with the nominal attribute PyPSA names it by.
NOMINAL = {
    'Generator': 'p_nom',
    'Link': 'p_nom',
    'Process': 'p_nom',
    'StorageUnit': 'p_nom',
    'Store': 'e_nom',
    'Line': 's_nom',
    'Transformer': 's_nom',
}

#: The components that commit, ramp and go into maintenance, each over its own power.
DISPATCHABLE = ('Generator', 'Link', 'Process')


def names(index: pd.Index) -> pd.Index:
    """A component index as its names — the ``name`` level once a network with scenarios stacks ``(scenario, name)``."""
    return index.get_level_values('name').unique() if index.nlevels > 1 else index


def keyed(index: pd.Index, dim: str) -> dict[str, object]:
    """The key columns a component index spells — *dim*, under a ``scenario`` column where the index carries one."""
    if index.nlevels > 1:
        return {'scenario': index.get_level_values('scenario'), dim: index.get_level_values('name').astype(str)}
    return {dim: index.astype(str)}


def timesteps(n: pypsa.Network) -> pd.Index:
    """The snapshots as the file's flat ``snapshot`` axis — the ``timestep`` level once a multi-period network stacks ``(period, timestep)``."""
    return n.snapshots.get_level_values('timestep') if n.snapshots.nlevels > 1 else n.snapshots


def scenario_labels(n: pypsa.Network) -> list[str]:
    return list(n.scenarios.astype(str)) if n.has_scenarios else [PLAIN_SCENARIO]


def period_labels(n: pypsa.Network) -> list[int]:
    return list(n.investment_periods) if n.snapshots.nlevels > 1 else [PLAIN_PERIOD]


def period_of(n: pypsa.Network) -> np.ndarray:
    """Each snapshot's investment period, in snapshot order."""
    if n.snapshots.nlevels > 1:
        return n.snapshots.get_level_values('period').to_numpy()
    return np.full(len(n.snapshots), PLAIN_PERIOD)


def first_scenario(table: pd.DataFrame | pd.Series) -> pd.DataFrame | pd.Series:
    """A per-component table read once, from the first scenario — what PyPSA refuses to differ by scenario."""
    if table.index.nlevels > 1:
        return table.groupby(level='name', sort=False).first()
    return table


def static(n: pypsa.Network, component: str, attr: str, default: object = float('nan')) -> pd.DataFrame:
    """A static attribute as ``(dim, value)``, one row per component — per scenario where the network has them."""
    table = n.static(component)
    values = table[attr].to_numpy() if attr in table.columns else [default] * len(table)
    return pd.DataFrame(keyed(table.index, DIM[component]) | {'value': values})


def varying(n: pypsa.Network, component: str, attr: str) -> pd.DataFrame:
    """A time-varying attribute as ``(snapshot, dim, value)``, static values broadcast over the snapshots as PyPSA does."""
    dense = get_switchable_as_dense(n, component, attr).set_axis(timesteps(n), axis=0)
    dense.columns.names = ['scenario', DIM[component]] if dense.columns.nlevels > 1 else [DIM[component]]
    table = dense.melt(ignore_index=False).reset_index(names='snapshot')
    return table.astype({DIM[component]: str, 'value': float})


def mapping(n: pypsa.Network, component: str, attr: str) -> pd.DataFrame:
    """What a component's *attr* names, as the mapping of that name the file declares on it.

    The file refuses a component with no row, so a blank is a label of its
    own, as PyPSA reads a blank carrier: one that matches no other.
    """
    table = first_scenario(n.static(component))
    named = table[attr].astype(str) if attr in table.columns else pd.Series('', index=table.index, dtype=str)
    return pd.DataFrame({DIM[component]: table.index.astype(str), attr: named.to_numpy()})


def per_component(component: str, values: pd.Series, dtype: object = float) -> pd.DataFrame:
    """One value per component, from a series indexed by name — or by ``(scenario, name)``."""
    return pd.DataFrame(keyed(values.index, DIM[component]) | {'value': values.to_numpy()}).astype({'value': dtype})


def long(component: str, dense: pd.DataFrame, dtype: object = float) -> pd.DataFrame:
    """A snapshot-by-component frame read long as ``(snapshot, dim, value)``."""
    table = dense.copy()
    table.index = pd.Index(table.index, name='snapshot')
    table.columns = pd.Index(table.columns.astype(str), name=DIM[component])
    return table.melt(ignore_index=False).reset_index().astype({'value': dtype})


# ---------------------------------------------------------------------------
# where an asset stands: investment periods
# ---------------------------------------------------------------------------


def active_by_period(n: pypsa.Network, component: str) -> pd.DataFrame:
    """Whether each asset stands in each investment period, names by periods — one column on a plain run."""
    c = n.components[component]
    if n.snapshots.nlevels > 1:
        table = pd.concat({p: c.get_active_assets(p) for p in n.investment_periods}, axis=1)
    else:
        table = c.get_active_assets().to_frame(PLAIN_PERIOD)
    return first_scenario(table).astype(bool)


def period_weights(n: pypsa.Network, column: str) -> pd.Series:
    if n.snapshots.nlevels > 1:
        return n.investment_period_weightings[column].loc[list(n.investment_periods)].astype(float)
    return pd.Series([1.0], index=[PLAIN_PERIOD])


def active_by_snapshot(n: pypsa.Network, component: str) -> pd.DataFrame:
    """Whether each asset stands at each snapshot — its period's flag, snapshots by names."""
    by_period = active_by_period(n, component)
    table = by_period[period_of(n)].T
    table.index = timesteps(n)
    return table


def standing(n: pypsa.Network, component: str) -> dict[str, object]:
    """``active``, ``active_asset``, ``capital_weight`` and ``first_active`` of one component — where it stands, and what that weighs.

    ``active_asset`` is the static ``active`` flag alone, PyPSA's ``active_assets``,
    so a unit that stands in no snapshot of the horizon still counts.
    """
    prefix = component
    by_period = active_by_period(n, component)
    weight = period_weights(n, 'objective')
    capital = (by_period.astype(float) * weight.reindex(by_period.columns).to_numpy()).sum(axis=1)
    earlier = by_period.astype(int).cumsum(axis=1).shift(1, axis=1).fillna(0) > 0
    first = (by_period & ~earlier).astype(float).T
    first.index = pd.Index(first.index, name='period')
    first.columns = pd.Index(first.columns.astype(str), name=DIM[component])
    return {
        f'{prefix}_active': long(component, active_by_snapshot(n, component), bool),
        f'{prefix}_active_asset': per_component(component, first_scenario(n.static(component)['active']), bool),
        f'{prefix}_capital_weight': per_component(component, capital),
        f'{prefix}_first_active': first.melt(ignore_index=False).reset_index().astype({'value': float}),
    }


def late_opening(n: pypsa.Network, component: str) -> dict[str, object]:
    """``opens_late`` and ``inactive_snapshots`` of a storage component — where it first stands past the first snapshot, and how long it does not."""
    active = active_by_snapshot(n, component)
    first = (active.astype(int).cumsum() == 1) & active
    first.iloc[0] = False
    return {
        f'{component}_opens_late': long(component, first, bool),
        f'{component}_inactive_snapshots': per_component(component, (~active).sum(), int),
    }


# ---------------------------------------------------------------------------
# ports: a link's outputs and a process's ports, read long
# ---------------------------------------------------------------------------


def _ports(n: pypsa.Network, component: str) -> list[tuple[str, str, str]]:
    """``(port, bus column, coefficient attribute)`` per port a multiport declares.

    A link's ports are its outputs, ``bus1`` on, each with ``efficiency``,
    ``efficiency2``, …; a process's are every bus it names, ``bus0`` on, each
    with ``rate0``, ``rate1``, …. PyPSA spells ``delay`` and ``cyclic_delay``
    the same way as the coefficient.
    """
    c = n.components[component]
    if component == 'Link':
        return [(p, f'bus{p}', 'efficiency' if p == '1' else f'efficiency{p}') for p in ['1', *c.additional_ports]]
    return [(str(p), f'bus{p}', f'rate{p}') for p in c.ports]


def _delay_attrs(component: str, coefficient: str) -> tuple[str, str]:
    suffix = coefficient.removeprefix('efficiency').removeprefix('rate')
    return f'delay{suffix}', f'cyclic_delay{suffix}'


def ports(n: pypsa.Network, component: str) -> dict[str, object]:
    """A multiport's ports read long — one label per port a component declares, its bus, its coefficient over the snapshots, its delay.

    PyPSA spells the ports across columns, and a component declares a port by
    naming a bus in one, so a component of any port count is as many labels
    here and one term in the balance. The label is the component and the
    column the port came from.

    PyPSA counts a delay in elapsed hours of generator weightings and delivers
    from the latest snapshot that far back, so the delay in whole snapshots is
    the hours over the weighting, rounded up. The file refuses uneven
    weightings under a delayed port, so the first snapshot's weighting is every
    snapshot's.
    """
    dim, port_dim = DIM[component], f'{DIM[component]}_output'
    table = n.static(component)
    blank = pd.Series('', index=table.index, dtype=str)
    hours = float(n.snapshot_weightings['generators'].iloc[0])
    statics, coefficients = [], []
    for port, bus_column, coefficient in _ports(n, component):
        delay_attr, cyclic_attr = _delay_attrs(component, coefficient)
        buses = table.get(bus_column, blank).astype(str)
        declared = buses.to_numpy() != ''
        delays = np.ceil(table.get(delay_attr, pd.Series(0, index=table.index)).fillna(0) / hours).astype(int)
        cyclic = table.get(cyclic_attr, pd.Series(True, index=table.index)).fillna(True).astype(bool)
        keys = keyed(table.index, dim)
        static = pd.DataFrame(
            keys | {'bus': buses.to_numpy(), 'delay': delays.to_numpy(), 'cyclic_delay': cyclic.to_numpy()}
        )
        static[port_dim] = static[dim] + '_bus' + port
        statics.append(static[declared])
        dense = get_switchable_as_dense(n, component, coefficient).set_axis(timesteps(n), axis=0)
        dense.columns.names = ['scenario', dim] if dense.columns.nlevels > 1 else [dim]
        melted = dense.melt(ignore_index=False).reset_index(names='snapshot').astype({dim: str, 'value': float})
        melted[port_dim] = melted[dim] + '_bus' + port
        named = set(static.loc[declared, port_dim])
        coefficients.append(melted[melted[port_dim].isin(named)].drop(columns=dim))
    every = pd.concat(statics, ignore_index=True)
    keys = [k for k in ('scenario', port_dim) if k in every.columns]
    once = every.drop_duplicates(port_dim)
    prefix = component
    return {
        port_dim: pl.Series(port_dim, list(pd.unique(once[port_dim])), dtype=pl.String),
        f'{port_dim}.{dim}': once[[port_dim, dim]].reset_index(drop=True),
        f'{port_dim}.bus': once[[port_dim, 'bus']].reset_index(drop=True),
        f'{prefix}_output_delay': every[[*keys, 'delay']].rename(columns={'delay': 'value'}),
        f'{prefix}_output_cyclic_delay': every[[*keys, 'cyclic_delay']].rename(columns={'cyclic_delay': 'value'}),
        f'{prefix}_{"efficiency" if component == "Link" else "rate"}': pd.concat(coefficients, ignore_index=True),
    }


# ---------------------------------------------------------------------------
# commitment, modules and maintenance: Generator, Link and Process alike
# ---------------------------------------------------------------------------


def _came_in_on(table: pd.DataFrame) -> pd.Series:
    """Whether a unit was on before the first snapshot — PyPSA's status history at lag one.

    A committable unit came in on where it brought in up time and no down
    time, since PyPSA reads the down time first; one that is not committable
    is always on.
    """
    up = table.get('up_time_before', pd.Series(1, index=table.index))
    down = table.get('down_time_before', pd.Series(0, index=table.index))
    return ~table['committable'].astype(bool) | ((down == 0) & (up > 0))


def _brought_in(n: pypsa.Network, component: str, kind: str) -> pd.DataFrame:
    """One while the start or stop a unit brought into the horizon still binds its minimum up or down time, zero elsewhere.

    PyPSA places the start ``up_time_before`` snapshots before the first, and
    the stop ``down_time_before``, and counts it at position ``k`` while
    ``before + k < min_time``. A stop is read first, so a unit that brought in
    down time brought in no start; one that is not committable brought in
    neither.
    """
    table = n.static(component)
    stamps = list(timesteps(n))
    committable = table['committable'].astype(bool)
    down = table.get('down_time_before', pd.Series(0, index=table.index))
    before = (
        down if kind == 'down' else table.get('up_time_before', pd.Series(1, index=table.index)).where(down == 0, 0)
    )
    minimum = table.get(f'min_{kind}_time', pd.Series(0, index=table.index))
    rows = []
    for key in table.index:
        binds = bool(committable.loc[key]) and before.loc[key] > 0
        scenario = {'scenario': key[0]} if table.index.nlevels > 1 else {}
        name = key[1] if table.index.nlevels > 1 else key
        rows.extend(
            scenario
            | {
                'snapshot': t,
                DIM[component]: str(name),
                'value': float(binds and before.loc[key] + k < minimum.loc[key]),
            }
            for k, t in enumerate(stamps)
        )
    columns = [*(['scenario'] if table.index.nlevels > 1 else []), 'snapshot', DIM[component], 'value']
    return pd.DataFrame(rows, columns=columns).astype({'value': float})


def _modules_installed(n: pypsa.Network, component: str) -> pd.DataFrame:
    """The whole modules a build has standing — ``p_nom / p_nom_mod`` where a fixed build is modular, one where it is not.

    PyPSA refuses a fixed modular build whose nominal power is not a whole number of modules, so the
    division is exact and left unrounded: a fraction here is a network this prep should not have taken.
    """
    table = n.static(component)
    modular = ~table['p_nom_extendable'] & (table.get('p_nom_mod', 0.0) > 0)
    counts = table['p_nom'].where(modular, 1.0) / table.get('p_nom_mod', 1.0).where(modular, 1.0)
    return per_component(component, counts)


def _big_m(n: pypsa.Network, component: str, committable_big_m: float | None) -> pd.DataFrame:
    """PyPSA's own big-M for a committable extendable build, under the ``committable_big_m`` the run passes."""
    c = n.components[component]
    applies = c.committables.intersection(c.extendables)
    if applies.empty:
        return pd.DataFrame({DIM[component]: [], 'value': []}).astype({DIM[component]: str, 'value': float})
    values = c.get_committable_big_m_values(names=applies, committable_big_m=committable_big_m).to_series()
    return (
        per_component(component, values)
        if values.index.nlevels == 1
        else per_component(component, values.reorder_levels(['scenario', 'name']))
    )


def maintenance(n: pypsa.Network, component: str) -> dict[str, object]:
    """What maintenance a component takes: the events, their cover and where none may start.

    A start covers itself and the snapshots after it until their generator
    weightings reach the duration — PyPSA's first window end whose cumulative
    weighting meets ``maintenance_duration`` less a relative ``1e-6``. A start
    is blocked where its window runs past the last snapshot or into a snapshot the
    unit does not stand in, and never for a unit that is not maintainable.
    """
    dim = DIM[component]
    table = n.static(component)
    maintainable = table.get('maintainable', pd.Series(False, index=table.index)).astype(bool)
    weights = n.snapshot_weightings['generators'].to_numpy(dtype=float)
    cum = weights.cumsum()
    cum_prev = cum - weights
    stamps = list(timesteps(n))
    total = len(stamps)
    active = active_by_snapshot(n, component)
    covers, blocked = [], []
    for key, unit in table.iterrows():
        scenario = {'scenario': key[0]} if table.index.nlevels > 1 else {}
        name = str(key[1] if table.index.nlevels > 1 else key)
        if not maintainable.loc[key]:
            blocked.extend(scenario | {'snapshot': t, dim: name, 'value': False} for t in stamps)
            continue
        ends = np.searchsorted(cum, float(unit['maintenance_duration']) * (1 - 1e-6) + cum_prev)
        standing_ = active[name].to_numpy() if name in active.columns else np.ones(total, dtype=bool)
        for start, end in enumerate(ends):
            covers.extend(
                scenario | {dim: name, 'start': stamps[start], 'snapshot': stamps[t]}
                for t in range(start, min(end, total - 1) + 1)
            )
            inside = range(start, min(end, total - 1) + 1)
            valid = standing_[start] and end < total and all(standing_[t] for t in inside)
            blocked.append(
                scenario | {'snapshot': stamps[start], dim: name, 'value': bool(standing_[start] and not valid)}
            )
    keys = ['scenario'] if table.index.nlevels > 1 else []
    return {
        f'{component}_maintainable': per_component(component, first_scenario(maintainable), bool),
        f'{component}_maintenance_pu': static(n, component, 'maintenance_pu')[lambda f: f['value'].notna()],
        f'{component}_maintenance_events': static(n, component, 'maintenance_events', 0)
        .fillna({'value': 0})
        .astype({'value': int}),
        f'{component}_maintenance_duration': pd.DataFrame(
            keyed(table.index, dim)
            | {'value': table.get('maintenance_duration', pd.Series(np.nan, index=table.index)).to_numpy()}
        )[maintainable.to_numpy()],
        f'{component}_maintenance_cover': pd.DataFrame(covers, columns=[*keys, dim, 'start', 'snapshot']),
        f'{component}_maintenance_start_blocked': pd.DataFrame(
            blocked, columns=[*keys, 'snapshot', dim, 'value']
        ).astype({'value': bool}),
    }


def dispatchable(n: pypsa.Network, component: str, optimize: dict) -> dict[str, object]:
    """Commitment, ramps, modules, maintenance and costs of a generator, link or process — PyPSA treats the three alike."""
    p = component
    table = n.static(component)
    came_in_on = _came_in_on(table)
    p_init = table.get('p_init', pd.Series(np.nan, index=table.index))
    min_pu = get_switchable_as_dense(n, component, 'p_min_pu')
    return {
        f'{p}_p_nom': static(n, component, 'p_nom'),
        f'{p}_p_nom_extendable': static(n, component, 'p_nom_extendable'),
        f'{p}_p_min_pu': varying(n, component, 'p_min_pu'),
        f'{p}_p_max_pu': varying(n, component, 'p_max_pu'),
        f'{p}_marginal_cost': varying(n, component, 'marginal_cost'),
        f'{p}_marginal_cost_quadratic': varying(n, component, 'marginal_cost_quadratic'),
        f'{p}_p_set': varying(n, component, 'p_set').dropna(),
        f'{p}_p_nom_min': static(n, component, 'p_nom_min'),
        f'{p}_p_nom_max': limit(n, component, 'p_nom_max'),
        f'{p}_capital_cost': per_component(component, n.components[component].periodized_cost.to_series())
        if not n.has_scenarios
        else _periodized(n, component),
        f'{p}_p_nom_set': static(n, component, 'p_nom_set').dropna(),
        f'{p}_committable': static(n, component, 'committable'),
        f'{p}_ramp_limit_up': varying(n, component, 'ramp_limit_up').dropna(),
        f'{p}_ramp_limit_down': varying(n, component, 'ramp_limit_down').dropna(),
        f'{p}_ramp_limit_start_up': static(n, component, 'ramp_limit_start_up').dropna(),
        f'{p}_ramp_limit_shut_down': static(n, component, 'ramp_limit_shut_down').dropna(),
        f'{p}_min_up_time': static(n, component, 'min_up_time', 0),
        f'{p}_min_down_time': static(n, component, 'min_down_time', 0),
        f'{p}_status_initial': per_component(component, came_in_on.astype(float)),
        f'{p}_p_init': pd.DataFrame(
            keyed(table.index, DIM[component]) | {'value': p_init.where(came_in_on, 0.0).to_numpy(dtype=float)}
        ).dropna(),
        f'{p}_up_time_brought_in': _brought_in(n, component, 'up'),
        f'{p}_down_time_brought_in': _brought_in(n, component, 'down'),
        f'{p}_e_sum_min': limit(n, component, 'e_sum_min'),
        f'{p}_e_sum_max': limit(n, component, 'e_sum_max'),
        f'{p}_start_up_cost': varying(n, component, 'start_up_cost'),
        f'{p}_shut_down_cost': varying(n, component, 'shut_down_cost'),
        f'{p}_stand_by_cost': varying(n, component, 'stand_by_cost'),
        f'{p}_p_nom_mod': static(n, component, 'p_nom_mod', 0.0).query('value > 0'),
        f'{p}_modules_installed': _modules_installed(n, component),
        f'{p}_big_m': _big_m(n, component, optimize.get('committable_big_m')),
        f'{p}_p_min_pu_nonneg': per_component(
            component,
            (min_pu >= 0).all().groupby(level='name').all() if min_pu.columns.nlevels > 1 else (min_pu >= 0).all(),
            bool,
        ),
        **maintenance(n, component),
        **standing(n, component),
    }


def _periodized(n: pypsa.Network, component: str) -> pd.DataFrame:
    """PyPSA's periodized capital cost per scenario and component."""
    cost = n.components[component].periodized_cost.to_series()
    cost = cost.reorder_levels(['scenario', 'name']) if cost.index.nlevels > 1 else cost
    return per_component(component, cost)


def capital_cost(n: pypsa.Network, component: str) -> pd.DataFrame:
    return _periodized(n, component)


# ---------------------------------------------------------------------------
# storage
# ---------------------------------------------------------------------------


def weighting(n: pypsa.Network, column: str) -> pd.DataFrame:
    return pd.DataFrame({'snapshot': timesteps(n), 'value': n.snapshot_weightings[column].to_numpy()})


def _retention(n: pypsa.Network, component: str) -> pd.DataFrame:
    """``(1 - standing_loss) ** elapsed hours`` per snapshot — the share kept over it."""
    lost = varying(n, component, 'standing_loss')
    hours = dict(zip(timesteps(n), n.snapshot_weightings['stores'].to_numpy(), strict=True))
    lost['value'] = (1.0 - lost['value']) ** lost['snapshot'].map(hours)
    return lost


def _per_period_flag(n: pypsa.Network, component: str, attr: str, multi: bool) -> pd.DataFrame:
    """A per-period storage flag — PyPSA reads it only under ``multi_investment_periods``, so false otherwise."""
    flags = static(n, component, attr, False).fillna({'value': False}).astype({'value': bool})
    if not multi:
        flags['value'] = False
    return flags


def finite(table: pd.DataFrame) -> pd.DataFrame:
    """*table*'s rows whose value is finite — PyPSA's infinite limit is no limit, which the file reads as no row."""
    return table[np.isfinite(table['value'].to_numpy(dtype=float))]


def limit(n: pypsa.Network, component: str, attr: str) -> pd.DataFrame:
    """A static limit where it is finite; one the network does not set is no row."""
    return finite(static(n, component, attr, float('inf')))


def _split_dispatch(n: pypsa.Network) -> pd.DataFrame:
    """Which stores PyPSA gives a charging variable apart from the net dispatch — its own ``split_dispatch()``."""
    split = n.components['Store'].split_dispatch().to_series()
    if split.index.nlevels > 1:
        split = split.reorder_levels(['scenario', 'name'])
    return per_component('Store', split, bool)


def storage(n: pypsa.Network, multi: bool) -> dict[str, object]:
    """What a storage unit and a store take, over and beyond their standing."""
    return {
        'StorageUnit_p_nom': static(n, 'StorageUnit', 'p_nom'),
        'StorageUnit_p_nom_extendable': static(n, 'StorageUnit', 'p_nom_extendable'),
        'StorageUnit_p_nom_mod': static(n, 'StorageUnit', 'p_nom_mod', 0.0).query('value > 0'),
        'StorageUnit_p_min_pu': varying(n, 'StorageUnit', 'p_min_pu'),
        'StorageUnit_p_max_pu': varying(n, 'StorageUnit', 'p_max_pu'),
        'StorageUnit_max_hours': static(n, 'StorageUnit', 'max_hours'),
        'StorageUnit_efficiency_store': varying(n, 'StorageUnit', 'efficiency_store'),
        'StorageUnit_efficiency_dispatch': varying(n, 'StorageUnit', 'efficiency_dispatch'),
        'StorageUnit_sign': per_component('StorageUnit', first_scenario(n.static('StorageUnit')['sign'])),
        'StorageUnit_retention': _retention(n, 'StorageUnit'),
        'StorageUnit_inflow': varying(n, 'StorageUnit', 'inflow'),
        'StorageUnit_state_of_charge_initial': static(n, 'StorageUnit', 'state_of_charge_initial'),
        'StorageUnit_cyclic_state_of_charge': static(n, 'StorageUnit', 'cyclic_state_of_charge'),
        'StorageUnit_cyclic_state_of_charge_per_period': _per_period_flag(
            n, 'StorageUnit', 'cyclic_state_of_charge_per_period', multi
        ),
        'StorageUnit_state_of_charge_initial_per_period': _per_period_flag(
            n, 'StorageUnit', 'state_of_charge_initial_per_period', multi
        ),
        'StorageUnit_marginal_cost': varying(n, 'StorageUnit', 'marginal_cost'),
        'StorageUnit_marginal_cost_quadratic': varying(n, 'StorageUnit', 'marginal_cost_quadratic'),
        'StorageUnit_marginal_cost_storage': varying(n, 'StorageUnit', 'marginal_cost_storage'),
        'StorageUnit_spill_cost': varying(n, 'StorageUnit', 'spill_cost'),
        'StorageUnit_p_set': varying(n, 'StorageUnit', 'p_set').dropna(),
        'StorageUnit_p_dispatch_set': varying(n, 'StorageUnit', 'p_dispatch_set').dropna(),
        'StorageUnit_p_store_set': varying(n, 'StorageUnit', 'p_store_set').dropna(),
        'StorageUnit_state_of_charge_set': varying(n, 'StorageUnit', 'state_of_charge_set').dropna(),
        'StorageUnit_p_nom_min': static(n, 'StorageUnit', 'p_nom_min'),
        'StorageUnit_p_nom_max': limit(n, 'StorageUnit', 'p_nom_max'),
        'StorageUnit_capital_cost': capital_cost(n, 'StorageUnit'),
        'StorageUnit_p_nom_set': static(n, 'StorageUnit', 'p_nom_set').dropna(),
        **standing(n, 'StorageUnit'),
        **late_opening(n, 'StorageUnit'),
        'Store_e_nom': static(n, 'Store', 'e_nom'),
        'Store_e_nom_extendable': static(n, 'Store', 'e_nom_extendable'),
        'Store_e_nom_mod': static(n, 'Store', 'e_nom_mod', 0.0).query('value > 0'),
        'Store_e_min_pu': varying(n, 'Store', 'e_min_pu'),
        'Store_e_max_pu': varying(n, 'Store', 'e_max_pu'),
        'Store_sign': per_component('Store', first_scenario(n.static('Store')['sign'])),
        'Store_retention': _retention(n, 'Store'),
        'Store_e_initial': static(n, 'Store', 'e_initial'),
        'Store_e_cyclic': static(n, 'Store', 'e_cyclic'),
        'Store_e_cyclic_per_period': _per_period_flag(n, 'Store', 'e_cyclic_per_period', multi),
        'Store_e_initial_per_period': _per_period_flag(n, 'Store', 'e_initial_per_period', multi),
        'Store_marginal_cost': varying(n, 'Store', 'marginal_cost'),
        'Store_marginal_cost_quadratic': varying(n, 'Store', 'marginal_cost_quadratic'),
        'Store_marginal_cost_storage': varying(n, 'Store', 'marginal_cost_storage'),
        'Store_e_set': varying(n, 'Store', 'e_set').dropna(),
        'Store_p_set': varying(n, 'Store', 'p_set').dropna(),
        'Store_e_nom_min': static(n, 'Store', 'e_nom_min'),
        'Store_e_nom_max': limit(n, 'Store', 'e_nom_max'),
        'Store_capital_cost': capital_cost(n, 'Store'),
        'Store_e_nom_set': static(n, 'Store', 'e_nom_set').dropna(),
        'Store_max_hours': limit(n, 'Store', 'max_hours'),
        'Store_p_min_pu': varying(n, 'Store', 'p_min_pu'),
        'Store_p_max_pu': varying(n, 'Store', 'p_max_pu'),
        'Store_efficiency_store': varying(n, 'Store', 'efficiency_store'),
        'Store_efficiency_dispatch': varying(n, 'Store', 'efficiency_dispatch'),
        'Store_inflow': varying(n, 'Store', 'inflow'),
        'Store_spill_cost': varying(n, 'Store', 'spill_cost'),
        'Store_marginal_cost_store': varying(n, 'Store', 'marginal_cost_store'),
        'Store_marginal_cost_dispatch': varying(n, 'Store', 'marginal_cost_dispatch'),
        'Store_cycles_max': limit(n, 'Store', 'cycles_max'),
        'Store_e_sum_min': limit(n, 'Store', 'e_sum_min'),
        'Store_e_sum_max': limit(n, 'Store', 'e_sum_max'),
        'Store_split_dispatch': _split_dispatch(n),
        **standing(n, 'Store'),
        **late_opening(n, 'Store'),
    }


# ---------------------------------------------------------------------------
# passive branches: cycles, losses, outages
# ---------------------------------------------------------------------------


def _everywhere(table: pd.DataFrame, labels: dict[str, list]) -> pd.DataFrame:
    """*table* with a zero at every combination of *labels* it has no row for — a table the file refuses to find short."""
    product = pd.MultiIndex.from_product(list(labels.values()), names=list(labels)).to_frame(index=False)
    return product.merge(table, on=list(labels), how='left').fillna({'value': 0.0}).astype({'value': float})


def _cycle_periods(n: pypsa.Network, multi: bool) -> list[tuple[object, object]]:
    """``(label, investment_period)`` per period PyPSA builds cycles for — every period under ``multi_investment_periods``, else the one with no period, which takes every branch."""
    return [(p, p) for p in period_labels(n)] if multi else [(PLAIN_PERIOD, None)]


def _cycle_weights(n: pypsa.Network, multi: bool) -> dict[str, object]:
    """The KVL rows PyPSA itself writes, per period and branch — ``n.cycle_matrix(apply_weights=True)``, times the 1e5 PyPSA scales every cycle row by for conditioning.

    Each period has its own basis, of the branches standing in it, so a cycle
    label is a position in its period's basis. A branch whose weight is NaN — an
    extendable one at zero nominal rating, whose per-unit reactance is infinite
    — has no term: linopy drops it.

    A transformer's phase shift enters the same rows: a fixed one as a constant
    in radians at each snapshot of the period, a varying one as the shift
    decision times its cycle sign and π/180. PyPSA builds the basis from the
    first scenario only, and adds a shift only for a transformer that stands;
    a fixed shift of zero adds nothing and has no row.
    """
    n.determine_network_topology()
    n.calculate_dependent_values()
    transformers = first_scenario(n.static('Transformer'))
    varying_ = transformers['phase_shift_min'] < transformers['phase_shift_max']
    dense = get_switchable_as_dense(n, 'Transformer', 'phase_shift').set_axis(timesteps(n), axis=0)
    if dense.columns.nlevels > 1:
        dense = dense.T.groupby(level='name').first().T
    active = active_by_snapshot(n, 'Transformer')
    stamps = pd.Series(period_of(n) if multi else PLAIN_PERIOD, index=timesteps(n))
    rows: dict[str, list[dict]] = {'Line': [], 'Transformer': []}
    shift_rows, decision_rows = [], []
    basis: dict[object, set[str]] = {}
    for label, period in _cycle_periods(n, multi):
        weighted = n.cycle_matrix(investment_period=period, apply_weights=True) * 1e5
        if weighted.empty:
            continue
        basis[label] = {str(cycle) for cycle in weighted.columns}
        for (kind, name), weights in weighted.iterrows():
            rows.setdefault(kind, [])
            rows[kind].extend(
                {'period': label, DIM[kind]: str(name), 'cycle': str(cycle), 'value': float(w)}
                for cycle, w in weights.items()
                if w and not math.isnan(w)
            )
        plain = n.cycle_matrix(investment_period=period, apply_weights=False)
        if 'Transformer' not in plain.index.get_level_values(0):
            continue
        snapshots = stamps.index[stamps.to_numpy() == label]
        for name, signs in plain.loc['Transformer'].iterrows():
            for cycle, sign in signs.items():
                if not sign:
                    continue
                if varying_.get(name, False):
                    decision_rows.append(
                        {
                            'period': label,
                            'transformer': str(name),
                            'cycle': str(cycle),
                            'value': sign * math.pi / 180 * 1e5,
                        }
                    )
                    continue
                shift_rows.extend(
                    {
                        'snapshot': t,
                        'transformer': str(name),
                        'cycle': str(cycle),
                        'value': float(sign) * float(dense.at[t, name]) * math.pi / 180 * 1e5,
                    }
                    for t in snapshots
                    if dense.at[t, name] and active.at[t, name]
                )
    line = pd.DataFrame(rows['Line'], columns=['period', 'line', 'cycle', 'value']).astype({'value': float})
    transformer = pd.DataFrame(rows['Transformer'], columns=['period', 'transformer', 'cycle', 'value']).astype(
        {'value': float}
    )
    cycles = list(pd.unique(pd.concat([line['cycle'], transformer['cycle']])))
    return {
        'cycle': pl.Series('cycle', cycles, dtype=pl.String),
        'Cycle_in_basis': pd.DataFrame(
            [
                {'period': label, 'cycle': cycle, 'value': cycle in basis.get(label, set())}
                for label, _ in _cycle_periods(n, multi)
                for cycle in cycles
            ],
            columns=['period', 'cycle', 'value'],
        ).astype({'value': bool}),
        'Line_cycle_weight': line,
        'Transformer_cycle_weight': transformer,
        'Transformer_phase_shift_weight': pd.DataFrame(
            shift_rows, columns=['snapshot', 'transformer', 'cycle', 'value']
        ).astype({'value': float}),
        'Transformer_phase_shift_cycle_weight': _everywhere(
            pd.DataFrame(decision_rows, columns=['period', 'transformer', 'cycle', 'value']),
            {
                'period': [label for label, _ in _cycle_periods(n, multi)],
                'transformer': list(transformers.index.astype(str)),
                'cycle': cycles,
            },
        ),
        'Transformer_phase_shift_varying': per_component('Transformer', varying_, bool),
        'Transformer_phase_shift_min': finite(per_component('Transformer', transformers['phase_shift_min'])),
        'Transformer_phase_shift_max': finite(per_component('Transformer', transformers['phase_shift_max'])),
        'Transformer_phase_shift_fixed': long('Transformer', dense),
    }


def _loss_cuts(n: pypsa.Network, component: str, losses: dict) -> dict[str, object]:
    """The cuts PyPSA holds a branch's loss above — tangents, or secants placed by its tolerance loop.

    Per branch and snapshot: the loss at rating, ``r_pu_eff * (s_max_pu * s_nom_max)**2``.
    A tangent ``k`` of ``segments`` touches the curve at ``p_k = k/segments`` of the
    rating, slope ``2 * r_pu_eff * p_k`` and offset ``loss_k - slope_k * p_k``. A
    secant joins consecutive breakpoints ``a, b`` of PyPSA's
    `define_secant_loss_constraints`, slope ``2 * sqrt(atol * r) * (a + b)`` and
    offset ``-4 * atol * a * b`` in its factors; a branch without resistance
    takes every cut at zero, and its loss at rating is zero at any rating —
    also where its ``r_pu_eff`` is undefined, at a zero ``s_nom``.

    A lossless run writes no cut.
    """
    dim = DIM[component]
    table = n.static(component)
    empty = pd.DataFrame({'snapshot': [], dim: [], 'value': []})
    if table.empty:
        return {'max': empty, 'slope': empty.assign(segment=[]), 'offset': empty.assign(segment=[]), 'segments': []}
    n.calculate_dependent_values()
    top = get_switchable_as_dense(n, component, 's_max_pu').set_axis(timesteps(n), axis=0)
    rating = table['s_nom_max'].where(table['s_nom_extendable'], table['s_nom'])
    if top.columns.nlevels > 1:
        rating.index = top.columns
    top = top * rating
    r = table['r_pu_eff'].copy()
    if top.columns.nlevels > 1:
        r.index = top.columns

    def melt(dense: pd.DataFrame) -> pd.DataFrame:
        wide = dense.copy()
        wide.columns.names = ['scenario', dim] if wide.columns.nlevels > 1 else [dim]
        return wide.melt(ignore_index=False).reset_index(names='snapshot').astype({dim: str, 'value': float})

    slopes, offsets = [], []
    if losses.get('mode') == 'secants':
        atol, rtol = float(losses.get('atol', 1)), float(losses.get('rtol', 0.1))
        max_segments = int(losses.get('max_segments', 20))
        lossy = r > 0
        p_1 = np.where(lossy, 2 * np.sqrt(atol / r.where(lossy, 1.0)), 0)
        target = top.max().where(lossy, 0) / pd.Series(np.where(lossy, p_1, 1.0), index=r.index)
        factors = [0.0, 1.0]
        while (factors[-1] < target.where(lossy, 0)).any():
            k = len(factors)
            factors.append(factors[-1] * max(k / (k - 1), 1 + 2 * (rtol + math.sqrt(rtol + rtol**2))))
            if k >= max_segments:
                break
        for k, (a, b) in enumerate(itertools.pairwise(factors)):
            slope = (2 * np.sqrt(atol * r) * (a + b)).where(lossy, 0.0)
            offset = pd.Series(-4 * atol * a * b, index=r.index).where(lossy, 0.0)
            slopes.append(melt(top * 0 + slope).assign(segment=k))
            offsets.append(melt(top * 0 + offset).assign(segment=k))
        segments = list(range(len(factors) - 1))
    else:
        count = int(losses.get('segments', 0))
        for k in range(1, count + 1):
            p_k = k / count * top
            slopes.append(melt(2 * r * p_k).assign(segment=k))
            offsets.append(melt(r * p_k**2 - 2 * r * p_k * p_k).assign(segment=k))
        segments = list(range(1, count + 1))
    at_rating = r * top**2
    at_rating.loc[:, (table['r'] == 0).to_numpy()] = 0.0
    return {
        'max': melt(at_rating),
        'slope': pd.concat(slopes, ignore_index=True) if slopes else empty.assign(segment=[]),
        'offset': pd.concat(offsets, ignore_index=True) if offsets else empty.assign(segment=[]),
        'segments': segments,
    }


def _loss_options(optimize: dict, outages: object) -> dict:
    """PyPSA's ``transmission_losses`` as a mapping — none in a security-constrained run, which PyPSA builds without it."""
    losses = optimize.get('transmission_losses', False)
    if outages is not None or not losses:
        return {}
    if losses is True:
        return {'mode': 'secants'}
    if isinstance(losses, int):
        return {'mode': 'tangents', 'segments': losses}
    return dict(losses)


def losses(n: pypsa.Network, optimize: dict, outages: object) -> dict[str, object]:
    """The loss cuts of lines and transformers over one ``segment`` dimension.

    PyPSA places secants per component, so one may need fewer than the other.
    At a segment it lacks, a component takes the zero cut, ``loss >= 0``, as
    PyPSA gives a branch without resistance. A lossless run models no loss, so
    its loss at rating is 0, also at an extendable branch with no cap.
    """
    options = _loss_options(optimize, outages)
    tables: dict[str, object] = {'transmission_losses': bool(options)}
    cuts = {component: _loss_cuts(n, component, options) for component in ('Line', 'Transformer')}
    segments = sorted({k for cut in cuts.values() for k in cut['segments']})
    for component, cut in cuts.items():
        tables |= {
            f'{component}_loss_max': cut['max'] if options else cut['max'].assign(value=0.0),
            f'{component}_loss_slope': _padded(cut['slope'], cut['max'], cut['segments'], segments),
            f'{component}_loss_offset': _padded(cut['offset'], cut['max'], cut['segments'], segments),
        }
    tables['segment'] = pl.Series('segment', segments, dtype=pl.Int64)
    return tables


def _padded(table: pd.DataFrame, top: pd.DataFrame, own: list[int], segments: list[int]) -> pd.DataFrame:
    missing = [k for k in segments if k not in own]
    if not missing or top.empty:
        return table
    zero = top.assign(value=0.0)
    return pd.concat([table, *(zero.assign(segment=k) for k in missing)], ignore_index=True)


def _outage_list(n: pypsa.Network, outages: object) -> list[tuple[str, str]]:
    """``(component, name)`` per branch a security-constrained run takes out — a plain list names lines."""
    if outages is None:
        return []
    if isinstance(outages, pd.MultiIndex):
        return [(str(c), str(name)) for c, name in outages]
    return [('Line', str(name)) for name in outages]


def outage_label(component: str, name: str) -> str:
    return f'{component}-{name}'


def security(n: pypsa.Network, outages: object, multi: bool) -> dict[str, object]:
    """The outages and each branch's share of an outaged branch's flow — PyPSA's BODF per period and sub-network.

    PyPSA finds each period's sub-networks among the branches standing in it,
    and the plain run's among every branch. On a network with scenarios it
    reads the topology of the first scenario, which is what a share with no
    scenario states.
    """
    taken = _outage_list(n, outages)
    rows: dict[str, list[dict]] = {'Line': [], 'Transformer': []}
    if taken:
        single = n.get_scenario(n.scenarios[0]) if n.has_scenarios else n
        for label, period in _cycle_periods(n, multi):
            if period is None:
                single.determine_network_topology()
            else:
                single.determine_network_topology(investment_period=period, skip_isolated_buses=True)
            single.calculate_dependent_values()
            for sub_network in single.c.sub_networks.static.obj:
                branches = sub_network.branches_i()
                inside = [(c, name) for c, name in taken if (c, name) in branches]
                if not inside:
                    continue
                sub_network.calculate_BODF()
                bodf = pd.DataFrame(sub_network.BODF, index=branches, columns=branches)
                for c_out, out in inside:
                    for (c_aff, affected), share in bodf[(c_out, out)].items():
                        rows[c_aff].append(
                            {
                                'period': label,
                                DIM[c_aff]: str(affected),
                                'outage': outage_label(c_out, out),
                                'value': float(share),
                            }
                        )
    labels = [outage_label(c, name) for c, name in taken]
    return {
        'outage': pl.Series('outage', labels, dtype=pl.String),
        'outage.line': pd.DataFrame(
            {
                'outage': [outage_label(c, x) for c, x in taken if c == 'Line'],
                'line': [x for c, x in taken if c == 'Line'],
            }
        ),
        'outage.transformer': pd.DataFrame(
            {
                'outage': [outage_label(c, x) for c, x in taken if c == 'Transformer'],
                'transformer': [x for c, x in taken if c == 'Transformer'],
            }
        ),
        'Line_BODF': pd.DataFrame(rows['Line'], columns=['period', 'line', 'outage', 'value']).astype({'value': float}),
        'Transformer_BODF': pd.DataFrame(
            rows['Transformer'], columns=['period', 'transformer', 'outage', 'value']
        ).astype({'value': float}),
    }


def _angle_limit(n: pypsa.Network, component: str) -> pd.DataFrame:
    """A branch's ``v_ang_max`` where it is finite — PyPSA builds no angle row elsewhere, and none for a line that is not AC."""
    limits = limit(n, component, 'v_ang_max')
    if component == 'Line':
        carriers = first_scenario(n.static('Line'))['carrier'].astype(str)
        limits = limits[limits['line'].map(carriers).eq('AC').to_numpy()]
    return limits


def branches(n: pypsa.Network) -> dict[str, object]:
    """What a line and a transformer take, beyond their cycles, losses and outages.

    ``x_pu_eff_inv`` is one over PyPSA's own ``x_pu_eff``, from
    ``calculate_dependent_values``, so an infinite reactance gives 0 and the
    angle rows pin the flow to 0, as PyPSA does.
    """
    n.calculate_dependent_values()
    out: dict[str, object] = {}
    for component in ('Line', 'Transformer'):
        p = component
        out |= {
            f'{p}_s_nom': static(n, component, 's_nom'),
            f'{p}_s_nom_extendable': static(n, component, 's_nom_extendable'),
            f'{p}_s_nom_mod': static(n, component, 's_nom_mod', 0.0).query('value > 0'),
            f'{p}_v_ang_max': _angle_limit(n, component),
            f'{p}_x_pu_eff_inv': static(n, component, 'x_pu_eff').assign(value=lambda t: 1.0 / t['value']),
            f'{p}_s_max_pu': varying(n, component, 's_max_pu'),
            f'{p}_s_nom_min': static(n, component, 's_nom_min'),
            f'{p}_s_nom_max': limit(n, component, 's_nom_max'),
            f'{p}_capital_cost': capital_cost(n, component),
            f'{p}_s_nom_set': static(n, component, 's_nom_set').dropna(),
            f'{p}_s_set': varying(n, component, 's_set').dropna(),
            f'{DIM[component]}.bus0': mapping(n, component, 'bus0'),
            f'{DIM[component]}.bus1': mapping(n, component, 'bus1'),
            **standing(n, component),
        }
    return out


# ---------------------------------------------------------------------------
# scenarios, periods, carriers
# ---------------------------------------------------------------------------


def scenarios(n: pypsa.Network) -> dict[str, object]:
    """The scenario dimension, its weights and the risk preference's two scalars — one scenario of weight one on a plain run.

    PyPSA builds the tail only where a risk preference is set, an ``omega`` of
    zero included, so the scalars have a row there and none elsewhere.
    """
    labels = scenario_labels(n)
    weights = n.scenario_weightings['weight'].to_numpy(dtype=float) if n.has_scenarios else [1.0]
    risk = n.risk_preference
    return {
        'scenario': pl.Series('scenario', labels, dtype=pl.String),
        'scenario_weight': pd.DataFrame({'scenario': labels, 'value': weights}),
        'CVaR_omega': pd.DataFrame({'value': [float(risk['omega'])] if risk else []}, dtype=float),
        'CVaR_alpha': pd.DataFrame({'value': [float(risk['alpha'])] if risk else []}, dtype=float),
    }


def periods(n: pypsa.Network, multi: bool) -> dict[str, object]:
    """The investment periods, their weights and the period each snapshot falls in — weight one unless PyPSA reads the weights, under ``multi_investment_periods``."""
    labels = period_labels(n)
    return {
        'period': pl.Series('period', labels, dtype=pl.Int64),
        'period_weight_objective': pd.DataFrame(
            {'period': labels, 'value': period_weights(n, 'objective').to_numpy() if multi else [1.0] * len(labels)}
        ),
        'period_weight_years': pd.DataFrame(
            {'period': labels, 'value': period_weights(n, 'years').to_numpy() if multi else [1.0]}
        ),
        'snapshot.period': pd.DataFrame({'snapshot': timesteps(n), 'period': period_of(n)}),
    }


def carriers(n: pypsa.Network, multi: bool) -> dict[str, object]:
    """The carriers, which one a component converts from, and the growth limits.

    An infinite `max_growth` is no limit and no row; with scenarios, the
    strictest limit, as PyPSA takes it. PyPSA reads a growth limit only under
    ``multi_investment_periods``, so there is none otherwise. A carrier a
    component names and the network does not declare is a label too, with
    PyPSA's default relative growth of zero.
    """
    table = n.carriers[['max_growth', 'max_relative_growth']]
    if table.index.nlevels > 1:
        table = table.groupby(level='name').min()
    mappings = {
        f'{DIM[component]}.carrier': mapping(n, component, 'carrier')
        for component in ('Generator', 'Link', 'Process', 'StorageUnit', 'Store', 'Line')
    }
    named = set().union(*(set(table['carrier']) for table in mappings.values()))
    labels = list(table.index.astype(str)) + sorted(named - set(table.index.astype(str)))
    growth = table['max_growth']
    relative = table['max_relative_growth'].set_axis(table.index.astype(str))
    bounded = growth[(growth < float('inf')) & multi] if multi else growth.iloc[:0]
    return {
        'carrier': pl.Series('carrier', labels, dtype=pl.String),
        **mappings,
        'Carrier_max_growth': pd.DataFrame(
            {'carrier': bounded.index.astype(str), 'value': bounded.to_numpy(dtype=float)}
        ),
        'Carrier_max_relative_growth': pd.DataFrame(
            {'carrier': labels, 'value': relative.reindex(labels, fill_value=0.0).to_numpy(dtype=float)}
        ),
    }


# ---------------------------------------------------------------------------
# global constraints
# ---------------------------------------------------------------------------


def _gc_rows(n: pypsa.Network) -> list[tuple[str | None, str, pd.Series]]:
    """``(scenario, label, row)`` per global constraint, one per scenario where the network has them."""
    table = n.global_constraints
    if table.index.nlevels > 1:
        return [(str(s), str(name), row) for (s, name), row in table.iterrows()]
    return [(None, str(name), row) for name, row in table.iterrows()]


def _named_period(n: pypsa.Network, gc: pd.Series, multi: bool) -> object:
    """The period a row names: ``None`` for every period, ``False`` for one the run does not model."""
    period = gc.get('investment_period', np.nan)
    if period is None or (isinstance(period, float) and np.isnan(period)):
        return None
    if not multi or period not in list(n.investment_periods):
        return False
    return int(period)


def _members(n: pypsa.Network, component: str, scenario: str | None) -> pd.DataFrame:
    table = n.static(component)
    if scenario is not None and table.index.nlevels > 1 and scenario in table.index.get_level_values('scenario'):
        return table.xs(scenario, level='scenario')
    return first_scenario(table)


def _stands_in(n: pypsa.Network, component: str, period: object, multi: bool) -> pd.Series:
    """Whether each asset stands in *period* — every period where it names none, the ``active`` flag on a plain run."""
    c = n.components[component]
    if not multi:
        return first_scenario(c.get_active_assets()).astype(bool)
    chosen = list(n.investment_periods) if period is None else [period]
    return first_scenario(c.get_active_assets(chosen)).astype(bool)


def _emissions(n: pypsa.Network, gc: pd.Series, scenario: str | None) -> pd.Series:
    """The nonzero values of the carrier attribute a `primary_energy` row weighs."""
    carriers_ = n.carriers
    if carriers_.index.nlevels > 1:
        carriers_ = carriers_.xs(scenario, level='scenario') if scenario is not None else first_scenario(carriers_)
    values = carriers_[gc['carrier_attribute']]
    return values[values != 0]


def _carrier_list(gc: pd.Series) -> list[str]:
    return [c.strip().strip('[]()') for c in str(gc['carrier_attribute']).split(',')]


def global_constraints(n: pypsa.Network, multi: bool) -> dict[str, object]:
    """The rows' type, sense and constant, which snapshots each counts, and every component's weight in each.

    A `primary_energy` or `operational_limit` row counts what its non-cyclic
    storage draws down, so PyPSA adds the initial charge as a constant on the
    variable side; the file keeps the variables and moves it here — once, or
    times its period's years for each counted period where the storage reopens
    per period.
    """
    stamps = list(timesteps(n))
    periods_ = period_of(n)
    years = dict(zip(period_labels(n), period_weights(n, 'years').to_numpy() if multi else [1.0], strict=True))
    objective_weight = dict(zip(period_labels(n), period_weights(n, 'objective').to_numpy(), strict=True))
    gen_eff = get_switchable_as_dense(n, 'Generator', 'efficiency').set_axis(timesteps(n), axis=0)
    weights: dict[str, list[dict]] = {
        key: []
        for key in (
            'Generator_primary_energy_weight',
            'StorageUnit_primary_energy_weight',
            'Store_primary_energy_weight',
            'Generator_operational_limit_weight',
            'StorageUnit_operational_limit_weight',
            'Store_operational_limit_weight',
            'Line_volume_weight',
            'Link_volume_weight',
            'Line_expansion_cost_weight',
            'Link_expansion_cost_weight',
            'Generator_tech_capacity_weight',
            'Link_tech_capacity_weight',
            'Line_tech_capacity_weight',
            'StorageUnit_tech_capacity_weight',
            'Store_tech_capacity_weight',
            'Process_tech_capacity_weight',
        )
    }
    counts, constants, senses, types = [], [], [], []
    for scenario, label, gc in _gc_rows(n):
        key = {'scenario': scenario} if scenario is not None else {}
        period = _named_period(n, gc, multi)
        types.append({'global_constraint': label, 'value': str(gc['type'])})
        senses.append(key | {'global_constraint': label, 'value': str(gc['sense'])})
        constant = float(gc['constant'])
        if period is not False:
            counts.extend(
                key | {'global_constraint': label, 'snapshot': t, 'value': bool(period is None or p == period)}
                for t, p in zip(stamps, periods_, strict=True)
            )
        counted = [p for p in period_labels(n) if period is None or p == period]
        kind = gc['type']
        if kind in ('primary_energy', 'operational_limit'):
            if kind == 'primary_energy':
                emissions = _emissions(n, gc, scenario)

                def rate(carrier: str, emissions: pd.Series = emissions) -> float:
                    return float(emissions.get(carrier, 0.0))
            else:
                target = gc['carrier_attribute']

                def rate(carrier: str, target: str = target) -> float:
                    return float(carrier == target)

            for component, cyclic_attr, initial_attr, per_period_attr in (
                (
                    'StorageUnit',
                    'cyclic_state_of_charge',
                    'state_of_charge_initial',
                    'state_of_charge_initial_per_period',
                ),
                ('Store', 'e_cyclic', 'e_initial', 'e_initial_per_period'),
            ):
                members = _members(n, component, scenario)
                stands = _stands_in(n, component, period if kind == 'primary_energy' else None, multi)
                for name, unit in members.iterrows():
                    weight = rate(unit['carrier'])
                    if not weight or unit[cyclic_attr] or not stands.get(name, False):
                        continue
                    if kind == 'operational_limit' and not unit.get('active', True):
                        continue
                    weights[
                        f'{component}_{"primary_energy" if kind == "primary_energy" else "operational_limit"}_weight'
                    ].append(key | {'global_constraint': label, DIM[component]: str(name), 'value': weight})
                    reopens = multi and bool(unit.get(per_period_attr, False))
                    times = sum(years[p] for p in counted) if reopens else 1.0
                    constant -= weight * float(unit[initial_attr]) * times
            generators = _members(n, 'Generator', scenario)
            stands = _stands_in(n, 'Generator', period if kind == 'primary_energy' else None, multi)
            efficiency = (
                gen_eff.xs(scenario, axis=1, level='scenario')
                if gen_eff.columns.nlevels > 1 and scenario
                else (gen_eff.T.groupby(level='name').first().T if gen_eff.columns.nlevels > 1 else gen_eff)
            )
            for name, g in generators.iterrows():
                weight = rate(g['carrier'])
                if not weight or not stands.get(name, False):
                    continue
                if kind == 'operational_limit' and not g.get('active', True):
                    continue
                if kind == 'primary_energy':
                    weights['Generator_primary_energy_weight'].extend(
                        key
                        | {
                            'global_constraint': label,
                            'snapshot': t,
                            'generator': str(name),
                            'value': weight / float(e),
                        }
                        for t, e in efficiency[name].items()
                    )
                else:
                    weights['Generator_operational_limit_weight'].append(
                        key | {'global_constraint': label, 'generator': str(name), 'value': weight}
                    )
        elif kind in ('transmission_volume_expansion_limit', 'transmission_expansion_cost_limit'):
            carriers_ = _carrier_list(gc)
            for component in ('Line', 'Link'):
                members = _members(n, component, scenario)
                stands = _stands_in(n, component, period, multi)
                cost = n.components[component].capital_cost
                if scenario is not None and scenario in cost.index.get_level_values('scenario'):
                    cost = cost.xs(scenario, level='scenario')
                elif cost.index.nlevels > 1:
                    cost = first_scenario(cost)
                by_period = active_by_period(n, component)
                for name, unit in members.iterrows():
                    if not unit[f'{NOMINAL[component]}_extendable'] or unit['carrier'] not in carriers_:
                        continue
                    if not stands.get(name, False):
                        continue
                    if kind == 'transmission_volume_expansion_limit':
                        value = float(unit['length'])
                        weight_name = f'{component}_volume_weight'
                    else:
                        share = 1.0
                        if multi and period is None:
                            share = float(sum(objective_weight[p] for p in by_period.columns if by_period.loc[name, p]))
                        value = float(cost.loc[name]) * share
                        weight_name = f'{component}_expansion_cost_weight'
                    if value:
                        weights[weight_name].append(
                            key | {'global_constraint': label, DIM[component]: str(name), 'value': value}
                        )
        elif kind == 'tech_capacity_expansion_limit':
            for component in NOMINAL:
                members = _members(n, component, scenario)
                if 'carrier' not in members.columns:
                    continue
                stands = _stands_in(n, component, period, multi)
                bus = 'bus0' if component in ('Line', 'Link', 'Transformer', 'Process') else 'bus'
                for name, unit in members.iterrows():
                    if not unit[f'{NOMINAL[component]}_extendable'] or unit['carrier'] != gc['carrier_attribute']:
                        continue
                    if gc.get('bus') and str(unit[bus]) != str(gc['bus']):
                        continue
                    if not stands.get(name, False):
                        continue
                    weights[f'{component}_tech_capacity_weight'].append(
                        {'global_constraint': label, DIM[component]: str(name), 'value': 1.0}
                    )
        constants.append(key | {'global_constraint': label, 'value': constant})
    keys = ['scenario'] if n.global_constraints.index.nlevels > 1 else []
    tables: dict[str, object] = {
        'GlobalConstraint_type': pd.DataFrame(types, columns=['global_constraint', 'value']).drop_duplicates(),
        'GlobalConstraint_sense': pd.DataFrame(senses, columns=[*keys, 'global_constraint', 'value']),
        'GlobalConstraint_constant': pd.DataFrame(constants, columns=[*keys, 'global_constraint', 'value']).astype(
            {'value': float}
        ),
        'GlobalConstraint_counts_snapshot': pd.DataFrame(
            counts, columns=[*keys, 'global_constraint', 'snapshot', 'value']
        ).astype({'value': bool}),
    }
    for name, rows in weights.items():
        table = pd.DataFrame(rows)
        if table.empty:
            dims = {
                'Generator_primary_energy_weight': [*keys, 'global_constraint', 'snapshot', 'generator'],
            }.get(name)
            component = name.split('_')[0]
            table = pd.DataFrame(columns=dims or [*keys, 'global_constraint', DIM[component], 'value'])
            if 'value' not in table.columns:
                table['value'] = []
        tables[name] = table.astype({'value': float})
    return tables


# ---------------------------------------------------------------------------
# flow-based market coupling
# ---------------------------------------------------------------------------


def _over_snapshots(n: pypsa.Network, frame: pd.DataFrame) -> pd.DataFrame:
    """A long frame of a flow-based attribute with a ``snapshot`` column — a static one repeated at every snapshot."""
    if 'snapshot' in frame.columns:
        return frame
    return pd.DataFrame({'snapshot': timesteps(n)}).merge(frame, how='cross')


def _flow_based_long(n: pypsa.Network, attr: str, rows: pd.Index) -> pd.DataFrame:
    """A flow-based attribute of the rows *rows*, read long with the file's key columns."""
    da = n.c.global_constraints._as_xarray(attr).sel(name=rows)
    frame = da.to_series().rename('value').reset_index().rename(columns={'name': 'global_constraint'})
    return _over_snapshots(n, frame.astype({'global_constraint': str}))


def _sets(n: pypsa.Network, attr: str) -> pd.Series:
    """Whether each global constraint has a value of *attr* in some snapshot or scenario."""
    da = n.c.global_constraints.da[attr].notnull()
    return da.any([d for d in da.dims if d != 'name']).to_pandas()


def flow_based(n: pypsa.Network) -> dict[str, object]:
    """The flow-based domains, their zones and every row's factors and margin.

    A ``ptdf_<name>`` column names a zone bus or a corridor link; a zone
    belongs to the domain whose rows set its column. PyPSA fills a factor a
    row does not set with zero, and drops a row in a snapshot without a
    margin. Rows that name no domain share one, labelled ``flow_based``.
    """
    c = n.c.global_constraints
    rows = c._flow_based_names()
    columns = c._ptdf_columns() if not rows.empty else pd.Index([])
    buses = names(n.buses.index)
    zones = columns[columns.isin(buses)]
    links = columns[columns.isin(names(n.links.index))]
    static_ = first_scenario(c.static)
    domain_of = static_['domain'].loc[rows].replace('', 'flow_based') if not rows.empty else pd.Series(dtype=str)
    member = {str(zone): domain_of[_sets(n, f'ptdf_{zone}').loc[rows].to_numpy()].iloc[0] for zone in zones}
    ptdf = (
        _flow_based_long(n, 'zonal_ptdf', rows)
        if not rows.empty and not columns.empty
        else pd.DataFrame(columns=['snapshot', 'global_constraint', 'bus', 'value'])
    )
    ram = (
        _flow_based_long(n, 'ram', rows).dropna(subset=['value'])
        if not rows.empty
        else pd.DataFrame(columns=['snapshot', 'global_constraint', 'value'])
    )
    return {
        'flow_based_domain': pl.Series('flow_based_domain', list(pd.unique(domain_of.astype(str))), dtype=pl.String),
        'Bus_flow_based_zone': pd.DataFrame({'bus': buses.astype(str), 'value': buses.isin(zones)}),
        'bus.flow_based_domain': pd.DataFrame(
            {'bus': list(member), 'flow_based_domain': [str(domain) for domain in member.values()]}
        ),
        'GlobalConstraint_zonal_ptdf': ptdf[ptdf['bus'].isin(zones)].reset_index(drop=True).astype({'value': float}),
        'GlobalConstraint_link_ptdf': ptdf[ptdf['bus'].isin(links)]
        .rename(columns={'bus': 'link'})
        .reset_index(drop=True)
        .astype({'value': float}),
        'GlobalConstraint_ram': ram.astype({'value': float}),
    }


# ---------------------------------------------------------------------------
# buses and piecewise curves
# ---------------------------------------------------------------------------


def _bus_columns(n: pypsa.Network) -> list[tuple[str, str]]:
    """``(component, bus column)`` per place a component attaches to a bus — every port of a link and a process."""
    single = [('Load', 'bus'), ('Generator', 'bus'), ('StorageUnit', 'bus'), ('Store', 'bus')]
    branch = [(c, f'bus{end}') for c in ('Line', 'Transformer') for end in (0, 1)]
    multiport = [('Link', 'bus0')] + [
        (component, column) for component in ('Link', 'Process') for _, column, _ in _ports(n, component)
    ]
    return single + branch + multiport


def attached(n: pypsa.Network) -> pd.DataFrame:
    """Whether something standing in the snapshot's period attaches to the bus — PyPSA builds no balance row for a bus with no term.

    A zone bus of a flow-based domain carries its net position in every snapshot.
    """
    buses = names(n.buses.index).astype(str)
    hit = pd.DataFrame(False, index=timesteps(n), columns=buses)
    for component, column in _bus_columns(n):
        table = first_scenario(n.static(component))
        if table.empty or column not in table.columns:
            continue
        active = active_by_snapshot(n, component).set_axis(timesteps(n), axis=0)
        for name, bus in table[column].astype(str).items():
            if bus in hit.columns:
                hit[bus] |= active[name].to_numpy()
    zones = flow_based(n)['Bus_flow_based_zone']
    hit.loc[:, zones.loc[zones['value'], 'bus'].tolist()] = True
    hit.index.name = 'snapshot'
    hit.columns.name = 'bus'
    return hit.melt(ignore_index=False).reset_index().astype({'value': bool})


def marginal_cost_curve(n: pypsa.Network) -> dict[str, object]:
    """A generator's piecewise ``marginal_cost`` as the output and running cost at each breakpoint.

    The output is PyPSA's ``p_pu`` times ``p_nom``; the cost is zero at the
    first breakpoint and grows by each segment's width times the marginal cost
    at its upper breakpoint, linopy's ``Slopes(...).to_breakpoints``. A
    breakpoint a shorter curve has no value at has no row.
    """
    curves = n.c.generators.piecewise.get('marginal_cost')
    empty = pd.DataFrame(columns=['generator', 'breakpoint', 'value']).astype({'value': float})
    if curves is None or curves.empty:
        return {
            'breakpoint': pl.Series('breakpoint', [], dtype=pl.Int64),
            'Generator_marginal_cost_curve_p': empty,
            'Generator_marginal_cost_curve_cost': empty,
        }
    p_nom = first_scenario(n.static('Generator'))['p_nom']
    outputs, costs = [], []
    for name in curves.columns.unique('name'):
        curve = curves[name].dropna(how='any')
        p = curve['p_pu'] * float(p_nom.loc[name])
        cost = (p.diff() * curve['marginal_cost']).fillna(0.0).cumsum()
        outputs.append(pd.DataFrame({'generator': str(name), 'breakpoint': curve.index, 'value': p.to_numpy()}))
        costs.append(pd.DataFrame({'generator': str(name), 'breakpoint': curve.index, 'value': cost.to_numpy()}))
    return {
        'breakpoint': pl.Series('breakpoint', list(curves.index), dtype=pl.Int64),
        'Generator_marginal_cost_curve_p': pd.concat(outputs, ignore_index=True).astype({'value': float}),
        'Generator_marginal_cost_curve_cost': pd.concat(costs, ignore_index=True).astype({'value': float}),
    }


# ---------------------------------------------------------------------------
# the whole network
# ---------------------------------------------------------------------------


def sources(n: pypsa.Network, optimize: dict | None = None, outages: object = None) -> dict[str, object]:
    """Every table the example specs declare, from one PyPSA network.

    *optimize* is the rung's ``OPTIMIZE``: ``multi_investment_periods`` and
    ``transmission_losses`` decide tables PyPSA reads only under them.
    *outages* is the rung's ``BRANCH_OUTAGES``, ``None`` on a plain run.
    """
    optimize = optimize or {}
    multi = bool(optimize.get('multi_investment_periods')) and n.snapshots.nlevels > 1
    loads = n.loads
    tables: dict[str, object] = {
        'snapshot': pl.Series('snapshot', list(timesteps(n)), dtype=pl.Datetime('us')),
        'bus': pl.Series('bus', list(names(n.buses.index).astype(str)), dtype=pl.String),
        **{
            dim: pl.Series(dim, list(names(n.static(component).index).astype(str)), dtype=pl.String)
            for component, dim in DIM.items()
        },
        **scenarios(n),
        **periods(n, multi),
        **carriers(n, multi),
        'generator.bus': mapping(n, 'Generator', 'bus'),
        'Generator_sign': per_component('Generator', first_scenario(n.generators['sign'])),
        'link.bus0': mapping(n, 'Link', 'bus0'),
        'load.bus': mapping(n, 'Load', 'bus'),
        'Load_sign': per_component('Load', first_scenario(loads['sign'])),
        'Load_active': per_component('Load', first_scenario(loads['active']), bool),
        'Load_p_set': varying(n, 'Load', 'p_set'),
        'storage_unit.bus': mapping(n, 'StorageUnit', 'bus'),
        'store.bus': mapping(n, 'Store', 'bus'),
        'snapshot_weightings_objective': weighting(n, 'objective'),
        'snapshot_weightings_stores': weighting(n, 'stores'),
        'snapshot_weightings_generators': weighting(n, 'generators'),
        **{name: table for component in DISPATCHABLE for name, table in dispatchable(n, component, optimize).items()},
        **ports(n, 'Link'),
        **ports(n, 'Process'),
        **storage(n, multi),
        **branches(n),
        **_cycle_weights(n, multi),
        **losses(n, optimize, outages),
        **security(n, outages, multi),
        **global_constraints(n, multi),
        **flow_based(n),
        **marginal_cost_curve(n),
        'Bus_attached': attached(n),
    }

    for name, table in tables.items():
        if isinstance(table, pd.DataFrame):
            tables[name] = pl.from_pandas(
                table.astype({column: _key_dtype(column) for column in table.columns if column != 'value'})
            )
    return tables


def _key_dtype(column: str) -> str:
    """The pandas dtype a key column takes whatever its rows — an empty table has none to infer it from."""
    if column in ('snapshot', 'start'):
        return 'datetime64[us]'
    if column in ('segment', 'period', 'breakpoint'):
        return 'int64'
    return 'string'
