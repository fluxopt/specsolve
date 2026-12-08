"""Guarded access to the linopy lane: importing this skips the importing module where linopy, xarray or pandas is absent.

Import the three through here, so import ordering cannot bypass the guard. The lane speaks linopy's v1 convention
only, since legacy fills every absent coordinate with 0 (PyPSA/linopy#712), so a linopy without it raises.
"""

from __future__ import annotations

import pytest

_REASON = 'needs the linopy lane (linopy from the dev group, xarray, pandas)'

linopy = pytest.importorskip('linopy', reason=_REASON)
xr = pytest.importorskip('xarray', reason=_REASON)
pd = pytest.importorskip('pandas', reason=_REASON)

if 'semantics' not in getattr(linopy.options, '_defaults', {}):
    raise RuntimeError(
        f'linopy {linopy.__version__} has no options["semantics"], so it cannot speak the v1 '
        f'arithmetic convention this package is written against. The linopy lane would silently '
        f'measure against the legacy convention instead. Install the pin in pyproject.toml '
        f'(the dev group: linopy 0.10.0) — `pixi install`.'
    )
from tests import linopy_lane as specsolve_linopy  # noqa: E402  — must follow the guard above
from tests.linopy_lane import builder, loader, operators, where  # noqa: E402

__all__ = [
    'builder',
    'linopy',
    'loader',
    'operators',
    'pd',
    'specsolve_linopy',
    'transport_linopy_objective',
    'where',
    'xr',
]


def transport_linopy_objective(gens, lines, load) -> float:
    gi = gens.set_index('generator')
    li = lines.set_index('line')
    snapshots = pd.Index(sorted(load['snapshot'].unique()), name='snapshot')
    buses = pd.Index(sorted(load['bus'].unique()), name='bus')

    load_da = xr.DataArray.from_series(load.set_index(['snapshot', 'bus'])['value'])
    p_max = xr.DataArray.from_series(gi['p_max'])
    cost = xr.DataArray.from_series(gi['cost'])
    cap = xr.DataArray.from_series(li['cap'])

    def incidence(at: pd.Series, index: pd.Index) -> xr.DataArray:
        matches = (at.to_numpy()[None, :] == buses.to_numpy()[:, None]).astype(float)
        return xr.DataArray(matches, coords={'bus': buses, index.name: index}, dims=['bus', index.name])

    gen_at, line_in, line_out = (
        incidence(gi['bus'], gi.index),
        incidence(li['to_bus'], li.index),
        incidence(li['from_bus'], li.index),
    )

    m = linopy.Model()
    p = m.add_variables(lower=0, upper=p_max, coords=[snapshots, gi.index], name='p')
    f = m.add_variables(lower=-cap, upper=cap, coords=[snapshots, li.index], name='f')
    injection = (p * gen_at).sum('generator') + (f * line_in).sum('line') - (f * line_out).sum('line')
    m.add_constraints(injection == load_da, name='balance')
    m.add_objective((p * cost).sum())
    m.solve(solver_name='highs', output_flag=False)
    return float(m.objective.value)
