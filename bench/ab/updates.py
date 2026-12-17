"""The changes an A/B with ``--op update`` times: one model, and one kind of change per cell.

A cell is ``update-<change>-<size>``. Its model is built and solved once, then
takes [`STEPS`][] steps of its change, each one ``update``, ``solve`` and the
readback a loop needs before its next step: the objective and the
first-stage capacity. The model is the smallest that has a place for every
change: capacity ``cap`` chosen once and dispatched over snapshots, a cut
family on ``cap`` that only rows span, and a pattern family that only columns
span, so a row or a column can be added without touching anything else.

| change | what a step does | who makes it |
|---|---|---|
| ``rhs`` | scales ``demand``, a row's constant | a Benders or SDDP subproblem given a new state |
| ``cost`` | scales ``cost``, the objective's coefficients | Lagrangian multipliers, a price sweep |
| ``bound`` | moves ``cap_max``, a column's upper bound | fixing a variable, progressive hedging's upper bound |
| ``coefficient`` | scales ``avail``, a coefficient inside the matrix | an efficiency or a COP in model predictive control |
| ``add-row`` | adds a label to ``cut``: one row | a Benders, SDDP, Lagrangian or lazy cut |
| ``add-column`` | adds a label to ``pattern``: one column | column generation |
| ``drop-row`` | removes the oldest ``cut``: one row fewer | pruning cuts |
| ``presence`` | takes one coordinate of ``online`` to zero, which a ``where`` reads: one row fewer | a unit switched off |

Every change moves numbers by an amount that cycles with the step, so every
step solves a model it has not solved before and both sides of an A/B solve
the same sequence.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import polars as pl

from bench.ab.grid import SIZES

if TYPE_CHECKING:
    from collections.abc import Callable

#: The technologies every snapshot dispatches; the snapshots take the size.
TECHS = ('wind', 'solar', 'gas')

#: The cuts a model starts with: enough for ``drop-row`` to remove one per step through a run's every step.
CUTS = 200

#: The steps one measurement takes at each size, so a measurement is long enough to time and short enough to repeat.
STEPS = {'tiny': 50, 's': 10, 'below': 3, 'above': 3, 'l': 2}

#: The sizes a run without ``--sizes`` takes.
UPDATE_SIZES = ('tiny', 's', 'below')

SPEC = {
    'dimensions': {
        'snapshot': {'dtype': 'int', 'ordered': True},
        'tech': {'dtype': 'str'},
        'cut': {'dtype': 'int'},
        'pattern': {'dtype': 'int'},
    },
    'parameters': {
        'demand': {'dims': ['snapshot']},
        'cost': {'dims': ['snapshot', 'tech']},
        'avail': {'dims': ['snapshot', 'tech']},
        'online': {'dims': ['snapshot', 'tech']},
        'capex': {'dims': ['tech']},
        'cap_max': {'dims': ['tech']},
        'cut_const': {'dims': ['cut']},
        'cut_slope': {'dims': ['cut', 'tech']},
        'pattern_cost': {'dims': ['pattern']},
        'pattern_yield': {'dims': ['pattern', 'snapshot'], 'missing': 'absent'},
    },
    'variables': {
        'p': {'dims': ['snapshot', 'tech'], 'bounds': {'lower': 0}},
        'cap': {'dims': ['tech'], 'bounds': {'lower': 0, 'upper': 'cap_max'}},
        'use': {'dims': ['pattern'], 'bounds': {'lower': 0}},
        'theta': {'dims': [], 'bounds': {'lower': 0}},
    },
    'constraints': {
        'balance': {
            'dims': ['snapshot'],
            'expression': 'sum(p, over=tech) + sum(pattern_yield * use, over=pattern) >= demand',
        },
        'within': {'dims': ['snapshot', 'tech'], 'where': 'online > 0', 'expression': 'p <= avail * cap'},
        'optimality_cut': {'dims': ['cut'], 'expression': 'theta >= cut_const + sum(cut_slope * cap, over=tech)'},
    },
    'objective': {
        'sense': 'minimize',
        'expression': 'sum(cost * p) + sum(capex * cap) + sum(pattern_cost * use) + theta',
    },
}


def tables(size: str) -> dict[str, pl.DataFrame]:
    """Every source [`SPEC`][] reads, at about ``SIZES[size]`` columns, from a fixed seed."""
    rng = np.random.default_rng(2421)
    n = max(2, SIZES[size] // len(TECHS))
    snapshots = np.arange(n)
    grid = pl.DataFrame({'snapshot': snapshots}).join(pl.DataFrame({'tech': TECHS}), how='cross')
    techs = pl.DataFrame({'tech': TECHS})
    return {
        'snapshot': pl.DataFrame({'snapshot': snapshots}),
        'tech': techs,
        'demand': pl.DataFrame({'snapshot': snapshots, 'value': rng.uniform(0.5, 1.0, n)}),
        'cost': grid.with_columns(value=pl.Series(rng.uniform(1.0, 3.0, grid.height))),
        'avail': grid.with_columns(value=pl.Series(rng.uniform(0.2, 1.0, grid.height))),
        'online': grid.with_columns(value=pl.lit(1.0)),
        'capex': techs.with_columns(value=pl.Series([20.0, 30.0, 10.0])),
        'cap_max': techs.with_columns(value=pl.Series([2.0, 2.0, 2.0])),
        **cut_tables(range(CUTS)),
        **pattern_tables(range(1), n),
    }


def cut_tables(labels: range) -> dict[str, pl.DataFrame]:
    """The cut family at *labels*: each cut's intercept and its slope on every technology, a function of its label alone."""
    cuts = np.asarray(labels, dtype=np.int64)
    slopes = pl.DataFrame({'cut': cuts}).join(pl.DataFrame({'tech': TECHS}), how='cross')
    return {
        'cut': pl.DataFrame({'cut': cuts}),
        'cut_const': pl.DataFrame({'cut': cuts, 'value': 1.0 + (cuts % 13) / 13.0}),
        'cut_slope': slopes.with_columns(value=-0.1 - (pl.col('cut') % 7) / 70.0),
    }


def pattern_tables(labels: range, snapshots: int) -> dict[str, pl.DataFrame]:
    """The pattern family at *labels*: each pattern's cost and what it yields at every tenth snapshot, a function of its label alone."""
    patterns = np.asarray(labels, dtype=np.int64)
    served = np.arange(0, snapshots, 10)
    yields = pl.DataFrame({'pattern': patterns}).join(pl.DataFrame({'snapshot': served}), how='cross')
    return {
        'pattern': pl.DataFrame({'pattern': patterns}),
        'pattern_cost': pl.DataFrame({'pattern': patterns, 'value': 5.0 + (patterns % 11).astype(np.float64)}),
        'pattern_yield': yields.with_columns(value=0.5 + (pl.col('pattern') % 5) / 10.0),
    }


def _scaled(sources: dict[str, pl.DataFrame], name: str, step: int) -> dict[str, pl.DataFrame]:
    return {name: sources[name].with_columns(pl.col('value') * (1.0 + 0.01 * (step % 7 + 1)))}


def _bound(sources: dict[str, pl.DataFrame], step: int) -> dict[str, pl.DataFrame]:
    return {'cap_max': sources['cap_max'].with_columns(value=pl.lit(1.0 + 0.1 * (step % 7)))}


def _added_row(sources: dict[str, pl.DataFrame], step: int) -> dict[str, pl.DataFrame]:
    return cut_tables(range(CUTS + step + 1))


def _added_column(sources: dict[str, pl.DataFrame], step: int) -> dict[str, pl.DataFrame]:
    return pattern_tables(range(step + 2), sources['snapshot'].height)


def _dropped_row(sources: dict[str, pl.DataFrame], step: int) -> dict[str, pl.DataFrame]:
    return cut_tables(range(step + 1, CUTS))


def _presence(sources: dict[str, pl.DataFrame], step: int) -> dict[str, pl.DataFrame]:
    online = sources['online']
    return {'online': online.with_columns(value=(pl.int_range(pl.len()) != step % online.height).cast(pl.Float64))}


#: Each change: the sources its *step*-th step updates, given the sources the model was built from.
CHANGES: dict[str, Callable[[dict[str, pl.DataFrame], int], dict[str, pl.DataFrame]]] = {
    'rhs': lambda sources, step: _scaled(sources, 'demand', step),
    'cost': lambda sources, step: _scaled(sources, 'cost', step),
    'bound': _bound,
    'coefficient': lambda sources, step: _scaled(sources, 'avail', step),
    'add-row': _added_row,
    'add-column': _added_column,
    'drop-row': _dropped_row,
    'presence': _presence,
}


@dataclass(frozen=True)
class UpdateCell:
    """One change at one size, named by its ``id``: ``update-<change>-<size>``."""

    id: str
    change: str
    size: str

    @property
    def steps(self) -> int:
        return STEPS[self.size]


def update_ids(sizes: list[str]) -> list[str]:
    """Every update cell's id: each change at each of *sizes* that is a size of the grid."""
    return [f'update-{change}-{size}' for change in CHANGES for size in sizes if size in SIZES]


def update_cell(cell_id: str) -> UpdateCell:
    """The cell *cell_id* names.

    Raises:
        KeyError: A change or a size this module does not have.
    """
    change, size = cell_id.removeprefix('update-').rsplit('-', 1)
    if change not in CHANGES or size not in STEPS:
        raise KeyError(f'{cell_id}: no such update cell (changes {", ".join(CHANGES)}; sizes {", ".join(STEPS)})')
    return UpdateCell(cell_id, change, size)
