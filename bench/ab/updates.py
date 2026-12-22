"""The changes an A/B with ``--op update`` times: one kind of change on one model per cell.

A cell is ``update-<change>-<model>-<size>``. Its model is built and solved
once, then takes [`STEPS`][] steps of its change, each one ``update``,
``solve`` and the readback a loop needs before its next step: the objective
and one variable. Every change moves numbers by an amount that cycles with the
step, so every step solves a model it has not solved before and both sides of
an A/B solve the same sequence.

| change | what a step does | who makes it |
|---|---|---|
| ``rhs`` | scales ``demand``, a row's constant | a Benders or SDDP subproblem given a new state |
| ``cost`` | scales ``cost``, the objective's coefficients | Lagrangian multipliers, a price sweep |
| ``bound`` | moves an upper bound | fixing a variable, progressive hedging's upper bound |
| ``coefficient`` | scales ``avail``, a coefficient inside the matrix | an efficiency or a COP in model predictive control |
| ``add-row`` | adds a label to ``cut``: one row | a Benders, SDDP, Lagrangian or lazy cut |
| ``add-column`` | adds a label to ``pattern``: one column | column generation |
| ``drop-row`` | removes the oldest ``cut``: one row fewer | pruning cuts |
| ``presence`` | drops one coordinate a ``where`` reads: rows fewer | a unit switched off |

The models:

- ``plain``: capacity ``cap`` chosen once and dispatched over snapshots, a
  cut family on ``cap`` that only rows span, and a pattern family that only
  columns span, so a row or a column can be added without touching anything
  else. Every sum is a plain one, and ``presence`` moves a number a
  ``where`` compares.
- ``linked``: the same, with each construct a loop's own model reaches for. A
  cut is labelled by its future and the step that read it, a dimension with
  those two members, and reads its future's ``theta`` through ``at``, as a
  multi-cut Benders master does; a pattern serves a region whose row sums
  dispatch through a mapping, as a column generation master does; and
  ``presence`` moves a mapping's label that a ``where`` compares. Its cut
  constraint is the last by name, so a new cut's row comes after every loaded
  row, where ``plain``'s lands before ``within``'s.
- ``grid-<shape>``: each model of [`bench.ab.grid`][] that HiGHS solves, at
  [`GRID_SIZES`][], taking ``rhs``, ``cost`` and ``bound`` where it has the
  table. Those changes move numbers alone in a plain model, so the grid says
  which construct takes them off that path or makes it slower.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import polars as pl

from bench.ab.grid import SHAPES, SIZES, spec, tables

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

    type Sources = dict[str, pl.DataFrame]
    type Change = Callable[[Sources, int], Sources]

#: The technologies every snapshot dispatches; the snapshots take the size.
TECHS = ('wind', 'solar', 'gas')

#: The futures a ``linked`` cut belongs to.
SCENARIOS = ('low', 'mid', 'high')

#: How many snapshots one ``linked`` region spans, and how far apart the snapshots one ``plain`` pattern serves are.
STRIDE = 10

#: The cuts a model starts with: enough for ``drop-row`` to remove one per step through a run's every step.
CUTS = 200

#: The steps one measurement takes at each size, so a measurement is long enough to time and short enough to repeat.
STEPS = {'tiny': 20, 's': 5, 'below': 3, 'above': 3, 'l': 2}

#: The sizes a run without ``--sizes`` takes. At ``below`` a step that loads a new solver solves cold, so a cell is
#: about a minute and the solve is its cost: it is taken where ``--sizes`` names it.
UPDATE_SIZES = ('tiny', 's')

#: The sizes a ``grid-<shape>`` model is taken at, of those a run asks for.
GRID_SIZES = ('tiny',)

#: The changes a grid model takes, each where it has the table the change moves.
GRID_CHANGES = {'rhs': 'demand', 'cost': 'cost', 'bound': 'ub'}

_PLAIN = {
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

_LINKED = {
    'dimensions': {
        'snapshot': {'dtype': 'int', 'ordered': True},
        'tech': {'dtype': 'str'},
        'pattern': {'dtype': 'int'},
        'scenario': {'dtype': 'str'},
        'step': {'dtype': 'int'},
        'cut': {'over': ['scenario', 'step'], 'missing': 'absent'},
        'region': {'dtype': 'int'},
        'status': {'dtype': 'str'},
    },
    'mappings': {'snapshot': {'region': {'dim': 'region'}, 'status': {'dim': 'status'}}},
    'parameters': {
        'demand': {'dims': ['snapshot']},
        'need': {'dims': ['region']},
        'cost': {'dims': ['snapshot', 'tech']},
        'avail': {'dims': ['snapshot', 'tech']},
        'capex': {'dims': ['tech']},
        'cap_max': {'dims': ['tech']},
        'cut_const': {'dims': ['cut']},
        'cut_slope': {'dims': ['cut', 'tech']},
        'pattern_cost': {'dims': ['pattern']},
        'pattern_yield': {'dims': ['pattern', 'region'], 'missing': 'absent'},
    },
    'variables': {
        'p': {'dims': ['snapshot', 'tech'], 'bounds': {'lower': 0}},
        'cap': {'dims': ['tech'], 'bounds': {'lower': 0, 'upper': 'cap_max'}},
        'use': {'dims': ['pattern'], 'bounds': {'lower': 0}},
        'theta': {'dims': ['scenario'], 'bounds': {'lower': 0}},
    },
    'constraints': {
        'balance': {'dims': ['snapshot'], 'expression': 'sum(p, over=tech) >= demand'},
        'regional': {
            'dims': ['region'],
            'expression': 'sum(p, over=[snapshot, tech], by=snapshot[region]) '
            '+ sum(pattern_yield * use, over=pattern) >= need',
        },
        'within': {
            'dims': ['snapshot', 'tech'],
            'where': "snapshot[status] == 'active'",
            'expression': 'p <= avail * cap',
        },
        'z_optimality_cut': {
            'dims': ['cut'],
            'expression': 'at(theta, by=cut[scenario]) >= cut_const + sum(cut_slope * cap, over=tech)',
        },
    },
    'objective': {
        'sense': 'minimize',
        'expression': 'sum(cost * p) + sum(capex * cap) + sum(pattern_cost * use) + sum(theta)',
    },
}


def _dispatch(size: str) -> Sources:
    """The sources both of this module's own models read: demand, costs and capacity, from a fixed seed."""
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
        'capex': techs.with_columns(value=pl.Series([20.0, 30.0, 10.0])),
        'cap_max': techs.with_columns(value=pl.Series([2.0, 2.0, 2.0])),
    }


def _plain_sources(size: str) -> Sources:
    sources = _dispatch(size)
    online = sources['avail'].with_columns(value=pl.lit(1.0))
    return {**sources, 'online': online, **_cuts(range(CUTS)), **_patterns(range(1), sources)}


def _linked_sources(size: str) -> Sources:
    sources = _dispatch(size)
    snapshots = sources['snapshot']['snapshot']
    regions = pl.DataFrame({'region': np.arange(snapshots.len() // STRIDE + 1)})
    sources |= {
        'scenario': pl.DataFrame({'scenario': SCENARIOS}),
        'region': regions,
        'snapshot.region': pl.DataFrame({'snapshot': snapshots, 'region': snapshots // STRIDE}),
        'need': regions.with_columns(value=pl.lit(0.1)),
        'status': pl.DataFrame({'status': ['active', 'idle']}),
        'snapshot.status': pl.DataFrame({'snapshot': snapshots}).with_columns(status=pl.lit('active')),
    }
    return {**sources, **_cuts(range(CUTS), linked=True), **_patterns(range(1), sources, linked=True)}


def _cuts(labels: range, *, linked: bool = False) -> Sources:
    """The cut family at *labels*, each cut's numbers a function of its label alone.

    A linked cut ``i`` is labelled ``(scenario, step)``: future ``i`` modulo the
    futures, read at step ``i`` divided by them, as a multi-cut loop reads one
    cut per future a step.
    """
    cuts = np.asarray(labels, dtype=np.int64)
    numbers = pl.DataFrame({'i': cuts})
    slopes = numbers.join(pl.DataFrame({'tech': TECHS}), how='cross')
    const = numbers.with_columns(value=1.0 + (pl.col('i') % 13) / 13.0)
    slope = slopes.with_columns(value=-0.1 - (pl.col('i') % 7) / 70.0)
    if linked:
        scenario = pl.Series(np.asarray(SCENARIOS)[cuts % len(SCENARIOS)])
        label = numbers.with_columns(scenario=scenario, step=pl.col('i') // len(SCENARIOS)).select(
            'i', cut=pl.struct('scenario', 'step')
        )
        const, slope, labelled = (t.join(label, on='i').drop('i') for t in (const, slope, label))
        steps = pl.DataFrame({'step': np.arange(int(cuts.max(initial=0)) // len(SCENARIOS) + 1)})
        cut = labelled.select(pl.col('cut').struct.unnest())
        return {'step': steps, 'cut': cut, 'cut_const': const, 'cut_slope': slope}
    rename = {'i': 'cut'}
    return {'cut': numbers.rename(rename), 'cut_const': const.rename(rename), 'cut_slope': slope.rename(rename)}


def _patterns(labels: range, sources: Sources, *, linked: bool = False) -> Sources:
    """The pattern family at *labels*, each pattern's numbers a function of its label alone.

    A plain pattern serves every [`STRIDE`][]-th snapshot, a linked one every region.
    """
    patterns = np.asarray(labels, dtype=np.int64)
    served = (
        sources['region'] if linked else pl.DataFrame({'snapshot': np.arange(0, sources['snapshot'].height, STRIDE)})
    )
    yields = pl.DataFrame({'pattern': patterns}).join(served, how='cross')
    return {
        'pattern': pl.DataFrame({'pattern': patterns}),
        'pattern_cost': pl.DataFrame({'pattern': patterns, 'value': 5.0 + (patterns % 11).astype(np.float64)}),
        'pattern_yield': yields.with_columns(value=0.5 + (pl.col('pattern') % 5) / 10.0),
    }


def _scaled(name: str) -> Change:
    """A change that scales table *name* by a factor that cycles with the step."""

    def change(sources: Sources, step: int) -> Sources:
        return {name: sources[name].with_columns(pl.col('value') * (1.0 + 0.01 * (step % 7 + 1)))}

    return change


def _bound(sources: Sources, step: int) -> Sources:
    return {'cap_max': sources['cap_max'].with_columns(value=pl.lit(2.0 + 0.1 * (step % 7)))}


def _online(sources: Sources, step: int) -> Sources:
    online = sources['online']
    return {'online': online.with_columns(value=(pl.int_range(pl.len()) != step % online.height).cast(pl.Float64))}


def _status(sources: Sources, step: int) -> Sources:
    status = sources['snapshot.status']
    idle = pl.int_range(pl.len()) == step % status.height
    return {
        'snapshot.status': status.with_columns(status=pl.when(idle).then(pl.lit('idle')).otherwise(pl.lit('active')))
    }


def _changes(*, linked: bool) -> dict[str, Change]:
    return {
        'rhs': _scaled('demand'),
        'cost': _scaled('cost'),
        'bound': _bound,
        'coefficient': _scaled('avail'),
        'add-row': lambda sources, step: _cuts(range(CUTS + step + 1), linked=linked),
        'add-column': lambda sources, step: _patterns(range(step + 2), sources, linked=linked),
        'drop-row': lambda sources, step: _cuts(range(step + 1, CUTS), linked=linked),
        'presence': _status if linked else _online,
    }


@dataclass(frozen=True)
class UpdateModel:
    """A model an update cell steps: its spec, its sources at a size, the changes it takes, and the variable a step reads back."""

    spec: object
    sources: Callable[[str], Sources]
    changes: Mapping[str, Change]
    read: str


def _grid(name: str) -> UpdateModel:
    shape = SHAPES[name]
    has = {'demand', 'cost', *(('ub',) if shape.bounds in ('every', 'first') else ())}
    return UpdateModel(
        spec(shape),
        lambda size: tables(shape, SIZES[size]),
        {change: _scaled(table) for change, table in GRID_CHANGES.items() if table in has},
        'p',
    )


#: This module's own models, by name; a grid model is ``grid-<shape>``.
MODELS = {
    'plain': UpdateModel(_PLAIN, _plain_sources, _changes(linked=False), 'cap'),
    'linked': UpdateModel(_LINKED, _linked_sources, _changes(linked=True), 'cap'),
}

#: Every change a model takes, in the order of the table above.
CHANGES = tuple(MODELS['plain'].changes)


def model(name: str) -> UpdateModel:
    """The model *name* names: one of [`MODELS`][], or ``grid-<shape>``.

    Raises:
        KeyError: A name that is neither.
    """
    if name.startswith('grid-'):
        return _grid(name.removeprefix('grid-'))
    return MODELS[name]


#: The solvers a cell may name after a ``:``, each with the options that solve it on one thread.
SOLVERS = {'highs': {'threads': 1}, 'gurobi': {'Threads': 1}}


@dataclass(frozen=True)
class UpdateCell:
    """One change to one model at one size, on one solver, named by its ``id``.

    The id is ``update-<change>-<model>-<size>``, then ``:<solver>`` for a solver other than HiGHS.
    """

    id: str
    change: str
    model_name: str
    size: str
    solver: str = 'highs'

    @property
    def model(self) -> UpdateModel:
        return model(self.model_name)

    @property
    def steps(self) -> int:
        return STEPS[self.size]


def update_ids(sizes: list[str]) -> list[str]:
    """Every update cell's id: each own model's changes at *sizes*, then each solvable grid model's at those in [`GRID_SIZES`][]."""
    own = [
        f'update-{c}-{name}-{size}' for name, m in MODELS.items() for c in m.changes for size in sizes if size in SIZES
    ]
    grid = [
        f'update-{c}-grid-{name}-{size}'
        for name, shape in SHAPES.items()
        if not shape.quadratic
        for c in _grid(name).changes
        for size in sizes
        if size in GRID_SIZES
    ]
    return own + grid


def update_cell(cell_id: str) -> UpdateCell:
    """The cell *cell_id* names.

    Raises:
        KeyError: A change, a model or a size this module does not have.
    """
    named, _, solver = cell_id.partition(':')
    if (solver or 'highs') not in SOLVERS:
        raise KeyError(f'{cell_id}: no such update cell: {solver!r} is not {", ".join(SOLVERS)}')
    rest = named.removeprefix('update-')
    change = max((c for c in CHANGES if rest.startswith(f'{c}-')), key=len, default=None)
    if change is None:
        raise KeyError(f'{cell_id}: no such update cell: it names none of the changes {", ".join(CHANGES)}')
    name, _, size = rest.removeprefix(f'{change}-').rpartition('-')
    try:
        taken = model(name).changes
    except KeyError:
        raise KeyError(f'{cell_id}: no such update cell: {name!r} is not {", ".join(MODELS)} or grid-<shape>') from None
    if change not in taken or size not in STEPS:
        raise KeyError(f'{cell_id}: no such update cell: {name} takes {", ".join(taken)} at {", ".join(STEPS)}')
    return UpdateCell(cell_id, change, name, size, solver or 'highs')
