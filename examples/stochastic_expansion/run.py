"""Generation and transmission expansion under weather uncertainty, by multi-cut Benders.

    pixi run python examples/stochastic_expansion/run.py [tiny|small|medium|large] [--whole] [--seconds]

The first stage builds generators in whole modules and upgrades lines; the
second dispatches the network in every weather year. Units and lines are
dimensions with members, ``unit`` over ``(bus, carrier)`` and ``line`` over
``(bus, to_bus)``, so a cut's slopes are tables over those dimensions, their
labels a struct of the members. A cut is labelled by its weather year and the
step that read it: the master's ``cut`` dimension has those two members.

Each weather year is its own built subproblem, kept loaded across steps, so a
new proposal is an update of two parameters and a re-solve from the last
basis. The master grows one cut per year per step. ``--whole`` solves the
extensive form as well, which is the oracle the decomposed answer is checked
against.
"""

from __future__ import annotations

import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import polars as pl
import yaml

import specsolve as sps

if TYPE_CHECKING:
    from collections.abc import Sequence

# --- data: a seeded network at a chosen size ---

CARRIERS = ('gas', 'solar', 'wind')

#: Per carrier: capital cost in k€ per MW-year, marginal cost in k€ per MWh, MW per module, modules a site takes.
#: Money is in thousands, so a cut's intercept stays within what HiGHS solves to its tolerances.
TECH = {
    'gas': (55.0, 0.07, 100.0, 8),
    'solar': (45.0, 0.0, 50.0, 12),
    'wind': (95.0, 0.0, 50.0, 12),
}


@dataclass(frozen=True)
class Size:
    """How large a case is: buses, weather years, and hours in each year's representative weeks."""

    buses: int
    scenarios: int
    snapshots: int


SIZES = {
    'tiny': Size(4, 2, 12),
    'small': Size(8, 4, 48),
    'medium': Size(20, 10, 168),
    'large': Size(30, 20, 336),
}


def _lines(xy: np.ndarray, neighbours: int) -> list[tuple[int, int]]:
    """A spanning tree by distance, then each bus joined to its nearest *neighbours*, each pair once."""
    n = len(xy)
    dist = np.linalg.norm(xy[:, None] - xy[None], axis=-1)
    inside, edges = {0}, set()
    while len(inside) < n:
        i, j = min(((i, j) for i in inside for j in range(n) if j not in inside), key=lambda e: dist[e])
        edges.add((min(i, j), max(i, j)))
        inside.add(j)
    for i in range(n):
        for j in np.argsort(dist[i])[1 : neighbours + 1]:
            edges.add((min(i, int(j)), max(i, int(j))))
    return sorted(edges)


def sources(size: Size, seed: int = 0) -> dict[str, pl.DataFrame | list]:
    """Every table the whole model reads, the labels of a dimension with members as one column per member."""
    rng = np.random.default_rng(seed)
    buses = [f'b{i:02d}' for i in range(size.buses)]
    scenarios = [f'y{i:02d}' for i in range(size.scenarios)]
    snapshots = list(range(size.snapshots))
    xy = rng.uniform(size=(size.buses, 2))

    sites = [(b, c) for b in buses for c in CARRIERS if c == 'gas' or rng.uniform() < 0.75]
    unit = pl.DataFrame(sites, schema=['bus', 'carrier'], orient='row')
    pairs = _lines(xy, 2)
    length = np.array([np.linalg.norm(xy[i] - xy[j]) for i, j in pairs])
    line = pl.DataFrame({'bus': [buses[i] for i, _ in pairs], 'to_bus': [buses[j] for _, j in pairs]})

    hour = np.arange(size.snapshots) % 24
    daily = 0.8 + 0.2 * np.sin((hour - 8) / 24 * 2 * np.pi)
    sun = np.clip(np.sin((hour - 6) / 12 * np.pi), 0, None).round(6)
    base = rng.uniform(80, 300, size.buses)
    windy = rng.uniform(0.25, 0.45, size.buses)

    avail_rows, load_rows = [], []
    for s in scenarios:
        level = rng.uniform(0.85, 1.15)
        shared = np.zeros(size.snapshots)
        for t in range(1, size.snapshots):
            shared[t] = 0.9 * shared[t - 1] + rng.normal(0, 0.12)
        for bi, b in enumerate(buses):
            own = np.zeros(size.snapshots)
            for t in range(1, size.snapshots):
                own[t] = 0.8 * own[t - 1] + rng.normal(0, 0.08)
            wind = np.clip(windy[bi] * level + shared + own, 0, 1)
            cloud = rng.uniform(0.4, 1.0, size.snapshots // 24 + 1).repeat(24)[: size.snapshots]
            factor = {'gas': np.full(size.snapshots, 0.95), 'solar': sun * cloud, 'wind': wind}
            for c in CARRIERS:
                if (b, c) in sites:
                    avail_rows += [(s, t, b, c, float(v)) for t, v in zip(snapshots, factor[c], strict=True)]
            demand = base[bi] * daily * rng.uniform(0.95, 1.05) * (1 + rng.normal(0, 0.03, size.snapshots))
            load_rows += [(b, s, t, float(v)) for t, v in zip(snapshots, demand, strict=True)]

    def over_unit(values: dict[str, list]) -> pl.DataFrame:
        return unit.with_columns(**{k: pl.Series(v) for k, v in values.items()}).select(
            pl.struct('bus', 'carrier').alias('unit'), *values
        )

    carriers = unit['carrier'].to_list()
    avail = pl.DataFrame(avail_rows, schema=['scenario', 'snapshot', 'bus', 'carrier', 'value'], orient='row')
    return {
        'bus': buses,
        'carrier': list(CARRIERS),
        'scenario': scenarios,
        'snapshot': snapshots,
        'unit': unit,
        'line': line,
        'capex': over_unit({'value': [TECH[c][0] for c in carriers]}),
        'opex': over_unit({'value': [TECH[c][1] for c in carriers]}),
        'module': over_unit({'value': [TECH[c][2] for c in carriers]}),
        'max_modules': over_unit({'value': [float(TECH[c][3]) for c in carriers]}),
        'avail': avail.select('scenario', 'snapshot', pl.struct('bus', 'carrier').alias('unit'), 'value'),
        'load': pl.DataFrame(load_rows, schema=['bus', 'scenario', 'snapshot', 'value'], orient='row'),
        'probability': pl.DataFrame({'scenario': scenarios, 'value': [1 / len(scenarios)] * len(scenarios)}),
        'line_existing': line.select(pl.struct('bus', 'to_bus').alias('line'), value=pl.lit(60.0)),
        'line_capex': line.select(pl.struct('bus', 'to_bus').alias('line'), value=pl.Series(30.0 + 120.0 * length)),
        'line_max': line.select(pl.struct('bus', 'to_bus').alias('line'), value=pl.lit(800.0)),
        'voll': pl.DataFrame({'value': [5.0]}),
        'hours': pl.DataFrame({'value': [8760.0 / size.snapshots]}),
    }


# --- the decomposition ---

HERE = Path(__file__).parent
MIP = {'mip_rel_gap': 2e-3, 'output_flag': False}
LP = {'output_flag': False}

#: The relative gap between the bounds at which the loop stops.
TOLERANCE = 5e-3


def for_scenario(src: dict, scenario: str) -> dict:
    """The tables one weather year's subproblem reads: its own weather and load, and the shared network."""
    shared = ('bus', 'carrier', 'snapshot', 'unit', 'line', 'module', 'opex', 'line_existing', 'voll', 'hours')
    return {
        **{name: src[name] for name in shared},
        'avail': src['avail'].filter(pl.col('scenario') == scenario).drop('scenario'),
        'load': src['load'].filter(pl.col('scenario') == scenario).drop('scenario'),
    }


def empty_cuts() -> dict[str, pl.DataFrame]:
    """The master's cut tables with no cut yet, typed as a cut will fill them."""
    cut = pl.Struct({'scenario': pl.String, 'step': pl.Int64})
    unit = pl.Struct({'bus': pl.String, 'carrier': pl.String})
    line = pl.Struct({'bus': pl.String, 'to_bus': pl.String})
    return {
        'step': pl.DataFrame(schema={'step': pl.Int64}),
        'cut': pl.DataFrame(schema={'scenario': pl.String, 'step': pl.Int64}),
        'cut_const': pl.DataFrame(schema={'cut': cut, 'value': pl.Float64}),
        'cut_modules': pl.DataFrame(schema={'cut': cut, 'unit': unit, 'value': pl.Float64}),
        'cut_upgrade': pl.DataFrame(schema={'cut': cut, 'line': line, 'value': pl.Float64}),
    }


def _cleaned() -> pl.Expr:
    """A dual at round-off level as zero, so a cut carries no coefficient HiGHS would drop and warn about."""
    return pl.when(pl.col('value').abs() < 1e-9).then(0.0).otherwise(pl.col('value')).alias('value')


def cut_from(answer: sps.types.Result, modules: pl.DataFrame, upgrade: pl.DataFrame, label: dict) -> dict:
    """One optimality cut: the year's cost at the proposal, and the holding rows' duals as its slopes."""
    slope_m = answer.dual('hold_modules').with_columns(_cleaned())
    slope_u = answer.dual('hold_upgrade').with_columns(_cleaned())
    at = slope_m.join(modules, on='unit').select((pl.col('value') * pl.col('value_right')).sum()).item()
    at += slope_u.join(upgrade, on='line').select((pl.col('value') * pl.col('value_right')).sum()).item()
    key = pl.lit(label, dtype=pl.Struct({'scenario': pl.String, 'step': pl.Int64})).alias('cut')
    return {
        'cut_const': pl.DataFrame({'value': [answer.objective - at]}).select(key, 'value'),
        'cut_modules': slope_m.select(key, 'unit', 'value'),
        'cut_upgrade': slope_u.select(key, 'line', 'value'),
    }


def blended(core: pl.DataFrame, proposal: pl.DataFrame, key: str, weight: float = 0.5) -> pl.DataFrame:
    """The point *weight* of the way from *proposal* to *core*: in-out stabilisation of the relaxed phase."""
    return proposal.join(core, on=key).select(
        key, value=(1 - weight) * pl.col('value') + weight * pl.col('value_right')
    )


def relaxed_master() -> dict:
    """The master with whole modules relaxed to any amount: the same cuts are valid in both."""
    spec = yaml.safe_load((HERE / 'master.yaml').read_text())
    spec['variables']['modules']['domain'] = 'continuous'
    return spec


def benders(src: dict, tolerance: float = TOLERANCE, max_steps: int = 200, verbose: bool = True) -> dict:
    """The multi-cut loop; returns the bounds, the proposal it ended on, and where the time went.

    The loop first runs on the relaxed master, whose LP gathers cuts in few
    steps, and moves to whole modules once the relaxation's gap is under 1%. The
    relaxed phase evaluates each year halfway between the master's proposal
    and the best point so far, which damps the swings between extreme builds. Every
    cut stays: a cut bounds the operating cost of any build, whole or not. The
    lower bound of the relaxed phase bounds the relaxation only, so the gap
    that stops the loop is the one the whole-module master reports.
    """
    scenarios = src['scenario']
    probability = dict(src['probability'].iter_rows())
    capex = src['capex'].join(src['module'], on='unit').select('unit', rate=pl.col('value') * pl.col('value_right'))

    modules = src['unit'].select(pl.struct('bus', 'carrier').alias('unit'), value=pl.lit(0.0))
    upgrade = src['line'].select(pl.struct('bus', 'to_bus').alias('line'), value=pl.lit(0.0))
    clock = {'sub_update': 0.0, 'sub_solve': 0.0, 'cut_read': 0.0, 'master_update': 0.0, 'master_solve': 0.0}

    t0 = time.perf_counter()
    subs = {
        s: sps.build(HERE / 'sub.yaml', for_scenario(src, s) | {'modules_hat': modules, 'upgrade_hat': upgrade})
        for s in scenarios
    }
    tables = empty_cuts()
    master_static = ('bus', 'carrier', 'scenario', 'unit', 'line', 'capex', 'module', 'max_modules', 'line_capex')
    master_sources = {name: src[name] for name in master_static} | {
        'line_max': src['line_max'],
        'probability': src['probability'],
    }
    master = sps.build(relaxed_master(), master_sources | tables)
    whole_modules = False
    clock['build'] = time.perf_counter() - t0

    lower, upper, relaxed_best, core, best, history = -float('inf'), float('inf'), float('inf'), None, None, []
    for step in range(max_steps):
        if not whole_modules and core is not None:
            modules, upgrade = blended(core[0], modules, 'unit'), blended(core[1], upgrade, 'line')
        operating, new = 0.0, []
        for s in scenarios:
            t = time.perf_counter()
            model = subs[s].update({'modules_hat': modules, 'upgrade_hat': upgrade})
            clock['sub_update'] += time.perf_counter() - t
            t = time.perf_counter()
            answer = model.solve(solver_options=LP)
            clock['sub_solve'] += time.perf_counter() - t
            t = time.perf_counter()
            operating += probability[s] * answer.objective
            new.append(cut_from(answer, modules, upgrade, {'scenario': s, 'step': step}))
            clock['cut_read'] += time.perf_counter() - t
        invest = capex.join(modules, on='unit').select((pl.col('rate') * pl.col('value')).sum()).item()
        invest += (
            src['line_capex'].join(upgrade, on='line').select((pl.col('value') * pl.col('value_right')).sum()).item()
        )
        if whole_modules and invest + operating < upper:
            upper, best = invest + operating, (modules, upgrade)
        if not whole_modules and invest + operating < relaxed_best:
            relaxed_best, core = invest + operating, (modules, upgrade)

        t = time.perf_counter()
        for name in ('cut_const', 'cut_modules', 'cut_upgrade'):
            tables[name] = pl.concat([tables[name], *(c[name] for c in new)])
        tables['step'] = pl.DataFrame({'step': list(range(step + 1))})
        tables['cut'] = tables['cut_const'].select(pl.col('cut').struct.unnest())
        master.update(tables)
        clock['master_update'] += time.perf_counter() - t
        t = time.perf_counter()
        answer = master.solve(solver_options=MIP if whole_modules else LP, start=None)
        clock['master_solve'] += time.perf_counter() - t
        lower = max(lower, answer.record.dual_bound) if whole_modules else answer.objective
        modules = answer.primal('modules')
        upgrade = answer.primal('upgrade')
        shown = upper if whole_modules else relaxed_best
        gap = (shown - lower) / abs(shown)
        history.append((step, whole_modules, lower, shown, gap))
        if verbose:
            phase = 'whole' if whole_modules else 'relaxed'
            print(f'  step {step:3d}  {phase:7}  lower {lower:14.1f}  upper {shown:14.1f}  gap {gap:9.2e}', flush=True)
        if whole_modules and gap <= tolerance:
            break
        if not whole_modules and gap <= 1e-2:
            t = time.perf_counter()
            master.close()
            master = sps.build(HERE / 'master.yaml', master_sources | tables)
            clock['master_update'] += time.perf_counter() - t
            t = time.perf_counter()
            answer = master.solve(solver_options=MIP)
            clock['master_solve'] += time.perf_counter() - t
            whole_modules, modules, upgrade = True, answer.primal('modules'), answer.primal('upgrade')
    clock['total'] = time.perf_counter() - t0
    for model in (*subs.values(), master):
        model.close()
    return {'lower': lower, 'upper': upper, 'steps': step + 1, 'best': best, 'clock': clock, 'history': history}


def whole(src: dict) -> tuple[float, float, float]:
    """The extensive form solved at once: its objective, its build seconds and its solve seconds."""
    t = time.perf_counter()
    model = sps.build(HERE / 'whole.yaml', src)
    built = time.perf_counter() - t
    t = time.perf_counter()
    answer = model.solve(solver_options=MIP)
    solved = time.perf_counter() - t
    sizes = model.metrics()
    print(f'whole model: {sizes.columns} columns, {sizes.rows} rows, {sizes.nonzeros} nonzeros')
    return answer.objective, built, solved


def main(args: Sequence[str] = ('tiny', '--whole')) -> None:
    """Solve one size by Benders, with ``--whole`` the extensive form too, ``--steps`` every step's bounds and both answers, and ``--seconds`` where the time went.

    Without ``--steps`` the run prints only what holds whichever HiGHS solves
    it: both answers are feasible, and each is within its own gap of the
    optimum, so they agree within the two gaps together.
    """
    name = next((a for a in args if not a.startswith('-')), 'tiny')
    steps = '--steps' in args
    src = sources(SIZES[name])
    print(f'{name}: {SIZES[name]}')
    if '--whole' in args:
        truth, built, solved = whole(src)
    run = benders(src, verbose=steps)
    if steps:
        print(f'benders: {run["upper"]:.1f}, gap {run["history"][-1][4]:.1e}')
    if '--whole' in args:
        within = TOLERANCE + MIP['mip_rel_gap']
        agree = abs(run['upper'] - truth) <= within * truth
        print(f'benders and the whole model agree within {within:.1%}: {agree}')
        if steps:
            print(f'whole model: {truth:.1f}, difference {(run["upper"] - truth) / truth:+.2e}')
    if '--seconds' in args:
        if '--whole' in args:
            print(f'whole model seconds: build {built:.2f}, solve {solved:.2f}')
        print('benders seconds: ' + ', '.join(f'{k} {v:.2f}' for k, v in run['clock'].items()))


if __name__ == '__main__':
    main(sys.argv[1:])
