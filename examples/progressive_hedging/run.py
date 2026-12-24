"""Progressive hedging on specsolve, checked against the extensive form it decomposes.

    pixi run python examples/progressive_hedging/run.py
    pixi run python examples/progressive_hedging/run.py --timings

specsolve ships no decomposition driver (https://github.com/fluxopt/specsolve/issues/596),
so the loop is written out here. ``docs/howto/decompose-progressive-hedging.md``
takes its code from the snippet sections below, and
``tests/test_progressive_hedging_example.py`` runs the checks over several seeds.

Two files:

- ``extensive.yaml``  modules once, dispatch in every future: the oracle
- ``scenario.yaml``   one future with its own copy of the modules, a price
  ``w`` on that copy and a proximal term pulling it towards the average ``xbar``

The modules are integer, so a future with its proximal term is a
mixed-integer quadratic program, which the pieces solve on Gurobi. The whole
model is a mixed-integer linear program, which it solves on HiGHS.
"""

from __future__ import annotations

import argparse
import os
import random
import re
import statistics
import subprocess
import time
from pathlib import Path
from typing import NamedTuple

import polars as pl
from mathspec import to_spec

import specsolve as sps

HERE = Path(__file__).parent

# --8<-- [start:instance]
SNAPSHOTS = [0, 1, 2]
GENERATORS = ['base', 'peak']


def instance(seed: int, size: int = 3) -> dict[str, pl.DataFrame]:
    """*size* futures that differ in their load, drawn from *seed*: the sources of the extensive form.

    Load grows from the first future to the last, up to about 1.9 times the
    first. A base module holds 20 MW and a peak module 10 MW.
    """
    rng = random.Random(seed)
    scenarios = [f'future_{i}' for i in range(size)]
    weights = [rng.uniform(1, 4) for _ in scenarios]
    probability = [w / sum(weights) for w in weights]
    profile = [rng.uniform(80, 120) for _ in SNAPSHOTS]
    level = {s: 1 + 0.9 * i / max(size - 1, 1) * rng.uniform(0.9, 1.1) for i, s in enumerate(scenarios)}
    module = [20.0, 10.0]
    per_mw = [rng.randint(130, 170), rng.randint(90, 130)]
    return {
        'scenario': pl.DataFrame({'scenario': scenarios}),
        'snapshot': pl.DataFrame({'snapshot': SNAPSHOTS}),
        'generator': pl.DataFrame({'generator': GENERATORS}),
        'probability': pl.DataFrame({'scenario': scenarios, 'value': probability}),
        'load': pl.DataFrame(
            {
                'scenario': [s for s in scenarios for _ in SNAPSHOTS],
                'snapshot': SNAPSHOTS * size,
                'value': [round(level[s] * x * rng.uniform(0.9, 1.1)) * 1.0 for s in scenarios for x in profile],
            }
        ),
        'module': pl.DataFrame({'generator': GENERATORS, 'value': module}),
        'capex': pl.DataFrame({'generator': GENERATORS, 'value': [c * m for c, m in zip(per_mw, module, strict=True)]}),
        'opex': pl.DataFrame({'generator': GENERATORS, 'value': [rng.randint(5, 15) * 1.0, rng.randint(50, 90) * 1.0]}),
        'voll': pl.DataFrame({'value': [3000.0]}),
    }


# --8<-- [end:instance]

# --8<-- [start:specs]
EXTENSIVE = to_spec(HERE / 'extensive.yaml')
SCENARIO = to_spec(HERE / 'scenario.yaml')
# --8<-- [end:specs]


# --8<-- [start:helpers]
MOST = 20.0


def table(values: dict[str, float]) -> pl.DataFrame:
    """A value per generator as the parameter table the specs read."""
    return pl.DataFrame({'generator': GENERATORS, 'value': [values[g] for g in GENERATORS]})


def values(frame: pl.DataFrame) -> dict[str, float]:
    """A table over one dimension as a value per label."""
    return dict(zip(frame[frame.columns[0]], frame['value'], strict=True))


def future(
    sources: dict[str, pl.DataFrame], scenario: str, fixed: dict[str, float] | None = None, **hedging: dict[str, float]
) -> dict[str, pl.DataFrame]:
    """The extensive form's sources cut to one future, plus its hedging terms; *fixed* pins its modules."""
    shared = {name: sources[name] for name in ('snapshot', 'generator', 'module', 'capex', 'opex', 'voll')}
    load = sources['load'].filter(pl.col('scenario') == scenario).select('snapshot', 'value')
    lo, hi = (fixed, fixed) if fixed else (dict.fromkeys(GENERATORS, 0.0), dict.fromkeys(GENERATORS, MOST))
    tables = {name: table(v) for name, v in {**hedging, 'modules_lo': lo, 'modules_hi': hi}.items()}
    return {**shared, 'load': load, **tables}


def pinnable() -> dict:
    """The extensive form with its modules between two bound parameters, so a caller fixes them."""
    spec = EXTENSIVE.to_dict()
    spec['parameters'] |= {'modules_lo': {'dims': ['generator']}, 'modules_hi': {'dims': ['generator']}}
    spec['variables']['modules']['bounds'] = {'lower': 'modules_lo', 'upper': 'modules_hi'}
    return spec


# --8<-- [end:helpers]


# --8<-- [start:step]
RHO_PER_CAPEX = 0.1


def penalty(sources: dict[str, pl.DataFrame]) -> dict[str, float]:
    """``rho`` per generator, proportional to the cost of one module."""
    return {g: RHO_PER_CAPEX * c for g, c in values(sources['capex']).items()}


def average(copies: dict[str, dict[str, float]], probability: dict[str, float]) -> dict[str, float]:
    """``xbar``: every future's copy of the modules, weighted by how likely the future is."""
    return {g: sum(probability[s] * copies[s][g] for s in probability) for g in GENERATORS}


def priced(
    w: dict[str, dict[str, float]], rho: dict[str, float], copies: dict[str, dict[str, float]], xbar: dict[str, float]
) -> dict[str, dict[str, float]]:
    """``w`` after one step: each future pays ``rho`` per module its copy sits away from ``xbar``."""
    return {s: {g: w[s][g] + rho[g] * (copies[s][g] - xbar[g]) for g in GENERATORS} for s in w}


def residual(copies: dict[str, dict[str, float]], xbar: dict[str, float], probability: dict[str, float]) -> float:
    """How far the copies sit from their average, in modules, weighted by probability."""
    return sum(probability[s] * abs(copies[s][g] - xbar[g]) for s in probability for g in GENERATORS)


# --8<-- [end:step]


# --8<-- [start:loop]
TOLERANCE = 0.01
LIMIT = 100


class Hedged(NamedTuple):
    """Where the loop ended, the answer it assembled for the extensive form, and its bounds on the way."""

    modules: dict[str, float]
    answer: dict[str, pl.DataFrame]
    history: pl.DataFrame
    models: list[sps.types.Model]


def hedge(sources: dict[str, pl.DataFrame], solver_options: dict | None = None, limit: int = LIMIT) -> Hedged:
    """Progressive hedging until every future builds the same modules, or *limit* iterations.

    Each iteration gives a lower bound, the Lagrangian bound at the current
    ``w``, and an upper bound, the expected cost of building the rounded
    ``xbar`` in every future. A rounded ``xbar`` seen before is not solved again.
    """
    solver = {'solver_name': 'gurobi', 'solver_options': solver_options}
    probability = values(sources['probability'])
    scenarios = list(probability)
    rho = penalty(sources)
    zero = dict.fromkeys(GENERATORS, 0.0)
    w, xbar = dict.fromkeys(scenarios, zero), zero
    hedged = {s: sps.build(SCENARIO, future(sources, s, w=zero, xbar=zero, rho=rho)) for s in scenarios}
    bounding = {s: sps.build(SCENARIO, future(sources, s, w=zero, xbar=zero, rho=zero)) for s in scenarios}
    pinned = {s: sps.build(SCENARIO, future(sources, s, zero, w=zero, xbar=zero, rho=zero)) for s in scenarios}
    costed: dict[tuple, tuple[float, dict]] = {}
    rows = []
    for iteration in range(limit):
        unhedged = {s: bounding[s].update({'w': table(w[s])}).solve(**solver) for s in scenarios}
        lower = sum(probability[s] * unhedged[s].objective for s in scenarios)
        answers = (
            unhedged
            if iteration == 0
            else {s: hedged[s].update({'w': table(w[s]), 'xbar': table(xbar)}).solve(**solver) for s in scenarios}
        )
        copies = {s: values(answers[s].primal('modules')) for s in scenarios}
        xbar = average(copies, probability)
        w = priced(w, rho, copies, xbar)

        built = {g: float(round(xbar[g])) for g in GENERATORS}
        if tuple(built.values()) not in costed:
            fixed = {'modules_lo': table(built), 'modules_hi': table(built)}
            at = {s: pinned[s].update(fixed).solve(**solver) for s in scenarios}
            costed[tuple(built.values())] = (sum(probability[s] * at[s].objective for s in scenarios), at)
        upper, at = costed[tuple(built.values())]
        spread = residual(copies, xbar, probability)
        rows.append(
            {'iteration': iteration, 'residual': spread, 'lower': lower, 'upper': upper, 'gap': 1 - lower / upper}
        )
        if iteration and spread < TOLERANCE:
            break
    best = min(costed, key=lambda key: costed[key][0])
    modules, at = dict(zip(GENERATORS, best, strict=True)), costed[best][1]
    answer = {'modules': table(modules)} | {
        name: pl.concat([at[s].primal(name).with_columns(scenario=pl.lit(s)) for s in scenarios])
        for name in ('p', 'shed')
    }
    return Hedged(modules, answer, pl.DataFrame(rows), [*hedged.values(), *bounding.values(), *pinned.values()])


# --8<-- [end:loop]


# --8<-- [start:checks]
def answered() -> dict:
    """The extensive form with its variables read as parameters, so ``sps.evaluate`` reads an answer against it."""
    spec = EXTENSIVE.to_dict()
    spec['parameters'] |= {name: {'dims': v['dims']} for name, v in spec.pop('variables').items()}
    return spec


def rows_broken(sources: dict[str, pl.DataFrame], answer: dict[str, pl.DataFrame]) -> dict[str, float]:
    """How far *answer* breaks each row of the extensive form."""
    spec = answered()
    constraints, _ = spec.pop('constraints'), spec.pop('objective')
    broken = {}
    for name, row in constraints.items():
        lhs, sense, rhs = re.split(r'\s(<=|>=|==)\s', row['expression'])
        spec['expressions'] = {name: {'dims': row['dims'], 'expression': f'({lhs}) - ({rhs})'}}
        gap = sps.evaluate(spec, {**sources, **answer}, name)['value']
        broken[name] = max({'<=': gap.max(), '>=': -gap.min(), '==': gap.abs().max()}[sense], 0.0)
    return broken


def cost(sources: dict[str, pl.DataFrame], answer: dict[str, pl.DataFrame]) -> float:
    """What *answer* costs in the extensive form's objective."""
    spec = answered()
    spec.pop('constraints')
    spec['expressions'] = {'cost': {'dims': [], 'expression': spec.pop('objective')['expression']}}
    return sps.evaluate(spec, {**sources, **answer}, 'cost')['value'].item()


def oracle(sources: dict[str, pl.DataFrame], hedged: Hedged) -> dict[str, float]:
    """The checks the extensive form makes of a hedged answer, each a distance from it."""
    truth = sps.solve(EXTENSIVE, sources, solver_options={'mip_rel_gap': 0}).objective
    pins = {'modules_lo': table(hedged.modules), 'modules_hi': table(hedged.modules)}
    at_modules = sps.solve(pinnable(), {**sources, **pins}).objective
    history = hedged.history
    return {
        'objective': (cost(sources, hedged.answer) - truth) / truth,
        'bounds': max((history['lower'] - truth).max(), (truth - history['upper']).min(), 0.0) / truth,
        'decision': (at_modules - truth) / truth,
        'upper': abs(history['upper'].min() - cost(sources, hedged.answer)) / truth,
        'rows': max(rows_broken(sources, hedged.answer).values()),
    }


# --8<-- [end:checks]


BUILD_PHASES = ('load', 'tidy', 'attach', 'build', 'handoff')
SECONDS = ('build', 'solve', 'other specsolve', 'outside specsolve', 'total')


def spent(models: list[sps.types.Model]) -> dict[str, float]:
    """Seconds over the life of *models*, by specsolve's own clocks: build, solve and the rest; with the size of the largest."""
    seen = [model.metrics() for model in models]
    phases = dict(pl.concat([m.phases for m in seen]).group_by('phase').agg(pl.col('seconds').sum()).iter_rows())
    largest = max(seen, key=lambda m: m.rows * m.columns)
    build = sum(phases[p] for p in BUILD_PHASES)
    return {
        'shape': f'{largest.rows} \N{MULTIPLICATION SIGN} {largest.columns}',
        'models': len(seen),
        'solves': sum(m.solves for m in seen),
        'build': build,
        'solve': phases['solve'],
        'other specsolve': sum(phases.values()) - build - phases['solve'],
    }


def timed(size: int) -> list[dict]:
    """One run of each side at *size* futures: the extensive form on HiGHS, then the loop with its pieces on Gurobi."""
    sources = instance(0, size)
    rows = []
    for name in ('whole model', 'progressive hedging'):
        start = time.perf_counter()
        if name == 'whole model':
            model = sps.build(EXTENSIVE, sources)
            model.solve(solver_options={'threads': 1, 'mip_rel_gap': 0})
            models, gap = [model], None
        else:
            hedged = hedge(sources, solver_options={'Threads': 1})
            models, gap = hedged.models, 1 - hedged.history['lower'].max() / hedged.history['upper'].min()
        wall = time.perf_counter() - start
        row = {'size': size, 'run': name, **spent(models)}
        row['outside specsolve'] = wall - row['build'] - row['solve'] - row['other specsolve']
        rows.append(row | {'total': wall, 'gap': gap})
    return rows


def timings(sizes: list[int], repeats: int) -> str:
    """The ladder as a markdown table, each time the median of *repeats* runs after one warm-up run."""
    load = os.getloadavg()[0]
    commit = subprocess.run(
        ['git', 'rev-parse', '--short', 'HEAD'], cwd=HERE, capture_output=True, text=True, check=True
    ).stdout.strip()
    lines = [
        '| size | run | rows \N{MULTIPLICATION SIGN} cols | models | solves | build | solve | other specsolve '
        '| outside specsolve | total | gap |',
        '|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|',
    ]
    for size in sizes:
        timed(size)
        runs = [timed(size) for _ in range(repeats)]
        for side in range(2):
            row = runs[0][side]
            cell = {k: statistics.median(run[side][k] for run in runs) for k in SECONDS}
            gap = '' if row['gap'] is None else f'{100 * statistics.median(run[side]["gap"] for run in runs):.2f}%'
            lines.append(
                f'| {size} | {row["run"]} | {row["shape"]} | {row["models"]} | {row["solves"]} | '
                + ' | '.join(f'{cell[k]:.3g}' for k in SECONDS)
                + f' | {gap} |'
            )
    lines += [
        '',
        f'Seconds, median of {repeats} after one warm-up, seed 0, one thread. The whole model runs on HiGHS, the '
        f'pieces of the loop on Gurobi. Commit {commit}, load average {load:.2f} at the start. The loop runs '
        f'serially and stops when every future builds the same modules or after {LIMIT} iterations. `gap` is '
        'between its best bounds.',
    ]
    return '\n'.join(lines) + '\n'


def main() -> None:
    """Seed 0: the extensive form, the loop one row per iteration, and the extensive form's checks, to nine decimals."""
    sources = instance(0)
    with sps.solve(EXTENSIVE, sources, solver_options={'mip_rel_gap': 0}) as whole:
        print(f'the extensive form: {whole.objective:.2f} at {shown(values(whole.primal("modules")))}\n')
    hedged = hedge(sources)
    with pl.Config(tbl_rows=-1, tbl_hide_dataframe_shape=True, tbl_hide_column_data_types=True, float_precision=4):
        print(hedged.history)
    print(f'\nhedged in {hedged.history.height} iterations: {shown(hedged.modules)}\n')
    for check, distance in oracle(sources, hedged).items():
        print(f'{check:9} {round(distance, 9) + 0.0:.1e}')


def shown(modules: dict[str, float]) -> str:
    """Modules per generator, for the printout."""
    return ', '.join(f'{g} {modules[g]:.0f}' for g in GENERATORS)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Run seed 0, or with --timings measure the ladder into timings.md.')
    parser.add_argument('--timings', action='store_true')
    parser.add_argument('--sizes', type=int, nargs='+', default=[2, 8, 32, 128])
    parser.add_argument('--repeats', type=int, default=5)
    args = parser.parse_args()
    if args.timings:
        (HERE / 'timings.md').write_text(timings(args.sizes, args.repeats))
    else:
        main()
