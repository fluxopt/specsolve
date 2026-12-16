"""Progressive hedging on specsolve, checked against the extensive form it decomposes.

    pixi run python examples/progressive_hedging/run.py

specsolve ships no decomposition driver (https://github.com/fluxopt/specsolve/issues/596),
so the loop is written out here. ``docs/howto/decompose-progressive-hedging.md``
takes its code from the snippet sections below, and
``tests/test_progressive_hedging_example.py`` runs the checks over many seeds.

Two files:

- ``extensive.yaml``  capacity once, dispatch in every future: the oracle
- ``scenario.yaml``   one future with its own copy of the capacity, a price
  ``w`` on that copy and a proximal term pulling it towards the average ``xbar``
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

    Load grows from the first future to the last, up to about 1.9 times the first.
    """
    rng = random.Random(seed)
    scenarios = [f'future_{i}' for i in range(size)]
    weights = [rng.uniform(1, 4) for _ in scenarios]
    probability = [w / sum(weights) for w in weights]
    profile = [rng.uniform(80, 120) for _ in SNAPSHOTS]
    level = {s: 1 + 0.9 * i / max(size - 1, 1) * rng.uniform(0.9, 1.1) for i, s in enumerate(scenarios)}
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
        'capex': pl.DataFrame(
            {'generator': GENERATORS, 'value': [rng.randint(130, 170) * 1.0, rng.randint(90, 130) * 1.0]}
        ),
        'opex': pl.DataFrame({'generator': GENERATORS, 'value': [rng.randint(5, 15) * 1.0, rng.randint(50, 90) * 1.0]}),
        'voll': pl.DataFrame({'value': [3000.0]}),
    }


# --8<-- [end:instance]

# --8<-- [start:specs]
EXTENSIVE = to_spec(HERE / 'extensive.yaml')
SCENARIO = to_spec(HERE / 'scenario.yaml')
# --8<-- [end:specs]


# --8<-- [start:helpers]
def table(values: dict[str, float]) -> pl.DataFrame:
    """A value per generator as the parameter table the specs read."""
    return pl.DataFrame({'generator': GENERATORS, 'value': [values[g] for g in GENERATORS]})


def values(frame: pl.DataFrame) -> dict[str, float]:
    """A table over one dimension as a value per label."""
    return dict(zip(frame[frame.columns[0]], frame['value'], strict=True))


def future(sources: dict[str, pl.DataFrame], scenario: str, **hedging: dict[str, float]) -> dict[str, pl.DataFrame]:
    """The extensive form's sources cut to one future, plus its hedging terms."""
    shared = {name: sources[name] for name in ('snapshot', 'generator', 'capex', 'opex', 'voll')}
    load = sources['load'].filter(pl.col('scenario') == scenario).select('snapshot', 'value')
    return {**shared, 'load': load, **{name: table(v) for name, v in hedging.items()}}


def pinnable() -> dict:
    """The extensive form with its capacity between two bound parameters, so ``update`` pins it."""
    spec = EXTENSIVE.to_dict()
    spec['parameters'] |= {'p_nom_lo': {'dims': ['generator']}, 'p_nom_hi': {'dims': ['generator']}}
    spec['variables']['p_nom']['bounds'] = {'lower': 'p_nom_lo', 'upper': 'p_nom_hi'}
    return spec


# --8<-- [end:helpers]


# --8<-- [start:step]
RHO_PER_CAPEX = 0.05


def penalty(sources: dict[str, pl.DataFrame]) -> dict[str, float]:
    """``rho`` per generator, proportional to its capital cost: 0.05 per MW of disagreement."""
    return {g: RHO_PER_CAPEX * c for g, c in values(sources['capex']).items()}


def average(copies: dict[str, dict[str, float]], probability: dict[str, float]) -> dict[str, float]:
    """``xbar``: every future's copy of the capacity, weighted by how likely the future is."""
    return {g: sum(probability[s] * copies[s][g] for s in probability) for g in GENERATORS}


def priced(
    w: dict[str, dict[str, float]], rho: dict[str, float], copies: dict[str, dict[str, float]], xbar: dict[str, float]
) -> dict[str, dict[str, float]]:
    """``w`` after one step: each future pays ``rho`` per MW its copy sits away from ``xbar``."""
    return {s: {g: w[s][g] + rho[g] * (copies[s][g] - xbar[g]) for g in GENERATORS} for s in w}


def residual(copies: dict[str, dict[str, float]], xbar: dict[str, float], probability: dict[str, float]) -> float:
    """How far the copies sit from their average, in MW, weighted by probability."""
    return sum(probability[s] * abs(copies[s][g] - xbar[g]) for s in probability for g in GENERATORS)


# --8<-- [end:step]


# --8<-- [start:loop]
TOLERANCE = 0.05


class Hedged(NamedTuple):
    """Where the loop ended, the answer it assembled for the extensive form, and its bounds on the way."""

    xbar: dict[str, float]
    answer: dict[str, pl.DataFrame]
    cost: float
    history: pl.DataFrame
    models: list[sps.types.Model]


def hedge(
    sources: dict[str, pl.DataFrame], solver_name: str = 'highs', limit: int = 300, solver_options: dict | None = None
) -> Hedged:
    """Progressive hedging until the copies agree to ``TOLERANCE`` MW, with a lower and an upper bound each iteration."""
    probability = values(sources['probability'])
    scenarios = list(probability)
    rho = penalty(sources)
    zero = dict.fromkeys(GENERATORS, 0.0)
    w, xbar = dict.fromkeys(scenarios, zero), zero
    hedged = {s: sps.build(SCENARIO, future(sources, s, w=zero, xbar=zero, rho=rho)) for s in scenarios}
    bounding = {s: sps.build(SCENARIO, future(sources, s, w=zero, xbar=zero, rho=zero)) for s in scenarios}
    pinned = sps.build(pinnable(), {**sources, 'p_nom_lo': table(zero), 'p_nom_hi': table(zero)})
    solver = {'solver_name': solver_name, 'solver_options': solver_options}
    rows = []
    for iteration in range(limit):
        unhedged = {s: bounding[s].update({'w': table(w[s])}).solve(**solver) for s in scenarios}
        lower = sum(probability[s] * unhedged[s].objective for s in scenarios)
        answers = (
            unhedged
            if iteration == 0
            else {s: hedged[s].update({'w': table(w[s]), 'xbar': table(xbar)}).solve(**solver) for s in scenarios}
        )
        copies = {s: values(answers[s].primal('p_nom')) for s in scenarios}
        xbar = average(copies, probability)
        w = priced(w, rho, copies, xbar)

        upper = pinned.update({'p_nom_lo': table(xbar), 'p_nom_hi': table(xbar)}).solve(**solver).objective
        spread = residual(copies, xbar, probability)
        rows.append(
            {'iteration': iteration, 'residual': spread, 'lower': lower, 'upper': upper, 'gap': 1 - lower / upper}
        )
        if iteration and spread < TOLERANCE:
            break
    cost = sum(probability[s] * answers[s].evaluate('cost')['value'].item() for s in scenarios)
    answer = {'p_nom': table(xbar)} | {
        name: pl.concat([answers[s].primal(name).with_columns(scenario=pl.lit(s)) for s in scenarios])
        for name in ('p', 'shed')
    }
    return Hedged(xbar, answer, cost, pl.DataFrame(rows), [*hedged.values(), *bounding.values(), pinned])


# --8<-- [end:loop]


# --8<-- [start:checks]
def rows_broken(sources: dict[str, pl.DataFrame], answer: dict[str, pl.DataFrame]) -> dict[str, float]:
    """How far *answer* breaks each row of the extensive form, its variables read as parameters by ``sps.evaluate``."""
    spec = EXTENSIVE.to_dict()
    spec['parameters'] |= {name: {'dims': v['dims']} for name, v in spec.pop('variables').items()}
    constraints, _ = spec.pop('constraints'), spec.pop('objective')
    broken = {}
    for name, row in constraints.items():
        lhs, sense, rhs = re.split(r'\s(<=|>=|==)\s', row['expression'])
        spec['expressions'] = {name: {'dims': row['dims'], 'expression': f'({lhs}) - ({rhs})'}}
        gap = sps.evaluate(spec, {**sources, **answer}, name)['value']
        broken[name] = max({'<=': gap.max(), '>=': -gap.min(), '==': gap.abs().max()}[sense], 0.0)
    return broken


def oracle(sources: dict[str, pl.DataFrame], hedged: Hedged, solver_name: str = 'highs') -> dict[str, float]:
    """The checks the extensive form makes of a hedged answer, each a distance that should be near zero."""
    truth = sps.solve(EXTENSIVE, sources, solver_name=solver_name).objective
    pins = {'p_nom_lo': table(hedged.xbar), 'p_nom_hi': table(hedged.xbar)}
    at_xbar = sps.solve(pinnable(), {**sources, **pins}, solver_name=solver_name).objective
    history = hedged.history
    return {
        'objective': abs(hedged.cost - truth) / truth,
        'bounds': max((history['lower'] - truth).max(), (truth - history['upper']).max(), 0.0) / truth,
        'decision': (at_xbar - truth) / truth,
        'upper': abs(history['upper'][-1] - at_xbar) / truth,
        'rows': max(rows_broken(sources, hedged.answer).values()),
    }


# --8<-- [end:checks]


BUILD_PHASES = ('load', 'tidy', 'attach', 'build', 'handoff')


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


def timed(size: int, solver_name: str, threads: dict) -> list[dict]:
    """One run of each side at *size* futures: the extensive form solved whole, then the loop."""
    sources = instance(0, size)
    rows = []
    for name in ('whole model', 'progressive hedging'):
        start = time.perf_counter()
        if name == 'whole model':
            model = sps.build(EXTENSIVE, sources)
            model.solve(solver_name=solver_name, solver_options=threads)
            models, gap = [model], None
        else:
            hedged = hedge(sources, solver_name, solver_options=threads)
            models, gap = hedged.models, hedged.history['gap'][-1]
        wall = time.perf_counter() - start
        row = {'size': size, 'run': name, **spent(models)}
        row['outside specsolve'] = wall - row['build'] - row['solve'] - row['other specsolve']
        rows.append(row | {'total': wall, 'gap': gap})
    return rows


def timings(sizes: list[int], repeats: int, solver_name: str = 'highs') -> str:
    """The ladder as a markdown table, each time the median of *repeats* runs after one warm-up run."""
    threads = {'threads': 1} if solver_name == 'highs' else {'Threads': 1}
    load, commit = (
        os.getloadavg()[0],
        subprocess.run(
            ['git', 'rev-parse', '--short', 'HEAD'], cwd=HERE, capture_output=True, text=True, check=True
        ).stdout.strip(),
    )
    lines = [
        '| size | run | rows \N{MULTIPLICATION SIGN} cols | models | solves | build | solve | other specsolve | outside specsolve | total | gap |',
        '|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|',
    ]
    for size in sizes:
        timed(size, solver_name, threads)
        runs = [timed(size, solver_name, threads) for _ in range(repeats)]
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
        f'Seconds, median of {repeats} after one warm-up, seed 0. {solver_name}, one thread. Commit {commit}, '
        f'load average {load:.2f} at the start. The loop runs serially, stops when the copies agree to {TOLERANCE} MW or after 300 iterations, '
        'and solves the whole model with its capacity fixed once an iteration for its upper bound.',
    ]
    return '\n'.join(lines) + '\n'


SECONDS = ('build', 'solve', 'other specsolve', 'outside specsolve', 'total')


def main() -> None:
    """Seed 0: the extensive form, the loop one row per iteration, and the extensive form's checks."""
    sources = instance(0)
    with sps.solve(EXTENSIVE, sources) as whole:
        print(f'the extensive form: {whole.objective:.2f} at {shown(values(whole.primal("p_nom")))}\n')
    hedged = hedge(sources)
    with pl.Config(tbl_rows=-1, tbl_hide_dataframe_shape=True, tbl_hide_column_data_types=True, float_precision=4):
        print(hedged.history)
    print(f'\nhedged in {hedged.history.height} iterations: {shown(hedged.xbar)}\n')
    for check, distance in oracle(sources, hedged).items():
        print(f'{check:9} {distance:.1e}')


def shown(capacity: dict[str, float]) -> str:
    """A capacity per generator, for the printout."""
    return ', '.join(f'{g} {capacity[g]:.3f}' for g in GENERATORS)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Run seed 0, or with --timings measure the ladder into timings.md.')
    parser.add_argument('--timings', action='store_true')
    parser.add_argument('--sizes', type=int, nargs='+', default=[2, 4, 8, 16])
    parser.add_argument('--repeats', type=int, default=5)
    args = parser.parse_args()
    if args.timings:
        (HERE / 'timings.md').write_text(timings(args.sizes, args.repeats))
    else:
        main()
