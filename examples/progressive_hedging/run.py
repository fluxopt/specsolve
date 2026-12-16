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

import random
import re
from pathlib import Path
from typing import NamedTuple

import polars as pl
from mathspec import to_spec

import specsolve as sps

HERE = Path(__file__).parent

# --8<-- [start:instance]
SCENARIOS = ['mild', 'cold', 'severe']
SNAPSHOTS = [0, 1, 2]
GENERATORS = ['base', 'peak']


def instance(seed: int) -> dict[str, pl.DataFrame]:
    """Three futures that differ in their load, drawn from *seed*: the sources of the extensive form."""
    rng = random.Random(seed)
    weights = [rng.uniform(1, 4) for _ in SCENARIOS]
    probability = [round(w / sum(weights), 2) for w in weights[:-1]]
    probability.append(round(1 - sum(probability), 2))
    profile = [rng.uniform(80, 120) for _ in SNAPSHOTS]
    level = {'mild': 1.0, 'cold': rng.uniform(1.1, 1.4), 'severe': rng.uniform(1.5, 1.9)}
    return {
        'scenario': pl.DataFrame({'scenario': SCENARIOS}),
        'snapshot': pl.DataFrame({'snapshot': SNAPSHOTS}),
        'generator': pl.DataFrame({'generator': GENERATORS}),
        'probability': pl.DataFrame({'scenario': SCENARIOS, 'value': probability}),
        'load': pl.DataFrame(
            {
                'scenario': [s for s in SCENARIOS for _ in SNAPSHOTS],
                'snapshot': SNAPSHOTS * len(SCENARIOS),
                'value': [round(level[s] * x * rng.uniform(0.9, 1.1)) * 1.0 for s in SCENARIOS for x in profile],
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
    return {g: sum(probability[s] * copies[s][g] for s in SCENARIOS) for g in GENERATORS}


def priced(
    w: dict[str, dict[str, float]], rho: dict[str, float], copies: dict[str, dict[str, float]], xbar: dict[str, float]
) -> dict[str, dict[str, float]]:
    """``w`` after one step: each future pays ``rho`` per MW its copy sits away from ``xbar``."""
    return {s: {g: w[s][g] + rho[g] * (copies[s][g] - xbar[g]) for g in GENERATORS} for s in SCENARIOS}


def residual(copies: dict[str, dict[str, float]], xbar: dict[str, float], probability: dict[str, float]) -> float:
    """How far the copies sit from their average, in MW, weighted by probability."""
    return sum(probability[s] * abs(copies[s][g] - xbar[g]) for s in SCENARIOS for g in GENERATORS)


# --8<-- [end:step]


# --8<-- [start:loop]
TOLERANCE = 0.05


class Hedged(NamedTuple):
    """Where the loop ended, the answer it assembled for the extensive form, and its bounds on the way."""

    xbar: dict[str, float]
    answer: dict[str, pl.DataFrame]
    cost: float
    history: pl.DataFrame


def hedge(sources: dict[str, pl.DataFrame], solver_name: str = 'highs', limit: int = 300) -> Hedged:
    """Progressive hedging until the copies agree to ``TOLERANCE`` MW, with a lower and an upper bound each iteration."""
    probability = values(sources['probability'])
    rho = penalty(sources)
    zero = dict.fromkeys(GENERATORS, 0.0)
    w, xbar = dict.fromkeys(SCENARIOS, zero), zero
    hedged = {s: sps.build(SCENARIO, future(sources, s, w=zero, xbar=zero, rho=rho)) for s in SCENARIOS}
    bounding = {s: sps.build(SCENARIO, future(sources, s, w=zero, xbar=zero, rho=zero)) for s in SCENARIOS}
    pinned = sps.build(pinnable(), {**sources, 'p_nom_lo': table(zero), 'p_nom_hi': table(zero)})
    rows = []
    for iteration in range(limit):
        unhedged = {s: bounding[s].update({'w': table(w[s])}).solve(solver_name=solver_name) for s in SCENARIOS}
        lower = sum(probability[s] * unhedged[s].objective for s in SCENARIOS)
        answers = (
            unhedged
            if iteration == 0
            else {
                s: hedged[s].update({'w': table(w[s]), 'xbar': table(xbar)}).solve(solver_name=solver_name)
                for s in SCENARIOS
            }
        )
        copies = {s: values(answers[s].primal('p_nom')) for s in SCENARIOS}
        xbar = average(copies, probability)
        w = priced(w, rho, copies, xbar)

        upper = (
            pinned.update({'p_nom_lo': table(xbar), 'p_nom_hi': table(xbar)}).solve(solver_name=solver_name).objective
        )
        spread = residual(copies, xbar, probability)
        rows.append(
            {'iteration': iteration, 'residual': spread, 'lower': lower, 'upper': upper, 'gap': 1 - lower / upper}
        )
        if iteration and spread < TOLERANCE:
            break
    cost = sum(probability[s] * answers[s].evaluate('cost')['value'].item() for s in SCENARIOS)
    answer = {'p_nom': table(xbar)} | {
        name: pl.concat([answers[s].primal(name).with_columns(scenario=pl.lit(s)) for s in SCENARIOS])
        for name in ('p', 'shed')
    }
    return Hedged(xbar, answer, cost, pl.DataFrame(rows))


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
    main()
