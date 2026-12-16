"""Lagrangian decomposition on specsolve, checked against the model it decomposes.

    pixi run python examples/lagrangian/run.py

Narrated in docs/howto/decompose-lagrangian.md, which takes its code from the
sections marked here. specsolve ships no decomposition driver
(https://github.com/fluxopt/specsolve/issues/596).

Three files:

- ``monolith.yaml``     regions drawing on one gas supply — the answer everything else must reach
- ``region.yaml``       one region alone, the shared gas row moved into its objective at a price
- ``multipliers.yaml``  the price the regions' answers so far point to, each answer a cut

Each region is one ``EachLabel('region')`` slice, built once; a step puts a new
price on it with ``update``. The regions' optima at a price, less the price of
the whole supply, bound the optimum from below. Each answer is also a cut on
that bound, and the highest point under the cuts, which ``multipliers.yaml``
finds, bounds it from above and is the next price. The cuts' duals weight the
regions' plans into one that keeps to the supply.
"""

from __future__ import annotations

import contextlib
import random
from pathlib import Path
from typing import NamedTuple

import polars as pl
from mathspec import to_spec

import specsolve as sps

HERE = Path(__file__).parent
MONOLITH = HERE / 'monolith.yaml'
REGION = to_spec(HERE / 'region.yaml')
MULTIPLIERS = to_spec(HERE / 'multipliers.yaml')
AXIS = sps.EachLabel('region')
RELAXED = 'shared_gas'
REGIONS = ['north', 'south', 'west']
TECHS = ['coal', 'gas', 'oil']
SNAPSHOTS = [0, 1, 2]


def _by_region(
    column: str, labels: list[object], draw: random.Random, low: list[float], high: list[float]
) -> pl.DataFrame:
    """A table over ``region`` and *column*, each value drawn between the *low* and *high* of its label."""
    rows = [
        (region, label, draw.uniform(lo, hi))
        for region in REGIONS
        for label, lo, hi in zip(labels, low, high, strict=True)
    ]
    return pl.DataFrame(rows, schema=['region', column, 'value'], orient='row')


# --8<-- [start:instance]
def instance(seed: int) -> dict[str, pl.DataFrame]:
    """Three regions' plant and load, drawn from *seed*, under a gas supply short of what they would burn unpriced."""
    draw = random.Random(seed)
    sources = {
        'region': pl.DataFrame({'region': REGIONS}),
        'tech': pl.DataFrame({'tech': TECHS}),
        'snapshot': pl.DataFrame({'snapshot': SNAPSHOTS}),
        'cost': _by_region('tech', TECHS, draw, [40.0, 25.0, 120.0], [100.0, 35.0, 180.0]),
        'cap': _by_region('tech', TECHS, draw, [20.0, 40.0, 120.0], [70.0, 80.0, 120.0]),
        'load': _by_region('snapshot', SNAPSHOTS, draw, [40.0] * 3, [100.0] * 3),
        'gas_rate': pl.DataFrame({'tech': TECHS, 'value': [0.0, 2.0, 0.0]}),
    }
    unpriced_burn = (
        sources['load']
        .join(sources['cap'].filter(pl.col('tech') == 'gas'), on='region')
        .group_by('snapshot')
        .agg((2.0 * pl.min_horizontal('value', 'value_right')).sum().alias('burn'))
    )
    short = draw.uniform(0.4, 0.8)
    sources['supply'] = unpriced_burn.select('snapshot', (pl.col('burn') * short).alias('value')).sort('snapshot')
    return sources
    # --8<-- [end:instance]


# --8<-- [start:whole]
def solve_whole(sources: dict[str, pl.DataFrame], solver_name: str = 'highs') -> tuple[float, pl.DataFrame]:
    """The whole model's optimum, and the price it puts on a unit of shared gas in each period."""
    with sps.solve(MONOLITH, sources, solver_name=solver_name) as whole:
        return whole.objective, whole.dual(RELAXED).select('snapshot', -pl.col('value'))
    # --8<-- [end:whole]


class Step(NamedTuple):
    """One iteration: the price, both bounds, and the cut the regions' answer adds."""

    price: pl.DataFrame
    lower: float
    upper: float
    cost: float
    overdraw: pl.DataFrame


class Run(NamedTuple):
    """Every step the loop took, the plan its cuts weight together, and what each model took."""

    steps: list[Step]
    plan: pl.DataFrame
    metrics: dict[str, sps.types.Metrics]


def _dot(left: pl.DataFrame, right: pl.DataFrame) -> float:
    return left.join(right, on='snapshot').select((pl.col('value') * pl.col('value_right')).sum()).item()


# --8<-- [start:regions]
def regions(stack: contextlib.ExitStack, sources: dict[str, pl.DataFrame]) -> dict[str, sps.types.Model]:
    """Each region's model, one ``EachLabel`` slice of *sources*, closed when *stack* is."""
    unpriced = pl.DataFrame({'snapshot': SNAPSHOTS, 'value': [0.0] * len(SNAPSHOTS)})
    known = {**REGION.parameters, **REGION.dimensions}
    sliced = {name: table for name, table in (sources | {'price': unpriced}).items() if name in known}
    return {region: stack.enter_context(sps.build_slice(REGION, sliced, AXIS, region)) for region in REGIONS}
    # --8<-- [end:regions]


# --8<-- [start:priced]
def priced(
    blocks: dict[str, sps.types.Model], sources: dict[str, pl.DataFrame], price: pl.DataFrame, solver_name: str
) -> tuple[float, pl.DataFrame, pl.DataFrame]:
    """What the regions' plant costs at *price* with gas unpriced, how far they overdraw the supply, and their plan.

    The cost plus the price of the overdraw is the Lagrangian bound at *price*.
    """
    cost, burned, plan = 0.0, [], []
    for region, block in blocks.items():
        answer = block.update({'price': price}).solve(solver_name=solver_name)
        burn = answer.evaluate('gas_use')
        cost += answer.objective - _dot(price, burn)
        burned.append(burn)
        plan.append(answer.primal('p').select(pl.lit(region).alias('region'), 'tech', 'snapshot', 'value'))
    overdraw = (
        pl.concat(burned)
        .group_by('snapshot')
        .agg(pl.col('value').sum())
        .join(sources['supply'], on='snapshot')
        .select('snapshot', (pl.col('value') - pl.col('value_right')).alias('value'))
        .sort('snapshot')
    )
    return cost, overdraw, pl.concat(plan)
    # --8<-- [end:priced]


# --8<-- [start:multipliers]
def multipliers(stack: contextlib.ExitStack, sources: dict[str, pl.DataFrame]) -> sps.types.Model:
    """The master over no cuts yet, closed when *stack* is.

    No unit of gas is worth more than the dearest plant's cost per unit of
    gas burned, which caps the price and keeps the first master bounded.
    """
    rate = sources['gas_rate'].filter(pl.col('value') > 0)['value'].min()
    given = {
        'snapshot': sources['snapshot'],
        'price_cap': sources['cost']['value'].max() / rate,
        'cut': [],
        'cut_cost': pl.DataFrame(schema={'cut': pl.Int64, 'value': pl.Float64}),
        'cut_overdraw': pl.DataFrame(schema={'cut': pl.Int64, 'snapshot': pl.Int64, 'value': pl.Float64}),
    }
    return stack.enter_context(sps.build(MULTIPLIERS, given))


def repriced(master: sps.types.Model, steps: list[Step], solver_name: str) -> tuple[float, pl.DataFrame, pl.DataFrame]:
    """The highest bound under one cut per step, the price that reaches it, and the weight of each cut there."""
    cuts = {
        'cut': list(range(len(steps))),
        'cut_cost': pl.DataFrame({'cut': range(len(steps)), 'value': [step.cost for step in steps]}),
        'cut_overdraw': pl.concat(
            [step.overdraw.select(pl.lit(index).alias('cut'), 'snapshot', 'value') for index, step in enumerate(steps)]
        ),
    }
    answer = master.update(cuts).solve(solver_name=solver_name)
    return answer.objective, answer.primal('price').select('snapshot', 'value'), answer.dual('cut_holds')
    # --8<-- [end:multipliers]


# --8<-- [start:loop]
def decompose(sources: dict[str, pl.DataFrame], solver_name: str = 'highs', steps: int = 50, gap: float = 1e-9) -> Run:
    """Price the regions, cut, and price again until the bounds close to *gap* of the upper one, or *steps* run out."""
    price = pl.DataFrame({'snapshot': SNAPSHOTS, 'value': [0.0] * len(SNAPSHOTS)})
    record: list[Step] = []
    plans: list[pl.DataFrame] = []
    with contextlib.ExitStack() as stack:
        blocks, master = regions(stack, sources), multipliers(stack, sources)
        for _ in range(steps):
            cost, overdraw, plan = priced(blocks, sources, price, solver_name)
            lower = max([cost + _dot(price, overdraw), *(step.lower for step in record)])
            record.append(Step(price, lower, float('inf'), cost, overdraw))
            plans.append(plan)
            upper, price, weights = repriced(master, record, solver_name)
            record[-1] = record[-1]._replace(upper=upper)
            if upper - lower <= gap * abs(upper):
                break
        mixed = pl.concat(
            [plan.with_columns(pl.col('value') * weight) for plan, weight in zip(plans, weights['value'], strict=True)]
        )
        plan = mixed.group_by('region', 'tech', 'snapshot', maintain_order=True).agg(pl.col('value').sum())
        models = {'multipliers': master} | blocks
        return Run(record, plan, {name: model.metrics() for name, model in models.items()})
    # --8<-- [end:loop]


# --8<-- [start:checks]
def crossing(run: Run, truth: float) -> float:
    """How far a lower bound rose above the optimum, or an upper bound fell below it, at the worst step."""
    return max(max(step.lower - truth, truth - step.upper) for step in run.steps)


def bound_at(sources: dict[str, pl.DataFrame], price: pl.DataFrame, solver_name: str = 'highs') -> float:
    """The Lagrangian bound at *price*, from regions built afresh."""
    with contextlib.ExitStack() as stack:
        cost, overdraw, _ = priced(regions(stack, sources), sources, price, solver_name)
    return cost + _dot(price, overdraw)


def worst_cut(run: Run, truth: float, shadow: pl.DataFrame) -> float:
    """How far the worst cut falls below the optimum at the whole model's shadow price *shadow*."""
    return max(truth - step.cost - _dot(shadow, step.overdraw) for step in run.steps)


def fixed(
    sources: dict[str, pl.DataFrame], plan: pl.DataFrame, techs: list[str], solver_name: str = 'highs'
) -> float | None:
    """The whole model's optimum with the output of *techs* fixed at *plan*, or ``None`` if no plan meets its rows.

    Both bounds of ``p`` read a parameter, as docs/howto/fix-relax-remove.md fixes a variable.
    """
    pinnable = to_spec(MONOLITH).to_dict()
    for bound in ('p_lo', 'p_hi'):
        pinnable['parameters'][bound] = {'dims': ['region', 'tech', 'snapshot']}
    pinnable['variables']['p']['bounds'] = {'lower': 'p_lo', 'upper': 'p_hi'}
    held = pl.col('tech').is_in(techs)
    bounds = plan.join(sources['cap'], on=['region', 'tech'], suffix='_cap')
    given = {
        'p_lo': bounds.select('region', 'tech', 'snapshot', pl.when(held).then(pl.col('value')).otherwise(0.0)),
        'p_hi': bounds.select(
            'region', 'tech', 'snapshot', pl.when(held).then(pl.col('value')).otherwise(pl.col('value_cap'))
        ),
    }
    with sps.solve(pinnable, sources | given, solver_name=solver_name) as answer:
        return answer.objective if answer.has_primal else None
    # --8<-- [end:checks]


def main(seed: int = 0) -> None:
    """The loop on the seeded instance, against the whole model on the same sources."""
    sources = instance(seed)
    linking = sps.check(MONOLITH).separability['region'].linking_rows
    print(f'rows no region holds alone: {", ".join(linking)}')
    print(f'the row each region prices: {RELAXED}')
    truth, shadow = solve_whole(sources)
    print(f'the whole model: {truth:.4f}\n')

    run = decompose(sources)
    for index, step in enumerate(run.steps):
        prices = ' '.join(f'{value:6.2f}' for value in step.price['value'])
        print(f'  step {index:2}  price {prices}   lower {step.lower:10.4f}   upper {step.upper:10.4f}')
    last = run.steps[-1]
    print(
        f'\ngap to the whole model: {(truth - last.lower) / truth:.1e} below, {(last.upper - truth) / truth:.1e} above'
    )
    for name, seen in run.metrics.items():
        print(f'{name} took {seen.solver_instances} solver instance(s) in {seen.solves} solves')

    print(f'\nworst bound crossing the optimum: {crossing(run, truth):.1e}')
    print(f'bound at the whole model shadow price: {bound_at(sources, shadow):.4f}')
    print(f'worst cut below the optimum there: {worst_cut(run, truth, shadow):.1e}')
    print(f'gas output fixed in the whole model: {fixed(sources, run.plan, ["gas"]):.4f}')
    print(f'whole plan fixed in the whole model: {fixed(sources, run.plan, TECHS):.4f}')


if __name__ == '__main__':
    main()
