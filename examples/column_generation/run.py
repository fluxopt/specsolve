"""Column generation on specsolve, checked against the master over every pattern.

    pixi run python examples/column_generation/run.py

A cutting-stock problem (Gilmore and Gomory): cut stock rolls of one width
into the pieces customers ordered, using as few rolls as possible. Two files:

- ``master.yaml``   how many rolls to cut to each known pattern, with every demand covered
- ``pricing.yaml``  the most valuable pattern at the master's duals, an integer knapsack

A pattern is a label of ``pattern`` and its counts are rows of ``count``, so
a new column is data: ``update`` gives the master the longer label list and
the longer table. New labels renumber the columns, so every master solve is a
rebuild and a new solver; the pricing problem changes its objective alone and
keeps its solver.

The oracle is ``master.yaml`` itself over every pattern that fits on a roll,
which a small instance can list. ``instance(seed)`` draws the instance; this
script and ``docs/howto/decompose-column-generation.md`` use seed 0. The
sections between ``--8<--`` markers are the code that page shows and runs.
specsolve ships no decomposition driver (https://github.com/fluxopt/specsolve/issues/596).
"""

from __future__ import annotations

import itertools
import math
import random
from pathlib import Path
from typing import NamedTuple

import polars as pl
from mathspec import to_spec

import specsolve as sps

HERE = Path(__file__).parent
MASTER = to_spec(HERE / 'master.yaml')
PRICING = to_spec(HERE / 'pricing.yaml')


# --8<-- [start:instance]
class Instance(NamedTuple):
    """A cutting-stock instance: one roll width, and a width and a demand per item."""

    roll_width: int
    width: dict[str, int]
    """Each item's width; an item is named by its width, and they come widest first."""
    demand: dict[str, int]


def instance(seed: int) -> Instance:
    """Five items between 12 and 49 wide, each ordered 20 to 400 times, to be cut from rolls 100 wide."""
    rng = random.Random(seed)
    widths = sorted(rng.sample(range(12, 50), 5), reverse=True)
    return Instance(100, {str(w): w for w in widths}, {str(w): rng.randint(20, 400) for w in widths})


Pattern = dict[str, int]


def label(pattern: Pattern) -> str:
    """A pattern's name, its pieces widest first: ``36+31+31``."""
    return '+'.join(item for item, n in sorted(pattern.items(), key=lambda kv: -int(kv[0])) for _ in range(n))


def columns(patterns: list[Pattern]) -> dict[str, object]:
    """The master's sources for *patterns*: the labels of ``pattern`` and the rows of ``count``."""
    rows = [(label(pattern), item, float(n)) for pattern in patterns for item, n in pattern.items()]
    return {
        'pattern': [label(pattern) for pattern in patterns],
        'count': pl.DataFrame(
            rows, schema={'pattern': pl.String, 'item': pl.String, 'value': pl.Float64}, orient='row'
        ),
    }


def every_pattern(case: Instance) -> list[Pattern]:
    """Every pattern that fits on a roll, the empty one left out, each holding only the items it cuts."""
    most = [range(case.roll_width // w + 1) for w in case.width.values()]
    return [
        {item: n for item, n in zip(case.width, counts, strict=True) if n}
        for counts in itertools.product(*most)
        if any(counts) and sum(n * w for n, w in zip(counts, case.width.values(), strict=True)) <= case.roll_width
    ]


def starting_patterns(case: Instance) -> list[Pattern]:
    """One pattern per item, as many of it as fit: a master that covers every demand before anything is priced."""
    return [{item: case.roll_width // w} for item, w in case.width.items()]


def master_sources(case: Instance) -> dict[str, object]:
    """What ``master.yaml`` takes beside its columns."""
    demand = pl.DataFrame({'item': list(case.demand), 'value': list(case.demand.values())})
    return {'item': list(case.width), 'demand': demand.cast({'value': pl.Float64})}


def pricing_sources(case: Instance, price: pl.DataFrame) -> dict[str, object]:
    """What ``pricing.yaml`` takes, each item worth *price*."""
    widths = pl.DataFrame({'item': list(case.width), 'value': list(case.width.values())})
    return {
        'item': list(case.width),
        'width': widths.cast({'value': pl.Float64}),
        'roll_width': float(case.roll_width),
        'price': price,
    }


# --8<-- [end:instance]


# --8<-- [start:whole]
def full_master(case: Instance, solver_name: str = 'highs') -> float:
    """The oracle: ``master.yaml``'s LP over every pattern that fits on a roll."""
    with sps.solve(MASTER, master_sources(case) | columns(every_pattern(case)), solver_name=solver_name) as whole:
        return whole.objective


# --8<-- [end:whole]


# --8<-- [start:price]
def price(pricing: sps.types.Model, duals: pl.DataFrame, solver_name: str = 'highs') -> tuple[Pattern, float]:
    """The most valuable pattern at *duals*, and its reduced cost: one roll, less what its pieces are worth."""
    priced = pricing.update({'price': duals}).solve(solver_name=solver_name)
    pattern = {item: round(n) for item, n in priced.primal('pieces').iter_rows() if round(n)}
    return pattern, 1.0 - priced.objective


# --8<-- [end:price]


# --8<-- [start:loop]
class Step(NamedTuple):
    """One iteration: the restricted master's LP and what pricing made of its duals."""

    restricted: float
    """The restricted master's LP objective, an upper bound on the full master's."""
    bound: float
    """Farley's lower bound on the full master's LP: ``restricted`` over the best pattern's value."""
    pattern: Pattern
    """The pattern pricing found, added to the master only where its reduced cost is negative."""
    reduced_cost: float


class Generation(NamedTuple):
    """What the loop leaves: its steps, its columns and the last restricted master's answer."""

    steps: list[Step]
    patterns: list[Pattern]
    rolls: pl.DataFrame
    """``(pattern, value)``: the last restricted master's LP solution."""
    duals: pl.DataFrame
    """``(item, value)``: the last restricted master's duals of ``cover``."""
    master: sps.types.Metrics
    pricing: sps.types.Metrics


def generate(case: Instance, solver_name: str = 'highs', limit: int = 100) -> Generation:
    """Solve the restricted master, price its duals, add the pattern, until no pattern has a negative reduced cost.

    A roll is worth at most ``1 - reduced_cost`` at the duals, so the restricted
    objective over that bounds the full master from below (Farley).
    """
    patterns = starting_patterns(case)
    zero = pl.DataFrame({'item': list(case.width), 'value': 0.0})
    steps = []
    with (
        sps.build(MASTER, master_sources(case) | columns(patterns)) as master,
        sps.build(PRICING, pricing_sources(case, zero)) as pricing,
    ):
        for _ in range(limit):
            restricted = master.solve(solver_name=solver_name)
            pattern, reduced_cost = price(pricing, restricted.dual('cover'), solver_name)
            bound = restricted.objective / (1.0 - reduced_cost)
            steps.append(Step(restricted.objective, bound, pattern, reduced_cost))
            if reduced_cost >= -1e-9:
                break
            patterns.append(pattern)
            master.update(columns(patterns))
        rolls, duals = restricted.primal('rolls'), restricted.dual('cover')
        return Generation(steps, patterns, rolls, duals, master.metrics(), pricing.metrics())


# --8<-- [end:loop]


# --8<-- [start:checks]
def pinned(case: Instance, rolls: pl.DataFrame, solver_name: str = 'highs') -> sps.types.Result:
    """The full master with every pattern's rolls fixed: at *rolls* where given, at zero elsewhere.

    It is feasible exactly when *rolls* meets every row of the full master,
    and its objective is then what *rolls* costs.
    """
    fixable = MASTER.to_dict()
    fixable['parameters']['rolls_fixed'] = {'dims': ['pattern'], 'missing': 0}
    fixable['variables']['rolls']['bounds'] = {'lower': 'rolls_fixed', 'upper': 'rolls_fixed'}
    sources = master_sources(case) | columns(every_pattern(case)) | {'rolls_fixed': rolls}
    return sps.solve(fixable, sources, solver_name=solver_name)


def reduced_costs(case: Instance, duals: pl.DataFrame) -> pl.DataFrame:
    """``(pattern, value)``: every pattern's reduced cost at *duals*, one roll less what its pieces are worth."""
    return (
        columns(every_pattern(case))['count']
        .join(duals, on='item', suffix='_dual')
        .group_by('pattern')
        .agg((1 - (pl.col('value') * pl.col('value_dual')).sum()).alias('value'))
    )


# --8<-- [end:checks]


# --8<-- [start:integer]
def in_whole_rolls(case: Instance, patterns: list[Pattern], solver_name: str = 'highs') -> float:
    """The last restricted master with integer rolls: a plan, not a proven optimum."""
    integral = MASTER.to_dict()
    integral['variables']['rolls']['domain'] = 'integer'
    with sps.solve(integral, master_sources(case) | columns(patterns), solver_name=solver_name) as plan:
        return plan.objective


# --8<-- [end:integer]


def main() -> None:
    """The loop on seed 0, against the master over every pattern solved in one LP."""
    case = instance(0)
    print('  '.join(f'{item} wide x {case.demand[item]}' for item in case.width), f'from rolls {case.roll_width} wide')
    truth = full_master(case)
    print(f'every pattern that fits: {len(every_pattern(case))}, their master LP: {truth:.4f}\n')

    run = generate(case)
    for step, (restricted, bound, pattern, reduced_cost) in enumerate(run.steps):
        found = f'adds {label(pattern):<14}' if reduced_cost < -1e-9 else 'no pattern pays'
        print(
            f'  step {step:2}  restricted LP {restricted:9.4f}  bound {bound:9.4f}  {found}  reduced cost {reduced_cost:+.4f}'
        )

    final = run.steps[-1].restricted
    print(f'\ncolumn generation: {final:.4f} in {len(run.steps)} steps, {len(run.patterns)} patterns')
    print(f'full master:       {truth:.4f}')
    print(f'difference:        {abs(final - truth) / truth:.1e} relative')

    plan = in_whole_rolls(case, run.patterns)
    print(f'\nin whole rolls over these patterns: {plan:.0f}, against at least {math.ceil(final - 1e-6)} by the LP')
    for name, seen in (('the master', run.master), ('pricing', run.pricing)):
        print(f'{name} took {seen.solver_instances} solver instance(s) in {seen.solves} solves')


if __name__ == '__main__':
    main()
