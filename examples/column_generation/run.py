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
which a toy instance can list. specsolve ships no decomposition driver
(https://github.com/fluxopt/specsolve/issues/596).
"""

from __future__ import annotations

import itertools
import math
from pathlib import Path
from typing import NamedTuple

import polars as pl
from mathspec import to_spec

import specsolve as sps

HERE = Path(__file__).parent
MASTER = to_spec(HERE / 'master.yaml')
PRICING = to_spec(HERE / 'pricing.yaml')

ROLL_WIDTH = 100
WIDTHS = {'45': 45, '36': 36, '31': 31, '14': 14}
DEMAND = {'45': 97, '36': 610, '31': 395, '14': 211}
ITEMS = list(WIDTHS)

TOLERANCE = 1e-9

Pattern = dict[str, int]


class Step(NamedTuple):
    """One iteration: the restricted master's LP and what pricing made of its duals."""

    restricted: float
    """The restricted master's LP objective, an upper bound on the full master's."""
    bound: float
    """Farley's lower bound on the full master's LP: ``restricted`` over the best pattern's value."""
    pattern: Pattern | None
    """The pattern pricing found, or ``None`` where none has a negative reduced cost."""
    reduced_cost: float
    """That pattern's reduced cost, one roll less what its pieces are worth at the duals."""


class Generation(NamedTuple):
    """What the loop leaves: its steps, its columns and the final restricted master's answer."""

    steps: list[Step]
    patterns: list[Pattern]
    rolls: pl.DataFrame
    """``(pattern, value)``: the final restricted master's LP solution."""
    duals: pl.DataFrame
    """``(item, value)``: the final restricted master's duals of ``cover``."""
    master: sps.types.Metrics
    pricing: sps.types.Metrics


def label(pattern: Pattern) -> str:
    """A pattern's name, its pieces widest first: ``36+31+31``."""
    return '+'.join(item for item in ITEMS for _ in range(pattern.get(item, 0)))


def columns(patterns: list[Pattern]) -> dict[str, object]:
    """The master's sources for *patterns*: the labels of ``pattern`` and the rows of ``count``."""
    rows = [(label(pattern), item, float(n)) for pattern in patterns for item, n in pattern.items() if n]
    return {
        'pattern': [label(pattern) for pattern in patterns],
        'count': pl.DataFrame(
            rows, schema={'pattern': pl.String, 'item': pl.String, 'value': pl.Float64}, orient='row'
        ),
    }


def every_pattern() -> list[Pattern]:
    """Every pattern that fits on a roll, the empty one left out, each holding only the items it cuts."""
    most = [range(ROLL_WIDTH // WIDTHS[item] + 1) for item in ITEMS]
    return [
        {item: n for item, n in zip(ITEMS, counts, strict=True) if n}
        for counts in itertools.product(*most)
        if any(counts) and sum(n * WIDTHS[item] for item, n in zip(ITEMS, counts, strict=True)) <= ROLL_WIDTH
    ]


def starting_patterns() -> list[Pattern]:
    """One pattern per item, as many of it as fit: a feasible master with nothing priced yet."""
    return [{item: ROLL_WIDTH // WIDTHS[item]} for item in ITEMS]


MASTER_SOURCES = {'item': ITEMS, 'demand': pl.DataFrame({'item': ITEMS, 'value': [float(DEMAND[i]) for i in ITEMS]})}
PRICING_SOURCES = {
    'item': ITEMS,
    'width': pl.DataFrame({'item': ITEMS, 'value': [float(WIDTHS[i]) for i in ITEMS]}),
    'roll_width': float(ROLL_WIDTH),
}


def generate(limit: int = 50) -> Generation:
    """Column generation: solve the restricted master, price its duals, add the pattern, until none pays.

    A pattern pays when its reduced cost, one roll less what its pieces are
    worth at the duals, is negative: then the knapsack's optimum is above 1.
    The knapsack's optimum *v* also bounds the full master from below by
    ``restricted / v`` (Farley), since every roll yields at most *v* in dual
    value.
    """
    patterns = starting_patterns()
    steps: list[Step] = []
    zero = pl.DataFrame({'item': ITEMS, 'value': [0.0] * len(ITEMS)})

    with (
        sps.build(MASTER, MASTER_SOURCES | columns(patterns)) as master,
        sps.build(PRICING, PRICING_SOURCES | {'price': zero}) as pricing,
    ):
        for _ in range(limit):
            restricted = master.solve()
            duals = restricted.dual('cover')
            rolls = restricted.primal('rolls')

            priced = pricing.update({'price': duals}).solve()
            best = priced.primal('pieces')
            pattern = {item: round(n) for item, n in best.iter_rows() if round(n)}
            reduced_cost = 1.0 - priced.objective
            pays = reduced_cost < -TOLERANCE
            steps.append(
                Step(
                    restricted.objective,
                    restricted.objective / priced.objective,
                    pattern if pays else None,
                    reduced_cost,
                )
            )
            if not pays:
                break
            patterns.append(pattern)
            master.update(columns(patterns))

        return Generation(steps, patterns, rolls, duals, master.metrics(), pricing.metrics())


def full_master() -> float:
    """The oracle: ``master.yaml``'s LP over every pattern that fits on a roll."""
    with sps.solve(MASTER, MASTER_SOURCES | columns(every_pattern())) as whole:
        return whole.objective


def pinned(rolls: pl.DataFrame) -> sps.types.Result:
    """The full master with every pattern's rolls fixed: at *rolls* where given, at zero elsewhere.

    It is solved as an LP over every pattern, so it is feasible exactly when
    *rolls* covers the demand and its objective is what *rolls* costs.
    """
    fixable = MASTER.to_dict()
    fixable['parameters']['rolls_fixed'] = {'dims': ['pattern'], 'missing': 0}
    fixable['variables']['rolls']['bounds'] = {'lower': 'rolls_fixed', 'upper': 'rolls_fixed'}
    return sps.solve(fixable, MASTER_SOURCES | columns(every_pattern()) | {'rolls_fixed': rolls})


def in_whole_rolls(patterns: list[Pattern]) -> float:
    """The final restricted master with integer rolls: a plan, not a proven optimum."""
    integral = MASTER.to_dict()
    integral['variables']['rolls']['domain'] = 'integer'
    with sps.solve(integral, MASTER_SOURCES | columns(patterns)) as plan:
        return plan.objective


def main() -> None:
    """The loop, against the master over every pattern solved in one LP."""
    everything = every_pattern()
    truth = full_master()
    print(f'every pattern that fits: {len(everything)}, their master LP: {truth:.4f}\n')

    run = generate()
    for step, (restricted, bound, pattern, reduced_cost) in enumerate(run.steps):
        found = f'adds {label(pattern):<12} reduced cost {reduced_cost:+.4f}' if pattern else 'no pattern pays'
        print(f'  step {step}  restricted LP {restricted:9.4f}  bound {bound:9.4f}  {found}')

    final = run.steps[-1].restricted
    print(
        f'\ncolumn generation: {final:.4f} in {len(run.steps)} steps, {len(run.patterns)} of {len(everything)} patterns'
    )
    print(f'full master:       {truth:.4f}')
    print(f'difference:        {abs(final - truth) / truth:.1e} relative')

    used = run.rolls.filter(pl.col('value') > TOLERANCE)
    for name, value in used.iter_rows():
        print(f'  {value:8.4f} rolls cut to {name}')

    plan = in_whole_rolls(run.patterns)
    print(f'\nin whole rolls over these patterns: {plan:.0f}, against at least {math.ceil(final - 1e-6)} by the LP')
    for name, seen in (('the master', run.master), ('pricing', run.pricing)):
        print(f'{name} took {seen.solver_instances} solver instance(s) in {seen.solves} solves')


if __name__ == '__main__':
    main()
