"""Column generation on specsolve, checked against the master over every pattern.

    pixi run python examples/column_generation/run.py

A cutting-stock problem (Gilmore and Gomory): cut stock rolls of one width
into the pieces customers ordered, using as few rolls as possible. Two files:

- ``master.yaml``   how many rolls to cut to each known pattern, with every demand covered
- ``pricing.yaml``  the most valuable pattern at the master's duals, an integer knapsack

A pattern is a label of ``pattern`` and its counts are rows of ``pieces``, so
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

import argparse
import bisect
import math
import os
import random
import statistics
import subprocess
import sys
import time
from collections.abc import Mapping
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


def instance(seed: int, size: int = 5) -> Instance:
    """*size* items, each ordered 20 to 400 times, cut from rolls ``20 * size`` wide.

    Each item is between 12% and half a roll wide, so a roll holds at most
    eight pieces and the number of patterns grows with *size* alone.
    """
    rng = random.Random(seed)
    roll_width = 20 * size
    widths = sorted(rng.sample(range(roll_width * 12 // 100, roll_width // 2), size), reverse=True)
    return Instance(roll_width, {str(w): w for w in widths}, {str(w): rng.randint(20, 400) for w in widths})


Pattern = dict[str, int]
Options = Mapping[str, object] | None


def label(pattern: Pattern) -> str:
    """A pattern's name, its pieces widest first: ``36+31+31``."""
    return '+'.join(item for item, n in sorted(pattern.items(), key=lambda kv: -int(kv[0])) for _ in range(n))


def columns(patterns: list[Pattern]) -> dict[str, object]:
    """The master's sources for *patterns*: the labels of ``pattern`` and the rows of ``pieces``."""
    rows = [(label(pattern), item, float(n)) for pattern in patterns for item, n in pattern.items()]
    return {
        'pattern': [label(pattern) for pattern in patterns],
        'pieces': pl.DataFrame(
            rows, schema={'pattern': pl.String, 'item': pl.String, 'value': pl.Float64}, orient='row'
        ),
    }


def every_pattern(case: Instance) -> list[Pattern]:
    """Every pattern that fits on a roll, the empty one left out, each holding only the items it cuts.

    A pattern grows by narrower items only, so each is reached once, and an
    item wider than the room left is skipped by bisection rather than tried.
    """
    items = list(case.width.items())
    narrowest_first = [w for _, w in reversed(items)]
    found: list[Pattern] = []

    def grow(start: int, room: int, pattern: Pattern) -> None:
        fits = len(items) - bisect.bisect_right(narrowest_first, room)
        for i in range(max(start, fits), len(items)):
            item, w = items[i]
            for n in range(1, room // w + 1):
                grown = {**pattern, item: n}
                found.append(grown)
                grow(i + 1, room - n * w, grown)

    grow(0, case.roll_width, {})
    return found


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
def full_master(case: Instance, solver_name: str = 'highs', options: Options = None) -> sps.types.Result:
    """The oracle: ``master.yaml``'s LP over every pattern that fits on a roll."""
    sources = master_sources(case) | columns(every_pattern(case))
    return sps.solve(MASTER, sources, solver_name=solver_name, solver_options=options)


# --8<-- [end:whole]


# --8<-- [start:price]
def price(
    pricing: sps.types.Model, duals: pl.DataFrame, solver_name: str = 'highs', options: Options = None
) -> tuple[Pattern, float]:
    """The most valuable pattern at *duals*, and its reduced cost: one roll, less what its pieces are worth."""
    priced = pricing.update({'price': duals}).solve(solver_name=solver_name, solver_options=options)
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


def generate(case: Instance, solver_name: str = 'highs', options: Options = None, limit: int = 10_000) -> Generation:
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
            restricted = master.solve(solver_name=solver_name, solver_options=options)
            pattern, reduced_cost = price(pricing, restricted.dual('cover'), solver_name, options)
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
        columns(every_pattern(case))['pieces']
        .join(duals, on='item', suffix='_dual')
        .group_by('pattern')
        .agg((1 - (pl.col('value') * pl.col('value_dual')).sum()).alias('value'))
    )


# --8<-- [end:checks]


# --8<-- [start:integer]
def in_whole_rolls(
    case: Instance, patterns: list[Pattern], solver_name: str = 'highs', options: Options = None
) -> sps.types.Result:
    """The last restricted master with integer rolls: a plan, not a proven optimum."""
    integral = MASTER.to_dict()
    integral['variables']['rolls']['domain'] = 'integer'
    sources = master_sources(case) | columns(patterns)
    return sps.solve(integral, sources, solver_name=solver_name, solver_options=options)


# --8<-- [end:integer]


LADDER = (5, 10, 20, 40, 80, 160)
BUILDABLE = 5_000_000
TIMES = '\N{MULTIPLICATION SIGN}'
SINGLE_THREAD = {'highs': {'threads': 1}, 'gurobi': {'Threads': 1}}
COLUMNS = (
    'size',
    'run',
    f'rows {TIMES} cols',
    'models',
    'solves',
    'build',
    'solve',
    'other specsolve',
    'outside specsolve',
    'total',
)


def clocked(size: int, run: str, wall: float, metrics: list[sps.types.Metrics]) -> dict[str, object]:
    """One run's row: specsolve's own clocks summed over every model it built, and the wall time around them.

    The largest piece gives the rows and columns; ``outside specsolve`` is the wall
    time no clock of specsolve holds — enumerating patterns, the loop's
    Python and its joins.
    """
    largest = max(metrics, key=lambda m: m.rows * m.columns)
    build = sum(
        m.load_seconds + m.tidy_seconds + m.attach_seconds + m.build_seconds + m.handoff_seconds for m in metrics
    )
    solve = sum(m.solve_seconds for m in metrics)
    other = sum(m.readback_seconds + m.write_seconds + m.archive_seconds for m in metrics)
    return {
        'size': size,
        'run': run,
        f'rows {TIMES} cols': f'{largest.rows} {TIMES} {largest.columns}',
        'models': len(metrics),
        'solves': sum(m.solves for m in metrics),
        'build': build,
        'solve': solve,
        'other specsolve': other,
        'outside specsolve': wall - build - solve - other,
        'total': wall,
    }


def pattern_count(case: Instance) -> int:
    """How many patterns fit on a roll, the empty one left out, counted without listing them."""
    ways = [1] + [0] * case.roll_width
    for w in case.width.values():
        for room in range(w, case.roll_width + 1):
            ways[room] += ways[room - w]
    return sum(ways) - 1


def whole_run(size: int, solver_name: str) -> dict[str, object]:
    """The master over every pattern, from enumerating them to its LP optimum."""
    start = time.perf_counter()
    with full_master(instance(0, size), solver_name, SINGLE_THREAD[solver_name]) as whole:
        metrics = [whole.metrics]
    return clocked(size, 'whole model', time.perf_counter() - start, metrics)


def loop_run(size: int, solver_name: str) -> dict[str, object]:
    """Column generation to the LP optimum, then the integer plan over the patterns it found."""
    start = time.perf_counter()
    case = instance(0, size)
    run = generate(case, solver_name, SINGLE_THREAD[solver_name])
    with in_whole_rolls(case, run.patterns, solver_name, SINGLE_THREAD[solver_name]) as plan:
        metrics = [run.master, run.pricing, plan.metrics]
    return clocked(size, 'column generation', time.perf_counter() - start, metrics)


def ladder(sizes: tuple[int, ...], repeats: int, solver_name: str, buildable: int = BUILDABLE) -> str:
    """Each run at each size, once to warm up and then *repeats* times, as ``timings.md``: the median of every cell.

    The whole model is not built where it has more than *buildable*
    patterns; its row says how many it would have.
    The minimum and maximum of each time are printed, not written: they are
    for the pull request that measured them.
    """
    load = os.getloadavg()[0]
    rows = []
    for size in sizes:
        patterns = pattern_count(instance(0, size))
        if patterns > buildable:
            unbuilt = {'size': size, 'run': 'whole model', COLUMNS[2]: f'not built: {patterns:,} patterns'}
            rows.append(dict.fromkeys(COLUMNS, '—') | unbuilt)
        for run in (whole_run, loop_run) if patterns <= buildable else (loop_run,):
            run(size, solver_name)
            samples = [run(size, solver_name) for _ in range(repeats)]
            row = dict(samples[0])
            for column in COLUMNS[5:]:
                spread = [sample[column] for sample in samples]
                row[column] = statistics.median(spread)
                print(f'{size:4} {row["run"]:18} {column:18} min {min(spread):.3f}  max {max(spread):.3f}', flush=True)
            rows.append(row)
    commit = subprocess.run(['git', 'rev-parse', '--short', 'HEAD'], capture_output=True, text=True, cwd=HERE).stdout
    lines = [
        '| ' + ' | '.join(COLUMNS) + ' |',
        '|' + '---|' * len(COLUMNS),
        *(
            '| ' + ' | '.join(f'{row[c]:.3f}' if isinstance(row[c], float) else str(row[c]) for c in COLUMNS) + ' |'
            for row in rows
        ),
    ]
    return '\n'.join(
        [
            *lines,
            '',
            f'Seconds, the median of {repeats} run(s) after one warm-up, seed 0, {solver_name} single-threaded, '
            f'at commit {commit.strip()}, load average {load:.2f} at the start.',
            '',
        ]
    )


def main(argv: tuple[str, ...] | list[str] = ()) -> None:
    """The loop on seed 0, against the master over every pattern solved in one LP; ``--timings`` runs the ladder.

    Without ``--steps`` it prints only what holds whichever HiGHS solves it:
    two versions may pick another of several equal duals, and then the steps differ.
    """
    parser = argparse.ArgumentParser()
    parser.add_argument('--steps', action='store_true', help='print every step, and the plan in whole rolls')
    parser.add_argument('--timings', action='store_true', help='time the ladder and write timings.md')
    parser.add_argument('--sizes', type=int, nargs='+', default=LADDER)
    parser.add_argument('--repeats', type=int, default=5)
    parser.add_argument('--solver', default='highs', choices=sorted(SINGLE_THREAD))
    options = parser.parse_args(argv)
    if options.timings:
        (HERE / 'timings.md').write_text(ladder(tuple(options.sizes), options.repeats, options.solver))
        return

    case = instance(0)
    print('  '.join(f'{item} wide x {case.demand[item]}' for item in case.width), f'from rolls {case.roll_width} wide')
    with full_master(case) as whole:
        truth = whole.objective
    print(f'every pattern that fits: {len(every_pattern(case))}, their master LP: {truth:.4f}\n')

    run = generate(case)
    final = run.steps[-1].restricted
    print(f'column generation: {final:.4f}')
    print(f'full master:       {truth:.4f}')
    print(f'difference:        {abs(final - truth):.4f}')
    if not options.steps:
        return

    print()
    for step, (restricted, bound, pattern, reduced_cost) in enumerate(run.steps):
        found = f'adds {label(pattern):<14}' if reduced_cost < -1e-9 else 'no pattern pays'
        print(
            f'  step {step:2}  restricted LP {restricted:9.4f}  bound {bound:9.4f}  {found}  reduced cost {reduced_cost:+.4f}'
        )

    print(f'\n{len(run.steps)} steps, {len(run.patterns)} patterns')
    with in_whole_rolls(case, run.patterns) as plan:
        rolls = plan.objective
    print(f'in whole rolls over these patterns: {rolls:.0f}, against at least {math.ceil(final - 1e-6)} by the LP')
    for name, seen in (('the master', run.master), ('pricing', run.pricing)):
        print(f'{name} took {seen.solver_instances} solver instance(s) in {seen.solves} solves')


if __name__ == '__main__':
    main(sys.argv[1:])
