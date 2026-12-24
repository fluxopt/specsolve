"""Lagrangian decomposition on specsolve, checked against the model it decomposes.

    pixi run python examples/lagrangian/run.py
    pixi run python -m examples.lagrangian.run --timings

Narrated in docs/howto/decompose-lagrangian.md, which takes its code from the
sections marked here. specsolve ships no decomposition driver
(https://github.com/fluxopt/specsolve/issues/596).

Three files:

- ``monolith.yaml``     regions committing their plant, drawing on one gas supply — the oracle
- ``region.yaml``       one region alone, the shared gas row moved into its objective at a price
- ``multipliers.yaml``  the price the regions' answers so far point to, each answer a cut

Each region is one ``EachLabel('region')`` slice, an integer program built
once; a step puts a new price on it with ``update``. The regions' optima at a
price, less the price of the whole supply, bound the integer optimum from
below. Each answer is also a cut on that bound, and the highest point under the
cuts, which ``multipliers.yaml`` finds, is the next price. The commitment the
regions chose at a price, fixed in the whole model, leaves a dispatch whose
cost, where it is feasible, bounds the optimum from above.
"""

from __future__ import annotations

import argparse
import contextlib
import math
import os
import random
import statistics
import subprocess
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any, NamedTuple

import polars as pl
from mathspec import to_spec

import specsolve as sps

if TYPE_CHECKING:
    from collections.abc import Mapping

HERE = Path(__file__).parent
MONOLITH = HERE / 'monolith.yaml'
REGION = to_spec(HERE / 'region.yaml')
MULTIPLIERS = to_spec(HERE / 'multipliers.yaml')
AXIS = sps.EachLabel('region')
RELAXED = 'shared_gas'
TECHS = ['coal', 'gas', 'oil']
SNAPSHOTS = list(range(6))


# --8<-- [start:exact]
def exact(solver_name: str = 'highs', **options: object) -> dict[str, object]:
    """*options* plus a relative MIP gap of zero, in *solver_name*'s own spelling.

    A region solved to a gap would report a cost above its optimum, and the
    Lagrangian bound built from it would no longer be a bound.
    """
    return {{'highs': 'mip_rel_gap', 'gurobi': 'MIPGap'}[solver_name]: 0.0, **options}
    # --8<-- [end:exact]


def _by_region(
    regions: list[str], column: str, labels: list[object], draw: random.Random, low: list[float], high: list[float]
) -> pl.DataFrame:
    """A table over ``region`` and *column*, each value drawn between the *low* and *high* of its label."""
    rows = [
        (region, label, draw.uniform(lo, hi))
        for region in regions
        for label, lo, hi in zip(labels, low, high, strict=True)
    ]
    return pl.DataFrame(rows, schema=['region', column, 'value'], orient='row')


# --8<-- [start:instance]
def instance(seed: int, size: int = 3) -> dict[str, pl.DataFrame]:
    """*size* regions' plant and load, drawn from *seed*, under a gas supply short of what they would burn unpriced.

    Oil can cover any load on its own, so every region can commit some plan.
    """
    draw = random.Random(seed)
    names = [f'r{index:03}' for index in range(size)]
    periods = len(SNAPSHOTS)
    cap = _by_region(names, 'tech', TECHS, draw, [20.0, 40.0, 120.0], [70.0, 80.0, 120.0])
    sources = {
        'region': pl.DataFrame({'region': names}),
        'tech': pl.DataFrame({'tech': TECHS}),
        'snapshot': pl.DataFrame({'snapshot': SNAPSHOTS}),
        'cost': _by_region(names, 'tech', TECHS, draw, [40.0, 25.0, 120.0], [100.0, 35.0, 180.0]),
        'no_load': _by_region(names, 'tech', TECHS, draw, [400.0, 150.0, 50.0], [900.0, 400.0, 150.0]),
        'cap': cap,
        'p_min': cap.with_columns(pl.col('value') * pl.when(pl.col('tech') == 'gas').then(0.5).otherwise(0.4)),
        'load': _by_region(names, 'snapshot', SNAPSHOTS, draw, [40.0] * periods, [100.0] * periods),
        'gas_rate': pl.DataFrame({'tech': TECHS, 'value': [0.0, 2.0, 0.0]}),
    }
    unpriced_burn = (
        sources['load']
        .join(cap.filter(pl.col('tech') == 'gas'), on='region')
        .group_by('snapshot')
        .agg((2.0 * pl.min_horizontal('value', 'value_right')).sum().alias('burn'))
    )
    short = draw.uniform(0.4, 0.8)
    sources['supply'] = unpriced_burn.select('snapshot', (pl.col('burn') * short).alias('value')).sort('snapshot')
    return sources
    # --8<-- [end:instance]


# --8<-- [start:whole]
def solve_whole(
    sources: dict[str, pl.DataFrame], solver_name: str = 'highs', solver_options: Mapping[str, object] | None = None
) -> float:
    """The whole model's integer optimum, solved to a gap of zero."""
    options = exact(solver_name, **(solver_options or {}))
    with sps.solve(MONOLITH, sources, solver_name=solver_name, solver_options=options) as whole:
        return whole.objective
    # --8<-- [end:whole]


class Step(NamedTuple):
    """One iteration: the price, the bounds so far, and the cut the regions' answer adds."""

    price: pl.DataFrame
    lower: float
    ceiling: float
    upper: float
    cost: float
    overdraw: pl.DataFrame


class Run(NamedTuple):
    """Every step the loop took, the best plan it recovered, and what each model took."""

    steps: list[Step]
    plan: dict[str, pl.DataFrame]
    metrics: dict[str, sps.types.Metrics]


def _dot(left: pl.DataFrame, right: pl.DataFrame) -> float:
    return (
        left.join(right, on='snapshot', maintain_order='left')
        .select((pl.col('value') * pl.col('value_right')).sum())
        .item()
    )


def pinnable(names: list[str]) -> dict[str, Any]:
    """The whole model with both bounds of each variable in *names* read from ``<name>_lo`` and ``<name>_hi``.

    That is how docs/howto/fix-relax-remove.md fixes a variable: write the same
    number into both. A ``binary`` variable keeps its own bounds of 0 and 1
    whatever ``bounds:`` says, so each variable named becomes continuous, held
    by the two parameters alone.
    """
    spec = to_spec(MONOLITH).to_dict()
    for name in names:
        for side in ('lo', 'hi'):
            spec['parameters'][f'{name}_{side}'] = {'dims': ['region', 'tech', 'snapshot']}
        spec['variables'][name] |= {'domain': 'continuous', 'bounds': {'lower': f'{name}_lo', 'upper': f'{name}_hi'}}
    return spec


def _pinned(name: str, values: pl.DataFrame) -> dict[str, pl.DataFrame]:
    return {f'{name}_lo': values, f'{name}_hi': values}


# --8<-- [start:regions]
def regions(stack: contextlib.ExitStack, sources: dict[str, pl.DataFrame]) -> dict[str, sps.types.Model]:
    """Each region's model, one ``EachLabel`` slice of *sources*, closed when *stack* is."""
    unpriced = pl.DataFrame({'snapshot': SNAPSHOTS, 'value': [0.0] * len(SNAPSHOTS)})
    known = {**REGION.parameters, **REGION.dimensions}
    sliced = {name: table for name, table in (sources | {'price': unpriced}).items() if name in known}
    names = sources['region']['region']
    return {region: stack.enter_context(sps.build_slice(REGION, sliced, AXIS, region)) for region in names}
    # --8<-- [end:regions]


# --8<-- [start:priced]
def priced(
    blocks: dict[str, sps.types.Model],
    sources: dict[str, pl.DataFrame],
    price: pl.DataFrame,
    solver_name: str,
    solver_options: Mapping[str, object],
) -> tuple[float, pl.DataFrame, pl.DataFrame]:
    """What the regions' plant costs at *price* with gas unpriced, how far they overdraw the supply, and what they commit.

    The cost plus the price of the overdraw is the Lagrangian bound at *price*.
    """
    cost, output, commitment = 0.0, [], []
    for region, block in blocks.items():
        answer = block.update({'price': price}).solve(solver_name=solver_name, solver_options=solver_options)
        p = answer.primal('p').join(sources['gas_rate'], on='tech', suffix='_rate', maintain_order='left')
        burn = p.group_by('snapshot', maintain_order=True).agg((pl.col('value') * pl.col('value_rate')).sum())
        cost += answer.objective - _dot(price, burn)
        output.append(burn)
        commitment.append(answer.primal('on').select(pl.lit(region).alias('region'), 'tech', 'snapshot', 'value'))
    overdraw = (
        pl.concat(output)
        .group_by('snapshot', maintain_order=True)
        .agg(pl.col('value').sum())
        .join(sources['supply'], on='snapshot', maintain_order='left')
        .select('snapshot', (pl.col('value') - pl.col('value_right')).alias('value'))
        .sort('snapshot')
    )
    return cost, overdraw, pl.concat(commitment)
    # --8<-- [end:priced]


# --8<-- [start:multipliers]
def multipliers(stack: contextlib.ExitStack, sources: dict[str, pl.DataFrame]) -> sps.types.Model:
    """The master over no cuts yet, closed when *stack* is.

    No unit of gas is worth more than the dearest plant's cost at its minimum
    output, per unit of gas burned, which caps the price and keeps the first
    master bounded.
    """
    rate = sources['gas_rate'].filter(pl.col('value') > 0)['value'].min()
    dearest = (
        sources['cost']
        .join(sources['no_load'], on=['region', 'tech'])
        .join(sources['p_min'], on=['region', 'tech'], suffix='_min')
        .select(pl.col('value') + pl.col('value_right') / pl.col('value_min'))
        .max()
        .item()
    )
    given = {
        'snapshot': sources['snapshot'],
        'price_cap': dearest / rate,
        'cut': [],
        'cut_cost': pl.DataFrame(schema={'cut': pl.Int64, 'value': pl.Float64}),
        'cut_overdraw': pl.DataFrame(schema={'cut': pl.Int64, 'snapshot': pl.Int64, 'value': pl.Float64}),
    }
    return stack.enter_context(sps.build(MULTIPLIERS, given))


def repriced(
    master: sps.types.Model, steps: list[Step], solver_name: str, solver_options: Mapping[str, object]
) -> tuple[float, pl.DataFrame]:
    """The highest bound under one cut per step, and the price that reaches it."""
    cuts = {
        'cut': list(range(len(steps))),
        'cut_cost': pl.DataFrame({'cut': range(len(steps)), 'value': [step.cost for step in steps]}),
        'cut_overdraw': pl.concat(
            [step.overdraw.select(pl.lit(index).alias('cut'), 'snapshot', 'value') for index, step in enumerate(steps)]
        ),
    }
    answer = master.update(cuts).solve(solver_name=solver_name, solver_options=solver_options)
    return answer.objective, answer.primal('price').select('snapshot', 'value')
    # --8<-- [end:multipliers]


# --8<-- [start:recovery]
def dispatch(stack: contextlib.ExitStack, sources: dict[str, pl.DataFrame]) -> sps.types.Model:
    """The whole model with its commitment read from two bound tables, every plant free to start with."""
    grid = sources['cap'].join(sources['snapshot'], how='cross').select('region', 'tech', 'snapshot')
    free = {'on_lo': grid.with_columns(value=pl.lit(0.0)), 'on_hi': grid.with_columns(value=pl.lit(1.0))}
    return stack.enter_context(sps.build(pinnable(['on']), sources | free))


def recovered(
    model: sps.types.Model, commitment: pl.DataFrame, solver_name: str, solver_options: Mapping[str, object]
) -> tuple[float, dict[str, pl.DataFrame]] | None:
    """The cheapest dispatch with *commitment* fixed and the supply shared, and its plan; ``None`` if there is none."""
    answer = model.update(_pinned('on', commitment)).solve(solver_name=solver_name, solver_options=solver_options)
    if not answer.has_primal:
        return None
    return answer.objective, {name: answer.primal(name) for name in ('p', 'on')}
    # --8<-- [end:recovery]


# --8<-- [start:loop]
def decompose(
    sources: dict[str, pl.DataFrame],
    solver_name: str = 'highs',
    solver_options: Mapping[str, object] | None = None,
    steps: int = 60,
    gap: float = 1e-6,
) -> Run:
    """Price the regions, recover a plan, cut and price again.

    Stops when the best bound is within *gap* of the highest the cuts allow,
    so no price can raise it further, or after *steps* steps.
    """
    options = exact(solver_name, **(solver_options or {}))
    price = pl.DataFrame({'snapshot': SNAPSHOTS, 'value': [0.0] * len(SNAPSHOTS)})
    record: list[Step] = []
    upper, plan = float('inf'), {}
    with contextlib.ExitStack() as stack:
        blocks, master = regions(stack, sources), multipliers(stack, sources)
        whole = dispatch(stack, sources)
        for _ in range(steps):
            cost, overdraw, commitment = priced(blocks, sources, price, solver_name, options)
            lower = max([cost + _dot(price, overdraw), *(step.lower for step in record)])
            found = recovered(whole, commitment, solver_name, options)
            if found is not None and found[0] < upper:
                upper, plan = found
            record.append(Step(price, lower, float('inf'), upper, cost, overdraw))
            ceiling, price = repriced(master, record, solver_name, options)
            record[-1] = record[-1]._replace(ceiling=ceiling)
            if ceiling - lower <= gap * abs(ceiling):
                break
        models = {'multipliers': master, 'dispatch': whole} | blocks
        return Run(record, plan, {name: model.metrics() for name, model in models.items()})
    # --8<-- [end:loop]


# --8<-- [start:checks]
def crossing(run: Run, truth: float) -> float:
    """How far a lower bound rose above the optimum, or an upper bound fell below it, at the worst step."""
    return max(max(step.lower - truth, truth - step.upper) for step in run.steps)


def bound_at(sources: dict[str, pl.DataFrame], price: pl.DataFrame, solver_name: str = 'highs') -> float:
    """The Lagrangian bound at *price*, from regions built afresh."""
    with contextlib.ExitStack() as stack:
        cost, overdraw, _ = priced(regions(stack, sources), sources, price, solver_name, exact(solver_name))
    return cost + _dot(price, overdraw)


def worst_cut(run: Run, bound: float, price: pl.DataFrame) -> float:
    """How far the worst cut falls below *bound*, the Lagrangian bound at *price*; no cut may fall below it."""
    return max(bound - step.cost - _dot(price, step.overdraw) for step in run.steps)


def fixed(sources: dict[str, pl.DataFrame], plan: dict[str, pl.DataFrame], solver_name: str = 'highs') -> float | None:
    """The whole model's optimum with every variable in *plan* fixed at its values, or ``None`` if they break a row."""
    given = {name: table for variable, values in plan.items() for name, table in _pinned(variable, values).items()}
    options = exact(solver_name)
    with sps.solve(pinnable(list(plan)), sources | given, solver_name=solver_name, solver_options=options) as answer:
        return answer.objective if answer.has_primal else None
    # --8<-- [end:checks]


BUILD_PHASES = frozenset({'load', 'tidy', 'attach', 'build', 'handoff'})
ONE_THREAD = {'threads': 1}


class Timing(NamedTuple):
    """One run's sizes and seconds, split by where specsolve's clocks put them."""

    shape: tuple[int, int]
    models: int
    solves: int
    build: float
    solve: float
    other: float
    outside: float
    total: float
    gap: float | None


def _timing(metrics: list[sps.types.Metrics], total: float, gap: float | None) -> Timing:
    """*metrics* summed by phase: build, solve and the rest; the wall time *total* less all three is outside."""
    phases = pl.concat([seen.phases for seen in metrics]).group_by('phase').agg(pl.col('seconds').sum())
    build = phases.filter(pl.col('phase').is_in(BUILD_PHASES))['seconds'].sum()
    solve = phases.filter(pl.col('phase') == 'solve')['seconds'].sum()
    other = phases['seconds'].sum() - build - solve
    largest = max(metrics, key=lambda seen: seen.rows * seen.columns)
    shape = (largest.rows, largest.columns)
    return Timing(
        shape,
        len(metrics),
        sum(seen.solves for seen in metrics),
        build,
        solve,
        other,
        total - build - solve - other,
        total,
        gap,
    )


def timed_whole(sources: dict[str, pl.DataFrame]) -> Timing:
    """The whole model, loaded, built and solved once on one thread to a gap of zero."""
    start = time.perf_counter()
    with sps.solve(MONOLITH, sources, solver_options=exact(**ONE_THREAD)) as whole:
        metrics = whole.metrics
    return _timing([metrics], time.perf_counter() - start, None)


def timed_loop(sources: dict[str, pl.DataFrame]) -> Timing:
    """The loop run serially on one thread, every model it built counted, and the gap it stopped at."""
    start = time.perf_counter()
    run = decompose(sources, solver_options=ONE_THREAD)
    total = time.perf_counter() - start
    last = run.steps[-1]
    return _timing(list(run.metrics.values()), total, (last.upper - last.lower) / abs(last.upper))


def write_timings(sizes: list[int], repeats: int) -> None:
    """Time the whole model and the loop at each number of regions, and write the medians to ``timings.md``.

    Every solve in the process runs on one HiGHS thread, the first included.
    Each cell is the median of *repeats* runs after one warm-up run; the
    minimum and maximum of each are printed, not written.
    """
    load = os.getloadavg()[0]
    commit = subprocess.run(
        ['git', 'rev-parse', '--short', 'HEAD'], cwd=HERE, capture_output=True, text=True
    ).stdout.strip()
    lines = [
        '| regions | run | rows \N{MULTIPLICATION SIGN} cols | models | solves | build | solve | other specsolve | outside specsolve | total | gap |',
        '|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|',
    ]
    for size in sizes:
        sources = instance(0, size)
        for label, timed in (('whole model', timed_whole), ('Lagrangian', timed_loop)):
            timed(sources)
            runs = [timed(sources) for _ in range(repeats)]
            first = runs[0]
            cells = {
                field: [getattr(run, field) for run in runs]
                for field in ('build', 'solve', 'other', 'outside', 'total')
            }
            print(size, label, {field: (min(values), max(values)) for field, values in cells.items()}, flush=True)
            middle = {field: statistics.median(values) for field, values in cells.items()}
            gap = '—' if first.gap is None else f'{statistics.median(run.gap for run in runs):.1%}'
            lines.append(
                f'| {size} | {label} | {first.shape[0]} \N{MULTIPLICATION SIGN} {first.shape[1]} | {first.models} | {first.solves} '
                f'| {middle["build"]:.3f} | {middle["solve"]:.3f} | {middle["other"]:.3f} | {middle["outside"]:.3f} '
                f'| {middle["total"]:.3f} | {gap} |'
            )
    lines += [
        '',
        f'Seconds, the median of {repeats} run(s) after one warm-up, seed 0, base commit `{commit}`, '
        f'HiGHS on one thread for every model, every integer program solved to a gap of zero, '
        f'load average {load:.2f} when the run started.',
    ]
    (HERE / 'timings.md').write_text('\n'.join(lines) + '\n')


def main(seed: int = 0, steps: bool = False) -> None:
    """The loop on the seeded instance, against the whole model on the same sources.

    Without *steps* it prints only what holds whichever HiGHS solves it: two
    versions may pick another of several equal prices, and then the steps differ.
    """
    sources = instance(seed)
    linking = sps.check(MONOLITH).separability['region'].linking_rows
    print(f'rows no region holds alone: {", ".join(linking)}')
    print(f'the row each region prices: {RELAXED}')
    truth = solve_whole(sources)
    print(f'the whole model: {truth:.4f}\n')

    run = decompose(sources)
    last = run.steps[-1]
    cost = fixed(sources, run.plan)
    print(f'the bounds hold the optimum between them at every step: {crossing(run, truth) <= 1e-7 * truth}')
    print(f'no price can raise the lower bound further: {last.ceiling - last.lower <= 1e-6 * last.ceiling}')
    print(f'the plan, fixed in the whole model, costs the upper bound: {math.isclose(cost, last.upper, rel_tol=1e-7)}')
    if not steps:
        return

    print()
    for index, step in enumerate(run.steps):
        print(f'  step {index:2}  lower {step.lower:10.4f}   ceiling {step.ceiling:10.4f}   upper {step.upper:10.4f}')
    print(f'\ngap the loop reached: {(last.upper - last.lower) / last.upper:.2%}')
    print(f'to the whole model: {(truth - last.lower) / truth:.2%} below, {(last.upper - truth) / truth:.2%} above')
    for name, seen in run.metrics.items():
        print(f'{name} took {seen.solver_instances} solver instance(s) in {seen.solves} solves')

    bound = bound_at(sources, last.price)
    print(f'\nclosest a bound came to the optimum: {-crossing(run, truth):.4f}')
    print(f'worst cut below the bound at the last price: {worst_cut(run, bound, last.price):.1e}')
    print(f'commitment fixed in the whole model: {fixed(sources, {"on": run.plan["on"]}):.4f}')
    print(f'whole plan fixed in the whole model: {cost:.4f}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='The Lagrangian example, or with --timings its timings ladder.')
    parser.add_argument('--steps', action='store_true', help="print every step's bounds and what the loop reached")
    parser.add_argument('--timings', action='store_true', help='time the ladder and write timings.md')
    parser.add_argument('--sizes', type=int, nargs='+', default=[3, 6, 12, 24, 48, 96, 192], help='numbers of regions')
    parser.add_argument('--repeats', type=int, default=5, help='timed runs per cell, after one warm-up')
    arguments = parser.parse_args()
    if arguments.timings:
        write_timings(arguments.sizes, arguments.repeats)
    else:
        main(steps=arguments.steps)
