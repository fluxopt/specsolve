"""Generalized Benders decomposition on specsolve, checked against the model it decomposes.

    pixi run python examples/generalized_benders/run.py

Geoffrion's method over a convex quadratic subproblem: the capacity of two
lines is decided in a linear master, and operating them, with losses that grow
with the square of the flow and shrink as a line grows, in a subproblem with a
quadratic constraint. specsolve ships no decomposition driver
(https://github.com/fluxopt/specsolve/issues/596); the loop is the caller's.

Three files:

- ``monolith.yaml``  the problem in one plan, the answer everything else must reach
- ``master.yaml``    whole units of capacity, plus a placeholder for what operating them will cost
- ``sub.yaml``       operation at a capacity someone else chose

The subproblem needs Gurobi, the one sink that takes a quadratic constraint,
with ``QCPDual`` on, without which a quadratic solve carries no prices. The
master is linear and integer, so HiGHS or Gurobi solves it. The monolith is
integer and quadratic, so Gurobi solves it. Every integer solve closes its gap
to zero, so the bounds the loop prints are the solvers' optima, not estimates.

``docs/howto/decompose-generalized-benders.md`` runs this file's sections, the
ones between ``--8<--`` markers, and ``tests/test_generalized_benders_example.py``
checks the decomposition against the whole model over many seeds.
"""

from __future__ import annotations

import argparse
import os
import statistics
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl
from mathspec import to_spec

import specsolve as sps

HERE = Path(__file__).parent
SNAPSHOTS = [0, 1, 2, 3]

SUB = to_spec(HERE / 'sub.yaml')
MASTER = to_spec(HERE / 'master.yaml')
MONOLITH = to_spec(HERE / 'monolith.yaml')

PRICED = {'QCPDual': 1, 'Threads': 1}
EXACT = {'highs': {'mip_rel_gap': 0}, 'gurobi': {'MIPGap': 0, 'Threads': 1}}

EMPTY = {
    'cut_const': pl.DataFrame(schema={'cut': pl.Int64, 'value': pl.Float64}),
    'cut_slope': pl.DataFrame(schema={'cut': pl.Int64, 'line': pl.String, 'value': pl.Float64}),
}


def instance(seed: int, size: int = 2) -> dict[str, pl.DataFrame]:
    """The data of one instance with *size* lines, drawn from *seed*: loads, costs and resistances per line."""
    rng = np.random.default_rng(seed)
    lines = ['north', 'south'][:size] + [f'line{n}' for n in range(2, size)]

    def per_line(low: float, high: float) -> pl.DataFrame:
        return pl.DataFrame({'line': lines, 'value': rng.uniform(low, high, len(lines))})

    return {
        'snapshot': pl.DataFrame({'snapshot': SNAPSHOTS}),
        'line': pl.DataFrame({'line': lines}),
        'invest': per_line(30.0, 70.0),
        'resistance': per_line(0.05, 0.2),
        'import_cost': per_line(5.0, 15.0),
        'local_cost': per_line(60.0, 90.0),
        'load': pl.DataFrame(
            {
                'snapshot': [s for s in SNAPSHOTS for _ in lines],
                'line': lines * len(SNAPSHOTS),
                'value': rng.uniform(20.0, 100.0, len(SNAPSHOTS) * len(lines)),
            }
        ),
    }


@dataclass(frozen=True)
class Step:
    """One pass of the loop: the capacity tried, what operating it cost, and the bounds after it."""

    capacity: pl.DataFrame
    operating: float
    lower: float
    upper: float


@dataclass(frozen=True)
class Decomposition:
    """What the loop leaves: every step, the cuts it gathered, the capacity it settled on, and each model's clocks."""

    steps: list[Step]
    cut_const: pl.DataFrame
    cut_slope: pl.DataFrame
    capacity: pl.DataFrame
    metrics: list[sps.types.Metrics]


def slice_for(spec, sources: dict[str, pl.DataFrame], **extra) -> dict[str, pl.DataFrame]:
    """The part of *sources* *spec* declares, plus what this call adds.

    Attaching refuses a name a spec does not declare, so a driver over several
    models says which slice it means.
    """
    known = {**spec.parameters, **spec.dimensions}
    return {name: table for name, table in {**sources, **extra}.items() if name in known}


def appended(tables: dict[str, pl.DataFrame], constant: float, slope: pl.DataFrame) -> None:
    """One more cut, in place."""
    index = tables['cut_const'].height
    tables['cut_const'] = pl.concat([tables['cut_const'], pl.DataFrame({'cut': [index], 'value': [constant]})])
    tables['cut_slope'] = pl.concat(
        [
            tables['cut_slope'],
            slope.select(pl.lit(index, dtype=pl.Int64).alias('cut'), 'line', pl.col('slope').alias('value')),
        ]
    )


def built_cost(sources: dict[str, pl.DataFrame], capacity: pl.DataFrame) -> float:
    """What building *capacity* costs."""
    priced = capacity.join(sources['invest'], on='line', suffix='_rate')
    return priced.select((pl.col('value') * pl.col('value_rate')).sum()).item()


# --8<-- [start:whole]
def whole(sources: dict[str, pl.DataFrame]) -> tuple[float, pl.DataFrame]:
    """The whole model's optimum and the capacity it builds: the oracle."""
    with sps.solve(MONOLITH, sources, solver_name='gurobi', solver_options=EXACT['gurobi']) as answer:
        return answer.objective, answer.primal('cap').select('line', 'value')


# --8<-- [end:whole]


# --8<-- [start:cut]
def cut_at(result: sps.types.Result, capacity: pl.DataFrame) -> tuple[pl.DataFrame, float]:
    """The slope of the subproblem's cost in capacity, and the slope times *capacity*.

    Capacity enters two rows. In ``rating`` it is the constant, so the row's
    price is its slope. In ``losses`` it multiplies ``loss``, so that row adds
    minus its price times the loss. Both are summed over snapshots.
    """
    slope = (
        result.dual('rating')
        .join(result.dual('losses'), on=['snapshot', 'line'], suffix='_losses')
        .join(result.primal('loss'), on=['snapshot', 'line'], suffix='_loss')
        .group_by('line')
        .agg((pl.col('value') - pl.col('value_losses') * pl.col('value_loss')).sum().alias('slope'))
    )
    here = slope.join(capacity, on='line').select((pl.col('slope') * pl.col('value')).sum()).item()
    return slope, here


# --8<-- [end:cut]


# --8<-- [start:loop]
def decompose(sources: dict[str, pl.DataFrame], master_solver: str = 'highs') -> Decomposition:
    """Operate the capacity tried, add its cut, ask the master for the next, until the bounds meet."""
    tables = dict(EMPTY)
    capacity = sources['line'].with_columns(value=pl.lit(0.0))
    upper = float('inf')
    steps = []

    with (
        sps.build(SUB, slice_for(SUB, sources, cap_hat=capacity)) as sub_model,
        sps.build(MASTER, slice_for(MASTER, sources, cut=[], **tables)) as master,
    ):
        for _ in range(500):
            sub = sub_model.update({'cap_hat': capacity}).solve(solver_name='gurobi', solver_options=PRICED)
            slope, here = cut_at(sub, capacity)
            upper = min(upper, built_cost(sources, capacity) + sub.objective)
            appended(tables, sub.objective - here, slope)

            answer = master.update({**tables, 'cut': tables['cut_const']['cut'].to_list()}).solve(
                solver_name=master_solver, solver_options=EXACT[master_solver]
            )
            steps.append(Step(capacity, sub.objective, answer.objective, upper))
            capacity = answer.primal('cap').select('line', 'value')
            if upper - answer.objective <= 1e-6 * abs(upper):
                break
    return Decomposition(
        steps, tables['cut_const'], tables['cut_slope'], capacity, [sub_model.metrics(), master.metrics()]
    )


# --8<-- [end:loop]


# --8<-- [start:steps]
def described(capacity: pl.DataFrame) -> str:
    """*capacity* as one line of text, in its own row order."""
    return '  '.join(f'{line} {round(value):3d}' for line, value in capacity.select('line', 'value').iter_rows())


def show(run: Decomposition) -> None:
    """One row per step: the capacity tried, both bounds, and the gap between them."""
    for number, step in enumerate(run.steps):
        print(
            f'step {number:2}  tried {described(step.capacity)}'
            f'   lower {step.lower:9.2f}   upper {step.upper:9.2f}   gap {round(step.upper - step.lower, 2) + 0.0:8.2f}'
        )


# --8<-- [end:steps]


# --8<-- [start:checks]
def operating_cost(sources: dict[str, pl.DataFrame], capacity: pl.DataFrame) -> float:
    """The subproblem's optimum at *capacity*, solved apart from the loop."""
    with sps.solve(
        SUB, slice_for(SUB, sources, cap_hat=capacity), solver_name='gurobi', solver_options=PRICED
    ) as answer:
        return answer.objective


def pinned(sources: dict[str, pl.DataFrame], capacity: pl.DataFrame) -> float:
    """The whole model's optimum with ``cap`` fixed at *capacity* by two bound parameters."""
    spec = MONOLITH.to_dict()
    spec['parameters'] |= {'cap_lo': {'dims': ['line']}, 'cap_hi': {'dims': ['line']}}
    spec['variables']['cap']['bounds'] = {'lower': 'cap_lo', 'upper': 'cap_hi'}
    fixed = {**sources, 'cap_lo': capacity, 'cap_hi': capacity}
    with sps.solve(to_spec(spec), fixed, solver_name='gurobi', solver_options=EXACT['gurobi']) as answer:
        return answer.objective


def highest_cut(run: Decomposition, capacity: pl.DataFrame) -> float:
    """The largest value any cut the loop added takes at *capacity*."""
    return (
        run.cut_slope.join(capacity, on='line', suffix='_cap')
        .group_by('cut')
        .agg((pl.col('value') * pl.col('value_cap')).sum().alias('linear'))
        .join(run.cut_const, on='cut')
        .select((pl.col('linear') + pl.col('value')).max())
        .item()
    )


# --8<-- [end:checks]


BUILD_PHASES = ('load', 'tidy', 'attach', 'build', 'handoff')
COLUMNS = ('build', 'solve', 'other specsolve', 'outside specsolve', 'total')


def split(metrics: list[sps.types.Metrics], wall: float) -> dict[str, float]:
    """*wall* split by specsolve's own clocks, summed over every model a run built."""
    phases = pl.concat([m.phases for m in metrics]).group_by('phase').agg(pl.col('seconds').sum())
    spent = dict(phases.iter_rows())
    build = sum(spent[phase] for phase in BUILD_PHASES)
    solve = spent['solve']
    other = sum(spent.values()) - build - solve
    return dict(zip(COLUMNS, (build, solve, other, wall - build - solve - other, wall), strict=True))


def timed_whole(sources: dict[str, pl.DataFrame]) -> tuple[list[sps.types.Metrics], float]:
    """The whole model solved once, its clocks, and the wall time."""
    start = time.perf_counter()
    with sps.solve(MONOLITH, sources, solver_name='gurobi', solver_options=EXACT['gurobi']) as answer:
        metrics = answer.metrics
    return [metrics], time.perf_counter() - start


def timed_loop(sources: dict[str, pl.DataFrame]) -> tuple[list[sps.types.Metrics], float]:
    """The loop run to the end with the master on Gurobi, each model's clocks, and the wall time."""
    start = time.perf_counter()
    run = decompose(sources, 'gurobi')
    wall = time.perf_counter() - start
    last = run.steps[-1]
    if last.upper - last.lower > 1e-6 * abs(last.upper):
        raise RuntimeError(
            f'the loop stopped at its step cap with a gap of {last.upper - last.lower}, so its time is not a solve time'
        )
    return run.metrics, wall


def measured(sizes: list[int], repeats: int) -> str:
    """The whole model against the loop at each size in *sizes*, as a markdown table of medians over *repeats* runs.

    Each side runs once to warm up before the runs that count. The minimum and
    maximum of each cell go to standard output.
    """
    load = os.getloadavg()[0]
    rows = []
    for size in sizes:
        sources = instance(0, size)
        for label, run in (('whole model', timed_whole), ('generalized Benders', timed_loop)):
            run(sources)
            samples = [run(sources) for _ in range(repeats)]
            metrics = samples[0][0]
            splits = [split(m, wall) for m, wall in samples]
            cells = {column: statistics.median(s[column] for s in splits) for column in COLUMNS}
            for column in COLUMNS:
                spread = [s[column] for s in splits]
                print(f'{size:3} {label:20} {column:18} min {min(spread):.3f}  max {max(spread):.3f}')
            largest = max(metrics, key=lambda m: m.rows * m.columns)
            rows.append(
                f'| {size} | {label} | {largest.rows} \u00d7 {largest.columns} | {len(metrics)} '
                f'| {sum(m.solves for m in metrics)} | ' + ' | '.join(f'{cells[c]:.3f}' for c in COLUMNS) + ' |'
            )
    commit = subprocess.run(
        ['git', 'rev-parse', '--short', 'HEAD'], cwd=HERE, capture_output=True, text=True
    ).stdout.strip()
    return '\n'.join(
        [
            'Gurobi solves every model on one thread, since the subproblem has a quadratic row.',
            '',
            '| lines | run | rows \u00d7 cols | models | solves | build | solve | other specsolve | outside specsolve | total |',
            '| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |',
            *rows,
            '',
            f'Seconds, seed 0, median of {repeats} after one warm-up; commit {commit}, Gurobi with `Threads=1`, '
            f'load average {load:.2f} at the start.',
            '',
        ]
    )


def main() -> None:
    """The decomposition of seed 0, against the same problem solved in one plan."""
    sources = instance(0)
    truth, built = whole(sources)
    print(f'the whole model: {truth:.2f}, building {described(built)}\n')

    run = decompose(sources)
    show(run)
    print(f'\ndecomposed: {run.steps[-1].upper:.2f} in {len(run.steps)} steps, building {described(run.capacity)}')
    print(f'difference: {abs(run.steps[-1].upper - truth):.2f}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='The example, or with --timings the whole model against the loop.')
    parser.add_argument('--timings', action='store_true', help='measure, and write timings.md beside this file')
    parser.add_argument('--sizes', type=int, nargs='+', default=[1, 2, 4, 8], help='lines at each size')
    parser.add_argument('--repeats', type=int, default=5, help='runs per cell after one warm-up')
    given = parser.parse_args()
    if given.timings:
        (HERE / 'timings.md').write_text(measured(given.sizes, given.repeats))
    else:
        main()
