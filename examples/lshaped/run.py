"""The L-shaped method on specsolve, checked against the stochastic model it decomposes.

    pixi run python examples/lshaped/run.py

Two-stage stochastic Benders: capacity is chosen once, dispatch once per
future. The whole model is ``whole.yaml``, the port
``../ports/pypsa_stochastic.yaml`` with capacity bought in whole modules, over
an instance drawn from a seed. ``run.out`` and the how-to page
``docs/howto/decompose-lshaped.md`` use seed 0, and the test draws four.

Two specs of its own:

- ``master.yaml``  capacity, plus one estimate of operating cost per future
- ``sub.yaml``     one future's dispatch at a capacity the master chose;
  infeasible if it is too small

The page executes the sections marked ``--8<--``, so it shows the code this
script and the test run. The imports and the three spec paths stay outside
them, because the page runs from ``examples/`` and states its own.
"""

from __future__ import annotations

import argparse
import os
import statistics
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import numpy as np
import polars as pl
from mathspec import to_spec

import specsolve as sps

HERE = Path(__file__).parent
MONOLITH = HERE / 'whole.yaml'
SUB = to_spec(HERE / 'sub.yaml')
MASTER = to_spec(HERE / 'master.yaml')


# --8<-- [start:instance]
def instance(seed: int, size: int = 3) -> tuple[dict[str, pl.DataFrame], dict[str, float]]:
    """Sources for the whole model, and a first capacity to try, drawn from *seed*.

    *size* futures differ in their load and their probability. Eight
    generators run from cheap to run and dear to build to the reverse, and each
    is bought in modules of its own size. The first capacity is whole modules totalling
    60 to 100% of the largest load, so the futures with the larger loads may
    have no dispatch at it.
    """
    rng = np.random.default_rng(seed)
    scenarios, snapshots = [f's{i}' for i in range(size)], list(range(6))
    generators = [f'g{k}' for k in range(8)]
    level = np.sort(rng.integers(80, 200, size=len(scenarios)))
    shape = rng.uniform(0.6, 1.0, size=(len(scenarios), len(snapshots)))
    load = [(s, t, float(round(level[i] * shape[i, t]))) for i, s in enumerate(scenarios) for t in snapshots]
    probability = rng.dirichlet(np.ones(len(scenarios)))
    capex = np.sort(rng.integers(20, 200, size=len(generators)))[::-1].astype(float)
    opex = np.sort(rng.integers(5, 150, size=len(generators))).astype(float)
    module = rng.integers(15, 45, size=len(generators)).astype(float)
    sources = {
        'scenario': pl.DataFrame({'scenario': scenarios}),
        'snapshot': pl.DataFrame({'snapshot': snapshots}),
        'generator': pl.DataFrame({'generator': generators}),
        'probability': pl.DataFrame({'scenario': scenarios, 'value': probability.tolist()}),
        'load': pl.DataFrame(load, schema=['scenario', 'snapshot', 'value'], orient='row'),
        'capex': pl.DataFrame({'generator': generators, 'value': capex.tolist()}),
        'opex': pl.DataFrame({'generator': generators, 'value': opex.tolist()}),
        'module': pl.DataFrame({'generator': generators, 'value': module.tolist()}),
    }
    share = rng.dirichlet(np.ones(len(generators))) * rng.uniform(0.6, 1.0) * max(row[2] for row in load)
    return sources, {g: float(m * round(share[k] / m)) for k, (g, m) in enumerate(zip(generators, module, strict=True))}


# --8<-- [end:instance]


# --8<-- [start:cuts]
@dataclass
class Cut:
    """One row of a cut family: the estimate it bounds, its intercept, and its slope per generator."""

    scenario: str
    const: float
    slope: dict[str, float]


def summed(weights: pl.DataFrame) -> dict[str, float]:
    """A weight per capacity row, summed over snapshots: the slope of a cut in each generator's capacity."""
    totals = weights.group_by('generator').agg(pl.col('value').sum()).sort('generator')
    return dict(zip(totals['generator'], totals['value'], strict=True))


def optimality_cut(scenario: str, result: sps.types.Result, capacity: dict[str, float]) -> Cut:
    """The tangent of this future's operating cost at the capacity it was solved at."""
    slope = summed(result.dual('within_capacity'))
    return Cut(scenario, result.objective - sum(slope[g] * capacity[g] for g in slope), slope)


def feasibility_cut(scenario: str, result: sps.types.Result, load: pl.DataFrame) -> Cut:
    """The row the certificate of an unservable future puts on capacity.

    ``dual_ray`` weights each capacity row by u and each balance row by v so
    that ``Σ u·p_nom_hat + Σ v·load > 0``. A capacity where the same
    combination is not positive is one row: slope ``Σ u`` per generator,
    against ``minus Σ v·load``.
    """
    against = (
        result.dual_ray('power_balance')
        .join(load, on='snapshot', suffix='_load')
        .select((pl.col('value') * pl.col('value_load')).sum())
        .item()
    )
    return Cut(scenario, -against, summed(result.dual_ray('within_capacity')))


def as_table(capacity: dict[str, float]) -> pl.DataFrame:
    return pl.DataFrame({'generator': list(capacity), 'value': list(capacity.values())})


def subproblems(sources: dict[str, pl.DataFrame], capacity: dict[str, float]) -> dict[str, sps.types.Model]:
    """One built subproblem per future, each cut out of the whole model's sources by ``EachLabel``."""
    known = {**SUB.parameters, **SUB.dimensions}
    sliced = {name: table for name, table in sources.items() if name in known} | {'p_nom_hat': as_table(capacity)}
    return {
        scenario: sps.build_slice(SUB, sliced, sps.EachLabel('scenario'), scenario)
        for scenario in sources['scenario']['scenario']
    }


# --8<-- [end:cuts]


# --8<-- [start:loop]
OPTIONS = {'highs': {}, 'gurobi': {'InfUnbdInfo': 1}}
EXACT = {'highs': {'mip_rel_gap': 0.0}, 'gurobi': {'MIPGap': 0.0}}
EXPECTED = 'expected'


@dataclass
class Step:
    """What one step saw: the capacity it tried, each future's cost there, the cuts it added, and the bounds."""

    capacity: dict[str, float]
    costs: dict[str, float]
    optimality: list[Cut]
    feasibility: list[Cut]
    lower: float
    upper: float


@dataclass
class Run:
    """A finished decomposition: every step, and the best capacity found with its dispatch in each future."""

    cuts: Literal['multi', 'single']
    steps: list[Step] = field(default_factory=list)
    objective: float = float('inf')
    decision: dict[str, float] = field(default_factory=dict)
    dispatch: pl.DataFrame | None = None
    metrics: list[sps.types.Metrics] = field(default_factory=list)


def weights(sources: dict[str, pl.DataFrame]) -> dict[str, float]:
    return dict(zip(*sources['probability'].select('scenario', 'value'), strict=True))


def expectation(cuts: list[Cut], weight: dict[str, float]) -> Cut:
    """One cut on the expected cost: the futures' cuts, weighted by how likely each future is."""
    return Cut(
        EXPECTED,
        sum(weight[c.scenario] * c.const for c in cuts),
        {g: sum(weight[c.scenario] * c.slope[g] for c in cuts) for g in cuts[0].slope},
    )


def cut_tables(optimality: list[Cut], feasibility: list[Cut]) -> dict[str, object]:
    """Both cut families as the master's sources, numbered in the order they were found."""
    tables: dict[str, object] = {}
    for family, cuts in (('cut', optimality), ('fcut', feasibility)):
        tables[family] = list(range(len(cuts)))
        tables[f'{family}_const'] = pl.DataFrame(
            {family: range(len(cuts)), 'value': [c.const for c in cuts]}, schema={family: pl.Int64, 'value': pl.Float64}
        )
        tables[f'{family}_slope'] = pl.DataFrame(
            [{family: i, 'generator': g, 'value': v} for i, c in enumerate(cuts) for g, v in c.slope.items()],
            schema={family: pl.Int64, 'generator': pl.String, 'value': pl.Float64},
        )
    tables['cut_scenario'] = pl.DataFrame(
        {'cut': range(len(optimality)), 'scenario': [c.scenario for c in optimality]},
        schema={'cut': pl.Int64, 'scenario': pl.String},
    )
    return tables


def master_sources(sources: dict[str, pl.DataFrame], cuts: Literal['multi', 'single']) -> dict[str, object]:
    """The master's data before any cut; single-cut sees one future, the expectation, with probability one."""
    if cuts == 'multi':
        estimates = {'scenario': sources['scenario'], 'probability': sources['probability']}
    else:
        estimates = {'scenario': [EXPECTED], 'probability': pl.DataFrame({'scenario': [EXPECTED], 'value': [1.0]})}
    first_stage = {name: sources[name] for name in ('generator', 'capex', 'module')}
    return {**first_stage, **estimates, **cut_tables([], [])}


def decompose(
    sources: dict[str, pl.DataFrame],
    start: dict[str, float],
    cuts: Literal['multi', 'single'],
    solver_name: str = 'highs',
    master_gap: float = 0.0,
) -> Run:
    """The L-shaped loop from capacity *start*, until the bounds meet within 1e-6 relative.

    The lower bound is the bound the master's search proved, which holds at
    any MIP gap. The master is solved with *master_gap*, 0 by default, which
    lets the bounds meet.

    The upper bound is known once a capacity serves every future: its cost
    plus the expected cost of operating it. The best such capacity is the
    decision, and its dispatch in each future is the rest of the answer.
    """
    solve = {'solver_name': solver_name, 'solver_options': OPTIONS[solver_name]}
    gap = {'highs': {'mip_rel_gap': master_gap}, 'gurobi': {'MIPGap': master_gap}}[solver_name]
    exact = {'solver_name': solver_name, 'solver_options': OPTIONS[solver_name] | gap}
    run, capacity, weight = Run(cuts), start, weights(sources)
    capex = dict(zip(*sources['capex'].select('generator', 'value'), strict=True))
    loads = sources['load'].partition_by('scenario', as_dict=True, include_key=False)
    optimality: list[Cut] = []
    feasibility: list[Cut] = []
    subs = subproblems(sources, capacity)
    with sps.build(MASTER, master_sources(sources, cuts)) as master:
        for _ in range(25):
            answers = {s: model.update({'p_nom_hat': as_table(capacity)}).solve(**solve) for s, model in subs.items()}
            served = {s: answer for s, answer in answers.items() if answer.has_primal}
            found = [optimality_cut(s, answer, capacity) for s, answer in served.items()]
            every = len(served) == len(answers)
            added = found if cuts == 'multi' else [expectation(found, weight)] if every else []
            unserved = [feasibility_cut(s, a, loads[(s,)]) for s, a in answers.items() if not a.has_primal]
            optimality += added
            feasibility += unserved
            costs = {s: answer.objective for s, answer in served.items()}
            total = sum(capex[g] * capacity[g] for g in capacity) + sum(weight[s] * costs[s] for s in costs)
            if every and total < run.objective:
                run.objective, run.decision = total, capacity
                run.dispatch = pl.concat(
                    [a.primal('p').select(pl.lit(s).alias('scenario'), pl.all()) for s, a in served.items()]
                )

            answer = master.update(cut_tables(optimality, feasibility)).solve(**exact)
            lower = answer.record.dual_bound
            run.steps.append(Step(capacity, costs, added, unserved, lower, run.objective))
            capacity = dict(zip(*answer.primal('p_nom').select('generator', 'value'), strict=True))
            if run.objective < float('inf') and run.objective - lower <= 1e-6 * abs(run.objective):
                break
        run.metrics = [model.metrics() for model in (*subs.values(), master)]
    for model in subs.values():
        model.close()
    return run


def report(run: Run) -> None:
    print(f'{run.cuts}-cut')
    for number, step in enumerate(run.steps):
        upper = f'{step.upper:9.2f}' if step.upper < float('inf') else ' none yet'
        added = f'{len(step.optimality)} optimality, {len(step.feasibility)} feasibility'
        gap = f'{(step.upper - step.lower) / abs(step.upper):.1e}' if step.upper < float('inf') else '-'
        print(f'  step {number}  {added:28}  lower {step.lower:9.2f}   upper {upper}   gap {gap}')
    print(f'  decomposed: {run.objective:.2f} in {len(run.steps)} steps')


# --8<-- [end:loop]


# --8<-- [start:checks]
def pinned(sources: dict[str, pl.DataFrame], values: dict[str, pl.DataFrame], solver_name: str) -> sps.types.Result:
    """The whole model with each variable in *values* held at those values by both its bounds."""
    spec = to_spec(MONOLITH).to_dict()
    for name in values:
        spec['parameters'][f'{name}_pin'] = {'dims': spec['variables'][name]['dims']}
        spec['variables'][name]['bounds'] = {'lower': f'{name}_pin', 'upper': f'{name}_pin'}
    pins = {f'{name}_pin': table for name, table in values.items()}
    options = OPTIONS[solver_name] | EXACT[solver_name]
    return sps.solve(spec, sources | pins, solver_name=solver_name, solver_options=options)


def cut_excess(run: Run, whole: sps.types.Result, sources: dict[str, pl.DataFrame]) -> float:
    """How far any cut, at the whole model's optimal capacity, promises more than the whole model pays there.

    An optimality cut is held to that future's operating cost in the whole
    model's answer, the single cut to their expectation, and a feasibility cut
    to admitting that capacity.
    """
    capacity = dict(zip(*whole.primal('p_nom').select('generator', 'value'), strict=True))
    per_scenario = whole.evaluate('sum(p * opex, over=[snapshot, generator])')
    cost = dict(zip(*per_scenario.select('scenario', 'value'), strict=True))
    cost[EXPECTED] = sum(w * cost[s] for s, w in weights(sources).items())
    excess = [0.0]
    for step in run.steps:
        excess += [
            c.const + sum(v * capacity[g] for g, v in c.slope.items()) - cost[c.scenario] for c in step.optimality
        ]
        excess += [sum(v * capacity[g] for g, v in c.slope.items()) - c.const for c in step.feasibility]
    return max(excess)


def check(run: Run, sources: dict[str, pl.DataFrame], solver_name: str = 'highs') -> dict[str, float]:
    """Each oracle check this method admits, as how far it is off: zero, up to round-off, where it holds."""
    options = OPTIONS[solver_name] | EXACT[solver_name]
    whole = sps.solve(MONOLITH, sources, solver_name=solver_name, solver_options=options)
    optimum = whole.objective
    decision = pinned(sources, {'p_nom': as_table(run.decision)}, solver_name)
    assembled = pinned(sources, {'p_nom': as_table(run.decision), 'p': run.dispatch}, solver_name)
    return {
        'final objective': abs(run.objective - optimum),
        'bounds bracket the optimum': max([0.0] + [max(s.lower - optimum, optimum - s.upper) for s in run.steps]),
        'decision pinned in the whole model': abs(decision.objective - optimum),
        'assembled answer pinned in the whole model': abs(assembled.objective - run.objective),
        'cuts at the whole optimum': cut_excess(run, whole, sources),
    }


# --8<-- [end:checks]


def main() -> None:
    """Both variants on seed 0, each held to the whole model."""
    sources, start = instance(0)
    with sps.solve(MONOLITH, sources, solver_options=EXACT['highs']) as whole:
        print(f'the whole model, solved at once: {whole.objective:.2f}\n')
    runs = [decompose(sources, start, 'multi'), decompose(sources, start, 'single')]
    for run in runs:
        report(run)
        for name, off in check(run, sources).items():
            print(f'  {name}: ' + ('holds' if off <= 1e-6 * abs(run.objective) else f'off by {off:.1e}'))
        print()
    multi, single = runs
    print(f'multi-cut took {len(multi.steps)} steps, single-cut {len(single.steps)}')


BUILD = ('load', 'tidy', 'attach', 'build', 'handoff')


def timed(size: int, variant: str) -> dict[str, object]:
    """One run at *size* futures, its phases summed over every model it built, by specsolve's own clocks."""
    sources, start = instance(0, size)
    began = time.perf_counter()
    if variant == 'whole model':
        result = sps.solve(MONOLITH, sources, solver_options=OPTIONS['highs'] | EXACT['highs'])
        metrics = [result.metrics]
    else:
        metrics = decompose(sources, start, variant.removesuffix('-cut')).metrics
    wall = time.perf_counter() - began
    phases = pl.concat([m.phases for m in metrics]).group_by('phase').agg(pl.col('seconds').sum())
    seconds = dict(zip(phases['phase'], phases['seconds'], strict=True))
    build = sum(seconds[phase] for phase in BUILD)
    solve = seconds['solve']
    other = sum(seconds.values()) - build - solve
    largest = max(metrics, key=lambda m: m.rows * m.columns)
    return {
        'size': size,
        'variant': variant,
        'rows × cols': f'{largest.rows} × {largest.columns}',  # noqa: RUF001 — the multiplication sign is meant
        'models': len(metrics),
        'solves': sum(m.solves for m in metrics),
        'build': build,
        'solve': solve,
        'other specsolve': other,
        'outside specsolve': wall - build - solve - other,
        'total': wall,
    }


def timings(sizes: list[int], repeats: int) -> None:
    """Time the whole model and both variants at each size, and write ``timings.md``.

    Each cell is the median over *repeats* runs after one warm-up run. Every
    solve is single-threaded. HiGHS fixes its thread count at the first solve
    of a process and answers ``unknown`` to a later solve that asks for
    another, so only this entry point sets it, before anything solves.
    """
    OPTIONS['highs'] = {'threads': 1}
    load = os.getloadavg()[0]
    commit = subprocess.run(['git', 'rev-parse', '--short', 'HEAD'], capture_output=True, text=True).stdout.strip()
    rows = []
    for size in sizes:
        for variant in ('whole model', 'multi-cut', 'single-cut'):
            timed(size, variant)
            runs = [timed(size, variant) for _ in range(repeats)]
            row = dict(runs[0])
            for column in ('build', 'solve', 'other specsolve', 'outside specsolve', 'total'):
                row[column] = f'{statistics.median(r[column] for r in runs):.3f}'
            rows.append(row)
            print(row)
    header = list(rows[0])
    table = [f'| {" | ".join(header)} |', f'|{"---|" * len(header)}']
    table += [f'| {" | ".join(str(row[c]) for c in header)} |' for row in rows]
    note = (
        f'Seed 0, base commit `{commit}`, HiGHS with threads=1 on every model and mip_rel_gap=0 on the master and '
        f'the whole model, the median of {repeats} '
        f'run(s) after one warm-up, load average {load:.2f} when the run began. Times in seconds.'
    )
    (HERE / 'timings.md').write_text('\n'.join([*table, '', note]) + '\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='The L-shaped example, or with --timings its timing ladder.')
    parser.add_argument('--timings', action='store_true', help='time the whole model and the loop, write timings.md')
    parser.add_argument('--sizes', type=int, nargs='+', default=[3, 12, 48, 192, 768], help='futures per rung')
    parser.add_argument('--repeats', type=int, default=5, help='timed runs per cell, after one warm-up')
    args = parser.parse_args()
    if args.timings:
        timings(args.sizes, args.repeats)
    else:
        main()
