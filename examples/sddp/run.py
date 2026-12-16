"""Stochastic dual dynamic programming on specsolve, checked against the extensive form it decomposes.

    pixi run python examples/sddp/run.py

The how-to is docs/howto/decompose-sddp.md, which takes its code from the
snippet sections below. specsolve ships no decomposition driver
(https://github.com/fluxopt/specsolve/issues/596).

- ``tree.yaml``   every stage over every inflow path at once, on a scenario tree: the answer to reach
- ``stage.yaml``  one stage under every inflow it may draw, from the level the stage before left

``instance(seed)`` draws the numbers; ``run.out`` and the page use seed 0, and
the test runs the checks against the extensive form over many seeds.
"""

from __future__ import annotations

# --8<-- [start:imports]
import argparse
import contextlib
import io
import os
import random
import subprocess
import time
from pathlib import Path
from typing import NamedTuple

import polars as pl
from mathspec import to_spec

import specsolve as sps

# --8<-- [end:imports]

HERE = Path(__file__).parent
STAGE = to_spec(HERE / 'stage.yaml')
TREE = to_spec(HERE / 'tree.yaml')


# --8<-- [start:data]
SNAPSHOTS = [0, 1, 2]
FIRST = 'known'


class Instance(NamedTuple):
    """The numbers of one hydro schedule: the first stage's inflow is known, every later stage draws an outcome."""

    load: list[list[float]]
    first: list[float]
    outcomes: dict[str, tuple[float, list[float]]]
    level_initial: float
    thermal_cost: float
    shortfall_cost: float


def instance(seed: int, stages: int = 4) -> Instance:
    """*stages* stages of loads, and inflows, probabilities and costs, drawn from *seed* and rounded to read plainly."""
    draw = random.Random(seed)

    def profile(low: float, high: float) -> list[float]:
        return [round(draw.uniform(low, high), 1) for _ in SNAPSHOTS]

    weights = [draw.uniform(1, 3) for _ in range(3)]
    dry, normal = (round(w / sum(weights), 2) for w in weights[:2])
    return Instance(
        load=[profile(50, 110) for _ in range(stages)],
        first=profile(10, 40),
        outcomes={
            'dry': (dry, profile(0, 15)),
            'normal': (normal, profile(15, 35)),
            'wet': (round(1 - dry - normal, 2), profile(35, 60)),
        },
        level_initial=round(draw.uniform(20, 80), 1),
        thermal_cost=round(draw.uniform(20, 40), 1),
        shortfall_cost=round(draw.uniform(200, 400), 1),
    )


def outcomes(case: Instance, stage: int) -> dict[str, tuple[float, list[float]]]:
    """The inflows *stage* may draw, each with its probability."""
    return {FIRST: (1.0, case.first)} if stage == 0 else case.outcomes


def scalar(value: float) -> pl.DataFrame:
    return pl.DataFrame({'value': [value]})


def costs(case: Instance) -> dict[str, pl.DataFrame]:
    return {'thermal_cost': scalar(case.thermal_cost), 'shortfall_cost': scalar(case.shortfall_cost)}


def over_snapshots(key: dict[str, str], values: list[float]) -> pl.DataFrame:
    """One row per snapshot, tagged with the columns in *key*."""
    return pl.DataFrame({'snapshot': SNAPSHOTS, 'value': values}).with_columns(
        **{column: pl.lit(label) for column, label in key.items()}
    )


def tree(case: Instance, start: int, level: float) -> dict[str, object]:
    """The sources of ``tree.yaml`` for stages *start* onward, whose roots start from *level*.

    A node is named by the outcomes of its history, so each root is one
    outcome of stage *start* and carries its probability. ``tree(case, 0,
    case.level_initial)`` is the whole problem; a later *start* is the true
    cost of the stages after one, from a level someone chose.
    """
    nodes: list[tuple[tuple[str, ...], float, int]] = []
    layer = [((name,), p, start) for name, (p, _) in outcomes(case, start).items()]
    while layer:
        nodes += layer
        layer = [
            ((*path, name), weight * p, stage + 1)
            for path, weight, stage in layer
            if stage + 1 < len(case.load)
            for name, (p, _) in outcomes(case, stage + 1).items()
        ]
    inflows = {name: inflow for stage in (0, 1) for name, (_, inflow) in outcomes(case, stage).items()}
    label = {path: '/'.join(path) for path, _, _ in nodes}
    children = [path for path, _, _ in nodes if len(path) > 1]
    roots = [label[path] for path, _, _ in nodes if len(path) == 1]
    return {
        'node': list(label.values()),
        'snapshot': SNAPSHOTS,
        'parent': pl.DataFrame({'node': [label[p] for p in children], 'parent': [label[p[:-1]] for p in children]}),
        'probability': pl.DataFrame({'node': list(label.values()), 'value': [p for _, p, _ in nodes]}),
        'load': pl.concat(over_snapshots({'node': label[path]}, case.load[stage]) for path, _, stage in nodes),
        'inflow': pl.concat(over_snapshots({'node': label[path]}, inflows[path[-1]]) for path, _, _ in nodes),
        'level_initial': pl.DataFrame({'node': roots, 'value': [level] * len(roots)}),
        **costs(case),
    }


# --8<-- [end:data]


# --8<-- [start:stage]
def no_cuts() -> dict[str, object]:
    return {
        'cut': [],
        'cut_const': pl.DataFrame(schema={'cut': pl.Int64, 'value': pl.Float64}),
        'cut_slope': pl.DataFrame(schema={'cut': pl.Int64, 'value': pl.Float64}),
    }


def stage_sources(case: Instance, stage: int) -> dict[str, object]:
    """The sources of ``stage.yaml`` for *stage*, every outcome it may draw, and no cuts yet."""
    drawn = outcomes(case, stage)
    return {
        'outcome': list(drawn),
        'snapshot': SNAPSHOTS,
        'probability': pl.DataFrame({'outcome': list(drawn), 'value': [p for p, _ in drawn.values()]}),
        'load': pl.DataFrame({'snapshot': SNAPSHOTS, 'value': case.load[stage]}),
        'inflow': pl.concat(over_snapshots({'outcome': name}, inflow) for name, (_, inflow) in drawn.items()),
        'level_initial': scalar(case.level_initial),
        **costs(case),
        **no_cuts(),
    }


# --8<-- [end:stage]


# --8<-- [start:cut]
def cut_at(
    model: sps.types.Model, level: float, solver_name: str, solver_options: dict[str, object] | None = None
) -> tuple[float, float]:
    """The cut a stage's *model*, solved from *level*, hands the stage before it: ``(constant, slope)``.

    The objective weights every outcome by its probability, so it is the
    expected cost from *level*, and the duals of ``level_open``, the rows
    ``level_initial`` enters, sum to its slope there. The constant puts the cut
    through that cost at *level*.
    """
    answer = model.update({'level_initial': scalar(level)}).solve(
        solver_name=solver_name, solver_options=solver_options
    )
    slope = answer.dual('level_open')['value'].sum()
    return answer.objective - slope * level, slope


def appended(cuts: dict[str, object], constant: float, slope: float) -> dict[str, object]:
    """*cuts* with one more row: ``theta >= constant + slope * level_end``."""
    index = len(cuts['cut'])
    return {
        'cut': [*cuts['cut'], index],
        'cut_const': pl.concat([cuts['cut_const'], pl.DataFrame({'cut': [index], 'value': [constant]})]),
        'cut_slope': pl.concat([cuts['cut_slope'], pl.DataFrame({'cut': [index], 'value': [slope]})]),
    }


# --8<-- [end:cut]


# --8<-- [start:forward]
class Policy(NamedTuple):
    """What one forward pass over every inflow path found."""

    lower: float
    upper: float
    levels: dict[tuple[str, ...], float]
    spent: dict[tuple[str, ...], float]
    answers: dict[tuple[str, ...], sps.types.Result]


def forward(
    case: Instance,
    models: list[sps.types.Model],
    solver_name: str,
    solver_options: dict[str, object] | None = None,
) -> Policy:
    """Every inflow path, each stage deciding from its cuts: the policy, priced exactly.

    One solve per node of the stage before gives every outcome below it. The
    first stage's objective, ``theta`` included, is the lower bound. What each
    node spends, weighted by the probability of its path, sums to the policy's
    expected cost, the upper bound.
    """
    levels: dict[tuple[str, ...], float] = {}
    spent: dict[tuple[str, ...], float] = {}
    answers: dict[tuple[str, ...], sps.types.Result] = {}
    lower = upper = 0.0
    layer = {(): (1.0, case.level_initial)}
    for stage, model in enumerate(models):
        following = {}
        for history, (weight, level) in layer.items():
            model.update({'level_initial': scalar(level)})
            answer = model.solve(solver_name=solver_name, solver_options=solver_options)
            lower = answer.objective if stage == 0 else lower
            handed = dict(answer.primal('level_end').iter_rows())
            for name, cost in answer.evaluate('spend').iter_rows():
                path = (*history, name)
                probability = weight * outcomes(case, stage)[name][0]
                upper += probability * cost
                levels[path], spent[path] = handed[name], cost
                following[path] = (probability, handed[name])
            answers[history] = answer
        layer = following
    return Policy(lower, upper, levels, spent, answers)


# --8<-- [end:forward]


# --8<-- [start:sddp]
class Run(NamedTuple):
    """What the decomposition reached, for the checks against the extensive form."""

    bounds: list[tuple[float, float]]
    cuts: list[pl.DataFrame]
    policy: Policy
    metrics: list[sps.types.Metrics]


def sddp(case: Instance, solver_name: str = 'highs', solver_options: dict[str, object] | None = None) -> Run:
    """The loop: price the policy forward, add cuts backward, until the bounds meet.

    The backward pass runs last stage first, so the cut a stage receives
    already prices the cuts the stage after it received this iteration. Two
    paths that leave a stage at one level ask for one cut, so each level is
    visited once.
    """
    stages = len(case.load)
    models = [sps.build(STAGE, stage_sources(case, stage)) for stage in range(stages)]
    cuts = [no_cuts() for _ in range(stages)]
    trials: list[list[float]] = [[] for _ in range(stages)]
    bounds = []
    for step in range(50):
        policy = forward(case, models, solver_name, solver_options)
        bounds.append((policy.lower, policy.upper))
        gap = policy.upper - policy.lower
        print(f'step {step:>2}  lower {policy.lower:12.4f}  upper {policy.upper:12.4f}  gap {gap:10.4f}')
        if gap <= 1e-6 * abs(policy.upper):
            break
        for stage in reversed(range(stages - 1)):
            for level in sorted({level for path, level in policy.levels.items() if len(path) == stage + 1}):
                cuts[stage] = appended(cuts[stage], *cut_at(models[stage + 1], level, solver_name, solver_options))
                trials[stage].append(level)
            models[stage].update(cuts[stage])
    tables = [
        table['cut_const']
        .join(table['cut_slope'], on='cut', suffix='_slope')
        .select('cut', pl.Series('level', levels, dtype=pl.Float64), const='value', slope='value_slope')
        for table, levels in zip(cuts, trials, strict=True)
    ]
    metrics = [model.metrics() for model in models]
    for model in models:
        model.close()
    return Run(bounds, tables, policy, metrics)


# --8<-- [end:sddp]


# --8<-- [start:checks]


def true_cost(case: Instance, stage: int, levels: list[float], solver_name: str = 'highs') -> list[float]:
    """What the stages after *stage* truly cost from each of *levels*: ``tree.yaml`` over them, built once."""
    with sps.build(TREE, tree(case, stage + 1, levels[0])) as rest:
        return [
            rest.update({'level_initial': tree(case, stage + 1, level)['level_initial']})
            .solve(solver_name=solver_name)
            .objective
            for level in levels
        ]


def schedule(policy: Policy) -> dict[str, pl.DataFrame]:
    """Every node's dispatch under *policy*, one table per variable of ``tree.yaml``, keyed by node."""
    parts: dict[str, list[pl.DataFrame]] = {name: [] for name in TREE.variables}
    for history, answer in policy.answers.items():
        node = pl.lit(''.join(f'{step}/' for step in history)) + pl.col('outcome')
        for variable, rows in parts.items():
            rows.append(answer.primal(variable).with_columns(node=node).drop('outcome'))
    return {name: pl.concat(rows) for name, rows in parts.items()}


def pinned(case: Instance, policy: Policy, solver_name: str = 'highs') -> sps.types.Result:
    """``tree.yaml`` with every variable held at *policy*'s schedule: both bounds read one parameter per variable."""
    spec = TREE.to_dict()
    for name, variable in spec['variables'].items():
        spec['parameters'][f'{name}_pin'] = {'dims': variable['dims']}
        variable['bounds'] = {'lower': f'{name}_pin', 'upper': f'{name}_pin'}
    pins = {f'{name}_pin': table for name, table in schedule(policy).items()}
    return sps.solve(spec, tree(case, 0, case.level_initial) | pins, solver_name=solver_name)


def checks(case: Instance, run: Run, truth: float) -> None:
    """Each check against the whole model's optimum *truth*, printed."""
    lower, upper = run.bounds[-1]
    print(f'final bounds        lower {lower:.4f}  upper {upper:.4f}  whole model {truth:.4f}')
    held = sum(low <= truth + 1e-6 * truth and up >= truth - 1e-6 * truth for low, up in run.bounds)
    print(f'every step          {held} of {len(run.bounds)} steps bracket the whole model')
    first = (FIRST,)
    rest = true_cost(case, 0, [run.policy.levels[first]])[0]
    print(
        f'first stage         leaves {run.policy.levels[first]:.4f}, which costs {run.policy.spent[first] + rest:.4f}'
    )
    excess = []
    for stage, cuts in enumerate(run.cuts[:-1]):
        levels = cuts['level'].to_list()
        for level, true in zip(levels, true_cost(case, stage, levels), strict=True):
            excess.append(cuts.select((pl.col('const') + pl.col('slope') * level).max()).item() - true)
    print(f'cuts                {len(excess)} cuts, at most {max(excess):.4f} above the true cost')
    with pinned(case, run.policy) as fixed:
        print(f'schedule            pinned in the whole model: {fixed.status}, cost {fixed.objective:.4f}')


# --8<-- [end:checks]


def report(case: Instance, run: Run) -> None:
    """What *run* reached, against the same problem solved whole on its scenario tree."""
    with sps.solve(TREE, tree(case, 0, case.level_initial)) as whole:
        truth = whole.objective
    lower, _ = run.bounds[-1]
    print(f'\ndecomposed: {lower:.4f} in {len(run.bounds)} steps')
    print(f'extensive:  {truth:.4f} over {len(case.outcomes) ** (len(case.load) - 1)} inflow paths')
    print(f'difference: {abs(lower - truth):.4f}')
    print(f'cuts per stage: {", ".join(str(table.height) for table in run.cuts)}')
    for stage, seen in enumerate(run.metrics):
        print(f'stage {stage} took {seen.solver_instances} solver instance(s) in {seen.solves} solves')


#: The phases [`Metrics`][specsolve.types.Metrics] counts as building a model, including an update's build work.
BUILDING = ('load', 'tidy', 'attach', 'build', 'handoff')
#: The column naming the largest model's size, its sign spelled out for the linter.
SIZE = 'rows \u00d7 cols'


def timed(label: str, stages: int, seconds: float, metrics: list[sps.types.Metrics]) -> dict[str, object]:
    """One row of the timings table: *metrics* summed over every model a run built, against its wall *seconds*."""
    phases = pl.concat(seen.phases for seen in metrics).group_by('phase').agg(pl.col('seconds').sum())
    spent = dict(phases.iter_rows())
    build = sum(spent[phase] for phase in BUILDING)
    other = sum(spent.values()) - build - spent['solve']
    largest = max(metrics, key=lambda seen: seen.rows * seen.columns)
    return {
        'size': stages,
        'run': label,
        SIZE: f'{largest.rows} \u00d7 {largest.columns}',
        'models': len(metrics),
        'solves': sum(seen.solves for seen in metrics),
        'build': build,
        'solve': spent['solve'],
        'other specsolve': other,
        'outside specsolve': seconds - build - spent['solve'] - other,
        'total': seconds,
    }


def once(stages: int, options: dict[str, object]) -> list[dict[str, object]]:
    """The whole model and the loop on seed 0 with *stages* stages, each timed from its specs to its answer."""
    case = instance(0, stages)
    start = time.perf_counter()
    with sps.solve(TREE, tree(case, 0, case.level_initial), solver_options=options) as whole:
        rows = [timed('whole model', stages, time.perf_counter() - start, [whole.metrics])]
    start = time.perf_counter()
    with contextlib.redirect_stdout(io.StringIO()):
        run = sddp(case, solver_options=options)
    return [*rows, timed('SDDP', stages, time.perf_counter() - start, run.metrics)]


def ladder(sizes: list[int], repeats: int) -> None:
    """Time each size *repeats* times after one warm-up, and write the medians to ``timings.md``.

    The minimum and maximum of each cell are printed, not written.
    """
    load = os.getloadavg()[0]
    options = {'threads': 1}
    cells = []
    for stages in sizes:
        once(stages, options)
        runs = pl.concat(pl.DataFrame(once(stages, options)) for _ in range(repeats))
        timed_columns = ['build', 'solve', 'other specsolve', 'outside specsolve', 'total']
        keys = ['size', 'run', SIZE, 'models', 'solves']
        spread = runs.group_by(keys, maintain_order=True).agg(
            *(pl.col(c).min().alias(f'{c} min') for c in timed_columns),
            *(pl.col(c).max().alias(f'{c} max') for c in timed_columns),
        )
        print(spread)
        cells.append(runs.group_by(keys, maintain_order=True).agg(pl.col(c).median() for c in timed_columns))
    table = pl.concat(cells)
    commit = subprocess.run(['git', 'rev-parse', '--short', 'HEAD'], cwd=HERE, capture_output=True, text=True)
    lines = [
        '| ' + ' | '.join(table.columns) + ' |',
        '|' + '---|' * len(table.columns),
        *(
            '| ' + ' | '.join(f'{v:.3f}' if isinstance(v, float) else str(v) for v in row) + ' |'
            for row in table.iter_rows()
        ),
        '',
        f'Seed 0, size = stages. Commit `{commit.stdout.strip()}`, HiGHS with `threads=1` on both sides, '
        f'median of {repeats} runs after one warm-up, load average {load:.2f} at the start.',
    ]
    (HERE / 'timings.md').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines))


def main() -> None:
    """``run.py`` prints the example; ``run.py --timings`` times the ladder and writes ``timings.md``."""
    parser = argparse.ArgumentParser()
    parser.add_argument('--timings', action='store_true')
    parser.add_argument('--sizes', type=int, nargs='+', default=[3, 4, 5, 6, 7, 8])
    parser.add_argument('--repeats', type=int, default=5)
    arguments = parser.parse_args()
    if arguments.timings:
        ladder(arguments.sizes, arguments.repeats)
        return
    case = instance(0)
    report(case, sddp(case))


if __name__ == '__main__':
    main()
