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
import itertools
import math
import os
import random
import statistics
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
    every = [(label[path], snapshot) for path, _, _ in nodes for snapshot in SNAPSHOTS]
    return {
        'node': list(label.values()),
        'snapshot': SNAPSHOTS,
        'node.parent': pl.DataFrame(
            {'node': [label[p] for p in children], 'parent': [label[p[:-1]] for p in children]}
        ),
        'probability': pl.DataFrame({'node': list(label.values()), 'value': [p for _, p, _ in nodes]}),
        'load': pl.DataFrame(every, schema=['node', 'snapshot'], orient='row').with_columns(
            value=pl.Series([v for _, _, stage in nodes for v in case.load[stage]])
        ),
        'inflow': pl.DataFrame(every, schema=['node', 'snapshot'], orient='row').with_columns(
            value=pl.Series([v for path, _, _ in nodes for v in inflows[path[-1]]])
        ),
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
class Pass(NamedTuple):
    """What one forward pass along some inflow paths found."""

    lower: float
    costs: list[float]
    levels: dict[tuple[str, ...], float]
    spent: dict[tuple[str, ...], float]
    answers: dict[tuple[str, ...], sps.types.Result]


def sampled(case: Instance, draw: random.Random, count: int) -> list[tuple[str, ...]]:
    """*count* inflow paths, each stage's outcome drawn by its probability."""
    stages = [outcomes(case, stage) for stage in range(len(case.load))]
    return [
        tuple(draw.choices(list(drawn), weights=[p for p, _ in drawn.values()])[0] for drawn in stages)
        for _ in range(count)
    ]


def forward(
    case: Instance,
    models: list[sps.types.Model],
    paths: list[tuple[str, ...]],
    solver_name: str = 'highs',
    solver_options: dict[str, object] | None = None,
) -> Pass:
    """Each of *paths*, each stage deciding from its cuts and handing on the level its outcome leaves.

    A stage solves every outcome at once, so paths that share a history share
    its solve. The first stage's objective, ``theta`` included, is the lower
    bound. A path's cost is what its stages spend along it.
    """
    levels: dict[tuple[str, ...], float] = {}
    spent: dict[tuple[str, ...], float] = {}
    answers: dict[tuple[str, ...], sps.types.Result] = {}
    for path in paths:
        level = case.level_initial
        for stage, model in enumerate(models):
            history = path[:stage]
            if history not in answers:
                model.update({'level_initial': scalar(level)})
                answers[history] = answer = model.solve(solver_name=solver_name, solver_options=solver_options)
                handed = dict(answer.primal('level_end').iter_rows())
                for name, cost in answer.evaluate('spend').iter_rows():
                    levels[(*history, name)], spent[(*history, name)] = handed[name], cost
            level = levels[path[: stage + 1]]
    costs = [sum(spent[path[: stage + 1]] for stage in range(len(path))) for path in paths]
    return Pass(answers[()].objective, costs, levels, spent, answers)


# --8<-- [end:forward]


# --8<-- [start:sddp]
class Run(NamedTuple):
    """What the decomposition reached: its lower bounds, its sampled costs and the cuts each stage holds."""

    lower: list[float]
    sampled: list[tuple[float, float]]
    cuts: list[dict[str, object]]
    trials: list[list[float]]
    metrics: list[sps.types.Metrics]


def sddp(
    case: Instance,
    solver_name: str = 'highs',
    solver_options: dict[str, object] | None = None,
    seed: int = 0,
    paths: int = 3,
) -> Run:
    """The loop: follow a few sampled paths forward, add cuts at their levels backward, until the lower bound stalls.

    The backward pass runs last stage first, so the cut a stage receives
    already prices the cuts the stage after it received this iteration. The
    loop stops once five steps in a row have raised the lower bound by no
    more than a millionth, or after 200 steps.
    """
    stages = len(case.load)
    draw = random.Random(seed)
    models = [sps.build(STAGE, stage_sources(case, stage)) for stage in range(stages)]
    cuts = [no_cuts() for _ in range(stages)]
    trials: list[list[float]] = [[] for _ in range(stages)]
    lower, costs = [], []
    for step in range(200):
        walked = forward(case, models, sampled(case, draw, paths), solver_name, solver_options)
        lower.append(walked.lower)
        costs.append((statistics.fmean(walked.costs), statistics.stdev(walked.costs)))
        print(f'step {step:>3}  lower {walked.lower:12.4f}  sampled cost {costs[-1][0]:12.4f} ± {costs[-1][1]:10.4f}')
        if step >= 5 and lower[-1] - lower[-6] <= 1e-6 * abs(lower[-1]):
            break
        for stage in reversed(range(stages - 1)):
            for level in sorted({level for path, level in walked.levels.items() if len(path) == stage + 1}):
                cuts[stage] = appended(cuts[stage], *cut_at(models[stage + 1], level, solver_name, solver_options))
                trials[stage].append(level)
            models[stage].update(cuts[stage])
    metrics = [model.metrics() for model in models]
    for model in models:
        model.close()
    return Run(lower, costs, cuts, trials, metrics)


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


def every_path(case: Instance) -> list[tuple[str, ...]]:
    return list(itertools.product(*(list(outcomes(case, stage)) for stage in range(len(case.load)))))


def probability(case: Instance, path: tuple[str, ...]) -> float:
    return math.prod(outcomes(case, stage)[name][0] for stage, name in enumerate(path))


def priced(case: Instance, run: Run, solver_name: str = 'highs') -> tuple[Pass, float]:
    """The policy *run*'s cuts make, over every inflow path: the pass, and its expected cost, an upper bound."""
    models = [sps.build(STAGE, stage_sources(case, stage) | run.cuts[stage]) for stage in range(len(case.load))]
    paths = every_path(case)
    walked = forward(case, models, paths, solver_name)
    for model in models:
        model.close()
    return walked, sum(probability(case, path) * cost for path, cost in zip(paths, walked.costs, strict=True))


def cut_table(run: Run, stage: int) -> pl.DataFrame:
    """Stage *stage*'s cuts as ``(cut, level, const, slope)``, *level* the one each was taken at."""
    cuts = run.cuts[stage]
    return (
        cuts['cut_const']
        .join(cuts['cut_slope'], on='cut', suffix='_slope')
        .select('cut', pl.Series('level', run.trials[stage], dtype=pl.Float64), const='value', slope='value_slope')
    )


def schedule(walked: Pass) -> dict[str, pl.DataFrame]:
    """Every node's dispatch on *walked*'s paths, one table per variable of ``tree.yaml``, keyed by node."""
    parts: dict[str, list[pl.DataFrame]] = {name: [] for name in TREE.variables}
    for history, answer in walked.answers.items():
        node = pl.lit(''.join(f'{step}/' for step in history)) + pl.col('outcome')
        for variable, rows in parts.items():
            rows.append(answer.primal(variable).with_columns(node=node).drop('outcome'))
    return {name: pl.concat(rows) for name, rows in parts.items()}


def pinned(case: Instance, walked: Pass, solver_name: str = 'highs') -> sps.types.Result:
    """``tree.yaml`` with every variable held at *walked*'s schedule: both bounds read one parameter per variable."""
    spec = TREE.to_dict()
    for name, variable in spec['variables'].items():
        spec['parameters'][f'{name}_pin'] = {'dims': variable['dims']}
        variable['bounds'] = {'lower': f'{name}_pin', 'upper': f'{name}_pin'}
    pins = {f'{name}_pin': table for name, table in schedule(walked).items()}
    return sps.solve(spec, tree(case, 0, case.level_initial) | pins, solver_name=solver_name)


def checks(case: Instance, run: Run, truth: float) -> None:
    """Each check against the whole model's optimum *truth*, printed."""
    print(f'final lower bound   {run.lower[-1]:.4f}  whole model {truth:.4f}  gap {1 - run.lower[-1] / truth:.2e}')
    held = sum(lower <= truth + 1e-6 * truth for lower in run.lower)
    print(f'every step          {held} of {len(run.lower)} lower bounds at or below the whole model')
    walked, upper = priced(case, run)
    first = (FIRST,)
    rest = true_cost(case, 0, [walked.levels[first]])[0]
    print(f'first stage         leaves {walked.levels[first]:.4f}, which costs {walked.spent[first] + rest:.4f}')
    excess = []
    for stage in range(len(case.load) - 1):
        cuts = cut_table(run, stage)
        levels = cuts['level'].to_list()
        for level, true in zip(levels, true_cost(case, stage, levels), strict=True):
            excess.append(cuts.select((pl.col('const') + pl.col('slope') * level).max()).item() - true)
    print(f'cuts                {len(excess)} cuts, at most {max(excess):.4f} above the true cost')
    print(f'every path          the policy costs {upper:.4f} in expectation')
    with pinned(case, walked) as fixed:
        print(f'schedule            pinned in the whole model: {fixed.status}, cost {fixed.objective:.4f}')


# --8<-- [end:checks]


def report(case: Instance, run: Run, steps: bool = False) -> None:
    """What *run* reached, against the same problem solved whole on its scenario tree.

    Without *steps* it prints only what holds whichever HiGHS solves it: two
    versions may leave another of several equal levels, and then the cuts differ.
    """
    with sps.solve(TREE, tree(case, 0, case.level_initial)) as whole:
        truth = whole.objective
    print(f'decomposed: lower bound {run.lower[-1]:.4f}')
    print(f'extensive:  {truth:.4f} over {len(case.outcomes) ** (len(case.load) - 1)} inflow paths')
    print(f'difference: {abs(run.lower[-1] - truth):.4f}')
    if not steps:
        return
    print(f'\n{len(run.lower)} steps')
    print(f'cuts per stage: {", ".join(str(len(cuts["cut"])) for cuts in run.cuts)}')
    for stage, seen in enumerate(run.metrics):
        print(f'stage {stage} took {seen.solver_instances} solver instance(s) in {seen.solves} solves')


#: The phases [`Metrics`][specsolve.types.Metrics] counts as building a model, including an update's build work.
BUILDING = ('load', 'tidy', 'attach', 'build', 'handoff')
#: The column naming the largest model's size, its sign spelled out for the linter.
SIZE = 'rows \u00d7 cols'


#: The largest scenario tree the ladder builds whole; above it the row records the node count instead.
MOST_NODES = 100_000


def timed(
    label: str, stages: int, seconds: float, metrics: list[sps.types.Metrics], objective: float, steps: int | None
) -> dict[str, object]:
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
        'steps': steps,
        'objective': objective,
        'build': build,
        'solve': spent['solve'],
        'other specsolve': other,
        'outside specsolve': seconds - build - spent['solve'] - other,
        'total': seconds,
    }


def once(stages: int, options: dict[str, object]) -> list[dict[str, object]]:
    """The whole model, where it fits, and the loop on seed 0 with *stages* stages, each timed from spec to answer."""
    case = instance(0, stages)
    nodes = (3**stages - 1) // 2
    if nodes > MOST_NODES:
        rows = [{'size': stages, 'run': 'whole model', SIZE: f'not built: {nodes} nodes'}]
    else:
        start = time.perf_counter()
        with sps.solve(TREE, tree(case, 0, case.level_initial), solver_options=options) as whole:
            seconds = time.perf_counter() - start
            rows = [timed('whole model', stages, seconds, [whole.metrics], whole.objective, None)]
    start = time.perf_counter()
    with contextlib.redirect_stdout(io.StringIO()):
        run = sddp(case, solver_options=options)
    seconds = time.perf_counter() - start
    return [*rows, timed('SDDP', stages, seconds, run.metrics, run.lower[-1], len(run.lower))]


def ladder(sizes: list[int], repeats: int) -> None:
    """Time each size *repeats* times after one warm-up, and write the medians to ``timings.md``.

    The minimum and maximum of each cell are printed, not written.
    """
    load = os.getloadavg()[0]
    options = {'threads': 1}
    keys = ['size', 'run', SIZE, 'models', 'solves', 'steps', 'objective']
    timed_columns = ['build', 'solve', 'other specsolve', 'outside specsolve', 'total']
    cells = []
    for stages in sizes:
        once(stages, options)
        runs = pl.concat((pl.DataFrame(once(stages, options)) for _ in range(repeats)), how='diagonal_relaxed')
        print(
            runs.group_by(keys, maintain_order=True).agg(
                *(pl.col(c).min().alias(f'{c} min') for c in timed_columns),
                *(pl.col(c).max().alias(f'{c} max') for c in timed_columns),
            )
        )
        cells.append(runs.group_by(keys, maintain_order=True).agg(pl.col(c).median() for c in timed_columns))
    table = pl.concat(cells, how='diagonal_relaxed').select(*keys, *timed_columns)
    commit = subprocess.run(['git', 'rev-parse', '--short', 'HEAD'], cwd=HERE, capture_output=True, text=True)

    def cell(value: object) -> str:
        if value is None:
            return '\u2014'
        return f'{value:.3f}' if isinstance(value, float) else str(value)

    lines = [
        '| ' + ' | '.join(table.columns) + ' |',
        '|' + '---|' * len(table.columns),
        *('| ' + ' | '.join(cell(v) for v in row) + ' |' for row in table.iter_rows()),
        '',
        f'Seed 0, size = stages, 3 sampled paths per step. Commit `{commit.stdout.strip()}`, HiGHS with '
        f'`threads=1` on both sides, median of {repeats} runs after one warm-up, load average {load:.2f} at the start.',
    ]
    (HERE / 'timings.md').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines))


def main() -> None:
    """``run.py`` prints the example, ``--steps`` its steps too; ``--timings`` writes the ladder to ``timings.md``."""
    parser = argparse.ArgumentParser()
    parser.add_argument('--steps', action='store_true')
    parser.add_argument('--timings', action='store_true')
    parser.add_argument('--sizes', type=int, nargs='+', default=[5, 7, 9, 11, 13])
    parser.add_argument('--repeats', type=int, default=5)
    arguments = parser.parse_args()
    if arguments.timings:
        ladder(arguments.sizes, arguments.repeats)
        return
    case = instance(0)
    with contextlib.nullcontext() if arguments.steps else contextlib.redirect_stdout(io.StringIO()):
        run = sddp(case)
    report(case, run, arguments.steps)


if __name__ == '__main__':
    main()
