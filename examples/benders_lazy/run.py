"""Benders decomposition with lazy constraints: one branch-and-bound search over an integer master.

    pixi run python examples/benders_lazy/run.py
    pixi run python examples/benders_lazy/run.py --timings

The master builds capacity in whole modules, so it is a mixed-integer model.
It is solved once: ``lazy=`` hands each incumbent the search finds to a
``Cuts``, which solves the subproblem at that capacity and returns the rows
that cut the incumbent off, and Gurobi adds them during the same search.

``monolith.yaml`` is the problem in one plan, the oracle; ``master.yaml``
holds the modules, the capacity and the two cut families; the subproblem is
``../benders/sub.yaml``. A cut is data: a new label of ``cut`` or ``fcut``
and its rows of the two parameter tables.

The page docs/howto/cuts-during-a-search.md runs the sections marked below.
``--timings`` times three runs at a ladder of sizes, the whole model, the
re-solve loop of examples/benders and one ``lazy=`` search, and writes the
table the page includes to ``timings.md``.
"""

from __future__ import annotations

import argparse
import os
import statistics
import subprocess
import time
from dataclasses import dataclass, field
from importlib.metadata import version
from pathlib import Path

import numpy as np
import polars as pl
from mathspec import to_spec

import specsolve as sps

HERE = Path(__file__).parent
SUB = to_spec(HERE.parent / 'benders' / 'sub.yaml')
MASTER = to_spec(HERE / 'master.yaml')
MONOLITH = HERE / 'monolith.yaml'


# --8<-- [start:instance]
def instance(seed: int, size: int = 4) -> dict[str, pl.DataFrame]:
    """*size* snapshots and two generators, drawn from *seed*: wind is cheap to run and rarely there, gas always there and dear."""
    rng = np.random.default_rng(seed)
    snapshots, generators = list(range(size)), ['wind', 'gas']
    wind = rng.uniform(0.05, 1.0, len(snapshots))
    return {
        'snapshot': pl.DataFrame({'snapshot': snapshots}),
        'generator': pl.DataFrame({'generator': generators}),
        'invest': pl.DataFrame({'generator': generators, 'value': [rng.uniform(30, 90), rng.uniform(20, 60)]}),
        'module': pl.DataFrame({'generator': generators, 'value': [float(rng.integers(10, 25)), 20.0]}),
        'cost': pl.DataFrame({'generator': generators, 'value': [0.0, rng.uniform(15, 40)]}),
        'load': pl.DataFrame({'snapshot': snapshots, 'value': rng.uniform(30, 110, len(snapshots)).round(1)}),
        'avail': pl.DataFrame(
            {
                'snapshot': [s for s in snapshots for _ in generators],
                'generator': generators * len(snapshots),
                'value': [v for w in wind for v in (round(w, 2), 1.0)],
            }
        ),
    }


# --8<-- [end:instance]

# --8<-- [start:cuts]
#: HiGHS fixes its threads at a process's first solve, so only ``--timings``, a process of its own, sets one.
HIGHS: dict[str, object] = {}
#: ``MIPGap: 0`` for an exact optimum, one thread for one search on every machine.
GUROBI = {'MIPGap': 0.0, 'Threads': 1}

EMPTY = {
    'cut': [],
    'fcut': [],
    'cut_const': pl.DataFrame(schema={'cut': pl.Int64, 'value': pl.Float64}),
    'cut_slope': pl.DataFrame(schema={'cut': pl.Int64, 'generator': pl.String, 'value': pl.Float64}),
    'fcut_const': pl.DataFrame(schema={'fcut': pl.Int64, 'value': pl.Float64}),
    'fcut_slope': pl.DataFrame(schema={'fcut': pl.Int64, 'generator': pl.String, 'value': pl.Float64}),
}


def declared(spec, sources: dict[str, pl.DataFrame], **extra) -> dict[str, object]:
    """The part of *sources* *spec* declares, plus *extra*."""
    known = {**spec.parameters, **spec.dimensions}
    return {name: table for name, table in {**sources, **extra}.items() if name in known}


def times(prices: pl.DataFrame, data: pl.DataFrame, by: str | None) -> pl.DataFrame:
    """*prices* times *data* on their shared dimensions, summed onto *by*, or onto one number where *by* is ``None``."""
    on = [column for column in prices.columns if column in data.columns and column != 'value']
    terms = prices.join(data, on=on).select(
        pl.exclude('value', 'value_right'), (pl.col('value') * pl.col('value_right')).alias('value')
    )
    if by is None:
        return terms.select(pl.col('value').sum())
    return terms.group_by(by).agg(pl.col('value').sum()).sort(by)


@dataclass
class Incumbent:
    """One incumbent the master's search found, and what the hook did with it."""

    objective: float
    #: The search's bound when it found this incumbent, ``None`` before it proved one.
    bound: float | None
    capacity: pl.DataFrame
    #: ``optimality`` or ``feasibility`` for the cut returned, ``accepted`` for none.
    kind: str
    #: What building and operating this capacity costs, ``inf`` where it cannot be operated.
    upper: float


@dataclass
class Cuts:
    """The function the search calls: the subproblem solved at each incumbent's capacity, and the cut that rules it out."""

    sources: dict[str, pl.DataFrame]
    sub: sps.types.Model
    incumbents: list[Incumbent] = field(default_factory=list)
    returned: dict[str, list[pl.DataFrame]] = field(default_factory=dict)

    def __call__(self, incumbent: sps.types.Result) -> dict[str, object]:
        """The rows that cut *incumbent* off: an optimality cut off the prices, a feasibility cut off ``dual_ray``, or none."""
        capacity = incumbent.primal('cap').select('generator', 'value')
        theta = incumbent.primal('theta')['value'].item()
        answer = self.sub.update({'cap_hat': capacity}).solve(solver_options=HIGHS)
        if answer.has_primal:
            slope = times(answer.dual('capacity'), self.sources['avail'], 'generator')
            here = times(slope, capacity, None).item()
            upper = times(capacity, self.sources['invest'], None).item() + answer.objective
            kind = 'accepted' if theta >= answer.objective - 1e-6 * max(1.0, answer.objective) else 'optimality'
            rows = self.cut('cut', answer.objective - here, slope) if kind == 'optimality' else {}
        else:
            slope = times(answer.dual_ray('capacity'), self.sources['avail'], 'generator')
            against = -times(answer.dual_ray('balance'), self.sources['load'], None).item()
            upper, kind = float('inf'), 'feasibility'
            rows = self.cut('fcut', against, slope)
        self.incumbents.append(Incumbent(incumbent.objective, incumbent.record.dual_bound, capacity, kind, upper))
        return rows

    def cut(self, family: str, constant: float, slope: pl.DataFrame) -> dict[str, object]:
        """One new label of *family*, and its rows of the family's two parameter tables."""
        label = len(self.returned.get(f'{family}_const', []))
        rows = {
            family: [label],
            f'{family}_const': pl.DataFrame({family: [label], 'value': [constant]}),
            f'{family}_slope': slope.select(pl.lit(label, dtype=pl.Int64).alias(family), 'generator', 'value'),
        }
        for name in (f'{family}_const', f'{family}_slope'):
            self.returned.setdefault(name, []).append(rows[name])
        return rows

    def tables(self) -> dict[str, pl.DataFrame]:
        """Every cut returned, per parameter table."""
        return {name: pl.concat(self.returned[name]) if name in self.returned else EMPTY[name] for name in EMPTY}


# --8<-- [end:cuts]


# --8<-- [start:solve]
@dataclass
class Decomposed:
    """What one lazy solve of the master gave."""

    objective: float
    capacity: pl.DataFrame
    incumbents: list[Incumbent]
    #: Per cut family that gained rows, the coordinates added.
    lazy_rows: dict[str, pl.DataFrame]
    cuts: dict[str, pl.DataFrame]
    #: The subproblem's and the master's clocks and counters, over the whole run.
    spent: list[sps.types.Metrics]


def decompose(sources: dict[str, pl.DataFrame]) -> Decomposed:
    """The master solved once, a ``Cuts`` as its lazy function."""
    zero = sources['generator'].with_columns(value=pl.lit(0.0))
    with (
        sps.build(SUB, declared(SUB, sources, cap_hat=zero)) as sub,
        sps.build(MASTER, declared(MASTER, sources, **EMPTY)) as master,
    ):
        cuts = Cuts(sources, sub)
        answer = master.solve(solver_name='gurobi', solver_options=GUROBI, lazy=cuts)
        capacity = answer.primal('cap').select('generator', 'value')
        spent = [sub.metrics(), master.metrics()]
        return Decomposed(answer.objective, capacity, cuts.incumbents, dict(answer.lazy_rows), cuts.tables(), spent)


def report(found: Decomposed) -> None:
    """One line per incumbent, then the optimum."""
    for step, seen in enumerate(found.incumbents):
        bound = 'none yet' if seen.bound is None else f'{seen.bound:8.2f}'
        upper = 'undispatchable' if seen.upper == float('inf') else f'{seen.upper:.2f}'
        capacity = ', '.join(f'{g} {v:g}' for g, v in seen.capacity.iter_rows())
        print(
            f'{step:2}  {seen.kind:11}  objective {seen.objective:8.2f}  bound {bound:>8}  {capacity:18}  upper {upper}'
        )
    added = {name: table.height for name, table in found.lazy_rows.items()}
    print(f'\noptimum {found.objective:.2f} in one search: {len(found.incumbents)} incumbents, rows added {added}')


# --8<-- [end:solve]


# --8<-- [start:checks]
@dataclass
class Checks:
    """The decomposed answer against the whole model, solved once from the same sources."""

    truth: float
    decomposed: float
    #: The search's bound at each incumbent that had one.
    bounds: list[float]
    #: What each dispatchable incumbent costs to build and operate.
    uppers: list[float]
    #: What the decomposed capacity costs to build and operate.
    decision: float
    #: The operating cost at the whole model's capacity, and each optimality cut's estimate of it.
    operating: float
    estimates: list[float]
    #: Each feasibility cut's slack at the whole model's capacity, at least zero where it holds.
    slacks: list[float]


def checked(sources: dict[str, pl.DataFrame], found: Decomposed) -> Checks:
    """The whole model's optimum and capacity, and the decomposed run read against them."""
    with sps.solve(MONOLITH, sources) as whole:
        truth, capacity = whole.objective, whole.primal('cap').select('generator', 'value')

    def operated(at: pl.DataFrame) -> float:
        with sps.solve(SUB, declared(SUB, sources, cap_hat=at)) as answer:
            return answer.objective

    cuts = found.cuts
    used = times(cuts['cut_slope'], capacity, 'cut').join(cuts['cut_const'], on='cut')
    room = times(cuts['fcut_slope'], capacity, 'fcut').join(cuts['fcut_const'], on='fcut')
    return Checks(
        truth=truth,
        decomposed=found.objective,
        bounds=[seen.bound for seen in found.incumbents if seen.bound is not None],
        uppers=[seen.upper for seen in found.incumbents if seen.upper != float('inf')],
        decision=times(found.capacity, sources['invest'], None).item() + operated(found.capacity),
        operating=operated(capacity),
        estimates=used.select(pl.col('value') + pl.col('value_right'))['value'].to_list(),
        slacks=room.select(pl.col('value_right') - pl.col('value'))['value_right'].to_list(),
    )


# --8<-- [end:checks]


def resolve(sources: dict[str, pl.DataFrame]) -> Decomposed:
    """The re-solve loop of examples/benders with the same ``Cuts``: the master solved to its optimum, cut, and solved again."""
    zero = sources['generator'].with_columns(value=pl.lit(0.0))
    with (
        sps.build(SUB, declared(SUB, sources, cap_hat=zero)) as sub,
        sps.build(MASTER, declared(MASTER, sources, **EMPTY)) as master,
    ):
        cuts = Cuts(sources, sub)
        answer = master.solve(solver_name='gurobi', solver_options=GUROBI)
        while cuts(answer):
            tables = cuts.tables()
            labels = {'cut': tables['cut_const']['cut'].to_list(), 'fcut': tables['fcut_const']['fcut'].to_list()}
            answer = master.update({**tables, **labels}).solve(solver_name='gurobi', solver_options=GUROBI)
        capacity = answer.primal('cap').select('generator', 'value')
        spent = [sub.metrics(), master.metrics()]
        return Decomposed(answer.objective, capacity, cuts.incumbents, {}, cuts.tables(), spent)


def whole(sources: dict[str, pl.DataFrame]) -> list[sps.types.Metrics]:
    """The whole model solved once, its clocks and counters."""
    with sps.solve(MONOLITH, sources, solver_options=HIGHS) as answer:
        assert answer.metrics is not None, 'a solve records its metrics'
        return [answer.metrics]


RUNS = {
    'whole model': whole,
    're-solve loop': lambda sources: resolve(sources).spent,
    'one `lazy=` search': lambda sources: decompose(sources).spent,
}
BUILD = ('load', 'tidy', 'attach', 'build', 'handoff')
OTHER = ('readback', 'write', 'archive')
COLUMNS = ('build', 'solve', 'other specsolve', 'outside specsolve', 'total')


def timed(run, sources: dict[str, pl.DataFrame]) -> tuple[list[sps.types.Metrics], dict[str, float]]:
    """*run* on *sources*: its metrics, and its seconds per column, read off the models' clocks and one wall clock."""
    started = time.perf_counter()
    spent = run(sources)
    total = time.perf_counter() - started
    seconds = {
        'build': sum(getattr(m, f'{phase}_seconds') for m in spent for phase in BUILD),
        'solve': sum(m.solve_seconds for m in spent),
        'other specsolve': sum(getattr(m, f'{phase}_seconds') for m in spent for phase in OTHER),
    }
    return spent, {**seconds, 'outside specsolve': total - sum(seconds.values()), 'total': total}


def timings(sizes: list[int], repeats: int) -> str:
    """The table ``timings.md`` holds: each run at each size, each cell the median of *repeats* runs after one warm-up."""
    load = os.getloadavg()[0]
    lines = [
        '| snapshots | run | rows \N{MULTIPLICATION SIGN} cols | models | solves | ' + ' | '.join(COLUMNS) + ' |',
        '|---:|---|---:|---:|---:|' + '---:|' * len(COLUMNS),
    ]
    for size in sizes:
        sources = instance(0, size)
        for name, run in RUNS.items():
            timed(run, sources)
            seen = [timed(run, sources) for _ in range(repeats)]
            spent = seen[-1][0]
            largest = max(spent, key=lambda m: m.rows * m.columns)
            cells = [statistics.median(s[column] for _, s in seen) for column in COLUMNS]
            spread = ', '.join(
                f'{c} {min(s[c] for _, s in seen):.3f}-{max(s[c] for _, s in seen):.3f}' for c in COLUMNS
            )
            print(f'{size:>8} {name:20} min-max: {spread}', flush=True)
            lines.append(
                f'| {size:,} | {name} | {largest.rows:,} \N{MULTIPLICATION SIGN} {largest.columns:,} | {len(spent)} '
                f'| {sum(m.solves for m in spent)} | ' + ' | '.join(f'{cell:.3f}' for cell in cells) + ' |'
            )
    commit = subprocess.run(['git', 'rev-parse', '--short', 'HEAD'], capture_output=True, text=True, cwd=HERE).stdout
    lines.append('')
    lines.append(
        f'Seed 0 at commit `{commit.strip()}`; HiGHS {version("highspy")} for the whole model and the subproblem, '
        f'Gurobi {version("gurobipy")} for the master, one thread each; the median of {repeats} runs after one '
        f'warm-up; load average {load:.2f} at the start.'
    )
    return '\n'.join(lines) + '\n'


def main() -> None:
    """The lazy solve of seed 0, against the same problem solved in one plan."""
    sources = instance(0)
    found = decompose(sources)
    report(found)
    seen = checked(sources, found)
    print(f'\nthe whole model: {seen.truth:.2f}, difference {abs(seen.decomposed - seen.truth):.1e}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--timings', action='store_true', help='time the ladder and write timings.md')
    parser.add_argument('--sizes', type=int, nargs='+', default=[1_000, 4_000, 16_000, 64_000, 256_000, 1_024_000])
    parser.add_argument('--repeats', type=int, default=5)
    arguments = parser.parse_args()
    if arguments.timings:
        HIGHS['threads'] = 1
        (HERE / 'timings.md').write_text(timings(arguments.sizes, arguments.repeats))
    else:
        main()
