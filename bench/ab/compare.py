"""Is the new code faster than the old? An A/B of two git refs over every cell of the grid.

    pixi run -e bench python -m bench.ab.compare <base-ref> <head-ref> [--sizes tiny s below above pypsa]
        [--rounds 6] [--op build|solve|update|native] [--solver highs|gurobi] [--focus module:Class.method] [--memory] [-k <substring>] [--out ab.md]
        [--raw ab.parquet]

Each ref is checked out with ``git worktree add --detach``; nothing is
installed. Each round starts one worker process per side, with that checkout's
``src`` first on ``PYTHONPATH``, and measures every cell in it, warm. The sides
alternate ABBA so a drift in the machine falls on both. With ``--memory`` each
measurement is a fresh process that runs the operation once, and the verdict is
on its peak resident memory. The first round also saves what each side
produced: the built model's numbers, or a solve's status and objective. Where the two differ beyond
the last bits, the cell *differs* and fails however fast it is. ``--op update``
measures `bench.ab.updates` instead of the grid: one kind of change per cell,
each a few steps of ``update``, ``solve`` and readback on a model that stands
between them, timed per step. ``--op native`` takes the update cells that move
numbers alone and holds each side's update to the bare solver call for the
same change (`bench.ab.native`). ``--solver`` says which solver either of the
two updates. Where floats
differ only within ``LAST_BITS`` of themselves or of the largest number of their
array, the sums ran in another order: the cell keeps its verdict, marked *last bits*.

A cell's verdict is a two-sided t-test on the logs of its paired ratios: head
is *faster* or *slower* where the p-value passes Benjamini and Hochberg's
step-up over every cell of the run, which holds the share of chance among the
verdicts at 5%, and *no change* otherwise. The change printed is the median of
the paired ratios. The exit status is 1 where any cell is slower (or higher, with ``--memory``), differs or fails.

The table goes to stdout and ``--out`` in markdown, ready for a PR's
``<details>``. ``--raw`` writes every round's numbers as one long parquet
table (`raw`), from which the medians are taken. Measure on an idle machine:
the load averages before and after are printed in its header.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import os
import platform
import statistics
import subprocess
import sys
import tempfile
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import polars as pl
import pytest

from bench.ab.grid import SIZES, cell, ids
from bench.ab.native import GOAL, NATIVE_MODELS, SMALL_CHANGE, UPDATE_PHASES, goal
from bench.ab.updates import UPDATE_SIZES, native_ids, update_cell, update_ids
from bench.conftest import BENCH_LOCK, refuse_unless_idle, take_lock

if TYPE_CHECKING:
    from collections.abc import Iterator

ROOT = Path(__file__).resolve().parents[2]

#: The false discovery rate a run's verdicts hold: of the cells it calls faster or slower, the share chance may have made.
ALPHA = 0.05

#: The fewest rounds whose spread a t-test can estimate.
MIN_ROUNDS = 3

#: The difference within which two floats are one number summed in another order, relative to the larger of the two or
#: to the largest number of their array, whichever is greater.
LAST_BITS = 1e-12

#: The numbers about a whole cell that [`raw`][] keeps from each measurement, beside each phase's seconds.
RAW_METRICS = ('seconds', 'total_seconds', 'peak_mb', 'calls', 'columns', 'rows', 'loads', 'native', 'library')

#: The raw table's columns, so a run that measured nothing still writes a table that pools.
RAW_SCHEMA = {
    'base': pl.String,
    'head': pl.String,
    'op': pl.String,
    'cell': pl.String,
    'side': pl.String,
    'round': pl.Int64,
    'phase': pl.String,
    'metric': pl.String,
    'value': pl.Float64,
}


@dataclass
class Row:
    """One cell's measurements on both sides, and what they say."""

    cell: str
    base: list[dict[str, Any]] = field(default_factory=list)
    head: list[dict[str, Any]] = field(default_factory=list)
    error: str | None = None
    #: What the verdict is on: ``seconds``, or ``peak_mb`` for a claim about memory.
    metric: str = 'seconds'
    #: Whether both sides built one model: ``same``, ``last bits`` where some numbers differ within [`LAST_BITS`][], or ``different``.
    model: str = 'same'
    #: The p-value at or under which the verdict is *faster* or *slower*: [`ALPHA`][] alone, until [`judge`][] sets it from every row of the run.
    threshold: float = ALPHA

    @property
    def ratios(self) -> list[float]:
        m = self.metric
        return [h[m] / b[m] for b, h in zip(self.base, self.head, strict=True) if b[m] > 0]

    @property
    def phases(self) -> list[str]:
        """The phases either side clocked, in the order head ran them, then any only base has."""
        seen = [*self.head[0].get('phases', {}), *self.base[0].get('phases', {})] if self.base and self.head else []
        return list(dict.fromkeys(seen))

    def phase_ratios(self, phase: str) -> list[float]:
        """Head over base for *phase*, per paired round, where both sides clocked it above zero."""
        pairs = zip(self.base, self.head, strict=True)
        return [
            h['phases'][phase] / b['phases'][phase]
            for b, h in pairs
            if b.get('phases', {}).get(phase, 0) > 0 and phase in h.get('phases', {})
        ]

    @property
    def verdict(self) -> str:
        if self.error:
            return 'error'
        if self.model == 'different':
            return 'differs'
        if self.base[0]['calls'] == 0 and self.head[0]['calls'] == 0:
            return 'not reached'
        said = verdict(self.ratios, self.threshold)
        return {'faster': 'lower', 'slower': 'higher'}.get(said, said) if self.metric == 'peak_mb' else said


def verdict(ratios: list[float], threshold: float = ALPHA) -> str:
    """*faster* where the [`p_value`][] of *ratios* is at or under *threshold* and head is lower, *slower* where it is higher."""
    if p_value(ratios) > threshold:
        return 'no change'
    return 'faster' if statistics.fmean(math.log(r) for r in ratios) < 0 else 'slower'


def p_value(ratios: list[float]) -> float:
    """The two-sided p-value of a t-test that the mean log of *ratios* is zero: 1 where there are fewer than two."""
    logs = [math.log(r) for r in ratios]
    if len(logs) < 2:
        return 1.0
    mean, sd = statistics.fmean(logs), statistics.stdev(logs)
    if sd == 0:
        return 0.0 if mean else 1.0
    return _t_tail(abs(mean) / sd * math.sqrt(len(logs)), len(logs) - 1)


def _t_tail(t: float, df: int) -> float:
    """The chance that Student's t with *df* degrees of freedom lies beyond ±*t*.

    The closed forms of Abramowitz and Stegun 26.7.3 and 26.7.4, a finite
    series for each parity of *df*, so the harness needs no scipy.
    """
    theta = math.atan(t / math.sqrt(df))
    sin, cos2 = math.sin(theta), math.cos(theta) ** 2
    term, series = (math.cos(theta), 0.0) if df % 2 else (1.0, 0.0)
    for k in range(df % 2, df - 1, 2):
        series += term
        term *= cos2 * (k + 1) / (k + 2)
    inside = 2 / math.pi * (theta + sin * series) if df % 2 else sin * series
    return max(0.0, 1.0 - inside)


def threshold(p_values: list[float]) -> float:
    """The largest of *p_values* that Benjamini and Hochberg's step-up passes at [`ALPHA`][], or -1 where none does."""
    ranked = sorted(p_values)
    return max((p for i, p in enumerate(ranked, 1) if p <= ALPHA * i / len(ranked)), default=-1.0)


def judge(rows: list[Row]) -> None:
    """Set every row's threshold from the p-values of all of them, so a run of many cells holds its false discovery rate."""
    judged = [r for r in rows if r.verdict not in ('error', 'differs', 'not reached')]
    cutoff = threshold([p_value(r.ratios) for r in judged])
    for r in judged:
        r.threshold = cutoff


@contextmanager
def checkouts(*refs: str) -> Iterator[list[tuple[str, Path]]]:
    """Each of *refs* as its commit and a detached worktree, removed on exit."""
    out = []
    with tempfile.TemporaryDirectory(prefix='ab-') as tmp:
        try:
            for i, ref in enumerate(refs):
                sha = _git('rev-parse', '--verify', f'{ref}^{{commit}}')
                path = Path(tmp) / f'{i}-{sha[:8]}'
                _git('worktree', 'add', '--detach', '--quiet', str(path), sha)
                out.append((sha, path))
            yield out
        finally:
            for _, path in out:
                _git('worktree', 'remove', '--force', str(path))


def _git(*args: str) -> str:
    return subprocess.run(['git', *args], cwd=ROOT, check=True, capture_output=True, text=True).stdout.strip()


class Worker:
    """A worker process measuring cells against the ``specsolve`` in *tree*, until closed."""

    def __init__(self, tree: Path, *, op: str, focus: str | None, memory: bool = False, solver: str = 'highs') -> None:
        command = [sys.executable, '-m', 'bench.ab.worker', '--tree', str(tree), '--op', op, '--solver', solver]
        if focus:
            command += ['--focus', focus]
        if memory:
            command += ['--memory']
        env = {**os.environ, 'PYTHONPATH': os.pathsep.join([str(tree / 'src'), str(ROOT)])}
        self.stderr = tempfile.TemporaryFile(mode='w+')  # noqa: SIM115 — closed in close(), with the process
        self.process = subprocess.Popen(
            command, cwd=ROOT, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.stderr, text=True
        )

    def ask(self, cell_id: str, *, fingerprint: Path | None) -> dict[str, Any]:
        """One measurement of *cell_id*; raises with the cell's error, or the worker's last words where it died."""
        assert self.process.stdin and self.process.stdout
        try:
            request = {'cell': cell_id, 'fingerprint': None if fingerprint is None else str(fingerprint)}
            self.process.stdin.write(json.dumps(request) + '\n')
            self.process.stdin.flush()
        except BrokenPipeError:
            pass
        line = self.process.stdout.readline()
        if not line:
            self.process.wait()
            self.stderr.seek(0)
            said = self.stderr.read().strip().splitlines()
            raise RuntimeError(said[-1] if said else f'the worker exited {self.process.returncode}')
        answer = json.loads(line)
        if 'error' in answer:
            raise RuntimeError(answer['error'])
        return answer

    @property
    def alive(self) -> bool:
        return self.process.poll() is None

    def close(self) -> None:
        with contextlib.suppress(BrokenPipeError):
            self.process.communicate()
        self.stderr.close()


def compare(
    cells: list[str],
    base: Path,
    head: Path,
    *,
    rounds: int,
    op: str = 'build',
    focus: str | None = None,
    memory: bool = False,
    solver: str = 'highs',
) -> list[Row]:
    """Every cell of *cells* measured *rounds* times on each side, ABBA, the first round fingerprinted.

    Each round starts one fresh worker per side and runs every cell in it, so
    what a process brings to its timings falls in one round and the rounds stay
    independent, as the t-test needs. With *memory*, every measurement gets
    a fresh process instead, which runs the cell once, and the verdict is on
    its peak resident memory.
    """
    trees = {'base': base, 'head': head}
    rows = {c: Row(c, metric='peak_mb' if memory else 'seconds') for c in cells}
    with tempfile.TemporaryDirectory(prefix='ab-numbers-') as numbers:
        _rounds(rows, trees, Path(numbers), rounds=rounds, op=op, focus=focus, memory=memory, solver=solver)
    judge(list(rows.values()))
    return list(rows.values())


def _rounds(
    rows: dict[str, Row],
    trees: dict[str, Path],
    numbers: Path,
    *,
    rounds: int,
    op: str,
    focus: str | None,
    memory: bool,
    solver: str,
) -> None:
    """[`compare`][]'s rounds, the first saving each side's numbers under *numbers* and judging the model by them."""
    for i in range(rounds):
        workers = (
            {} if memory else {side: Worker(tree, op=op, focus=focus, solver=solver) for side, tree in trees.items()}
        )
        try:
            for row in rows.values():
                if row.error:
                    continue
                saved = {side: numbers / f'{row.cell}-{side}.npz' for side in trees} if i == 0 else {}
                try:
                    for side in ('base', 'head') if i % 2 == 0 else ('head', 'base'):
                        getattr(row, side).append(
                            _ask(workers, trees, side, row.cell, op, focus, saved.get(side), solver)
                        )
                except RuntimeError as e:
                    row.error = str(e)
                if saved and not row.error and row.base[0]['fingerprint'] != row.head[0]['fingerprint']:
                    row.model = 'last bits' if same_model(saved['base'], saved['head']) else 'different'
                if i == rounds - 1:
                    print(f'{row.cell:40} {row.verdict}', file=sys.stderr)
        finally:
            for w in workers.values():
                w.close()


def same_model(base: Path, head: Path) -> bool:
    """Whether two saved sets of numbers are one model: every name and shape alike, floats within [`LAST_BITS`][], the rest equal."""
    with np.load(base) as a, np.load(head) as b:
        if sorted(a.files) != sorted(b.files):
            return False
        for name in a.files:
            x, y = a[name], b[name]
            if x.shape != y.shape:
                return False
            if np.issubdtype(x.dtype, np.floating):
                if not np.allclose(x, y, rtol=LAST_BITS, atol=LAST_BITS * _largest(x, y), equal_nan=True):
                    return False
            elif not np.array_equal(x, y):
                return False
    return True


def _largest(*arrays: np.ndarray) -> float:
    """The largest finite magnitude in *arrays*, 0 where they hold none.

    A sum that cancels to near zero is off by the last bits of its terms, not of
    its result. The terms are not saved, so the largest number of the array
    stands in for them.
    """
    finite = [np.abs(a[np.isfinite(a)]) for a in arrays]
    return float(max((f.max() for f in finite if f.size), default=0.0))


def _ask(
    workers: dict[str, Worker],
    trees: dict[str, Path],
    side: str,
    cell_id: str,
    op: str,
    focus: str | None,
    fingerprint: Path | None,
    solver: str = 'highs',
) -> dict[str, Any]:
    """One measurement on *side*: in its worker for the round, or in a process of its own where there is none.

    A process of its own is a memory run's, and runs the cell once. A worker
    that died on a cell is replaced, so the cells after it are still measured.
    """
    if side not in workers:
        own = Worker(trees[side], op=op, focus=focus, memory=True, solver=solver)
        try:
            return own.ask(cell_id, fingerprint=fingerprint)
        finally:
            own.close()
    if not workers[side].alive:
        workers[side].close()
        workers[side] = Worker(trees[side], op=op, focus=focus, solver=solver)
    return workers[side].ask(cell_id, fingerprint=fingerprint)


def raw(rows: list[Row], *, base: str, head: str, op: str) -> pl.DataFrame:
    """Every number each round measured, one row per number, long as `bench.tidy`'s table is.

    The medians [`table`][] prints are taken from these, so pooling two runs of
    one pair of commits is a concat. ``round`` pairs a base number with the head
    number measured beside it. ``phase`` is empty for a number about the whole
    cell. A number a measurement did not produce is an absent row, never a null.
    """
    out = []
    for r in rows:
        for side in ('base', 'head'):
            for i, x in enumerate(getattr(r, side)):
                key = {'base': base, 'head': head, 'op': op, 'cell': r.cell, 'side': side, 'round': i}
                out += [{**key, 'phase': '', 'metric': m, 'value': x[m]} for m in RAW_METRICS if x.get(m) is not None]
                out += [{**key, 'phase': p, 'metric': 'seconds', 'value': s} for p, s in x.get('phases', {}).items()]
    return pl.DataFrame(out, schema=RAW_SCHEMA)


def table(rows: list[Row], header: list[str], *, memory: bool = False) -> str:
    """The rows as markdown, with *header* lines above, and below them a count of verdicts and how many chance may have made."""
    unit, scale = ('MB', 1.0) if memory else ('ms', 1e3)
    loads = any(r.base and r.base[0].get('loads') is not None for r in rows)
    solver = ' new solver per step, base · head |' if loads else ''
    lines = [
        *header,
        '',
        f'| cell | columns | rows | base {unit} | head {unit} | change | head lower in | verdict |{solver}',
        '|---|--:|--:|--:|--:|--:|--:|---|' + ('--:|' if loads else ''),
    ]
    for r in rows:
        if r.error:
            lines.append(f'| `{r.cell}` | | | | | | | error: {r.error} |')
            continue
        b = r.base[0]
        change = statistics.median(r.ratios) - 1 if r.ratios else 0.0
        lines.append(
            f'| `{r.cell}` | {b["columns"] or ""} | {b["rows"] or ""} '
            f'| {statistics.median(x[r.metric] for x in r.base) * scale:.3g} '
            f'| {statistics.median(x[r.metric] for x in r.head) * scale:.3g} '
            f'| {change:+.1%} | {sum(x < 1 for x in r.ratios)}/{len(r.ratios)} | {r.verdict}'
            + (' · last bits |' if r.model == 'last bits' else ' |')
            + (f' {b["loads"]:.2g} · {r.head[0]["loads"]:.2g} |' if loads else '')
        )
    lines += ['', *_discoveries([r.verdict for r in rows], 'cells')]
    lines[-1] += (
        ' A cell left at *no change* may still have moved less than its rounds can tell: re-run it with `-k` and more rounds.'
    )

    if not memory:
        lines += native_table(rows) + phase_table(rows)
    return '\n'.join(lines)


def native_table(rows: list[Row]) -> list[str]:
    """Each side's update against the bare solver call for the same change, or nothing where no cell took one.

    The update is the tidy, attach, build and handoff; the solve and the
    readback are left out. What it takes beyond the bare call is split into
    more time inside the library, a costlier choice of call, and specsolve's own.
    """
    measured = [r for r in rows if not r.error and r.base and r.base[0].get('native') is not None]
    if not measured:
        return []
    lines = [
        '',
        f'The update without solve and readback, against the bare solver call with its arrays ready. The goal is {GOAL:g} times that call, or {_ms(SMALL_CHANGE)} ms where that is more. '
        "*Extra library* is head's time inside the solver's library beyond the bare call, *own* the rest of head's update.",
        '',
        '| cell | bare call ms | goal ms | base ms | head ms | base, times bare | head, times bare | extra library ms | own ms | goal |',
        '|---|--:|--:|--:|--:|--:|--:|--:|--:|---|',
    ]
    for r in measured:
        bare = statistics.median(x['native'] for x in [*r.base, *r.head])
        base, head = (statistics.median(_update_seconds(x) for x in side) for side in (r.base, r.head))
        inside = [x['library'] for x in r.head if x['library'] is not None]
        library = statistics.median(inside) if inside else None
        lines.append(
            f'| `{r.cell}` | {_ms(bare)} | {_ms(goal(bare))} | {_ms(base)} | {_ms(head)} '
            f'| {base / bare:.3g} | {head / bare:.3g} | {_ms(None if library is None else library - bare)} '
            f'| {_ms(None if library is None else head - library)} | {"met" if head <= goal(bare) else "missed"} |'
        )
    return lines


def _update_seconds(run: dict[str, Any]) -> float:
    return sum(run['phases'].get(phase, 0.0) for phase in UPDATE_PHASES)


def phase_table(rows: list[Row]) -> list[str]:
    """Each cell's seconds per phase on both sides, so a slower cell says which phase moved.

    A phase one side never clocked, as a base older than a phase has none of
    it, reads ``—`` there and takes no verdict. The verdicts here are for
    reading: the exit status is the totals'.
    """
    measured = [r for r in rows if not r.error and r.phases]
    if not measured:
        return []
    lines = [
        '',
        "Where the time went: each phase's median ms, its median paired ratio and its verdict, as above.",
        '',
        '| cell | phase | base ms | head ms | change | head lower in | verdict |',
        '|---|---|--:|--:|--:|--:|---|',
    ]
    entries = [
        (r.cell, phase, _phase_median(r.base, phase), _phase_median(r.head, phase), r.phase_ratios(phase))
        for r in measured
        for phase in r.phases
    ]
    cutoff = threshold([p_value(ratios) for _, _, base, head, ratios in entries if base and head and ratios])
    said: list[str] = []
    for cell_id, phase, base, head, ratios in entries:
        if base is None or head is None or not ratios:
            lines.append(f'| `{cell_id}` | {phase} | {_ms(base)} | {_ms(head)} | | | — |')
            continue
        said.append(verdict(ratios, cutoff))
        lines.append(
            f'| `{cell_id}` | {phase} | {_ms(base)} | {_ms(head)} | {statistics.median(ratios) - 1:+.1%} '
            f'| {sum(x < 1 for x in ratios)}/{len(ratios)} | {said[-1]} |'
        )
    return [*lines, '', *_discoveries(said, 'phases')] if said else lines


def _discoveries(said: list[str], noun: str) -> list[str]:
    """The verdicts counted, and how many of those that moved chance may have made, so a lone verdict is not read as a finding."""
    counts = {v: said.count(v) for v in dict.fromkeys(said)}
    moved = sum(v in ('faster', 'slower', 'lower', 'higher') for v in said)
    return [
        ', '.join(f'{n} {v}' for v, n in counts.items())
        + f'. The verdicts hold the false discovery rate at {ALPHA:.0%} over these {len(said)} {noun}: '
        f'of the {moved} that moved, about {ALPHA * moved:.1f} may be chance.'
    ]


def _phase_median(runs: list[dict[str, Any]], phase: str) -> float | None:
    """The median seconds *runs* spent in *phase*, or None where none of them clocked it."""
    spent = [run['phases'][phase] for run in runs if phase in run.get('phases', {})]
    return statistics.median(spent) if spent else None


def _ms(seconds: float | None) -> str:
    return '—' if seconds is None else f'{seconds * 1e3:.3g}'


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('base')
    parser.add_argument('head')
    parser.add_argument(
        '--sizes',
        nargs='+',
        choices=[*SIZES, 'pypsa'],
        help='tiny s below above by default; tiny s with --op update or native',
    )
    parser.add_argument('--rounds', type=int, default=6)
    parser.add_argument('--op', choices=('build', 'solve', 'update', 'native'), default='build')
    parser.add_argument(
        '--solver', choices=tuple(NATIVE_MODELS), default='highs', help='the solver that --op update and native update'
    )
    parser.add_argument('--focus', help='module:Qual.name of one function, to time it alone')
    parser.add_argument(
        '--memory', action='store_true', help='the verdict on peak memory, a fresh process and one run per measurement'
    )
    parser.add_argument('-k', dest='select', help='only the cells whose id contains this')
    parser.add_argument('--out', type=Path, help='the report as markdown, for the PR')
    parser.add_argument('--raw', type=Path, help="every round's numbers as one long parquet table")
    parser.add_argument('--i-know-another-is-running', dest='shared', action='store_true')
    args = parser.parse_args()
    if args.rounds < MIN_ROUNDS:
        parser.error(f'a t-test needs {MIN_ROUNDS} rounds to estimate their spread, not {args.rounds}')
    if not args.shared:
        try:
            take_lock(BENCH_LOCK)
            refuse_unless_idle(os.getloadavg()[0], os.cpu_count() or 1)
        except pytest.UsageError as e:
            raise SystemExit(str(e)) from None
    try:
        _run(args)
    finally:
        if not args.shared:
            BENCH_LOCK.unlink(missing_ok=True)


def _run(args: argparse.Namespace) -> None:
    updating = args.op in ('update', 'native')
    named = {'update': update_ids, 'native': native_ids}.get(args.op, ids)
    sizes = args.sizes or (list(UPDATE_SIZES) if updating else ['tiny', 's', 'below', 'above'])
    selected = [c for c in named(sizes) if not args.select or args.select in c]
    if args.op == 'solve':
        selected = [c for c in selected if cell(c).solvable]
    for c in selected:
        update_cell(c) if updating else cell(c)
    before = os.getloadavg()
    with checkouts(args.base, args.head) as ((base_sha, base), (head_sha, head)):
        rows = compare(
            selected,
            base,
            head,
            rounds=args.rounds,
            op=args.op,
            focus=args.focus,
            memory=args.memory,
            solver=args.solver,
        )
    after = os.getloadavg()

    if args.memory:
        counted = f'the peak resident memory of a fresh process that ran `sps.{args.op}` once'
    elif updating:
        counted = (
            f'one step of `Model.update`, `solve` in {args.solver} on one thread and reading back the objective and one variable, '
            'averaged over a measurement of several steps, warm, a fresh process per side per round'
        )
    elif args.focus:
        counted = f'`{args.focus}`, summed over its calls, warm, a fresh process per side per round'
    else:
        counted = f'`sps.{args.op}` wall time, warm, a fresh process per side per round'
    header = [
        f'A/B: base `{args.base}` (`{base_sha[:8]}`) against head `{args.head}` (`{head_sha[:8]}`).',
        f'What is counted: {counted}; {args.rounds} rounds per side, ABBA. '
        'The values are medians; the change is the median paired ratio.',
        f'Machine: {os.cpu_count()} cores, {platform.python_version()}, polars {pl.__version__}; '
        f'load average {before[0]:.2f} before, {after[0]:.2f} after.',
    ]
    report = table(rows, header, memory=args.memory)
    print(report)
    if args.out:
        args.out.write_text(report + '\n')
    if args.raw:
        raw(rows, base=base_sha, head=head_sha, op=args.op).write_parquet(args.raw)
    sys.exit(any(r.verdict in ('slower', 'higher', 'differs', 'error') for r in rows))


if __name__ == '__main__':
    main()
