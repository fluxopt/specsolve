"""A process that measures cells for one checkout, one request per line on stdin.

    python -m bench.ab.worker --tree <checkout> [--op solve|update|bare] [--focus module:Class.method] [--memory]

Each request is a JSON line ``{"cell": <id>, "fingerprint": <path or null>}``, and each
answer one JSON line: the seconds, the peak resident memory of the process, the
model's size and, where asked, a digest of what the build or the solve
produced. With ``--op update`` a measurement is one cell's steps on a model the
worker keeps between measurements, and its seconds and phases are per step
(`bench.ab.updates`). With ``--op bare`` it is the same steps made by a script
that changes the loaded solver in place (`bench.ab.bare`). The numbers behind the digest are saved at the path, so that two
digests that differ can be compared number by number. The first request for a cell builds it once off the
clock, so every timed build is a warm one. With ``--memory`` nothing runs off
the clock, and the peak is that of a process asked once.

Runs under whichever ``specsolve`` is first on ``PYTHONPATH``, which is how
[`bench.ab.compare`][] points it at one checkout or the other, and refuses to
start where that is not the checkout named by ``--tree``.

``--focus`` puts the clock on one function instead of the whole build: the
seconds spent inside it, summed over its calls and counting nested calls once.
It is patched where it is defined, so a caller that imported the name before
the patch is not seen. Work a function only plans, a ``LazyFrame`` it returns,
is counted where the plan is collected, not inside it.
"""

from __future__ import annotations

import argparse
import functools
import gc
import hashlib
import importlib
import json
import resource
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

import specsolve as sps
from bench.ab import bare, updates
from bench.ab.grid import Cell, cell
from bench.arms.specsolve import _tables


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--tree', type=Path, required=True)
    parser.add_argument('--op', choices=('build', 'solve', 'update', 'bare'), default='build')
    parser.add_argument('--focus')
    parser.add_argument('--memory', action='store_true')
    args = parser.parse_args()

    loaded = Path(sps.__file__).resolve()
    if not loaded.is_relative_to(args.tree.resolve()):
        raise SystemExit(f'specsolve was imported from {loaded}, not from the checkout under test {args.tree}')

    run = {'build': _build, 'solve': _solve, 'update': _update, 'bare': _bare}[args.op]
    named = updates.update_cell if args.op in ('update', 'bare') else cell
    clock = _Clock(args.focus) if args.focus else None
    warm: set[str] = set()
    for line in sys.stdin:
        request = json.loads(line)
        try:
            record = _measure(
                named(request['cell']), run, clock, warm, memory=args.memory, fingerprint=request['fingerprint']
            )
        except Exception as e:  # one cell that fails must not end the run of every cell after it
            record = {'error': f'{type(e).__name__}: {e}'.splitlines()[0]}
        print(json.dumps(record), flush=True)


def _measure(
    target: Cell | updates.UpdateCell,
    run: Any,
    clock: _Clock | None,
    warm: set[str],
    *,
    memory: bool,
    fingerprint: str | None,
) -> dict[str, Any]:
    """One timed run of *target*, after a run off the clock the first time this process sees it.

    A full collection runs just before the clock starts. Otherwise a pass over
    every earlier cell's garbage lands in whichever timed run crosses the
    threshold, and both sides of a cell rarely cross it at the same place.

    With *memory* there is no run off the clock. ``ru_maxrss`` never falls, so
    the peak would be of both runs, and higher or lower with the moment the
    first run's garbage was collected.
    """
    if not memory and target.id not in warm:
        run(target)
        warm.add(target.id)
    if clock:
        clock.reset()
    gc.collect()
    start = time.perf_counter()
    out = run(target)
    seconds = getattr(out, 'seconds', None) or time.perf_counter() - start
    steps = getattr(out, 'steps', 1)
    return {
        'seconds': (clock.seconds if clock else seconds) / steps,
        'calls': clock.calls if clock else None,
        'total_seconds': seconds / steps,
        'loads': getattr(out, 'loads', None),
        'outside_seconds': getattr(out, 'outside', None),
        'own_solve_seconds': getattr(out, 'own_solve', None),
        'iterations': getattr(out, 'iterations', None),
        'peak_mb': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
        'phases': out.phases,
        **out.sizes,
        'fingerprint': _saved(out.numbers(), fingerprint) if fingerprint else None,
    }


class _Clock:
    """The seconds spent inside the function *dotted* names (``module:Qual.name``), over every call."""

    def __init__(self, dotted: str) -> None:
        module_name, _, qualname = dotted.partition(':')
        owner: Any = importlib.import_module(module_name)
        *path, name = qualname.split('.')
        for part in path:
            owner = getattr(owner, part)
        raw = vars(owner).get(name) if isinstance(owner, type) else getattr(owner, name, None)
        if raw is None:
            raise SystemExit(f'{dotted}: no such function in this checkout')
        func = raw.__func__ if isinstance(raw, (staticmethod, classmethod)) else raw
        self.depth = 0
        self.reset()

        @functools.wraps(func)
        def timed(*a: Any, **kw: Any) -> Any:
            self.depth += 1
            start = time.perf_counter()
            try:
                return func(*a, **kw)
            finally:
                self.depth -= 1
                if self.depth == 0:
                    self.seconds += time.perf_counter() - start
                    self.calls += 1

        setattr(owner, name, type(raw)(timed) if isinstance(raw, (staticmethod, classmethod)) else timed)

    def reset(self) -> None:
        self.seconds = 0.0
        self.calls = 0


def _column(table: Any, spellings: tuple[str, ...]) -> Any:
    """The column one of *spellings* names, bare or under ``specsolve_``: the refs an A/B compares spell it as their time did."""
    return table[next(name for s in spellings for name in (s, f'specsolve_{s}') if name in table.columns)]


def _dense_cost(tables: Any) -> np.ndarray:
    """The objective's linear coefficient per column, zero for a column in no term."""
    cost = np.zeros(tables.column_count)
    cost[_column(tables.obj, ('col',)).to_numpy()] = _column(tables.obj, ('coeff', 'coefficient')).to_numpy()
    return cost


class _Built:
    """A built model's size, the seconds its build spent in each phase, and its numbers as its fingerprint."""

    def __init__(self, model: sps.Model) -> None:
        self.model = model
        metrics = model.metrics()
        self.sizes = {'columns': metrics.columns, 'rows': metrics.rows}
        self.phases = _clocked(metrics)

    def numbers(self) -> dict[str, np.ndarray]:
        """The fields two builds of one model are held to."""
        tables = _tables(self.model)
        #: Each field's spellings, oldest first; the first keys the fingerprint, so two refs compare.
        fields = (
            ('matrix', ('coeff', 'coefficient')),
            ('cols', ('lb',)),
            ('cols', ('ub',)),
            ('quad', ('coeff', 'coefficient')),
            ('rows', ('row',)),
            ('rows', ('constant',)),
        )
        return {
            'structure': np.frombuffer(tables.structure, dtype=np.uint8),
            'objective_constant': np.array([tables.objective_constant], dtype=np.float64),
            'cost': _dense_cost(tables),
            **{f'{table}.{names[0]}': _column(getattr(tables, table), names).to_numpy() for table, names in fields},
        }


class _Solved:
    """A solve's status and objective as its fingerprint, and its model's size and seconds in each phase."""

    def __init__(self, result: sps.Result, metrics: Any) -> None:
        self.result = result
        self.sizes = {'columns': metrics.columns, 'rows': metrics.rows}
        self.phases = _clocked(metrics)

    def numbers(self) -> dict[str, np.ndarray]:
        return {'status': np.array([self.result.status]), 'objective': np.array([self.result.objective])}


def _saved(numbers: dict[str, np.ndarray], path: str) -> str:
    """*numbers* saved at *path*, and their digest."""
    np.savez(path, **numbers)
    digest = hashlib.sha256()
    for name, array in numbers.items():
        digest.update(name.encode())
        digest.update(np.ascontiguousarray(array).tobytes())
    return digest.hexdigest()


def _build(target: Cell) -> _Built:
    return _Built(sps.build(target.spec, target.sources))


def _solve(target: Cell) -> _Solved:
    result = sps.solve(target.spec, target.sources, solver_name='highs')
    assert result.metrics is not None, 'a solve hands back what it took'
    return _Solved(result, result.metrics)


#: The standing model of the update cell a worker is on, kept between its measurements so every step continues the last;
#: moving to another cell closes it, so a worker holds one model at a time.
_STANDING: dict[str, _Standing] = {}


class _Standing:
    """An update cell's model, the sources it was built from, and the next step its change takes."""

    def __init__(self, target: updates.UpdateCell) -> None:
        self.sources = target.model.sources(target.size)
        self.model = sps.build(target.model.spec, self.sources)
        self.model.solve(solver_name=target.solver, solver_options=updates.SOLVERS[target.solver]).close()
        self.step = 0


class _Updated:
    """What one measurement of an update cell took per step: its phases, and the share of its steps that loaded a new solver.

    The fingerprint is the last step's status and objective, so a change that
    solves another model differs.
    """

    def __init__(
        self, standing: _Standing, laps: Any, steps: int, loads: int, status: str, objective: float, iterations: int
    ) -> None:
        metrics = standing.model.metrics()
        self.sizes = {'columns': metrics.columns, 'rows': metrics.rows}
        self.steps = steps
        self.loads = loads / steps
        self.phases = {
            phase: seconds / steps
            for phase, seconds in laps.group_by('phase', maintain_order=True).agg(pl.col('seconds').sum()).iter_rows()
            if seconds
        }
        self.outside = sum(s for phase, s in self.phases.items() if phase != 'solve')
        inside = laps.filter(phase='solve', step='solver').get_column('seconds')
        self.own_solve = self.phases['solve'] - inside.sum() / steps if inside.len() else None
        self.iterations = iterations / steps
        self._last = (status, objective)

    def numbers(self) -> dict[str, np.ndarray]:
        return {'status': np.array([self._last[0]]), 'objective': np.array([self._last[1]])}


def _update(target: updates.UpdateCell) -> _Updated:
    """*target*'s steps on its standing model, each an update, a solve and the readback a loop takes before its next step."""
    if target.id not in _STANDING:
        for done in _STANDING.values():
            done.model.close()
        _STANDING.clear()
        _STANDING[target.id] = _Standing(target)
    standing = _STANDING[target.id]
    model, change, read = standing.model, target.model.changes[target.change], target.model.read
    laps_before, loads_before = model.timings().height, model.metrics().solver_instances
    status, objective, iterations = '', float('nan'), 0
    for _ in range(target.steps):
        model.update(change(standing.sources, standing.step))
        with model.solve(solver_name=target.solver, solver_options=updates.SOLVERS[target.solver]) as result:
            status, objective = result.status, result.objective
            result.primal(read)
        iterations += _ITERATIONS[target.solver](model._solver.handle)
        standing.step += 1
    loads = model.metrics().solver_instances - loads_before
    laps = model.timings().slice(laps_before)
    return _Updated(standing, laps, target.steps, loads, status, objective, iterations)


#: The simplex iterations the last solve took, read off each solver's native model.
_ITERATIONS = {
    'highs': lambda native: int(native.getInfo().simplex_iteration_count),
    'gurobi': lambda native: int(native.IterCount),
}


class _ScriptStanding:
    """An update cell's script: the solver it changes in place, the specsolve model it takes each step's numbers from, and where each row and column of that model's last build lands in the solver."""

    def __init__(self, target: updates.UpdateCell) -> None:
        self.sources = target.model.sources(target.size)
        self.model = sps.build(target.model.spec, self.sources)
        self.built = self.model._built
        self.script = bare.SCRIPTS[target.solver](self.built.tables)
        self.script.solve()
        self.rows_at = np.arange(self.built.tables.row_count, dtype=np.int64)
        self.columns_at = np.arange(self.built.tables.column_count, dtype=np.int64)
        self.step = 0

    def plans(self, change: Any, steps: int) -> list[bare.Plan]:
        """The next *steps* steps' plans, each from the build specsolve makes of its data and the one before it."""
        planned = []
        for _ in range(steps):
            self.model.update(change(self.sources, self.step))
            now = self.model._built
            step, self.rows_at, self.columns_at = bare.plan(
                self.built, now, self.rows_at, self.columns_at, self.script.infinity
            )
            planned.append(step)
            self.built = now
            self.step += 1
        return planned


class _Scripted:
    """What one measurement of a script took per step: its calls before the solve, the solve, and the iterations."""

    def __init__(
        self, sizes: dict[str, int], steps: int, outside: float, inside: float, iterations: int, last: tuple[str, float]
    ) -> None:
        self.sizes = sizes
        self.steps = steps
        self.seconds = outside + inside
        self.outside = outside / steps
        self.iterations = iterations / steps
        self.phases = {'update': outside / steps, 'solve': inside / steps}
        self._last = last

    def numbers(self) -> dict[str, np.ndarray]:
        return {'status': np.array([self._last[0]]), 'objective': np.array([self._last[1]])}


#: The script of the update cell a worker is on, kept between its measurements as `_STANDING` keeps a model.
_SCRIPTED: dict[str, _ScriptStanding] = {}


def _bare(target: updates.UpdateCell) -> _Scripted:
    """*target*'s steps made by its script: every step planned off the clock, then each step's calls and its solve timed."""
    if target.id not in _SCRIPTED:
        _SCRIPTED.clear()
        _SCRIPTED[target.id] = _ScriptStanding(target)
    standing = _SCRIPTED[target.id]
    planned = standing.plans(target.model.changes[target.change], target.steps)
    script, outside, inside, iterations, last = standing.script, 0.0, 0.0, 0, ('', float('nan'))
    gc.collect()
    for step in planned:
        start = time.perf_counter()
        script.apply(step)
        applied = time.perf_counter()
        last = script.solve()
        inside += time.perf_counter() - applied
        outside += applied - start
        iterations += script.iterations()
    tables = standing.built.tables
    sizes = {'columns': tables.column_count, 'rows': tables.row_count}
    return _Scripted(sizes, target.steps, outside, inside, iterations, last)


def _clocked(metrics: Any) -> dict[str, float]:
    """The seconds of each phase *metrics* entered; one it never entered is left out, as [`phase_table`][bench.ab.compare.phase_table] expects."""
    return {phase: seconds for phase, seconds in metrics.phases.iter_rows() if seconds}


if __name__ == '__main__':
    main()
