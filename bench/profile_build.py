"""Attribute build wall time to the queries that spend it.

Wraps ``LazyFrame.collect`` and ``pl.collect_all`` and tags every collection
with the build step that issued it, so the output is a ranked list of queries.
A build step is a lap of the build, as ``Model.timings()`` names it, or the
attach, so the entries built at once share one step, and a collect of several
plans splits its time evenly among them.

    pixi run -e bench python -m bench.profile_build dispatch l
    pixi run -e bench python -m bench.profile_build transport m

The wrapper adds overhead per call, so read the shares, not the seconds.
"""

from __future__ import annotations

import argparse
import collections
import time
from pathlib import Path
from typing import Any

from bench import cases as bench_cases

#: What a collection is attributed to, as ``(module path, owner or None, name)``
#: — a method on the class that owns it, or a module-level function. A build
#: lap's step names it, and anything else the function's own name.
STEPS = (
    ('specsolve._engine.assembly', 'Assembly', '_timed'),
    ('specsolve._engine.attaching', None, 'attach'),
)


def _instrument(timings: dict[Any, list[float]], phase: dict[str, str]) -> None:
    """Tag each collection with the build step that issued it.

    A query is identified by its flattened plan — the same role the SQL text
    plays in a statement-level profiler.
    """
    import importlib

    import polars as pl

    original_collect, original_collect_all = pl.LazyFrame.collect, pl.collect_all

    def tallied(plans, elapsed):
        for plan in plans:
            key = (phase['now'], ' '.join(plan.explain(optimized=False).split())[:88])
            tally = timings.setdefault(key, [0.0, 0])
            tally[0] += elapsed / len(plans)
            tally[1] += 1

    def collect(self, *args, **kwargs):
        started = time.perf_counter()
        try:
            return original_collect(self, *args, **kwargs)
        finally:
            tallied([self], time.perf_counter() - started)

    def collect_all(plans, *args, **kwargs):
        plans, started = list(plans), time.perf_counter()
        try:
            return original_collect_all(plans, *args, **kwargs)
        finally:
            if plans:
                tallied(plans, time.perf_counter() - started)

    pl.LazyFrame.collect = collect
    pl.collect_all = collect_all

    for module_path, class_name, name in STEPS:
        module = importlib.import_module(module_path)
        owner = module if class_name is None else getattr(module, class_name)
        original_step = getattr(owner, name)

        def wrap(step, label):
            def wrapper(*args, **kwargs):
                lap = args[1] if label is None else label
                previous, phase['now'] = phase['now'], lap
                try:
                    return step(*args, **kwargs)
                finally:
                    phase['now'] = previous

            return wrapper

        label = None if name == '_timed' else f'{class_name}.{name}' if class_name else name
        setattr(owner, name, wrap(original_step, label))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('case', choices=sorted(bench_cases.CASES))
    parser.add_argument('size', help='a rung of the case ladder, e.g. xs s m l')
    parser.add_argument('--top', type=int, default=12, help='queries to list')
    args = parser.parse_args()

    timings: dict[Any, list[float]] = {}
    phase = {'now': 'setup'}
    _instrument(timings, phase)

    import specsolve as sps

    case = bench_cases.CASES[args.case]
    shape = case.shape(args.size)
    sources = case.data(shape)

    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        started = time.perf_counter()
        with sps.build(case.spec_path(shape), sources) as model:
            build = time.perf_counter() - started
            phase['now'] = 'emit'
            started = time.perf_counter()
            model.write(Path(tmp) / 'model.lp')
            emit = time.perf_counter() - started

    print(f'\n{args.case}/{args.size}: build {build:.2f}s, emit {emit:.2f}s')
    print('(instrumented — read the shares, not the seconds)\n')

    by_step: dict[str, list[float]] = collections.defaultdict(lambda: [0.0, 0])
    for (step, _), (elapsed, calls) in timings.items():
        by_step[step][0] += elapsed
        by_step[step][1] += calls
    total = sum(v[0] for v in by_step.values()) or 1.0

    print(f'{"step":24} {"seconds":>8} {"share":>7} {"calls":>7}')
    for step, (elapsed, calls) in sorted(by_step.items(), key=lambda kv: -kv[1][0]):
        print(f'{step:24} {elapsed:8.2f} {100 * elapsed / total:6.0f}% {calls:7d}')

    print(f'\ntop {args.top} queries')
    ranked = sorted(timings.items(), key=lambda kv: -kv[1][0])[: args.top]
    for (step, sql), (elapsed, calls) in ranked:
        print(f'  {elapsed:6.2f}s {100 * elapsed / total:4.0f}%  n={calls:<4d} [{step}]\n      {sql}')


if __name__ == '__main__':
    main()
