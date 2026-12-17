"""Head kill matrix: for each mutant, which holdings the kept units already take, and which candidates kill the rest.

python runner2.py --tree <repo> --mutants mutants_head.json --cov cov_head.db --units units_head.json
    --forced forced.json --out results_head.jsonl --workers N [--only ids.json] [--exclude-tests ids.json]

A holding of mutant m is m itself, (m, solver) for each solver a covering test runs it on, and (m, lane) for each
lane. Stage A: for each holding group (a solver, a lane), the covering tests of forced units in that group run with
-x, skipping a group a failure already settled. Stage B: every covering test of a candidate unit in a group stage A
left unkilled runs without -x, so each candidate kill is recorded. One line per mutant: the groups, which stage-A
test settled each group, and every failed candidate test.
"""

import argparse
import json
import os
import re
import sys
import tempfile
import threading
import time
from pathlib import Path
from queue import Queue

sys.path.insert(0, str(Path(__file__).parent))
from runner import contexts_by_line, copy_tree  # noqa: E402
from runner import run_one  # noqa: E402

SOLVERS = ('gurobi', 'xpress', 'highs')


def unit_of(test: str) -> str:
    m = re.match(r'tests/test_frozen\.py::Test\w+::test_a_case_gives_what_its_file_states\[(.+?)/(.+)\]$', test)
    if m:
        return f'tests/frozen/{m.group(1)}.yaml::{m.group(2)}'
    return test.split('[', 1)[0]


def groups_of(test: str, unit: dict) -> set[str]:
    params = test.split('[', 1)[1] if '[' in test else ''
    if unit.get('kind') == 'case':
        solver = unit.get('solver', 'highs')
        lanes = {'relational', 'linopy'} if unit.get('both') else {'relational'}
    else:
        tokens = set(re.split(r'[^a-z0-9]+', params.lower()))
        named = [s for s in SOLVERS if s in tokens]
        solver = named[0] if named else 'highs'
        lanes = {'relational', 'linopy'} if unit.get('lane_linopy') else {'relational'}
    return {f'solver:{solver}', *(f'lane:{lane}' for lane in lanes)}


def main() -> None:
    ap = argparse.ArgumentParser()
    for flag in ('--tree', '--mutants', '--cov', '--units', '--forced', '--out'):
        ap.add_argument(flag, required=True)
    ap.add_argument('--workers', type=int, default=2)
    ap.add_argument('--only')
    ap.add_argument('--exclude-tests')
    ap.add_argument('--python', default=sys.executable)
    ap.add_argument('--timeout', type=int, default=1800)
    ap.add_argument('--workdir')
    a = ap.parse_args()

    units = {u['unit']: u for u in json.load(open(a.units))}
    forced = set(json.load(open(a.forced)))
    mutants = json.load(open(a.mutants))
    if a.only:
        order = json.load(open(a.only))
        by_id = {m['id']: m for m in mutants}
        mutants = [by_id[i] for i in order if i in by_id]
    done = set()
    if os.path.exists(a.out):
        done = {json.loads(line)['id'] for line in open(a.out) if line.strip()}
    mutants = [m for m in mutants if m['id'] not in done]
    lines = contexts_by_line(a.cov, a.tree)
    excluded = set(json.load(open(a.exclude_tests))) if a.exclude_tests else set()
    queue: Queue = Queue()
    for m in mutants:
        tests = sorted(t for t in lines.get((m['file'], m['line']), ()) if t and t not in excluded)
        queue.put((m, tests))
    total, finished, lock = queue.qsize(), [0], threading.Lock()
    print(f'{total} to run, {len(done)} already done', flush=True)
    work = Path(a.workdir or tempfile.mkdtemp(prefix='mut2-', dir=Path(__file__).parent))

    def worker(i: int) -> None:
        wdir = work / f'w{i}'
        if not wdir.exists():
            copy_tree(a.tree, wdir)
        while True:
            try:
                m, tests = queue.get_nowait()
            except Exception:
                return
            t0 = time.time()
            groups: dict[str, set[str]] = {}
            for t in tests:
                u = units.get(unit_of(t), {})
                for g in groups_of(t, u):
                    groups.setdefault(g, set()).add(t)
            settled: dict[str, str] = {}
            for g in sorted(groups, key=lambda g: (g != 'solver:highs', g != 'lane:relational', g)):
                if g in settled:
                    continue
                kept = sorted(t for t in groups[g] if unit_of(t) in forced)
                if not kept:
                    continue
                r = run_one(wdir, a.python, m, kept, True, a.timeout)
                failed = list(r.get('failed', {})) + [f'collect:{k}' for k in r.get('collect', {})]
                if failed:
                    hit = failed[0]
                    hit_groups = groups_of(hit, units.get(unit_of(hit), {})) if not hit.startswith('collect:') else {g}
                    for h in hit_groups | {g}:
                        settled.setdefault(h, hit)
            open_groups = [g for g in groups if g not in settled]
            candidates = sorted({t for g in open_groups for t in groups[g] if unit_of(t) not in forced})
            b = run_one(wdir, a.python, m, candidates, False, a.timeout) if candidates else {}
            row = {
                'id': m['id'],
                'groups': sorted(groups),
                'settled': settled,
                'open': sorted(open_groups),
                'asked_b': len(candidates),
                'failed_b': sorted(b.get('failed', {})),
                'collect_b': b.get('collect', {}),
                'status_b': b.get('status'),
                'seconds': round(time.time() - t0, 1),
            }
            with lock:
                with open(a.out, 'a') as f:
                    f.write(json.dumps(row) + '\n')
                finished[0] += 1
                if finished[0] % 25 == 0:
                    print(f'{finished[0]}/{total}', time.strftime('%H:%M:%S'), flush=True)

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(a.workers)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    print('finished', flush=True)


if __name__ == '__main__':
    main()
