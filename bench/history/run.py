"""Time every materialised A/B cell at each commit in commits.csv. Resumable.

    pixi run -e bench python bench/history/run.py [--passes 2] [--timed 2] [--seed 2071]

Each pass visits the commits in a shuffled order, one worker process per
commit, which builds each cell once off the clock and then `--timed` times
against that commit's own `src/`, taken with `git archive`. A commit whose
pyproject pins mathspec 0.4 runs with mathspec 0.4.0 first on its path, from
`bench/.cache/history/mathspec-0.4.0`. Every answer is appended to
`bench/.cache/history/measurements.jsonl`, and a (pass, commit) already there
is skipped.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import platform
import random
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CACHE = ROOT / 'bench' / '.cache' / 'history'
MEASUREMENTS = CACHE / 'measurements.jsonl'
MATHSPEC_04 = CACHE / 'mathspec-0.4.0'


def tree(sha: str) -> Path:
    """The `src/` of commit *sha*, extracted once under the cache."""
    d = CACHE / 'trees' / sha
    if not (d / 'src' / 'specsolve').exists():
        d.mkdir(parents=True, exist_ok=True)
        archive = subprocess.run(
            ['git', '-C', str(ROOT), 'archive', sha, 'src'], check=True, capture_output=True
        ).stdout
        subprocess.run(['tar', '-x', '-C', str(d)], input=archive, check=True)
    return d


def host() -> dict:
    """The machine and the harness commit, written once beside the measurements."""
    cpuinfo = Path('/proc/cpuinfo')
    lines = cpuinfo.read_text().splitlines() if cpuinfo.exists() else []
    return {
        'platform': platform.platform(),
        'cpus': os.cpu_count(),
        'cpu': next((line.split(':', 1)[1].strip() for line in lines if line.startswith('model name')), None),
        'mem_gb': round(os.sysconf('SC_PAGE_SIZE') * os.sysconf('SC_PHYS_PAGES') / 2**30, 1),
        'polars': __import__('polars').__version__,
        'harness_commit': subprocess.run(
            ['git', '-C', str(ROOT), 'rev-parse', 'HEAD'], capture_output=True, text=True
        ).stdout.strip(),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--passes', type=int, default=2)
    ap.add_argument('--timed', type=int, default=2)
    ap.add_argument('--seed', type=int, default=2071)
    args = ap.parse_args()

    with (HERE / 'commits.csv').open() as f:
        commits = list(csv.DictReader(f))
    cells = list(json.loads((CACHE / 'cells' / 'manifest.json').read_text()))
    if any(c['mathspec_pin'].startswith('>=0.4') for c in commits) and not (MATHSPEC_04 / 'mathspec').exists():
        raise SystemExit(f'pip install --no-deps --target {MATHSPEC_04} mathspec==0.4.0')
    if not (CACHE / 'host.json').exists():
        (CACHE / 'host.json').write_text(json.dumps(host(), indent=1))
    done = set()
    if MEASUREMENTS.exists():
        done = {(r['pass'], r['sha']) for r in map(json.loads, MEASUREMENTS.read_text().splitlines())}

    rng = random.Random(args.seed)
    for p in range(1, args.passes + 1):
        order = commits[:]
        rng.shuffle(order)
        for commit in order:
            sha = commit['sha']
            if (p, sha) in done:
                continue
            overlay = commit['mathspec_pin'].startswith('>=0.4')
            d = tree(sha)
            path = ([str(MATHSPEC_04)] if overlay else []) + [str(d / 'src')]
            requests = [(c, s) for c in cells for s in range(args.timed)]
            proc = subprocess.run(
                [sys.executable, str(HERE / 'worker.py'), '--tree', str(d), '--cells', str(CACHE / 'cells')],
                cwd=CACHE,
                env={**os.environ, 'PYTHONPATH': os.pathsep.join(path)},
                input=''.join(json.dumps({'cell': c}) + '\n' for c, _ in requests),
                capture_output=True,
                text=True,
            )
            answers = [json.loads(line) for line in proc.stdout.splitlines() if line.startswith('{')]
            if len(answers) < len(requests):
                last = (proc.stderr.strip().splitlines() or [f'worker exited {proc.returncode}'])[-1]
                answers += [{'error': f'worker died: {last}'}] * (len(requests) - len(answers))
            now = datetime.now(UTC).isoformat(timespec='seconds')
            load = os.getloadavg()[0]
            with MEASUREMENTS.open('a') as f:
                for (c, s), a in zip(requests, answers, strict=True):
                    record = {'pass': p, 'sample': s, 'sha': sha, 'cell': c, 'mathspec_overlay_0_4_0': overlay}
                    f.write(json.dumps({**record, 'finished_at': now, 'loadavg_1m': load, **a}) + '\n')
            ok = sum('error' not in a for a in answers)
            print(f'pass {p} #{commit["pr"]} position {commit["position"]}: {ok}/{len(answers)} ok', flush=True)


if __name__ == '__main__':
    main()
