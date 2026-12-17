"""Run mutants against the tests whose coverage context reaches the mutated statement.

python runner.py --tree <repo> --mutants mutants.json --cov cov.db --out results.jsonl --workers 4 [--stop-first]
    [--only ids.json] [--python <python>]

Each worker holds its own copy of the tree (no .git, no .pixi) and imports specsolve from that copy's src via
PYTHONPATH, so a mutant written there is the one that runs. Bytecode is never written. One line per mutant in
results.jsonl: id, tests asked, failed tests, failed collections, exit status, seconds. Resumes: a mutant already
in results.jsonl is skipped.
"""

import argparse
import json
import os
import shutil
import signal
import sqlite3
import subprocess
import sys
import tempfile
import threading
import time
from collections import defaultdict
from pathlib import Path
from queue import Queue

HERE = Path(__file__).resolve().parent


def contexts_by_line(cov: str, tree: str) -> dict[tuple[str, int], set[str]]:
    """(relative file, line) -> the test ids whose context ran it, from coverage's own tables."""
    db = sqlite3.connect(cov)
    files = {i: p for i, p in db.execute('select id, path from file')}
    ctx = {i: c for i, c in db.execute('select id, context from context')}
    from coverage.numbits import numbits_to_nums

    out = defaultdict(set)
    tree = str(Path(tree).resolve())
    rows = [(f, c, numbits_to_nums(n)) for f, c, n in db.execute('select file_id, context_id, numbits from line_bits')]
    arcs = defaultdict(set)
    for f, c, a, b in db.execute('select file_id, context_id, fromno, tono from arc'):
        arcs[(f, c)].update(x for x in (a, b) if x > 0)
    rows += [(f, c, sorted(v)) for (f, c), v in arcs.items()]
    for file_id, ctx_id, nums in rows:
        path = files[file_id]
        rel = os.path.relpath(path, tree) if path.startswith(tree) else None
        if rel is None:
            idx = path.find('/src/specsolve/')
            rel = path[idx + 1 :] if idx >= 0 else path
        c = ctx[ctx_id].rsplit('|', 1)[0]
        for line in nums:
            out[(rel, line)].add(c)
    return out


def copy_tree(tree: str, dest: Path) -> None:
    ignore = shutil.ignore_patterns('.git', '.pixi', '__pycache__', '.coverage*', 'node_modules', 'site', '.ruff_cache')
    shutil.copytree(tree, dest, ignore=ignore, symlinks=True)


def run_one(wdir: Path, python: str, mutant: dict, tests: list[str], stop_first: bool, timeout: int) -> dict:
    target = wdir / mutant['file']
    original = target.read_bytes()
    mutated = original[: mutant['start']] + mutant['after'].encode() + original[mutant['end'] :]
    target.write_bytes(mutated)
    out = wdir / '.mut_out.json'
    if out.exists():
        out.unlink()
    argfile = wdir / '.mut_args'
    argfile.write_text('\n'.join(tests))
    env = dict(os.environ, PYTHONPATH=f'{wdir / "src"}{os.pathsep}{HERE}', PYTHONDONTWRITEBYTECODE='1', MUT_OUT=str(out))
    env.pop('PYTEST_ADDOPTS', None)
    cmd = [python, '-m', 'pytest', '-p', 'mutplugin', '-p', 'no:cacheprovider', '-q', '--no-header', '-o',
           'console_output_style=classic', f'@{argfile}']
    if stop_first:
        cmd.insert(3, '-x')
    t0 = time.time()
    status = 'done'
    try:
        proc = subprocess.Popen(cmd, cwd=wdir, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                start_new_session=True)
        try:
            proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.wait()
            status = 'timeout'
    finally:
        target.write_bytes(original)
    result = {'id': mutant['id'], 'asked': len(tests), 'status': status, 'seconds': round(time.time() - t0, 1)}
    if out.exists():
        data = json.loads(out.read_text())
        result.update(failed=data['failed'], collect=data['collect'], exit=data['exit'], passed_n=len(data['passed']))
    else:
        result.update(failed={}, collect={}, exit=None, passed_n=0)
    return result


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--tree', required=True)
    ap.add_argument('--mutants', required=True)
    ap.add_argument('--cov', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--stop-first', action='store_true')
    ap.add_argument('--only')
    ap.add_argument('--exclude-tests', help='json list of test ids to leave out (failing at baseline)')
    ap.add_argument('--python', default=sys.executable)
    ap.add_argument('--timeout', type=int, default=900)
    ap.add_argument('--workdir', default=None)
    a = ap.parse_args()

    mutants = json.load(open(a.mutants))
    if a.only:
        only = set(json.load(open(a.only)))
        mutants = [m for m in mutants if m['id'] in only]
    done = set()
    if os.path.exists(a.out):
        done = {json.loads(line)['id'] for line in open(a.out) if line.strip()}
    mutants = [m for m in mutants if m['id'] not in done]
    lines = contexts_by_line(a.cov, a.tree)
    excluded = set(json.load(open(a.exclude_tests))) if a.exclude_tests else set()
    work = Path(a.workdir or tempfile.mkdtemp(prefix='mutw-', dir=HERE))
    queue: Queue = Queue()
    lock = threading.Lock()
    uncovered = 0
    for m in mutants:
        tests = sorted(t for t in lines.get((m['file'], m['line']), ()) if t and t not in excluded)
        if not tests:
            uncovered += 1
            with lock, open(a.out, 'a') as f:
                f.write(json.dumps({'id': m['id'], 'asked': 0, 'status': 'uncovered'}) + '\n')
            continue
        queue.put((m, tests))
    print(f'{queue.qsize()} to run, {uncovered} uncovered, {len(done)} already done', flush=True)
    total = queue.qsize()
    finished = [0]

    def worker(i: int) -> None:
        wdir = work / f'w{i}'
        if not wdir.exists():
            copy_tree(a.tree, wdir)
        while True:
            try:
                m, tests = queue.get_nowait()
            except Exception:
                return
            r = run_one(wdir, a.python, m, tests, a.stop_first, a.timeout)
            with lock:
                with open(a.out, 'a') as f:
                    f.write(json.dumps(r) + '\n')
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
