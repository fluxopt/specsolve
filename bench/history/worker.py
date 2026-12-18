"""Build materialised cells under whichever `specsolve` is first on PYTHONPATH; one JSON line in, one out.

    PYTHONPATH=<tree>/src python bench/history/worker.py --tree <tree> --cells <dir>

Each request is `{"cell": <id>}`. The first request for a cell builds it once
off the clock, as `bench.ab.worker` does, so every timed build is a warm one.
Each answer holds the seconds of one `sps.build`, the model's columns and rows
where the commit can say them, the build's phases where it keeps them, and the
process's peak RSS so far. Unlike `bench.ab.worker`, it asks a commit for
nothing but `sps.build`, so a commit from before `Model.metrics()` (#2188) still
answers with its seconds.
"""

from __future__ import annotations

import argparse
import json
import resource
import sys
import time
from pathlib import Path
from typing import Any

import specsolve as sps


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--tree', type=Path, required=True)
    ap.add_argument('--cells', type=Path, required=True)
    args = ap.parse_args()
    loaded = Path(sps.__file__).resolve()
    if not loaded.is_relative_to(args.tree.resolve()):
        raise SystemExit(f'specsolve was imported from {loaded}, not from {args.tree}')
    manifest = json.loads((args.cells / 'manifest.json').read_text())
    warm: set[str] = set()
    for line in sys.stdin:
        cell_id = json.loads(line)['cell']
        try:
            spec, sources = _inputs(manifest[cell_id])
            if cell_id not in warm:
                sps.build(spec, sources)
                warm.add(cell_id)
            start = time.perf_counter()
            model = sps.build(spec, sources)
            seconds = time.perf_counter() - start
            record = {
                'seconds': seconds,
                **_sizes(model),
                'peak_mb': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
            }
        except Exception as e:  # one cell that fails must not end the run of every cell after it
            record = {'error': f'{type(e).__name__}: {e}'.splitlines()[0][:300]}
        print(json.dumps(record), flush=True)


def _inputs(entry: dict[str, Any]) -> tuple[Any, dict[str, Any]]:
    spec = entry['spec']['value']
    return spec, {name: s['value'] for name, s in entry['sources'].items()}


def _sizes(model: Any) -> dict[str, Any]:
    """Columns, rows and phase seconds from `Model.metrics()` where the commit has it, else nothing."""
    metrics = getattr(model, 'metrics', None)
    if not callable(metrics):
        return {}
    m = metrics()
    phases = {phase: s for phase, s in m.phases.iter_rows() if s}
    return {'columns': m.columns, 'rows': m.rows, 'phases': phases}


if __name__ == '__main__':
    main()
