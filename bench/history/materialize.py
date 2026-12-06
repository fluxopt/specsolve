"""Write every A/B cell, as this checkout's harness defines it, to files that any commit's `src/` can build from.

    pixi run -e bench python bench/history/materialize.py [--sizes s l pypsa]

A grid cell's spec is a dict and a ladder case's a path; both are kept as they
are. A port's or PyPSA model's spec is a `Spec` this checkout's harness built
through test helpers that import specsolve internals an older `src/` lacks, so
it is written out with `to_dict()`. Every in-memory source table is written as
parquet, and a scalar source is kept in the manifest.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CELLS = ROOT / 'bench' / '.cache' / 'history' / 'cells'
sys.path.insert(0, str(ROOT))

import polars as pl  # noqa: E402

from bench.ab.grid import cell, ids  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--sizes', nargs='+', default=['s', 'l', 'pypsa'])
    args = ap.parse_args()
    manifest = {}
    for cell_id in ids(args.sizes):
        c = cell(cell_id)
        here = CELLS / cell_id
        here.mkdir(parents=True, exist_ok=True)
        if isinstance(c.spec, dict):
            spec = {'kind': 'dict', 'value': c.spec}
        elif isinstance(c.spec, (str, Path)):
            spec = {'kind': 'path', 'value': str(c.spec)}
        else:
            spec = {'kind': 'dict', 'value': c.spec.to_dict()}
        sources = {}
        for name, value in c.sources.items():
            if isinstance(value, pl.DataFrame):
                path = here / f'{name}.parquet'
                value.write_parquet(path)
                sources[name] = {'kind': 'path', 'value': str(path)}
            elif isinstance(value, (str, Path)):
                sources[name] = {'kind': 'path', 'value': str(value)}
            else:
                sources[name] = {'kind': 'value', 'value': value}
        manifest[cell_id] = {'spec': spec, 'sources': sources}
    (CELLS / 'manifest.json').write_text(json.dumps(manifest, default=str))
    print(len(manifest), 'cells written to', CELLS)


if __name__ == '__main__':
    main()
