"""Time a plain write of the store in ``examples/blocks/`` against a write that adds its blocks, across sizes.

    pixi run python examples/blocks/run.py --timings
    pixi run python examples/blocks/run.py --timings --sizes 35040 140160 --repeats 1

Each size is a number of snapshots, cut into one block per day of 24. Each cell
is the median of the repeats after one warm-up, each repeat a fresh build and
one write; specsolve's own clocks split it into phases, and one
``perf_counter`` pair around the run gives the wall time. No solver runs. The
table goes to ``timings.md`` beside this file, which the how-to includes.
"""

from __future__ import annotations

import argparse
import os
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import polars as pl

import specsolve as sps

HERE = Path(__file__).resolve().parent
SPEC = HERE / 'storage.yaml'
SIZES = (35_040, 140_160, 560_640, 2_242_560)
SNAPSHOTS_PER_BLOCK = 24
BUILD_PHASES = ('load', 'tidy', 'attach', 'build', 'handoff')
TIMES = '\N{MULTIPLICATION SIGN}'


def instance(seed: int = 0, size: int = 6) -> dict[str, object]:
    """The store's sources over *size* snapshots, a load and a price drawn from *seed*."""
    rng = np.random.default_rng(seed)
    snapshot = pl.Series('snapshot', range(size))
    return {
        'snapshot': snapshot,
        'load': pl.DataFrame({'snapshot': snapshot, 'value': rng.uniform(1.0, 6.0, size).round(2)}),
        'price': pl.DataFrame({'snapshot': snapshot, 'value': rng.uniform(1.0, 6.0, size).round(2)}),
    }


def one_run(sources: dict[str, object], blocks: tuple[str, int] | None, folder: Path) -> dict[str, float]:
    """Build the store and write it once: each phase group's seconds, the wall time and the ``.dec`` size."""
    path = folder / 'store.mps'
    started = time.perf_counter()
    with sps.build(SPEC, sources) as model:
        model.write(path, blocks=blocks)
        metrics = model.metrics()
    wall = time.perf_counter() - started
    phases = {
        name.removesuffix('_seconds'): value for name, value in metrics._asdict().items() if name.endswith('_seconds')
    }
    build = sum(phases[name] for name in BUILD_PHASES)
    write = phases['write']
    other = sum(phases.values()) - build - write
    dec = path.with_suffix('.dec')
    return {
        'rows': metrics.rows,
        'columns': metrics.columns,
        'build': build,
        'write': write,
        'other': other,
        'outside': wall - build - write - other,
        'total': wall,
        'dec_mb': dec.stat().st_size / 1e6 if dec.exists() else 0.0,
    }


def ladder(sizes: tuple[int, ...], repeats: int) -> pl.DataFrame:
    """One row per size and kind of write, each time the median of *repeats* runs after one warm-up."""
    rows = []
    for size in sizes:
        sources = instance(0, size)
        for written, blocks in (('.mps', None), ('.mps + .dec', ('snapshot', size // SNAPSHOTS_PER_BLOCK))):
            with tempfile.TemporaryDirectory() as folder:
                one_run(sources, blocks, Path(folder))
                runs = [one_run(sources, blocks, Path(folder)) for _ in range(repeats)]
            median = {key: statistics.median(run[key] for run in runs) for key in runs[0]}
            rows.append(
                {
                    'size': size,
                    'blocks': 0 if blocks is None else blocks[1],
                    'written': written,
                    f'rows {TIMES} cols': f'{int(median["rows"]):,} {TIMES} {int(median["columns"]):,}',
                    'build': median['build'],
                    'write': median['write'],
                    'other specsolve': median['other'],
                    'outside specsolve': median['outside'],
                    'total': median['total'],
                    '.dec MB': median['dec_mb'],
                }
            )
    return pl.DataFrame(rows)


def markdown(table: pl.DataFrame) -> str:
    """*table* as a Markdown table, the seconds to three digits and the megabytes to one."""
    header = '| ' + ' | '.join(table.columns) + ' |\n|' + '---|' * table.width + '\n'

    def cell(value: object, column: str) -> str:
        if column == '.dec MB':
            return f'{value:.1f}' if value else '—'
        return f'{value:.3f}' if isinstance(value, float) else f'{value:,}' if isinstance(value, int) else str(value)

    body = ''.join(
        '| ' + ' | '.join(cell(v, c) for c, v in row.items()) + ' |\n' for row in table.iter_rows(named=True)
    )
    return header + body


def main() -> None:
    """Run the ladder and write ``timings.md``."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--timings', action='store_true', help='run the size ladder and write timings.md')
    parser.add_argument('--sizes', type=int, nargs='+', default=list(SIZES), help='snapshots per size')
    parser.add_argument('--repeats', type=int, default=5, help='runs per cell after one warm-up')
    args = parser.parse_args()
    if not args.timings:
        parser.print_help()
        return
    load = os.getloadavg()[0]
    commit = subprocess.run(
        ['git', 'rev-parse', '--short', 'HEAD'], capture_output=True, text=True, check=True, cwd=HERE
    ).stdout.strip()
    table = ladder(tuple(args.sizes), args.repeats)
    note = (
        f'Base commit `{commit}`; no solver; one block per {SNAPSHOTS_PER_BLOCK} snapshots; numbered names; '
        f'median of {args.repeats} after one warm-up; load average {load:.2f} at the start; Python {sys.version.split()[0]}.\n'
    )
    (HERE / 'timings.md').write_text(markdown(table) + '\n' + note)
    print(markdown(table) + '\n' + note)


if __name__ == '__main__':
    main()
