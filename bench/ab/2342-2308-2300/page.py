"""Write the page that draws the A/B runs of #2342, #2308 and #2300, from the reports beside this script.

    pixi run -e bench python bench/ab/2342-2308-2300/page.py

Each run in `reports/` is the markdown report of `python -m bench.ab.compare <base> <head>` and its `--raw`
parquet. The report gives each model's verdict, the parquet each round's seconds in total and in each phase of
the build. A model the first pass called slower was re-run alone with `-k <cell> --rounds 12`, in
`reports/rerun/<base>-<cell>.md`. Every model of every run is filled, inline, into `page.html` and written to
`docs/development/ab-2342-2308-2300.html`.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import polars as pl

HERE = Path(__file__).resolve().parent
REPORTS = HERE / 'reports'
ROOT = HERE.parents[2]
PAGE = ROOT / 'docs' / 'development' / 'ab-2342-2308-2300.html'

RUNS = ('2342', '2308', '2300', 'together')
PHASES = ('load', 'tidy', 'attach', 'build')


def cells(report: Path) -> tuple[str, str, list[list[str]]]:
    """The base, the head and each model's row of a report, its phase tables left out."""
    part = report.read_text().split('Where the time went')[0]
    base, head = re.search(r'base `(\w+)`.*head `(\w+)`', part).groups()
    rows = [[c.strip() for c in line.split('|')[1:-1]] for line in part.splitlines() if line.startswith('| `')]
    return base, head, rows


def rerun_of(base: str, head: str, cell: str) -> list[str] | None:
    """*cell*'s row in its re-run between the same base and head, if it was re-run."""
    path = REPORTS / 'rerun' / f'{base}-{cell}.md'
    if not path.exists():
        return None
    again_base, again_head, rows = cells(path)
    if (again_base, again_head) != (base, head):
        return None
    return next(r for r in rows if r[0].strip('`') == cell)


def rounds(raw: Path) -> dict[str, dict]:
    """Each model's median milliseconds per phase on each side, and head over base per paired round."""
    seconds = pl.read_parquet(raw).filter(pl.col('metric') == 'seconds')
    phases = (
        seconds.filter(pl.col('phase').is_in(PHASES))
        .group_by('cell', 'phase', 'side')
        .agg(ms=pl.col('value').median() * 1000)
    )
    total = seconds.filter(pl.col('phase') == '').pivot(on='side', index=['cell', 'round'], values='value')
    ratios = total.sort('round').group_by('cell').agg(ratio=(pl.col('head') / pl.col('base')).round(4))
    out: dict[str, dict] = {r['cell']: {'phases': {}, 'ratios': r['ratio']} for r in ratios.iter_rows(named=True)}
    for r in phases.iter_rows(named=True):
        out[r['cell']]['phases'].setdefault(r['phase'], [None, None])[r['side'] == 'head'] = round(r['ms'], 4)
    return out


def number(text: str) -> float | None:
    return float(text) if text else None


def row(run: str, base: str, head: str, r: list[str], raw: dict) -> dict:
    cell = r[0].strip('`')
    family, rest = cell.split('-', 1)
    shape, size = (rest, None) if family == 'port' else rest.rsplit('-', 1)
    again = rerun_of(base, head, cell)
    return {
        'run': run,
        'cell': cell,
        'family': family,
        'shape': shape,
        'size': size,
        'columns': number(r[1]),
        'rows': number(r[2]),
        'base_ms': number(r[3]),
        'head_ms': number(r[4]),
        'change_pct': float(r[5].rstrip('%')),
        'head_lower_in': r[6],
        'verdict': r[7].split(' · ')[0],
        'last_bits': 'last bits' in r[7],
        'rerun_change_pct': float(again[5].rstrip('%')) if again else None,
        'rerun_verdict': again[7] if again else None,
        'phases': raw[cell]['phases'],
        'ratios': raw[cell]['ratios'],
    }


def main() -> None:
    rows = []
    for run in RUNS:
        base, head, report = cells(REPORTS / f'{run}.md')
        raw = rounds(REPORTS / f'{run}.parquet')
        rows += [row(run, base, head, r, raw) for r in report]
    data = json.dumps(rows, separators=(',', ':')).replace('</', '<\\/')
    PAGE.write_text((HERE / 'page.html').read_text().replace('__CELLS__', data))
    print(f'{PAGE.relative_to(ROOT)}: {len(rows)} models, {sum(r["rerun_verdict"] is not None for r in rows)} re-run')


if __name__ == '__main__':
    main()
