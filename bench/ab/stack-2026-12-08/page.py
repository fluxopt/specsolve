"""Write the page that draws the A/B runs of the December engine stack, from the reports beside this script.

    pixi run -e bench python bench/ab/stack-2026-12-08/page.py

Reads the six reports of `python -m bench.ab.compare <base> <head>` in `reports/` and the 12-round
`-k <cell>` re-runs in `reports/rerun/` and beside them, and writes every cell of every run, inline, into
`docs/development/ab-stack-2026-12-08.html`, filled into `page.html`.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PAGE = ROOT / 'docs' / 'development' / 'ab-stack-2026-12-08.html'

RUNS = (
    ('chores', 'pr2350-2344-2352'),
    ('2342', 'pr2342'),
    ('2356', 'pr2356'),
    ('2308', 'pr2308'),
    ('2300', 'pr2300'),
    ('stack', 'stack-main-to-2300'),
)

RERUNS = {
    ('2300', 'port-pypsa_unit_commitment'): 'pr2300-unit-commitment',
    ('stack', 'port-pypsa_unit_commitment'): 'stack-unit-commitment',
}


def cells(report: Path) -> tuple[str, str, list[list[str]]]:
    """The base, the head and each cell's row of a report, its phase tables left out."""
    part = report.read_text().split('Where the time went')[0]
    base, head = re.search(r'base `(\w+)`.*head `(\w+)`', part).groups()
    rows = [[c.strip() for c in line.split('|')[1:-1]] for line in part.splitlines() if line.startswith('| `')]
    return base, head, rows


def number(text: str) -> float | None:
    return float(text) if text else None


def rerun_of(run: str, base: str, head: str, cell: str) -> list[str] | None:
    """The row of *cell*'s re-run in *run*, if it was re-run: one between the same base and head."""
    stem = RERUNS.get((run, cell))
    path = HERE / 'reports' / f'{stem}.md' if stem else HERE / 'reports' / 'rerun' / f'{base}-{cell}.md'
    if not path.exists():
        return None
    again_base, again_head, rows = cells(path)
    if (again_base, again_head) != (base, head):
        return None
    return next(r for r in rows if r[0].strip('`') == cell)


def row(run: str, base: str, head: str, r: list[str]) -> dict:
    cell = r[0].strip('`')
    family, rest = cell.split('-', 1)
    shape, size = (rest, None) if family == 'port' else rest.rsplit('-', 1)
    again = rerun_of(run, base, head, cell)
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
    }


def main() -> None:
    rows = []
    for run, stem in RUNS:
        base, head, report = cells(HERE / 'reports' / f'{stem}.md')
        rows += [row(run, base, head, r) for r in report]
    data = json.dumps(rows, separators=(',', ':')).replace('</', '<\\/')
    PAGE.write_text((HERE / 'page.html').read_text().replace('__CELLS__', data))
    print(f'{PAGE.relative_to(ROOT)}: {len(rows)} cells, {sum(r["rerun_verdict"] is not None for r in rows)} re-run')


if __name__ == '__main__':
    main()
