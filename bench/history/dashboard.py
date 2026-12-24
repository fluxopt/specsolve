"""Write the dataset beside this script into `dashboard.html`, which carries its numbers inline.

    pixi run -e bench python bench/history/dashboard.py

Only the page's `<script id="timings">` block is rewritten: the commits, the
models, and one row per commit and model with its median, fastest and slowest
build. The page's own script turns them back into one record per row.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import polars as pl

HERE = Path(__file__).resolve().parent
PAGE = HERE / 'dashboard.html'
BLOCK = re.compile(r'(<script id="timings" type="application/json">)(.*?)(</script>)', re.DOTALL)


def payload() -> dict:
    commits = pl.read_csv(HERE / 'commits.csv').sort('position')
    summary = pl.read_csv(HERE / 'summary.csv', schema_overrides={'size': pl.String})
    cells = summary.select('cell', 'family', 'model', 'size').unique('cell', maintain_order=True)
    label = pl.when(pl.col('size').is_null()).then(pl.col('model')).otherwise(pl.col('model') + ' · ' + pl.col('size'))
    cells = cells.with_columns(label=label)
    cell_at = {c: i for i, c in enumerate(cells['cell'])}
    commit_at = {s: i for i, s in enumerate(commits['sha'])}
    rows = [
        [cell_at[r['cell']], commit_at[r['sha']], r['seconds_median'], r['seconds_min'], r['seconds_max']]
        for r in summary.iter_rows(named=True)
    ]
    return {
        'commits': commits.select('position', 'sha', 'pr', 'committed', 'type', 'subject').rows(),
        'cells': cells.select('cell', 'family', 'label').rows(),
        'rows': rows,
    }


def main() -> None:
    data = json.dumps(payload(), separators=(',', ':')).replace('</', '<\\/')
    page, n = BLOCK.subn(lambda m: m.group(1) + data + m.group(3), PAGE.read_text())
    if n != 1:
        raise SystemExit(f'{PAGE} has {n} timings blocks, not one')
    PAGE.write_text(page)
    print(PAGE, len(page.encode()), 'bytes')


if __name__ == '__main__':
    main()
