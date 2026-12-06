"""The cache's measurements as the committed dataset: every build, and one row per commit and model.

    pixi run -e bench python bench/history/summarize.py

Writes `builds.parquet` (one row per timed build), `summary.csv` (the median,
fastest and slowest build of each model at each commit in `commits.csv`, a
missing commit and model included as not buildable) and `host.json`, beside
this script. Join either on `sha` with `commits.csv` for the commit's PR and
subject.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import polars as pl

HERE = Path(__file__).resolve().parent
CACHE = HERE.parents[1] / 'bench' / '.cache' / 'history'
FAMILY = {'pypsa': 'carbon_management', 'case': 'ladder case', 'grid': 'grid shape', 'port': 'port'}
PHASES = ('load_seconds', 'tidy_seconds', 'attach_seconds', 'build_seconds')


def describe(cell: str) -> dict[str, str | None]:
    """The family, model and size of an A/B cell id."""
    kind, rest = cell.split('-', 1)
    if kind in ('grid', 'case'):
        name, size = rest.rsplit('-', 1)
        return {'family': FAMILY[kind], 'model': name, 'size': size}
    return {'family': FAMILY[kind], 'model': rest, 'size': None}


def builds() -> pl.DataFrame:
    rows = [json.loads(line) for line in (CACHE / 'measurements.jsonl').read_text().splitlines()]
    for r in rows:
        for phase, s in (r.pop('phases', None) or {}).items():
            r[f'{phase}_seconds'] = s
    raw = pl.DataFrame(rows, infer_schema_length=None)
    for col in ('error', 'columns', 'rows', *PHASES):
        if col not in raw.columns:
            raw = raw.with_columns(pl.lit(None).alias(col))
    return raw.select(
        'pass', 'sample', 'sha', 'cell', 'mathspec_overlay_0_4_0', 'finished_at', 'loadavg_1m',
        'seconds', 'peak_mb', 'error', 'columns', 'rows', *PHASES,
    ).sort('sha', 'cell', 'pass', 'sample')  # fmt: skip


def summary(built: pl.DataFrame, commits: pl.DataFrame) -> pl.DataFrame:
    ok = pl.col('error').is_null()
    agg = built.group_by('sha', 'cell').agg(
        n=ok.sum(),
        seconds_median=pl.col('seconds').filter(ok).median(),
        seconds_min=pl.col('seconds').filter(ok).min(),
        seconds_max=pl.col('seconds').filter(ok).max(),
        **{f'{p}_median': pl.col(p).filter(ok).median() for p in PHASES[1:]},
        columns=pl.col('columns').filter(ok).first(),
        rows=pl.col('rows').filter(ok).first(),
        error=pl.col('error').drop_nulls().first(),
    )
    cells = pl.DataFrame([{'cell': c, **describe(c)} for c in built['cell'].unique().sort()])
    return (
        commits.select('sha', 'position')
        .join(cells, how='cross')
        .join(agg, on=['sha', 'cell'], how='left')
        .with_columns(pl.col('n').fill_null(0), pl.col(pl.Float64).round(6))
        .with_columns(buildable=pl.col('n') > 0)
        .sort('family', 'cell', 'position')
        .select('cell', 'family', 'model', 'size', 'sha', 'position', 'buildable', 'n', 'seconds_median', 'seconds_min',
                'seconds_max', *(f'{p}_median' for p in PHASES[1:]), 'columns', 'rows', 'error')
    )  # fmt: skip


def main() -> None:
    commits = pl.read_csv(HERE / 'commits.csv')
    built = builds()
    built.write_parquet(HERE / 'builds.parquet', compression='zstd', compression_level=19)
    table = summary(built, commits)
    table.write_csv(HERE / 'summary.csv')
    shutil.copyfile(CACHE / 'host.json', HERE / 'host.json')
    print(
        table.height,
        'rows;',
        table['buildable'].sum(),
        'buildable;',
        table['cell'].n_unique(),
        'models;',
        commits.height,
        'commits',
    )


if __name__ == '__main__':
    main()
