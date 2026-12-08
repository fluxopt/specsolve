"""The curves the piecewise tests solve, a copy of `mathspec`'s test models, since a test package is not shipped."""

from __future__ import annotations

from pathlib import Path

import polars as pl

NONCONVEX_YAML = (Path(__file__).parent / 'frozen' / 'models' / 'piecewise_nonconvex.yaml').read_text()


def curve_table(points: dict) -> pl.DataFrame:
    """A per-generator curve ``{(generator, bp): value}`` as the tidy table it is supplied as."""
    return pl.DataFrame(
        {
            'generator': [g for g, _ in points],
            'bp': [k for _, k in points],
            'value': list(points.values()),
        }
    )
