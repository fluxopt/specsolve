"""The both-lanes harness: one model, two backends, one answer; importing it skips a module on a bare install."""

from __future__ import annotations

import tempfile
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import polars as pl
import pytest

import specsolve as sps
from specsolve.errors import DataError
from tests.conftest import schema_of, solve_written_file
from tests.oracle import linopy, specsolve_linopy, xr

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator, Mapping

    from specsolve.types import Model, Output, Result

#: Both lanes hand the same numbers to the same solver, so they agree to solver precision.
RTOL = 1e-9
ACTIVITY_RTOL = 1e-9
ACTIVITY_ONLY = frozenset({'activity'})


class NoFiniteAnswerError(AssertionError):
    """The fixture admits no finite optimum, so neither lane is on trial — not that the lanes disagree."""


@dataclass
class Agreement:
    """What the two lanes produced, for tests that assert past the objective."""

    oracle: float
    model: linopy.Model
    result: Result
    """The relational solution; live until the ``with`` block exits."""
    relational: Model
    lp: Path | None = None
    """The written LP file when ``lp=True``, already checked to agree; it exists until the ``with`` block exits."""


@contextmanager
def differential(
    spec: str | Path | dict[str, Any],
    sources: Mapping[str, Any],
    *,
    lp: bool = False,
    outputs: frozenset[Output] = frozenset(),
) -> Iterator[Agreement]:
    """Build *spec* expanded on both lanes and assert the same objective, column and row count, and LP file if *lp*.

    Duals are never compared: an LP with alternative optima has many optimal duals.
    """
    model = schema_of(spec).expand()
    m = specsolve_linopy.build(model, dict(sources))
    m.solve(solver_name='highs', output_flag=False, io_api='direct', sanitize_zeros=False)
    oracle = float(m.objective.value)
    if not np.isfinite(oracle):
        raise NoFiniteAnswerError(
            "the linopy lane's model is infeasible or unbounded — fix the data, not the tolerance"
        )

    with sps.build(model, dict(sources)) as relational, tempfile.TemporaryDirectory() as tmp:
        result = relational.solve(outputs=outputs)
        assert result.is_ok, f'the relational lane reached no solution: {result.status}'
        assert result.objective == pytest.approx(oracle, rel=RTOL), (
            f'the lanes disagree on the objective — relational {result.objective}, linopy {oracle}'
        )
        metrics = relational.metrics()
        shape = metrics.columns, metrics.rows
        assert shape == (m.nvars, m.ncons), f'columns and rows differ — relational {shape}, linopy {(m.nvars, m.ncons)}'
        written = None
        if lp:
            written = Path(tmp) / 'model.lp'
            relational.write(written)
            assert solve_written_file(written) == pytest.approx(oracle, rel=RTOL), (
                'the written LP file re-solves to a different objective than both lanes reached'
            )
        yield Agreement(oracle=oracle, model=m, result=result, relational=relational, lp=written)


@contextmanager
def at_a_point(
    spec: str | Path | dict[str, Any], sources: Mapping[str, Any]
) -> Iterator[Callable[[str | Mapping[str, Any]], pl.DataFrame]]:
    """Both lanes with every variable fixed at one seeded point; yield a reader that asserts they agree, at any degree."""
    model = schema_of(spec).expand()
    m = specsolve_linopy.build(model, dict(sources))
    point = _hold(m)
    with sps.build(model, dict(sources)) as built:
        relational = built._evaluator(point, None, 'a chosen point has no duals')

        def read(expression: str | Mapping[str, Any]) -> pl.DataFrame:
            ours = relational(expression)
            theirs = _table(specsolve_linopy.evaluate(m, model, expression, dict(sources)))
            assert by_coordinate(ours) == pytest.approx(by_coordinate(theirs), rel=RTOL), (
                f'the lanes read `{expression}` differently at '
                f'{ {name: by_coordinate(table) for name, table in point.items()} } — '
                f'relational {by_coordinate(ours)}, linopy {by_coordinate(theirs)}'
            )
            return ours

        yield read


def _hold(m: linopy.Model) -> dict[str, pl.DataFrame]:
    """Set a nonzero seeded value on every variable of *m* where it exists, mark *m* solved, and return the point.

    Nonzero, on the quarter grid in ``[-2, 2]``, so a zero arises only where an expression makes one.
    """
    rng = np.random.default_rng(1203)
    point = {}
    for name, variable in m.variables.items():
        labels = variable.labels
        values = rng.integers(1, 9, labels.shape) * rng.choice([-1, 1], labels.shape) / 4
        held = labels.copy(data=values).where(labels != -1)
        variable.solution = held
        point[name] = _table(held)
    m.status = 'ok'
    m.termination_condition = 'optimal'
    return point


def _table(values: xr.DataArray) -> pl.DataFrame:
    """A linopy-lane value as the relational lane's ``(dims…, value)`` table, with no row where it is absent."""
    if not values.dims:
        return pl.DataFrame({'value': [float(values)]}).filter(pl.col('value').is_not_nan())
    table = values.rename('value').to_dataframe().reset_index()[[*values.dims, 'value']]
    return pl.from_pandas(table).filter(pl.col('value').is_not_nan())


def by_coordinate(table: pl.DataFrame) -> dict[tuple[str, ...], float]:
    """*table*'s values keyed by coordinate, dimensions sorted by name and labels as text, as the lanes differ in both."""
    dims = sorted(c for c in table.columns if c != 'value')
    return {tuple(str(label) for label in row[:-1]): row[-1] for row in table.select(*dims, 'value').iter_rows()}


def both_lanes_refuse(spec: str | Path | dict[str, Any], sources: Mapping[str, Any], match: str) -> str:
    """Both lanes, built apart, refuse *sources* with one sentence, which is returned."""
    model = schema_of(spec).expand()
    with pytest.raises(DataError, match=match) as relational:
        sps.build(model, dict(sources)).close()
    with pytest.raises(DataError, match=match) as linopy_lane:
        specsolve_linopy.build(model, dict(sources))
    assert str(relational.value) == str(linopy_lane.value), 'one defect, one sentence'
    return str(relational.value)
