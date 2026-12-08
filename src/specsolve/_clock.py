"""The clock a model's life is timed on: each call starts it and each step ends a lap, so the laps tile the call."""

from __future__ import annotations

import math
from array import array
from collections.abc import Callable
from dataclasses import dataclass
from time import perf_counter
from typing import Literal

import numpy as np
import polars as pl

from specsolve._answer.records import PHASES, Metrics

#: [`PHASES`][specsolve._answer.records.PHASES] as a type, so the type checker refuses a lap under no phase.
Phase = Literal['load', 'tidy', 'attach', 'build', 'handoff', 'solve', 'readback', 'write', 'archive']

#: A step of ``tidy``, ``attach``, ``build`` or ``handoff``, as [`Model.timings`][specsolve._api.Model.timings] names them.
Step = Literal[
    'read',
    'shape',
    'encode',
    'content',
    'fill',
    'specialize',
    'assumptions',
    'splice',
    'variables',
    'sos',
    'constraints',
    'objective',
    'matrix',
    'sink_tables',
    'digest',
    'match',
    'capability',
    'push',
    'solver_instance',
    'start',
]

Lap = Callable[[Phase, Step | None, str | None], None]


def untimed(phase: Phase, step: Step | None, entry: str | None) -> None:
    """A lap no clock takes, for a step run outside a model."""


@dataclass
class _RunCounts:
    """One run's solves, and the solver instances they took."""

    solves: int = 0
    instances: int = 0


class Clock:
    """Every lap of one model's life, stored as columns so a long-lived model's log stays small.

    Each step, ``(phase, step, entry)``, is stored once and a lap holds its
    number: 21.5 bytes a lap stored, where a tuple of the five took 145 (#2207).
    A run's clocks are summed as its laps arrive, and the whole life's are the
    runs' summed exactly and rounded once, so no run passes the whole.
    """

    def __init__(self) -> None:
        self._steps: dict[tuple[str, str | None, str | None], int] = {}
        self._runs = array('I')
        self._codes = array('I')
        self._seconds = array('d')
        self._totals: list[dict[str, float]] = []
        self._counts: list[_RunCounts] = [_RunCounts()]
        self._mark = perf_counter()

    def start(self) -> None:
        """Begin a call: the next [`lap`][] measures from now."""
        self._mark = perf_counter()

    def lap(self, phase: Phase, step: Step | None = None, entry: str | None = None) -> None:
        """Log the wall time since the last lap, or since [`start`][]; a call that raises keeps the laps it finished."""
        now = perf_counter()
        run = self.run
        self._runs.append(run)
        self._codes.append(self._steps.setdefault((phase, step, entry), len(self._steps)))
        self._seconds.append(now - self._mark)
        while len(self._totals) <= run:
            self._totals.append(dict.fromkeys(PHASES, 0.0))
        self._totals[run][phase] += now - self._mark
        self._mark = now

    def count_a_solve(self, *, reloaded: bool) -> None:
        """Count one solve toward this run, and one solver instance where it was *reloaded*."""
        counts = self._counts[-1]
        counts.solves += 1
        counts.instances += int(reloaded)

    def next_run(self) -> None:
        """End the run: a result has been handed back."""
        self._counts.append(_RunCounts())

    @property
    def run(self) -> int:
        """Which run the laps belong to now: how many results the model has handed back."""
        return len(self._counts) - 1

    def metrics(self, columns: int, rows: int, nonzeros: int, run: int | None = None) -> Metrics:
        """The build's sizes, with the counters and clocks over the whole life or over *run* alone."""
        if run is None:
            clocks = {phase: math.fsum(totals[phase] for totals in self._totals) for phase in PHASES}
            counts = _RunCounts(sum(c.solves for c in self._counts), sum(c.instances for c in self._counts))
        else:
            clocks, counts = self._totals[run], self._counts[run]
        return Metrics(
            columns=columns,
            rows=rows,
            nonzeros=nonzeros,
            solves=counts.solves,
            solver_instances=counts.instances,
            load_seconds=clocks['load'],
            tidy_seconds=clocks['tidy'],
            attach_seconds=clocks['attach'],
            build_seconds=clocks['build'],
            handoff_seconds=clocks['handoff'],
            solve_seconds=clocks['solve'],
            readback_seconds=clocks['readback'],
            write_seconds=clocks['write'],
            archive_seconds=clocks['archive'],
        )

    def timings(self) -> pl.DataFrame:
        """Every lap as a row ``(run, phase, step, entry, seconds)``, in the order they ran."""
        steps = pl.DataFrame(
            list(self._steps), schema=dict.fromkeys(('phase', 'step', 'entry'), pl.String), orient='row'
        )
        runs = pl.Series('run', np.frombuffer(self._runs, dtype=np.uint32).copy())
        seconds = pl.Series('seconds', np.frombuffer(self._seconds, dtype=np.float64).copy())
        return steps[np.frombuffer(self._codes, dtype=np.uint32)].insert_column(0, runs).with_columns(seconds)
