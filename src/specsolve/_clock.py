"""The clock a model's life is timed on: each call starts it and each step ends a lap, so the laps tile the call."""

from __future__ import annotations

import math
from array import array
from collections import defaultdict
from collections.abc import Callable
from time import perf_counter
from typing import Literal

import numpy as np
import polars as pl

from specsolve._answer.records import PHASES, Metrics

#: [`PHASES`][specsolve._answer.records.PHASES] as a type, so the type checker refuses a lap under no phase.
Phase = Literal['load', 'tidy', 'attach', 'build', 'handoff', 'solve', 'readback', 'write', 'archive']

#: A step of ``tidy``, ``attach``, ``build`` or ``handoff``, or ``solver``, the part of any lap spent
#: inside the solver's library, as [`Model.timings`][specsolve._api.Model.timings] names them.
Step = Literal[
    'read',
    'shape',
    'encode',
    'content',
    'fill',
    'specialize',
    'assumptions',
    'route',
    'follow',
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
    'solver',
]

Lap = Callable[[Phase, Step | None, str | None], None]


def untimed(phase: Phase, step: Step | None, entry: str | None) -> None:
    """A lap no clock takes, for a step run outside a model."""


class Tally:
    """Seconds spent inside a solver's library since a lap last took them, by the function called, added by the solver's proxy."""

    def __init__(self) -> None:
        self.seconds: defaultdict[str, float] = defaultdict(float)

    def take(self) -> dict[str, float]:
        """Every function's seconds, in the order they were first called, leaving none."""
        taken, self.seconds = self.seconds, defaultdict(float)
        return taken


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
        self._solves = [0]
        self._instances = [0]
        self._mark = perf_counter()
        self.library = Tally()
        """What the solvers this model loads add their library's seconds to, which the next lap takes."""

    def start(self) -> None:
        """Begin a call: the next [`lap`][] measures from now, and the library's seconds before it are dropped."""
        self._mark = perf_counter()
        self.library.take()

    def lap(self, phase: Phase, step: Step | None = None, entry: str | None = None) -> None:
        """Log the wall time since the last lap, or since [`start`][]; a call that raises keeps the laps it finished.

        The part of it [`library`][] took is logged after it, a ``solver`` row
        in the same phase per function called, so the rows still add up to the
        lap.
        """
        now = perf_counter()
        inside = self.library.take()
        self._log(phase, step, entry, now - self._mark - math.fsum(inside.values()))
        for function, seconds in inside.items():
            self._log(phase, 'solver', function, seconds)
        run = self.run
        while len(self._totals) <= run:
            self._totals.append(dict.fromkeys(PHASES, 0.0))
        self._totals[run][phase] += now - self._mark
        self._mark = now

    def _log(self, phase: Phase, step: Step | None, entry: str | None, seconds: float) -> None:
        self._runs.append(self.run)
        self._codes.append(self._steps.setdefault((phase, step, entry), len(self._steps)))
        self._seconds.append(seconds)

    def count_a_solve(self, *, reloaded: bool) -> None:
        """Count one solve toward this run, and one solver instance where it was *reloaded*."""
        self._solves[-1] += 1
        self._instances[-1] += int(reloaded)

    def next_run(self) -> None:
        """End the run: a result has been handed back."""
        self._solves.append(0)
        self._instances.append(0)

    @property
    def run(self) -> int:
        """Which run the laps belong to now: how many results the model has handed back."""
        return len(self._solves) - 1

    def metrics(self, columns: int, rows: int, nonzeros: int, run: int | None = None) -> Metrics:
        """The build's sizes, with the counters and clocks over the whole life or over *run* alone."""
        if run is None:
            clocks = {phase: math.fsum(totals[phase] for totals in self._totals) for phase in PHASES}
            solves, instances = sum(self._solves), sum(self._instances)
        else:
            clocks, solves, instances = self._totals[run], self._solves[run], self._instances[run]
        seconds = {f'{phase}_seconds': clocks[phase] for phase in PHASES}
        return Metrics(
            columns=columns,
            rows=rows,
            nonzeros=nonzeros,
            solves=solves,
            solver_instances=instances,
            **seconds,  # pyrefly: ignore[bad-argument-type] — it holds only the float *_seconds fields
        )

    def timings(self) -> pl.DataFrame:
        """Every lap as a row ``(run, phase, step, entry, seconds)``, in the order they ran."""
        steps = pl.DataFrame(
            list(self._steps), schema=dict.fromkeys(('phase', 'step', 'entry'), pl.String), orient='row'
        )
        runs = pl.Series('run', np.frombuffer(self._runs, dtype=np.uint32).copy())
        seconds = pl.Series('seconds', np.frombuffer(self._seconds, dtype=np.float64).copy())
        return steps[np.frombuffer(self._codes, dtype=np.uint32)].insert_column(0, runs).with_columns(seconds)
