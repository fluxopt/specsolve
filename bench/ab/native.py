"""The bare highspy call an update is held to: the numbers a step changed, sent from arrays that are ready.

A [`NativeHighs`][] holds the model an update cell stands on in a ``highspy.Highs`` of
its own. After each step it takes the difference between the solver tables
before and after, off the clock, and times only the calls that send it. It then
solves, off the clock too, and refuses a step whose objective is not
specsolve's. So the floor is the solver's own time for the same change, and a
loop written by hand cannot go under it by more than a better choice of call.
When someone finds a better one, it goes in here first.
"""

from __future__ import annotations

import math
import time
from typing import TYPE_CHECKING, Any

import highspy
import numpy as np

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

#: What the whole update may take, as a multiple of the bare call: tidy, attach, build and handoff, without the solve.
GOAL = 1.3

#: The seconds any update may take, however fast the bare call: a few values go in 0.1 ms, and one polars query is 0.3 ms (#2422).
SMALL_CHANGE = 0.001

#: The phases that are the update; a solver takes the new numbers in the handoff.
UPDATE_PHASES = ('tidy', 'attach', 'build', 'handoff')

#: The matrix goes again whole where more than one coefficient in this many moved, and one call each below that (#2458).
WHOLE_MATRIX = 16

#: The relative gap allowed between the native model's objective and specsolve's.
OBJECTIVE_RTOL = 1e-6


def goal(bare: float) -> float:
    """The seconds an update may take whose bare call takes *bare*."""
    return max(GOAL * bare, SMALL_CHANGE)


class NativeHighs:
    """One model in a ``highspy.Highs`` no specsolve code touches, stepped by the numbers that moved."""

    def __init__(self, tables: Any, options: Mapping[str, Any]) -> None:
        self._highs = highspy.Highs()
        for option, value in {'output_flag': False, 'small_matrix_value': 1e-12, **options}.items():
            self._highs.setOptionValue(option, value)
        self._now = _arrays(tables)
        self._pass(self._now)
        self._highs.run()

    def step(self, tables: Any, objective: float) -> float:
        """The seconds the bare calls took to put *tables*' numbers onto the model.

        Raises:
            ValueError: Another shape or sparsity than the native model holds, or an objective that is not *objective*.
        """
        now = _arrays(tables)
        calls = self._calls(self._now, now)
        start = time.perf_counter()
        for call in calls:
            call()
        seconds = time.perf_counter() - start
        self._now = now
        self._highs.run()
        found = self._highs.getInfo().objective_function_value + tables.objective_constant
        if not math.isclose(found, objective, rel_tol=OBJECTIVE_RTOL, abs_tol=OBJECTIVE_RTOL):
            raise ValueError(f'the bare highspy model solved to {found}, and specsolve to {objective}')
        return seconds

    def _calls(self, was: dict[str, np.ndarray], now: dict[str, np.ndarray]) -> list[Callable[[], object]]:
        """One call per kind of number that moved, every argument built."""
        h = self._highs
        if any(was[k].shape != now[k].shape for k in now) or any((was[k] != now[k]).any() for k in ('starts', 'cols')):
            raise ValueError('the update changed which rows, columns or coefficients there are, not numbers alone')
        calls: list[Callable[[], object]] = []
        if (at := _moved(was, now, 'cost')).size:
            cost = now['cost'][at]
            calls.append(lambda: h.changeColsCost(at.size, at, cost))
        if (cols := _moved(was, now, 'lb', 'ub')).size:
            lb, ub = now['lb'][cols], now['ub'][cols]
            calls.append(lambda: h.changeColsBounds(cols.size, cols, lb, ub))
        if (rows := _moved(was, now, 'lower', 'upper')).size:
            lower, upper = now['lower'][rows], now['upper'][rows]
            calls.append(lambda: h.changeRowsBounds(rows.size, rows, lower, upper))
        if (entries := _moved(was, now, 'values')).size:
            calls.append(self._matrix_call(now, entries))
        return calls

    def _matrix_call(self, now: dict[str, np.ndarray], entries: np.ndarray) -> Callable[[], object]:
        """The whole model again with its basis set back, or a ``changeCoeff`` each, by how many of *entries* moved."""
        h = self._highs
        if entries.size * WHOLE_MATRIX > now['values'].size:

            def whole() -> None:
                basis = h.getBasis()
                self._pass(now)
                h.setBasis(basis)

            return whole
        rows = (np.searchsorted(now['starts'], entries, side='right') - 1).tolist()
        each = list(zip(rows, now['cols'][entries].tolist(), now['values'][entries].tolist(), strict=True))

        def one_by_one() -> None:
            for row, col, value in each:
                h.changeCoeff(row, col, value)

        return one_by_one

    def _pass(self, a: dict[str, np.ndarray]) -> None:
        none = np.empty(0, dtype=np.int32)
        status = self._highs.passModel(
            a['cost'].size,
            a['lower'].size,
            a['values'].size,
            0,
            int(highspy.MatrixFormat.kRowwise),
            int(highspy.HessianFormat.kTriangular),
            int(a['sense'][0]),
            0.0,
            a['cost'],
            a['lb'],
            a['ub'],
            a['lower'],
            a['upper'],
            a['starts'],
            a['cols'],
            a['values'],
            none,
            none,
            np.empty(0),
            a['integral'],
        )
        if status == highspy.HighsStatus.kError:
            raise ValueError('highspy refused the model')


class TimedHandle:
    """A solver's native object, with the seconds of every call made on it from [`listen`][] until ``run``.

    That is what an update spends inside the library: the solve starts at
    ``run``, and reads its vectors after it. Each call costs two clock reads
    more, which fall outside *seconds* and so in the caller's own time.
    """

    def __init__(self, native: Any) -> None:
        self.native = native
        self.seconds = 0.0
        self._listening = False

    def listen(self) -> None:
        self._listening = True

    def __getattr__(self, name: str) -> Any:
        method = getattr(self.native, name)

        def timed(*args: Any, **kwargs: Any) -> Any:
            if name == 'run':
                self._listening = False
            start = time.perf_counter()
            try:
                return method(*args, **kwargs)
            finally:
                if self._listening:
                    self.seconds += time.perf_counter() - start

        setattr(self, name, timed)
        return timed


def _moved(was: dict[str, np.ndarray], now: dict[str, np.ndarray], *names: str) -> np.ndarray:
    """The indices at which any of *names* differs, as HiGHS reads them."""
    changed = np.logical_or.reduce([was[name] != now[name] for name in names])
    return np.flatnonzero(changed).astype(np.int32)


def _arrays(tables: Any) -> dict[str, np.ndarray]:
    """*tables* as the arrays ``passModel`` takes, copied so the next update cannot reach them."""
    from specsolve._sinks.tables import SENSE_CODES

    inf = highspy.kHighsInf
    columns, rows = tables.dense_columns(inf), tables.dense_rows(inf)
    code = {sense: i for i, sense in enumerate(SENSE_CODES)}
    maximize = tables.objective_sense == 'maximize'
    return {
        'cost': columns.cost.copy(),
        'lb': columns.lb.copy(),
        'ub': columns.ub.copy(),
        'integral': columns.integral.astype(np.int32),
        'lower': np.where(rows.sense == code['<='], -inf, rows.constant),
        'upper': np.where(rows.sense == code['>='], inf, rows.constant),
        'starts': tables.row_starts.astype(np.int32),
        'cols': _column(tables.matrix, 'col').astype(np.int32),
        'values': _column(tables.matrix, 'coefficient').copy(),
        'sense': np.array([int(highspy.ObjSense.kMaximize if maximize else highspy.ObjSense.kMinimize)]),
    }


def _column(table: Any, name: str) -> np.ndarray:
    """The column *name* of a solver table, whatever prefix the checkout gives it."""
    return table[next(c for c in table.columns if c.removeprefix('specsolve_') == name)].to_numpy()
