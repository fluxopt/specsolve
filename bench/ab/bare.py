"""How much slower is an update through specsolve than the same update a script makes straight through the solver?

    pixi run -e bench python -m bench.ab.bare <ref> [--sizes tiny s] [--rounds 6] [-k <substring>] [--out bare.md]

Every cell of `bench.ab.updates` on its own two models, ``plain`` and
``linked``, is stepped two ways in two workers a round:

- **specsolve**: ``Model.update``, ``solve`` and the readback, as
  ``--op update`` steps the cell, with the specsolve of ``<ref>``;
- **the script**: a hand-written loop that holds the solver itself and changes
  the loaded model in place, then solves and reads the primal and the duals
  off it. On HiGHS it calls ``deleteRows``, ``deleteCols``, ``addCols``,
  ``addRows``, ``changeCoeff`` per coefficient, ``changeColsCost``,
  ``changeColsBounds`` and ``changeRowsBounds``; on Gurobi ``remove``,
  ``addMVar``, ``addMConstr``, ``chgCoeff`` per coefficient, ``setAttr`` on
  the variables and constraints it changes, and one ``update``.

The script plans with the specsolve of this checkout, whatever ``<ref>`` is, so
every ref is priced against the same script.

The script is given its numbers: each step's arrays are computed off the clock,
from the two builds specsolve makes of the step's data, before and after. So
the script knows which rows and columns come and go, at which index, and every
new number, before its step starts, which a real script has to work out itself.

The time compared is a step's time outside the solve. For specsolve it is the
step's laps without its ``solve`` phase, and for the script its calls before
``run`` or ``optimize``. The solve is the same on both: the solver's run and
the primal and the duals read off it, which specsolve's ``solve`` phase holds.

A cell is ``<update cell>:<solver>``: HiGHS at ``tiny`` and ``s``, and at
``below`` and ``l`` where ``--sizes`` names them, Gurobi at ``tiny`` alone, since its restricted licence stops at 2000 rows and columns.
The rounds, their ABBA order and the verdicts are `bench.ab.compare`'s, with
the script as base and specsolve as head, so *slower* says specsolve's time
outside the solve is more than the script's beyond chance. The first round
checks the two solved the same models: the last step's status and objective
agree to [`SAME_OBJECTIVE`][].
"""

from __future__ import annotations

import argparse
import os
import platform
import statistics
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import polars as pl
import pytest

from bench.ab.compare import ROOT, _discoveries, _git, checkouts, compare, phase_table
from bench.ab.updates import MODELS, UPDATE_SIZES, update_cell
from bench.conftest import BENCH_LOCK, refuse_unless_idle, take_lock

if TYPE_CHECKING:
    from bench.ab.compare import Row

    type Ints = np.ndarray[tuple[int], np.dtype[np.int64]]
    type Floats = np.ndarray[tuple[int], np.dtype[np.float64]]

#: The sizes each solver's cells are taken at: Gurobi's restricted licence stops at 2000 rows and columns.
SOLVER_SIZES = {'highs': ('tiny', 's', 'below', 'l'), 'gurobi': ('tiny',)}

#: The tolerance within which the two sides' objectives are one: both solve to the solver's default tolerances.
SAME_OBJECTIVE = 1e-7


def bare_ids(sizes: list[str]) -> list[str]:
    """Every cell of `bench.ab.updates`'s own models at *sizes*, once per solver that takes the size."""
    return [
        f'update-{change}-{name}-{size}:{solver}'
        for name, model in MODELS.items()
        for change in model.changes
        for solver, taken in SOLVER_SIZES.items()
        for size in sizes
        if size in taken
    ]


@dataclass(frozen=True)
class Plan:
    """One step of the script: what it calls, every index in the solver's own numbering, every number computed.

    The calls go in this order: rows dropped, columns dropped, columns added
    with their coefficients in the rows kept, rows added over every column,
    the coefficients of kept rows and columns that moved, then the costs,
    the column bounds and the rows' constants that moved.
    """

    dropped_rows: Ints
    dropped_columns: Ints
    #: ``cost``, ``lb``, ``ub``, and the coefficients by column: ``starts``, ``rows``, ``values``.
    added_columns: dict[str, np.ndarray]
    #: ``sense``, ``constant``, ``lower``, ``upper``, and the coefficients by row: ``starts``, ``columns``, ``values``.
    added_rows: dict[str, np.ndarray]
    coefficients: tuple[list[int], list[int], list[float]]
    costs: tuple[Ints, Floats]
    bounds: tuple[Ints, Floats, Floats]
    #: The rows whose constant moved, with each one's sense, constant and HiGHS's lower and upper.
    constants: tuple[Ints, np.ndarray, Floats, Floats, Floats]
    objective_constant: float | None


def plan(was: Any, now: Any, rows_at: Ints, columns_at: Ints, infinity: float) -> tuple[Plan, Ints, Ints]:
    """The step from build *was* to build *now*, and where each row and column of *now* lands in the solver.

    *rows_at* and *columns_at* give each row and column of *was* its index in
    the solver. The solver drops its rows and columns in place, closing the
    gaps, and adds new ones after its last, so a kept index shifts down by the
    dropped ones before it.
    """
    from specsolve._engine import readback

    tw, tn = was.tables, now.tables
    earlier_rows = readback.earlier_rows(was, now)
    earlier_columns = readback.earlier_columns(was, now)
    dropped_rows = _dropped(earlier_rows, tw.row_count, rows_at)
    dropped_columns = _dropped(earlier_columns, tw.column_count, columns_at)
    now_rows = _landing(earlier_rows, rows_at, dropped_rows, tw.row_count)
    now_columns = _landing(earlier_columns, columns_at, dropped_columns, tw.column_count)

    rows, columns, values = _entries(tn)
    kept_row, kept_column = earlier_rows[rows] >= 0, earlier_columns[columns] >= 0
    added_rows = _added_rows(tn, earlier_rows, rows, columns, values, now_columns, infinity)
    in_new_columns = kept_row & ~kept_column
    added_columns = _added_columns(
        tn, earlier_columns, rows[in_new_columns], columns[in_new_columns], values[in_new_columns], now_rows, infinity
    )

    was_rows, was_columns, was_values = _entries(tw)
    keep_was = np.isin(was_rows, earlier_rows[earlier_rows >= 0]) & np.isin(
        was_columns, earlier_columns[earlier_columns >= 0]
    )
    both = kept_row & kept_column
    key_now = earlier_rows[rows[both]] * tw.column_count + earlier_columns[columns[both]]
    key_was = was_rows[keep_was] * tw.column_count + was_columns[keep_was]
    moved = _moved_coefficients(key_now, values[both], key_was, was_values[keep_was])
    gone = np.setdiff1d(key_was, key_now)
    changed_rows = np.concatenate(
        [now_rows[rows[both]][moved], _landed(gone // tw.column_count, earlier_rows, now_rows)]
    )
    changed_columns = np.concatenate(
        [now_columns[columns[both]][moved], _landed(gone % tw.column_count, earlier_columns, now_columns)]
    )
    changed_values = np.concatenate([values[both][moved], np.zeros(len(gone))])

    cw, cn = tw.dense_columns(infinity), tn.dense_columns(infinity)
    kept = np.flatnonzero(earlier_columns >= 0)
    before = earlier_columns[kept]
    cost_moved = kept[cn.cost[kept] != cw.cost[before]]
    bound_moved = kept[(cn.lb[kept] != cw.lb[before]) | (cn.ub[kept] != cw.ub[before])]

    rw, rn = tw.dense_rows(infinity), tn.dense_rows(infinity)
    kept = np.flatnonzero(earlier_rows >= 0)
    before = earlier_rows[kept]
    constant_moved = kept[(rn.constant[kept] != rw.constant[before]) | (rn.sense[kept] != rw.sense[before])]
    lower, upper = _row_bounds(rn.sense[constant_moved], rn.constant[constant_moved], infinity)

    step = Plan(
        dropped_rows=dropped_rows,
        dropped_columns=dropped_columns,
        added_columns=added_columns,
        added_rows=added_rows,
        coefficients=(changed_rows.tolist(), changed_columns.tolist(), changed_values.tolist()),
        costs=(now_columns[cost_moved], cn.cost[cost_moved]),
        bounds=(now_columns[bound_moved], cn.lb[bound_moved], cn.ub[bound_moved]),
        constants=(now_rows[constant_moved], rn.sense[constant_moved], rn.constant[constant_moved], lower, upper),
        objective_constant=None if tn.objective_constant == tw.objective_constant else tn.objective_constant,
    )
    return step, now_rows, now_columns


def _dropped(earlier: Ints, count: int, at: Ints) -> Ints:
    """The solver's index of each of the *count* earlier rows or columns no later one maps to, ascending."""
    gone = np.ones(count, dtype=bool)
    gone[earlier[earlier >= 0]] = False
    return np.sort(at[gone])


def _landing(earlier: Ints, at: Ints, dropped: Ints, count: int) -> Ints:
    """Each later index's index in the solver: a kept one shifted down past the dropped, a new one after the last."""
    landing = np.empty(len(earlier), dtype=np.int64)
    kept = earlier >= 0
    was = at[earlier[kept]]
    landing[kept] = was - np.searchsorted(dropped, was)
    landing[~kept] = count - len(dropped) + np.arange(int((~kept).sum()))
    return landing


def _landed(earlier_index: Ints, earlier: Ints, landing: Ints) -> Ints:
    """The solver's index now of each earlier index in *earlier_index*, every one of them kept."""
    later = np.empty(int(earlier.max(initial=-1)) + 1, dtype=np.int64)
    kept = np.flatnonzero(earlier >= 0)
    later[earlier[kept]] = landing[kept]
    return later[earlier_index]


def _entries(tables: Any) -> tuple[Ints, Ints, Floats]:
    """Every coefficient of *tables*' linear rows as ``(row, column, value)``, in row order."""
    from specsolve._names import InternalColumn

    rows = np.repeat(np.arange(tables.row_count, dtype=np.int64), np.diff(tables.row_starts))
    return (
        rows,
        tables.matrix[InternalColumn.COL].to_numpy().astype(np.int64),
        tables.matrix[InternalColumn.COEFFICIENT].to_numpy(),
    )


def _moved_coefficients(key_now: Ints, now: Floats, key_was: Ints, was: Floats) -> np.ndarray:
    """Which of *now*'s coefficients, at *key_now*, has no coefficient at the same key in *was* or another value."""
    order = np.argsort(key_was)
    at = np.minimum(np.searchsorted(key_was[order], key_now), max(len(key_was) - 1, 0))
    found = (key_was[order][at] == key_now) if len(key_was) else np.zeros(len(key_now), dtype=bool)
    return ~found | (was[order][at] != now)


def _row_bounds(sense: np.ndarray, constant: Floats, infinity: float) -> tuple[Floats, Floats]:
    """HiGHS's lower and upper for each row's sense code and constant."""
    from specsolve._sinks.tables import SENSE_CODES

    return (
        np.where(sense == SENSE_CODES['<='], -infinity, constant),
        np.where(sense == SENSE_CODES['>='], infinity, constant),
    )


def _added_rows(
    tables: Any, earlier: Ints, rows: Ints, columns: Ints, values: Floats, landing: Ints, infinity: float
) -> dict[str, np.ndarray]:
    """The rows only *tables* has, in its order, over the solver's columns once the new ones are added."""
    new = np.flatnonzero(earlier < 0)
    inside = np.isin(rows, new)
    counts = np.bincount(np.searchsorted(new, rows[inside]), minlength=len(new))
    dense = tables.dense_rows(infinity)
    lower, upper = _row_bounds(dense.sense[new], dense.constant[new], infinity)
    return {
        'sense': dense.sense[new],
        'constant': dense.constant[new],
        'lower': lower,
        'upper': upper,
        'starts': np.concatenate([[0], np.cumsum(counts)[:-1]]).astype(np.int32) if len(new) else np.empty(0, np.int32),
        'columns': landing[columns[inside]].astype(np.int32),
        'values': values[inside],
    }


def _added_columns(
    tables: Any, earlier: Ints, rows: Ints, columns: Ints, values: Floats, landing: Ints, infinity: float
) -> dict[str, np.ndarray]:
    """The columns only *tables* has, in its order, with their coefficients in the rows the solver keeps."""
    new = np.flatnonzero(earlier < 0)
    order = np.lexsort((rows, columns))
    counts = np.bincount(np.searchsorted(new, columns[order]), minlength=len(new))
    dense = tables.dense_columns(infinity)
    return {
        'cost': dense.cost[new],
        'lb': dense.lb[new],
        'ub': dense.ub[new],
        'starts': np.concatenate([[0], np.cumsum(counts)[:-1]]).astype(np.int32) if len(new) else np.empty(0, np.int32),
        'rows': landing[rows[order]].astype(np.int32),
        'values': values[order],
    }


class HighsScript:
    """A model loaded into ``highspy`` and changed in place, as a script that holds the solver writes it."""

    def __init__(self, tables: Any) -> None:
        import highspy

        from specsolve._names import InternalColumn

        self.infinity = highspy.kHighsInf
        h = highspy.Highs()
        h.setOptionValue('output_flag', False)
        h.setOptionValue('threads', 1)
        cols, rows = tables.dense_columns(self.infinity), tables.dense_rows(self.infinity)
        lower, upper = _row_bounds(rows.sense, rows.constant, self.infinity)
        sense = highspy.ObjSense.kMaximize if tables.objective_sense == 'maximize' else highspy.ObjSense.kMinimize
        empty_i, empty_f = np.empty(0, dtype=np.int32), np.empty(0, dtype=np.float64)
        h.passModel(
            tables.column_count,
            tables.row_count,
            tables.matrix.height,
            0,
            int(highspy.MatrixFormat.kRowwise),
            int(highspy.HessianFormat.kTriangular),
            int(sense),
            tables.objective_constant,
            cols.cost,
            cols.lb,
            cols.ub,
            lower,
            upper,
            tables.row_starts.astype(np.int32),
            tables.matrix[InternalColumn.COL].to_numpy().astype(np.int32),
            tables.matrix[InternalColumn.COEFFICIENT].to_numpy(),
            empty_i,
            empty_i,
            empty_f,
            np.zeros(tables.column_count, dtype=np.int32),
        )
        self.h = h

    def apply(self, step: Plan) -> None:
        h = self.h
        if len(step.dropped_rows):
            h.deleteRows(len(step.dropped_rows), step.dropped_rows.astype(np.int32))
        if len(step.dropped_columns):
            h.deleteCols(len(step.dropped_columns), step.dropped_columns.astype(np.int32))
        new = step.added_columns
        if len(new['cost']):
            h.addCols(
                len(new['cost']),
                new['cost'],
                new['lb'],
                new['ub'],
                len(new['values']),
                new['starts'],
                new['rows'],
                new['values'],
            )
        new = step.added_rows
        if len(new['lower']):
            h.addRows(
                len(new['lower']),
                new['lower'],
                new['upper'],
                len(new['values']),
                new['starts'],
                new['columns'],
                new['values'],
            )
        for row, column, value in zip(*step.coefficients, strict=True):
            h.changeCoeff(row, column, value)
        at, cost = step.costs
        if len(at):
            h.changeColsCost(len(at), at.astype(np.int32), cost)
        at, lb, ub = step.bounds
        if len(at):
            h.changeColsBounds(len(at), at.astype(np.int32), lb, ub)
        at, _, _, lower, upper = step.constants
        if len(at):
            h.changeRowsBounds(len(at), at.astype(np.int32), lower, upper)
        if step.objective_constant is not None:
            h.changeObjectiveOffset(step.objective_constant)

    def solve(self) -> tuple[str, float]:
        """The run, then the primal and the duals read off HiGHS, as a loop's next step needs them."""
        import highspy

        h = self.h
        h.run()
        solution = h.getSolution()
        np.asarray(solution.col_value)
        np.asarray(solution.row_dual)
        ok = h.getModelStatus() == highspy.HighsModelStatus.kOptimal
        return ('ok' if ok else 'error'), h.getInfo().objective_function_value

    def iterations(self) -> int:
        return int(self.h.getInfo().simplex_iteration_count)


class GurobiScript:
    """A model loaded into ``gurobipy`` and changed in place, as a script that holds the solver writes it."""

    def __init__(self, tables: Any) -> None:
        import gurobipy as gp
        import scipy.sparse

        from specsolve._names import InternalColumn

        grb = gp.GRB
        self.infinity = grb.INFINITY
        self.env = gp.Env(params={'OutputFlag': 0, 'Threads': 1})
        self.senses = _gurobi_senses()
        cols, rows = tables.dense_columns(self.infinity), tables.dense_rows(self.infinity)
        matrix = scipy.sparse.csr_matrix(
            (
                tables.matrix[InternalColumn.COEFFICIENT].to_numpy(),
                tables.matrix[InternalColumn.COL].to_numpy(),
                tables.row_starts,
            ),
            shape=(tables.row_count, tables.column_count),
        ).tocsc()
        self.m = gp.loadModel(
            env=self.env,
            numvars=tables.column_count,
            numconstrs=tables.row_count,
            modelsense=grb.MAXIMIZE if tables.objective_sense == 'maximize' else grb.MINIMIZE,
            objcon=tables.objective_constant,
            obj=cols.cost,
            lb=cols.lb,
            ub=cols.ub,
            constr_csc=(matrix.data, matrix.indices, matrix.indptr),
            sense=self.senses[rows.sense],
            rhs=rows.constant,
        )
        self.m.update()
        self.variables, self.constraints = self.m.getVars(), self.m.getConstrs()

    def apply(self, step: Plan) -> None:
        import gurobipy as gp
        import scipy.sparse

        m = self.m
        if len(step.dropped_rows):
            m.remove([self.constraints[i] for i in step.dropped_rows.tolist()])
            self.constraints = _kept(self.constraints, step.dropped_rows)
        if len(step.dropped_columns):
            m.remove([self.variables[i] for i in step.dropped_columns.tolist()])
            self.variables = _kept(self.variables, step.dropped_columns)
        new = step.added_columns
        if len(new['cost']):
            self.variables += m.addMVar(len(new['cost']), lb=new['lb'], ub=new['ub'], obj=new['cost']).tolist()
            column = np.repeat(
                len(self.variables) - len(new['cost']) + np.arange(len(new['cost'])),
                np.diff([*new['starts'], len(new['values'])]),
            )
            for row, at, value in zip(new['rows'].tolist(), column.tolist(), new['values'].tolist(), strict=True):
                m.chgCoeff(self.constraints[row], self.variables[at], value)
        new = step.added_rows
        if len(new['sense']):
            matrix = scipy.sparse.csr_matrix(
                (new['values'], new['columns'], np.append(new['starts'], len(new['values']))),
                shape=(len(new['sense']), len(self.variables)),
            )
            added = m.addMConstr(matrix, gp.MVar.fromlist(self.variables), self.senses[new['sense']], new['constant'])
            self.constraints += added.tolist()
        for row, column, value in zip(*step.coefficients, strict=True):
            m.chgCoeff(self.constraints[row], self.variables[column], value)
        at, cost = step.costs
        if len(at):
            m.setAttr('Obj', [self.variables[i] for i in at.tolist()], cost)
        at, lb, ub = step.bounds
        if len(at):
            chosen = [self.variables[i] for i in at.tolist()]
            m.setAttr('LB', chosen, lb)
            m.setAttr('UB', chosen, ub)
        at, sense, constant, _, _ = step.constants
        if len(at):
            chosen = [self.constraints[i] for i in at.tolist()]
            m.setAttr('Sense', chosen, self.senses[sense].astype(str).tolist())
            m.setAttr('RHS', chosen, constant)
        if step.objective_constant is not None:
            m.ObjCon = step.objective_constant
        m.update()

    def solve(self) -> tuple[str, float]:
        """The run, then the primal and the duals read off Gurobi, as a loop's next step needs them."""
        m = self.m
        m.optimize()
        m.getAttr('X')
        m.getAttr('Pi')
        return ('ok' if m.Status == 2 else 'error'), m.ObjVal

    def iterations(self) -> int:
        return int(self.m.IterCount)


def _gurobi_senses() -> np.ndarray:
    """Gurobi's sense letter at each of specsolve's sense codes, as bytes, which ``loadModel`` reads without converting each."""
    from specsolve._sinks.tables import SENSE_CODES

    return np.array([{'<=': b'<', '>=': b'>', '==': b'='}[sense] for sense in SENSE_CODES])


def _kept(items: list[Any], dropped: Ints) -> list[Any]:
    """*items* without those at *dropped*, in order: what the solver's own numbering closes up to."""
    gone = set(dropped.tolist())
    return [item for i, item in enumerate(items) if i not in gone]


#: The script for each solver a cell names.
SCRIPTS = {'highs': HighsScript, 'gurobi': GurobiScript}


def table(rows: list[Row], header: list[str]) -> str:
    """The rows as markdown: each side's median time outside the solve, their difference and ratio, the iterations."""
    lines = [
        *header,
        '',
        '| cell | columns | rows | specsolve ms | script ms | difference ms | ratio | script lower in | verdict '
        '| iterations per step, specsolve · script | specsolve in its solve phase, not in the library, ms |',
        '|---|--:|--:|--:|--:|--:|--:|--:|---|--:|--:|',
    ]
    for r in rows:
        if r.error:
            lines.append(f'| `{r.cell}` | | | | | | | | error: {r.error} | | |')
            continue
        specsolve = statistics.median(x[r.metric] for x in r.head)
        script = statistics.median(x[r.metric] for x in r.base)
        own = [x['own_solve_seconds'] for x in r.head if x.get('own_solve_seconds') is not None]
        lines.append(
            f'| `{r.cell}` | {r.head[0]["columns"]} | {r.head[0]["rows"]} | {specsolve * 1e3:.3g} | {script * 1e3:.3g} '
            f'| {(specsolve - script) * 1e3:+.3g} | {statistics.median(r.ratios):.3g} '
            f'| {sum(x > 1 for x in r.ratios)}/{len(r.ratios)} | {r.verdict} '
            f'| {statistics.median(x["iterations"] for x in r.head):.3g} · '
            f'{statistics.median(x["iterations"] for x in r.base):.3g} '
            f'| {f"{statistics.median(own) * 1e3:.3g}" if own else "—"} |'
        )
    lines += ['', *_discoveries([r.verdict for r in rows], 'cells')]
    lines += [
        '',
        'Where the time went, the script as base and specsolve as head: the script has `update` and `solve`, '
        "specsolve its own phases, and `solve` compares the two solves' times.",
        *phase_table(rows),
    ]
    return '\n'.join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('ref')
    parser.add_argument('--sizes', nargs='+', choices=sorted({s for taken in SOLVER_SIZES.values() for s in taken}))
    parser.add_argument('--rounds', type=int, default=6)
    parser.add_argument('-k', dest='select', help='only the cells whose id contains this')
    parser.add_argument('--out', type=Path, help='the report as markdown, for the PR')
    args = parser.parse_args()
    try:
        take_lock(BENCH_LOCK)
        refuse_unless_idle(os.getloadavg()[0], os.cpu_count() or 1)
    except pytest.UsageError as e:
        raise SystemExit(str(e)) from None
    try:
        _run(args)
    finally:
        BENCH_LOCK.unlink(missing_ok=True)


def _run(args: argparse.Namespace) -> None:
    selected = [c for c in bare_ids(args.sizes or list(UPDATE_SIZES)) if not args.select or args.select in c]
    for c in selected:
        update_cell(c)
    before = os.getloadavg()
    with checkouts(args.ref) as [(sha, tree)]:
        rows = compare(
            selected,
            ROOT,
            tree,
            rounds=args.rounds,
            ops={'base': 'bare', 'head': 'update'},
            metric='outside_seconds',
            same_within=SAME_OBJECTIVE,
        )
    after = os.getloadavg()
    header = [
        f'specsolve at `{args.ref}` (`{sha[:8]}`) against a script that changes the loaded solver in place, '
        f"planned at this checkout's `{_git('rev-parse', '--short=8', 'HEAD')}`.",
        "What is counted: one step of the update, per step, outside the solve: specsolve's laps of `Model.update` "
        "and `solve` without its `solve` phase, and the script's calls before `run` or `optimize`; one thread; "
        f'{args.rounds} rounds per side, ABBA, a fresh process per side per round. The values are medians; '
        'the ratio is the median paired ratio, specsolve over the script.',
        f'Machine: {os.cpu_count()} cores, {platform.python_version()}, polars {pl.__version__}; '
        f'load average {before[0]:.2f} before, {after[0]:.2f} after.',
    ]
    report = table(rows, header)
    print(report)
    if args.out:
        args.out.write_text(report + '\n')
    sys.exit(any(r.verdict in ('differs', 'error') for r in rows))


if __name__ == '__main__':
    main()
