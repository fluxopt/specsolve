"""Benders decomposition: one spec solved as a master and a subproblem, answered as the whole model.

[`Benders`][] is what ``decomposition=`` takes on [`solve`][specsolve._api.solve]
and [`solve_over`][specsolve._sweep.solve_over.solve_over]. ``mathspec.benders``
splits the spec before any data is read; this module runs the loop over the
two models it gives and hands back a [`Result`][specsolve._answer.result.Result]
of the spec as written, so a reader cannot tell it from a solve of the whole
model except where duals are asked for.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field, fields, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Literal

import mathspec
import numpy as np
import polars as pl

from specsolve import _parquet as parquet
from specsolve._answer import WHOLE, Answer
from specsolve._answer.records import METRICS_SCHEMA, Decomposition, Metrics, Record
from specsolve._answer.result import Expressions, Result
from specsolve._api import SolveOptions, _provenance, attach_sources, build
from specsolve._archive_layout import carried_sources, check_the_target, write_archive
from specsolve._collect import collected
from specsolve._engine import readback
from specsolve._inputs import as_program, as_spec
from specsolve._names import COEFF, COL, VALUE
from specsolve._sweep.sweep import Sweep
from specsolve.errors import SpecsolveError

if TYPE_CHECKING:
    from collections.abc import Generator, Mapping, Sequence

    from mathspec.spec import BendersSplit, Spec

    from specsolve._answer.outputs import Output
    from specsolve._api import Model
    from specsolve._inputs import Label, Source, SpecLike
    from specsolve._sinks.tables import SinkTables
    from specsolve._start import Start

#: What a decomposed answer says in place of the duals of the whole model.
NO_DUALS = (
    'a decomposed solve has no duals of the whole model: the master and the subproblem price other problems. '
    "Solve without decomposition=, or pass Benders(duals='subproblem') for the prices of the subproblem at "
    'the first stage it chose.'
)

#: Why a constraint only the master holds has no dual, where the subproblem's are carried.
MASTER_ONLY = (
    "a constraint only the master holds has no dual with duals='subproblem': the subproblem prices its own rows "
    'at the first stage the answer holds, and the master prices another problem.'
)

#: Why a first-stage variable has no reduced cost, where the subproblem's are carried.
FIRST_STAGE_ONLY = (
    "a first-stage variable has no reduced cost with duals='subproblem': the subproblem holds it fixed, and the "
    'master prices another problem.'
)

#: Why a decomposed answer has no basis, which no single solve of the whole model left.
NO_BASIS = (
    'a decomposed solve ends on no basis of the whole model: the master and the subproblem each end on their own.'
)

#: The columns of [`Run.steps`][], in order.
STEP_COLUMNS = {
    'step': pl.Int64,
    'kind': pl.String,
    'lower': pl.Float64,
    'upper': pl.Float64,
    'gap': pl.Float64,
    'master_status': pl.String,
    'master_objective': pl.Float64,
    'master_seconds': pl.Float64,
    'subproblem_status': pl.String,
    'subproblem_objective': pl.Float64,
    'subproblem_seconds': pl.Float64,
}

_LABELS = {'str': pl.String, 'int': pl.Int64, 'float': pl.Float64, 'datetime': pl.Datetime('us')}


@dataclass(frozen=True)
class Benders:
    """Solve a spec by Benders decomposition: a master over the first stage, and a subproblem over the rest.

    Pass it as ``decomposition=`` to [`solve`][specsolve._api.solve] or
    [`solve_over`][specsolve._sweep.solve_over.solve_over]::

        sps.solve(spec, sources, decomposition=sps.Benders(first_stage=['cap'], lower_bound=0, max_steps=50))

    The answer is a [`Result`][specsolve._answer.result.Result] of the spec as
    written: every variable's value, the objective, and an archive laid out as
    a solve of the whole model lays it out. The split is ``mathspec.benders``,
    which refuses at load what the cuts do not describe exactly. The loop
    adds textbook cuts only, and is deterministic: the same spec, data and
    solver give the same steps.

    Attributes:
        first_stage: The variables the master decides. The subproblem takes
            each as fixed, and its dual on that fixing is the slope of a cut.
        lower_bound: A lower bound on the subproblem's objective at any first
            stage, such as ``0`` for a cost. The master starts from it, and a
            subproblem objective below it is refused: an invalid bound cuts off
            the optimum.
        max_steps: How many subproblem solves the loop may take. A loop that
            reaches it answers ``iteration_limit`` with the best first stage
            it found. There is no time limit, so a run does not depend on the
            machine.
        tolerance: The relative gap at which the loop stops:
            ``upper - lower <= tolerance * |upper|``.
        feasibility: ``'cuts'`` answers an infeasible subproblem with a
            feasibility cut, read off its dual ray; ``'refuse'`` raises, for a
            model whose every first stage has a feasible second stage.
        duals: ``None`` leaves the answer without duals, as a mixed-integer
            solve does. ``'subproblem'`` carries the duals of the subproblem's
            constraints, and the reduced costs of its variables, at the first
            stage the answer holds. They equal the whole model's wherever that
            subproblem's duals are unique. A constraint only the master holds,
            and a first-stage variable, have none.
        solver_name_master: The master's solver, which is often
            mixed-integer; ``None`` takes the call's ``solver_name``. Naming
            one needs *solver_options_master* too. The subproblem always runs
            on the call's solver and options.
        solver_options_master: The master's ``solver_options``, in place of
            the call's rather than merged into them; ``{}`` for none. ``None``
            takes the call's.
    """

    first_stage: Sequence[str]
    lower_bound: float
    max_steps: int
    tolerance: float = 1e-6
    feasibility: Literal['cuts', 'refuse'] = 'cuts'
    duals: Literal['subproblem'] | None = None
    solver_name_master: str | None = None
    solver_options_master: Mapping[str, object] | None = None

    def __post_init__(self) -> None:
        if isinstance(self.first_stage, str):
            raise SpecsolveError(
                f'first_stage={self.first_stage!r} is one string, which would name each of its letters. '
                f'Pass a list: first_stage=[{self.first_stage!r}].'
            )
        object.__setattr__(self, 'first_stage', tuple(self.first_stage))
        if self.solver_name_master is not None and self.solver_options_master is None:
            raise SpecsolveError(
                f'Benders(solver_name_master={self.solver_name_master!r}) needs solver_options_master too: the '
                f"call's options are never carried to a master solver you name. Pass solver_options_master={{}} "
                f'for none.'
            )
        if not math.isfinite(self.lower_bound):
            raise SpecsolveError(
                f'lower_bound={self.lower_bound!r}: the master starts from it, so it is a number. Write a bound '
                f'the subproblem objective cannot fall below, such as 0 for a cost.'
            )
        if isinstance(self.max_steps, bool) or not isinstance(self.max_steps, int) or self.max_steps < 1:
            raise SpecsolveError(f'max_steps={self.max_steps!r}: write a whole number of steps, 1 or more.')
        if not self.tolerance >= 0:
            raise SpecsolveError(f'tolerance={self.tolerance!r}: write a relative gap of 0 or more, such as 1e-6.')
        if self.feasibility not in ('cuts', 'refuse'):
            raise SpecsolveError(f"feasibility={self.feasibility!r}: write 'cuts' or 'refuse'.")
        if self.duals not in (None, 'subproblem'):
            raise SpecsolveError(f"duals={self.duals!r}: write None or 'subproblem'.")

    def to_dict(self) -> dict[str, object]:
        """This decomposition as plain data, each field that differs from its default and the three that have none.

        [`method_from`][] reads it back, dispatching on ``kind``, so an
        answer's archive keeps it as its ``config``.
        """
        written: dict[str, object] = {
            'kind': 'benders',
            'first_stage': list(self.first_stage),
            'lower_bound': self.lower_bound,
            'max_steps': self.max_steps,
        }
        for name, default in (
            ('tolerance', 1e-6),
            ('feasibility', 'cuts'),
            ('duals', None),
            ('solver_name_master', None),
        ):
            if getattr(self, name) != default:
                written[name] = getattr(self, name)
        if self.solver_options_master is not None:
            written['solver_options_master'] = dict(self.solver_options_master)
        return written

    def _solve(
        self,
        spec: SpecLike,
        sources: Mapping[str, Source],
        options: SolveOptions,
        archive: str | Path | None,
        start: Result | Start | None = None,
    ) -> Result:
        """What ``solve(..., decomposition=self)`` returns, written to *archive* where one is given."""
        out = None if archive is None else Path(archive)
        if out is not None:
            parquet.require('archive=')
            check_the_target(out)
        loop = _Loop(self, as_spec(spec), sources, options, start=start)
        result = loop.run().result
        if out is None:
            return result
        return _archived(out, result, loop)


def driven(
    benders: Benders,
    spec: SpecLike,
    sources: Mapping[str, Source],
    options: SolveOptions,
    *,
    start: Result | Start | None = None,
    keep_answers: bool = False,
) -> Run:
    """The loop with what it did beside the answer: the steps, the cuts and, where *keep_answers*, each step's answers.

    Private, for the tests and for whoever studies one decomposition; the
    verbs read only its result.
    """
    return _Loop(benders, as_spec(spec), sources, options, start=start, keep_answers=keep_answers).run()


@dataclass(frozen=True)
class Run:
    """What one Benders loop did, beside the answer it gave, as [`driven`][] returns it. Nothing here reaches an archive."""

    #: The answer, as ``solve(..., decomposition=...)`` returns it.
    result: Result
    #: One row per step, in order: ``(step, kind, lower, upper, gap,
    #: master_status, master_objective, master_seconds, subproblem_status,
    #: subproblem_objective, subproblem_seconds)``. ``kind`` is the cut the
    #: step added, ``optimality`` or ``feasibility``; ``lower`` is the master's
    #: objective after that cut, and ``upper`` the best whole-model objective
    #: found so far, ``inf`` until a subproblem is feasible.
    steps: pl.DataFrame
    #: Every cut, as the master's parameter tables hold them, keyed by
    #: parameter name.
    cuts: Mapping[str, pl.DataFrame]
    #: Each master solve's answer keyed by ``step``, ``0`` being the master
    #: with no cut; ``None`` unless the run was asked to keep answers.
    master: Sweep | None = None
    #: Each subproblem solve's answer keyed by ``step``; ``None`` unless the
    #: run was asked to keep answers.
    subproblem: Sweep | None = None


@dataclass
class _Best:
    """The step that set the upper bound: its first stage from the master and its subproblem answer."""

    step: int
    first_stage: dict[str, pl.DataFrame]
    sub: Result


@dataclass
class _Loop:
    """One run of the loop over one spec and its data.

    Builds each model once and puts the next step's numbers on it with
    ``update``, so the subproblem keeps its solver between steps. Closes both
    models whatever the loop raises.
    """

    benders: Benders
    spec: Spec
    sources: Mapping[str, Source]
    options: SolveOptions
    start: Result | Start | None = None
    keep_answers: bool = False
    split: BendersSplit = field(init=False)
    tidied: dict[str, pl.DataFrame] = field(init=False)
    master_model: Model | None = None
    sub_model: Model | None = None
    #: How many steps the loop has taken so far.
    steps: int = 0

    def __post_init__(self) -> None:
        self.split = mathspec.benders(self.spec, self.benders.first_stage)
        self._refuse_before_any_solve()
        self.tidied, _ = attach_sources(as_program(self.spec), self.sources)

    def _refuse_before_any_solve(self) -> None:
        """Refuse what the loop cannot answer exactly, before any data is read."""
        if self.options.outputs & {'basis'}:
            raise SpecsolveError(f"outputs={{'basis'}}: {NO_BASIS} Ask for the other outputs.")
        if 'reduced_cost' in self.options.outputs and self.benders.duals is None:
            raise SpecsolveError(
                f"outputs={{'reduced_cost'}}: {NO_DUALS} Reduced costs come with the duals, so they need it too."
            )
        if self.benders.feasibility == 'cuts':
            self._refuse_unprovable_feasibility_cuts()
        self._master_options  # noqa: B018 — builds the master's options, which checks its solver
        needs = {'gurobi': ('InfUnbdInfo', 1), 'xpress': ('presolve', 0)}
        solver_name = self.options.solver_name
        if self.benders.feasibility == 'cuts' and solver_name in needs:
            option, value = needs[solver_name]
            given = {k.casefold(): v for k, v in (self.options.solver_options or {}).items()}
            if given.get(option.casefold()) != value:
                raise SpecsolveError(
                    f"feasibility='cuts' reads an infeasible subproblem's dual ray, which {solver_name} "
                    f'leaves only with {{{option!r}: {value!r}}} in solver_options. Add it, or pass '
                    f"Benders(feasibility='refuse') for a model whose every first stage is feasible."
                )

    def _refuse_unprovable_feasibility_cuts(self) -> None:
        """Refuse a subproblem variable whose bounds a dual ray's proof does not cover.

        ``dual_ray`` proves infeasibility as ``Σ weight·rhs > 0``, which holds
        only where every column is free or bounded below by zero, since no
        bound's share of the ray is read back.
        """
        for name, entry in self.split.sub.variables.items():
            if entry.bounds.upper is not None or entry.bounds.lower not in (None, 0, 0.0):
                raise SpecsolveError(
                    f"feasibility='cuts': the subproblem variable '{name}' has bounds "
                    f'{{lower: {entry.bounds.lower}, upper: {entry.bounds.upper}}}, and a feasibility cut is read off a '
                    f'dual ray only where every subproblem variable is free or has lower bound 0 and no upper bound. '
                    f"State the bound as a constraint, make '{name}' first-stage, or pass "
                    f"Benders(feasibility='refuse') for a model whose every first stage is feasible."
                )

    @property
    def _master_options(self) -> SolveOptions:
        """The master's options: its own solver where named, and options that never cross from another solver.

        Built with ``replace``, which runs the solver check again, so a master
        solver this environment cannot run is refused before any build.
        """
        given, call = self.benders, self.options
        solver_options = (
            call.solver_options if given.solver_options_master is None else dict(given.solver_options_master)
        )
        return replace(
            call,
            solver_name=given.solver_name_master or call.solver_name,
            solver_options=solver_options,
            outputs=call.outputs - {'reduced_cost'},
        )

    @property
    def _sub_options(self) -> SolveOptions:
        """The subproblem's options: the call's, always."""
        return self.options

    def _declared_by(self, spec: Spec) -> dict[str, pl.DataFrame]:
        """The tidy sources *spec* declares, out of the whole spec's."""
        names = {*spec.parameters, *spec.dimensions, *spec.relations}
        return {name: table for name, table in self.tidied.items() if name in names}

    def _empty_cuts(self) -> dict[str, pl.DataFrame]:
        """The master's cut tables before any cut: every cut dimension without a member."""
        split, program = self.split, as_program(self.spec)
        tables: dict[str, pl.DataFrame] = {
            split.recourse_lower: pl.DataFrame({VALUE: [float(self.benders.lower_bound)]})
        }
        for cuts in (split.optimality, split.feasibility):
            tables[cuts.dimension] = pl.DataFrame(schema={cuts.dimension: pl.Int64})
            tables[cuts.constant] = pl.DataFrame(schema={cuts.dimension: pl.Int64, VALUE: pl.Float64})
            for variable, slope in cuts.slopes.items():
                dims = program.variables[variable].dims
                schema = {cuts.dimension: pl.Int64, **{d: _LABELS[program.dimensions[d].dtype] for d in dims}}
                tables[slope] = pl.DataFrame(schema={**schema, VALUE: pl.Float64})
        return tables

    def run(self) -> Run:
        try:
            return self._run()
        finally:
            for model in (self.master_model, self.sub_model):
                if model is not None:
                    model.close()

    def _run(self) -> Run:
        split, given = self.split, self.benders
        cuts = self._empty_cuts()
        self.master_model = build(split.master, {**self._declared_by(split.master), **cuts})
        masters: list[tuple[int, Answer]] = []
        subs: list[tuple[int, Answer]] = []
        rows: list[dict[str, object]] = []
        upper, lower, best = math.inf, -math.inf, None
        converged = False
        proposal = self._started()
        if proposal is None:
            master = self.master_model._solve(self._master_options, None)
            if self.keep_answers:
                masters.append((0, _kept(master)))
            if not master.has_primal:
                return self._ended(master, rows, cuts, masters, subs)
            lower = master.objective
            proposal, first_cost = self._proposed(master)
        else:
            first_cost = self._first_cost(proposal) if self._holds_in_master(proposal) else None
        for step in range(given.max_steps):
            fixed = {split.fixed[v]: table for v, table in proposal.items()}
            if self.sub_model is None:
                self.sub_model = build(split.sub, {**self._declared_by(split.sub), **fixed})
            else:
                self.sub_model.update(fixed)
            sub = self.sub_model._solve(self._sub_options, 'previous')
            if self.keep_answers:
                subs.append((step, _kept(sub)))
            if sub.has_primal:
                self._refuse_below_the_bound(sub)
                if first_cost is not None and first_cost + sub.objective < upper:
                    upper = first_cost + sub.objective
                    best = _Best(step, proposal, sub)
                kind = 'optimality'
                constant, slopes = _optimality_cut(split, sub, proposal)
            elif sub.termination_condition == 'infeasible' and given.feasibility == 'cuts':
                kind = 'feasibility'
                constant, slopes = _feasibility_cut(split, sub, self.sub_model)
            else:
                raise SpecsolveError(_subproblem_ended_message(sub, step, given.feasibility))
            cuts = _appended(cuts, split, kind, constant, slopes)
            self.master_model.update(cuts)
            master = self.master_model._solve(self._master_options, None)
            if self.keep_answers:
                masters.append((step + 1, _kept(master)))
            lower = master.objective if master.has_primal else lower
            rows.append(_step_row(step, kind, lower, upper, master, sub))
            self.steps = len(rows)
            if not master.has_primal:
                return self._ended(master, rows, cuts, masters, subs)
            if upper < math.inf and upper - lower <= given.tolerance * abs(upper):
                converged = True
                break
            proposal, first_cost = self._proposed(master)
        result = self._answer(best, upper, lower, converged=converged)
        return self._run_of(result, rows, cuts, masters, subs)

    def _proposed(self, master: Result) -> tuple[dict[str, pl.DataFrame], float]:
        """The first stage *master* proposes, and what it costs: the master's objective less its recourse."""
        split = self.split
        proposal = {v: master.primal(v) for v in split.first_stage}
        return proposal, master.objective - master.primal(split.recourse)[VALUE].item()

    def _started(self) -> dict[str, pl.DataFrame] | None:
        """The first stage *start* gives the loop to begin from, or ``None`` where the master proposes the first.

        Only the first-stage values are read: each stage's solver carries
        itself on from step to step.

        Raises:
            SpecsolveError: A start with no value of any first-stage variable.
        """
        if self.start is None:
            return None
        first = self.split.first_stage
        if isinstance(self.start, Result):
            given = {v: self.start.primal(v) for v in first if v in self.start._answer.tables.get('primal', {})}
        else:
            given = {v: table for v, table in self.start.get('primal', {}).items() if v in first}
        if not given:
            raise SpecsolveError(
                f'start= with decomposition= begins the loop at the first stage it gives, and this start gives no '
                f'value of {list(first)}: a basis alone, or values of other variables, give the loop nothing to '
                f'begin from. Pass a start whose primal holds the first-stage variables, or drop start=.'
            )
        return given

    def _holds_in_master(self, proposal: Mapping[str, pl.DataFrame]) -> bool:
        """Whether *proposal* meets the first-stage bounds and every master row, so its cost may set the upper bound.

        A cut from any first stage is valid, but only a first stage the
        whole model admits may be the answer. Checked before the first cut,
        when every master row is one the source spec states.
        """
        assert self.master_model is not None, 'the master is built before the loop asks it'
        built = self.master_model._standing('to check a start against')
        tables = built.tables
        if tables.qmatrix.height:
            return False
        x = readback.matched_values(built, {v: table.lazy() for v, table in proposal.items()})
        given = ~np.isnan(x)
        lower, upper = tables.cols['lb'].to_numpy(), tables.cols['ub'].to_numpy()
        if np.any(x[given] < lower[given] - _FEASIBLE * (1 + np.abs(lower[given]))):
            return False
        if np.any(x[given] > upper[given] + _FEASIBLE * (1 + np.abs(upper[given]))):
            return False
        activity = _row_activity(tables, x)
        rhs = tables.rows['rhs'].to_numpy()
        sense = tables.rows['sense'].cast(pl.String).to_numpy()
        slack = _FEASIBLE * (1 + np.abs(rhs))
        holds = np.where(
            sense == '<=',
            activity <= rhs + slack,
            np.where(sense == '>=', activity >= rhs - slack, np.abs(activity - rhs) <= slack),
        )
        return bool(holds.all())

    def _first_cost(self, proposal: Mapping[str, pl.DataFrame]) -> float:
        """What *proposal* costs in the master's objective, the recourse left out."""
        assert self.master_model is not None, 'the master is built before the loop asks it'
        split = self.split
        values = {**proposal, split.recourse: pl.DataFrame({VALUE: [0.0]})}
        read = self.master_model._evaluator(values, None, NO_DUALS)
        objective = split.master.objective
        assert objective is not None, 'a master always minimises its recourse'
        return _total(read(objective.expression)[VALUE])

    def _refuse_below_the_bound(self, sub: Result) -> None:
        if sub.objective < self.benders.lower_bound - 1e-9 * max(1.0, abs(self.benders.lower_bound)):
            raise SpecsolveError(
                f'the subproblem reached {sub.objective!r}, below lower_bound={self.benders.lower_bound!r}, so the '
                f'master started from a bound that cuts off first stages the whole model may choose. Pass a '
                f'lower_bound no subproblem objective can fall below.'
            )

    def _ended(
        self,
        master: Result,
        rows: list[dict[str, object]],
        cuts: Mapping[str, pl.DataFrame],
        masters: list[tuple[int, Answer]],
        subs: list[tuple[int, Answer]],
    ) -> Run:
        """The run of a master that left no first stage: the whole model ends as the master did, with no values."""
        record = Record.of(
            master.termination_condition,
            math.nan,
            has_primal=False,
            solved_at=datetime.now(UTC),
            provenance=_provenance(self.options.solver_name, self.options.solver_options, self.options.also_record),
        )
        answer = Answer(
            record,
            metrics=self._metrics(),
            tables={'primal': {}, 'dual': {}},
            wording=master._answer.wording,
            decomposition=self._row(None, math.inf, converged=False, steps=len(rows)),
        )
        return self._run_of(Result(answer, _spec=self.spec, _method_from=method_from), rows, cuts, masters, subs)

    def _run_of(
        self,
        result: Result,
        rows: list[dict[str, object]],
        cuts: Mapping[str, pl.DataFrame],
        masters: list[tuple[int, Answer]],
        subs: list[tuple[int, Answer]],
    ) -> Run:
        split = self.split
        held = {
            name: table
            for name, table in cuts.items()
            if isinstance(table, pl.DataFrame)
            and (
                name in (split.optimality.constant, split.feasibility.constant)
                or name in {*split.optimality.slopes.values(), *split.feasibility.slopes.values()}
            )
        }
        return Run(
            result=result,
            steps=pl.DataFrame(rows, schema=STEP_COLUMNS),
            cuts=held,
            master=_swept(masters, split.master, self._master_options.outputs) if self.keep_answers else None,
            subproblem=_swept(subs, split.sub, self._sub_options.outputs) if self.keep_answers else None,
        )

    def _answer(self, best: _Best | None, upper: float, lower: float, *, converged: bool) -> Result:
        """The whole model's answer at the best step: its values, the upper bound, and what the outputs asked for."""
        condition = 'optimal' if converged else 'iteration_limit'
        provenance = _provenance(self.options.solver_name, self.options.solver_options, self.options.also_record)
        record = Record.of(
            condition, upper, has_primal=best is not None, solved_at=datetime.now(UTC), provenance=provenance
        )
        decomposed = self._row(lower, upper, converged=converged)
        if best is None:
            answer = Answer(
                record, metrics=self._metrics(), tables={'primal': {}, 'dual': {}}, decomposition=decomposed
            )
            return Result(answer, _spec=self.spec, _method_from=method_from)
        program = as_program(self.spec)
        master_only = [n for n in program.constraints if n in self.split.master.constraints]
        primal = {
            name: (best.first_stage[name] if name in best.first_stage else best.sub.primal(name)).lazy()
            for name in program.variables
        }
        tables: dict[str, dict[str, pl.LazyFrame]] = {'primal': primal, 'dual': {}}
        reasons: dict[str, dict[str, str]] = {}
        if self.benders.duals is None:
            reasons['dual'] = {WHOLE: NO_DUALS}
        else:
            tables['dual'] = {n: best.sub.dual(n).lazy() for n in program.constraints if n not in master_only}
            reasons['dual'] = dict.fromkeys(master_only, MASTER_ONLY)
        for kind in sorted(self.options.outputs):
            if kind == 'reduced_cost':
                tables[kind] = {
                    n: best.sub.reduced_cost(n).lazy() for n in program.variables if n not in best.first_stage
                }
                reasons[kind] = dict.fromkeys(best.first_stage, FIRST_STAGE_ONLY)
                continue
            reader = best.sub.activity if kind == 'activity' else best.sub.slack
            at_master = self._master_rows(kind, best.first_stage)
            tables[kind] = {n: (at_master[n] if n in master_only else reader(n).lazy()) for n in program.constraints}
        answer = Answer(record, metrics=self._metrics(), tables=tables, reasons=reasons, decomposition=decomposed)
        return Result(answer, _expressions=self._expressions(primal), _spec=self.spec, _method_from=method_from)

    def _master_rows(self, kind: str, first_stage: Mapping[str, pl.DataFrame]) -> dict[str, pl.LazyFrame]:
        """*kind*, activity or slack, of every master row at *first_stage*, the answer's own rather than a master solve's.

        A master-only row reads first-stage variables alone, so its left-hand
        side is the matrix times the first stage; a cut row, which reads the
        recourse, comes out NaN and is never asked for.
        """
        assert self.master_model is not None, 'an answer with values was reached through the master'
        built = self.master_model._standing('to read the rows of')
        x = readback.matched_values(built, {v: table.lazy() for v, table in first_stage.items()})
        activity = pl.Series(VALUE, _row_activity(built.tables, x))
        values = activity if kind == 'activity' else readback.slacks(built.tables, activity)
        return readback.per_constraint(built, values)

    def _row(self, lower: float | None, upper: float, *, converged: bool, steps: int | None = None) -> Decomposition:
        """The row the answer's archive keeps of this run: the algorithm's settings, the master's solver, and the outcome.

        The settings are the ones [`method_from`][] rebuilds a runnable
        [`Benders`][] from, so the master's solver and options stay out of
        them and are kept apart, redacted as provenance redacts options, for
        reading only.
        """
        config = {k: v for k, v in self.benders.to_dict().items() if k not in _SOLVER_FIELDS}
        master = self._master_options
        found = math.isfinite(upper)
        return Decomposition(
            kind='benders',
            config=json.dumps(config, sort_keys=True),
            lower=lower if lower is not None and math.isfinite(lower) else None,
            upper=upper if found else None,
            gap=_gap(lower, upper) if found and lower is not None else None,
            converged=converged,
            steps=self.steps if steps is None else steps,
            solver_master=master.solver_name,
            solver_options_master=_provenance(master.solver_name, master.solver_options).solver_options,
        )

    def _expressions(self, primal: Mapping[str, pl.LazyFrame]) -> Expressions:
        """Readers of every expression at the answer's values, over the whole model built once at the first read.

        Built, never solved: the whole model is the one these values belong to.
        """
        held: list[object] = []

        def evaluate(written: str | Mapping[str, object]) -> pl.DataFrame:
            if not held:
                values = {name: table.pipe(collected) for name, table in primal.items()}
                with build(self.spec, self.tidied) as whole:
                    held.append(whole._evaluator(values, None, NO_DUALS if self.benders.duals is None else None))
            reader = held[0]
            assert callable(reader), 'the reader is the evaluator built above'
            return reader(written)

        declared = {name: (lambda name=name: evaluate(name)) for name in self.spec.expressions}
        return Expressions(declared=declared, undeclared=evaluate)

    def _metrics(self) -> Metrics:
        """The whole model's sizes, which no build of it measured, with the clocks and counts of both models."""
        taken = [model.metrics() for model in (self.master_model, self.sub_model) if model is not None]
        columns, rows, nonzeros = self._whole_size()

        def total(name: str) -> float:
            return sum(float(getattr(m, name)) for m in taken)

        return Metrics(
            columns=columns,
            rows=rows,
            nonzeros=nonzeros,
            solves=sum(m.solves for m in taken),
            solver_instances=sum(m.solver_instances for m in taken),
            load_seconds=total('load_seconds'),
            tidy_seconds=total('tidy_seconds'),
            attach_seconds=total('attach_seconds'),
            build_seconds=total('build_seconds'),
            handoff_seconds=total('handoff_seconds'),
            solve_seconds=total('solve_seconds'),
            readback_seconds=total('readback_seconds'),
            write_seconds=total('write_seconds'),
            archive_seconds=total('archive_seconds'),
        )

    def _whole_size(self) -> tuple[int, int, int]:
        """Columns, rows and nonzeros of the whole model, from the two builds.

        The subproblem holds every variable, so its columns are the whole
        model's; its rows less the fixings, plus the master's own rows, are
        the whole model's rows.
        """
        if self.sub_model is None or self.master_model is None:
            return 0, 0, 0
        split = self.split
        sub_rows, sub_nonzeros = _sized(
            self.sub_model, [n for n in split.sub.constraints if n not in split.fixing.values()]
        )
        cut_rows = (split.optimality.constraint, split.feasibility.constraint)
        master_rows, master_nonzeros = _sized(
            self.master_model, [n for n in split.master.constraints if n not in cut_rows]
        )
        return self.sub_model.metrics().columns, sub_rows + master_rows, sub_nonzeros + master_nonzeros


#: The fields of [`Benders`][] an archive keeps apart from its runnable settings, for reading only.
_SOLVER_FIELDS = frozenset({'solver_name_master', 'solver_options_master'})

#: The relative tolerance within which a start meets a bound or a master row.
_FEASIBLE = 1e-6


def _row_activity(tables: SinkTables, x: np.ndarray) -> np.ndarray:
    """Each linear row's left-hand side at the column values *x*; NaN where a row reads a column *x* leaves NaN."""
    starts = np.asarray(tables.row_starts, dtype=np.int64)
    linear = tables.linear_row_count
    rows = np.repeat(np.arange(linear), np.diff(starts[: linear + 1]))
    columns = tables.matrix[COL].to_numpy()[: starts[linear]]
    terms = tables.matrix[COEFF].to_numpy()[: starts[linear]] * x[columns]
    out = np.zeros(tables.row_count)
    np.add.at(out, rows, terms)
    out[linear:] = np.nan
    return out


def _sized(model: Model, constraints: Sequence[str]) -> tuple[int, int]:
    """The rows and nonzeros *model*'s build holds of *constraints*.

    Each constraint owns a contiguous run of rows, and each row a run of the
    matrix, so both are differences of offsets.
    """
    built = model._standing('to size')
    starts = built.tables.row_starts
    rows = nonzeros = 0
    for name in constraints:
        held = built.constraints[name]
        rows += held.height
        nonzeros += int(starts[held.start + held.height] - starts[held.start])
    return rows, nonzeros


def _optimality_cut(
    split: BendersSplit, sub: Result, proposal: Mapping[str, pl.DataFrame]
) -> tuple[float, dict[str, pl.DataFrame]]:
    """The cut ``recourse >= constant + Σ slope·v`` that the subproblem's prices at *proposal* give.

    The slope is the dual of each fixing row, the rate at which the
    subproblem's objective rises with the fixed value, so the constant is its
    objective less the slope times the proposal.
    """
    slopes = {v: sub.dual(split.fixing[v]) for v in split.first_stage}
    constant = sub.objective - sum(_dot(slopes[v], proposal[v]) for v in split.first_stage)
    return constant, slopes


def _feasibility_cut(split: BendersSplit, sub: Result, model: Model) -> tuple[float, dict[str, pl.DataFrame]]:
    """The cut ``Σ slope·v <= constant`` that the subproblem's dual ray gives.

    The ray weights the rows so that ``Σ weight·rhs > 0`` proves no
    subproblem solution exists. The fixing rows' right-hand side is the first
    stage, so the master is asked for one where that sum is not positive:
    the fixing rows' weights are the slope, and minus the other rows' share
    is the constant.
    """
    fixing = set(split.fixing.values())
    sides = model._right_hand_sides()
    constant = -sum(
        _positional_dot(sub.dual_ray(name), sides[name].pipe(collected))
        for name in split.sub.constraints
        if name not in fixing
    )
    return constant, {v: sub.dual_ray(split.fixing[v]) for v in split.first_stage}


def _dot(left: pl.DataFrame, right: pl.DataFrame) -> float:
    """``Σ left·right`` over the coordinates both tables have."""
    dims = [c for c in left.columns if c != VALUE]
    if not dims:
        return _total(left[VALUE]) * _total(right[VALUE]) if left.height and right.height else 0.0
    joined = left.join(right, on=dims, suffix='_right')
    return _total(joined[VALUE] * joined[f'{VALUE}_right'])


def _total(values: pl.Series) -> float:
    """The sum of *values* as a float."""
    return float(values.cast(pl.Float64).sum())


def _positional_dot(left: pl.DataFrame, right: pl.DataFrame) -> float:
    """``Σ left·right`` of two tables of one constraint laid out in the same row order."""
    assert left.height == right.height, 'a ray and the right-hand sides are both laid out over the same rows'
    return _total(left[VALUE] * right[VALUE])


def _appended(
    cuts: Mapping[str, pl.DataFrame],
    split: BendersSplit,
    kind: str,
    constant: float,
    slopes: Mapping[str, pl.DataFrame],
) -> dict[str, pl.DataFrame]:
    """*cuts* with one more cut of *kind*, numbered after the last."""
    family = split.optimality if kind == 'optimality' else split.feasibility
    held = dict(cuts)
    constants = held[family.constant]
    index = constants.height
    held[family.constant] = pl.concat(
        [constants, pl.DataFrame({family.dimension: [index], VALUE: [constant]}, schema=constants.schema)]
    )
    for v, slope in slopes.items():
        before = held[family.slopes[v]]
        added = slope.select(pl.lit(index, dtype=pl.Int64).alias(family.dimension), pl.all()).cast(before.schema)
        held[family.slopes[v]] = pl.concat([before, added])
    held[family.dimension] = pl.DataFrame(
        {family.dimension: list(range(index + 1))}, schema={family.dimension: pl.Int64}
    )
    return held


def _step_row(step: int, kind: str, lower: float, upper: float, master: Result, sub: Result) -> dict[str, object]:
    def seconds(result: Result) -> float:
        taken = result.metrics
        return 0.0 if taken is None else float(taken.handoff_seconds + taken.solve_seconds + taken.readback_seconds)

    gap = _gap(lower, upper) if math.isfinite(upper) else math.inf
    return {
        'step': step,
        'kind': kind,
        'lower': lower,
        'upper': upper,
        'gap': gap,
        'master_status': master.termination_condition,
        'master_objective': master.objective,
        'master_seconds': seconds(master),
        'subproblem_status': sub.termination_condition,
        'subproblem_objective': sub.objective,
        'subproblem_seconds': seconds(sub),
    }


def _gap(lower: float, upper: float) -> float:
    """``(upper - lower) / |upper|``, or the absolute gap where *upper* is zero."""
    return (upper - lower) / abs(upper) if upper != 0 else upper - lower


def method_from(row: Decomposition) -> Benders:
    """The method a decomposed answer's row names, rebuilt from its settings, runnable as it stands.

    Dispatches on ``kind``, so another method is another ``kind`` and not
    another column. The master runs on the call's solver: the row's
    ``solver_master`` and ``solver_options_master`` are for reading, and a
    rerun that wants them again passes them with ``dataclasses.replace``.

    Raises:
        SpecsolveError: A ``kind`` this specsolve has no method for, or
            settings its method does not take; the message names the keys
            it takes.
    """
    if row.kind != 'benders':
        raise SpecsolveError(
            f'this answer was decomposed with kind={row.kind!r}, which this specsolve has no method for. '
            "It reads 'benders'."
        )
    given = json.loads(row.config)
    given.pop('kind', None)
    taken = {f.name for f in fields(Benders)} - _SOLVER_FIELDS
    if unknown := sorted(set(given) - taken):
        raise SpecsolveError(
            f'this answer was decomposed with Benders settings {unknown}, which this specsolve does not take. '
            f'Benders takes {sorted(taken)}; the rest of the answer reads as it stands.'
        )
    return Benders(**given)


def _kept(result: Result) -> Answer:
    """*result* as plain data held in memory, as a sweep keeps a slice."""
    if not result.has_primal:
        return replace(result._answer, tables={}, reasons={})
    return result._whole().in_memory()


def _swept(answers: list[tuple[int, Answer]], spec: Spec, outputs: frozenset[Output]) -> Sweep:
    """Each step's answer folded as a sweep keyed by ``step``."""

    def stream() -> Generator[tuple[Label, Answer], None, None]:
        yield from answers

    return Sweep._folded('step', None, stream(), None, pl.Int64(), outputs, spec)


def _subproblem_ended_message(sub: Result, step: int, feasibility: str) -> str:
    if sub.termination_condition == 'infeasible':
        return (
            f"step {step}: the subproblem is infeasible at the master's first stage, and feasibility='{feasibility}' "
            f"refuses it. Pass Benders(feasibility='cuts') to cut that first stage off."
        )
    return (
        f'step {step}: the subproblem terminated {sub.termination_condition!r}, which no cut describes. An unbounded '
        f'subproblem means the whole model is unbounded at that first stage.'
    )


def _archived(out: Path, result: Result, loop: _Loop) -> Result:
    """*result* written to *out* as a solve of the whole model writes its archive, with the sources it now carries."""
    tables = loop.tidied

    def metrics() -> pl.DataFrame:
        assert result.metrics is not None, 'a decomposed answer carries the metrics of its run'
        return pl.DataFrame([result.metrics._asdict()], schema_overrides=METRICS_SCHEMA)

    write_archive(out, loop.spec, tables, answer=result._save, metrics=metrics)
    return replace(result, _sources=carried_sources(out, tables))
