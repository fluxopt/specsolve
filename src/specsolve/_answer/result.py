"""What a caller reads back — a solve's [`Result`][], a build's [`Diagnostics`][].

A [`Result`][] reads one [`Answer`][specsolve._answer.Answer]: one finished
table per entry, its values already laid out over the build's coordinates.
``archive=`` writes one to disk, and [`read_result`][] reads it back out of an
archive's ``answer/``.
"""

from __future__ import annotations

import importlib.util
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Literal

from specsolve._answer import Answer, named_reasons, whole_kind_reason
from specsolve._answer.layout import read_answer, read_spec, write_answer, write_format, write_reasons, write_spec
from specsolve._answer.outputs import (
    BASES,
    ENTRIES,
    NO_BASIS,
    OUTPUT_KINDS,
    checked_kind,
    not_requested_message,
    outputs_of,
)
from specsolve._collect import collected
from specsolve._messages import coordinate_text, no_model_behind_this_answer_message, unknown_name_message
from specsolve._names import VALUE
from specsolve.errors import NoSolutionError, SpecsolveError

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence
    from datetime import datetime
    from pathlib import Path

    import pandas as pd
    import polars as pl
    import xarray as xr
    from mathspec.spec import Spec

    from specsolve._answer import Tables
    from specsolve._answer.layout import TableWriter
    from specsolve._answer.records import BendersRecord, Metrics, Provenance, Record
    from specsolve._benders import Benders
    from specsolve._inputs import Source


#: What the bridges out say when the environment cannot serve them, ``{module}``
#: being pandas or xarray.
_NEEDS_THE_EXTRA = (
    '{module} is not installed, and specsolve does not install it, so this build cannot bridge out to it: '
    'pip install {module}. A result needs nothing added to be read as it stands — primal() and dual() return '
    'polars tables, and archive= writes one file per entry.'
)


def tidy_to_pandas(table: pl.DataFrame) -> pd.DataFrame:
    """A tidy polars table as pandas, column by column.

    Raises:
        ModuleNotFoundError: On an install without pandas, naming the extra.
    """
    try:
        import pandas as pd
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError(_NEEDS_THE_EXTRA.format(module='pandas')) from exc

    return pd.DataFrame({column: table[column].to_numpy() for column in table.columns})


def tidy_to_dataarray(table: pd.DataFrame, name: str) -> xr.DataArray:
    """A tidy table as an ``xarray.DataArray``, labelled by its non-``value`` columns.

    A scalar entry has none and comes back 0-dimensional.

    Raises:
        ModuleNotFoundError: On an install without xarray, naming the extra.
    """
    if importlib.util.find_spec('xarray') is None:
        raise ModuleNotFoundError(_NEEDS_THE_EXTRA.format(module='xarray'))

    dims = [column for column in table.columns if column != VALUE]
    if not dims:
        return table[VALUE].to_xarray().rename(name)
    return table.set_index(dims).to_xarray()[VALUE].rename(name)


def tidy_to_dataset(names: Sequence[str], one: Callable[[str], xr.DataArray]) -> xr.Dataset:
    """*names* as one dataset, each array built by *one*."""
    first, *rest = names
    dataset = one(first).to_dataset(name=first)
    for name in rest:
        dataset[name] = one(name)
    return dataset


def _number(value: float, *, sign: bool = False) -> str:
    """*value* as the shortest string that reads back as itself, without a trailing ``.0``."""
    text = repr(float(value))
    text = text.removesuffix('.0')
    return f'+{text}' if sign and not text.startswith('-') else text


def _bracket(coordinate: str) -> str:
    """``[t=1, g=wind]``, or nothing at all for an entry over no dimensions."""
    return f'[{coordinate}]' if coordinate else ''


def _named_at(name: str, coordinate: Mapping[str, object]) -> str:
    """``balance[snapshot=1, g=gas]`` — an entry at one coordinate, in its dimension order."""
    return name + _bracket(coordinate_text(coordinate))


@dataclass(frozen=True)
class ConstraintRow:
    """One built constraint row, spelled back out — what [`row`][specsolve._api.Model.row] returns.

    The row at one coordinate as the model built it, read off the built model,
    so it needs no solve. ``where:`` conditions, absent variables and coefficients
    the data made exactly zero have already removed their terms, so it can be
    shorter than the file suggests.

    Printed, it is one line of math, each term at its named coordinate; a row
    wider than [`display_terms`][] prints each variable's term count and
    coefficient span instead. [`terms`][] is the same content as a table.

    Attributes:
        name: The constraint this row belongs to.
        coordinate: Where in that entry it sits.
        terms: ``(variable, coordinate, coefficient)``, one row per term, in
            the solver's own column order. ``coordinate`` is the term's
            coordinate as one string, ``t=1, g=gas``, in its variable's
            dimension order.
        sense: ``<=``, ``>=`` or ``==``.
        rhs: What the left-hand side is compared against.
    """

    name: str
    coordinate: Mapping[str, object]
    terms: pl.DataFrame
    sense: str
    rhs: float

    #: How many terms a line spells out before it summarises instead.
    display_terms = 12

    def __str__(self) -> str:
        """The row as one line: ``balance[snapshot=1]: +1 p[…] +50 p[…] >= 60``."""
        return f'{_named_at(self.name, self.coordinate)}: {self._body()} {self.sense} {_number(self.rhs)}'

    #: The line, not the field-by-field dataclass dump.
    __repr__ = __str__

    def _body(self) -> str:
        """The terms, spelled out or summarised."""
        if not self.terms.height:
            return '(no terms)'
        if self.terms.height <= self.display_terms:
            return ' '.join(
                f'{_number(coefficient, sign=True)} {variable}{_bracket(coordinate)}'
                for variable, coordinate, coefficient in self.terms.iter_rows()
            )
        return f'{self.terms.height} terms — {self._per_variable()}'

    def _per_variable(self) -> str:
        """``p: 300 (|coef| 1…50)`` per variable, in the row's own term order."""
        import polars as pl

        grouped = self.terms.group_by('variable', maintain_order=True).agg(
            pl.len().alias('terms'),
            pl.col('coefficient').abs().min().alias('low'),
            pl.col('coefficient').abs().max().alias('high'),
        )
        return ', '.join(
            f'{variable}: {terms} (|coef| {_number(low)})'
            if low == high
            else f'{variable}: {terms} (|coef| {_number(low)}…{_number(high)})'
            for variable, terms, low, high in grouped.iter_rows()
        )


@dataclass(frozen=True)
class InfeasibleSubsystem:
    """The rows and bounds that cannot hold together — what [`infeasible_subsystem`][specsolve._api.Model.infeasible_subsystem] returns.

    Irreducible: drop any one member and the rest can hold. A model can have
    several, and each solver may find a different one. Printed, it is one line
    per member, constraints first.

    Attributes:
        constraints: ``(dims…, sense, rhs)`` per constraint with a row in it,
            in entry order, its rows in index order.
        bounds: ``(dims…, bound, value)`` per variable with a bound in it,
            in entry order. ``bound`` is ``lower`` or ``upper``.
    """

    constraints: Mapping[str, pl.DataFrame]
    bounds: Mapping[str, pl.DataFrame]

    def __str__(self) -> str:
        """``balance[snapshot=1] == 200``, then ``p[snapshot=1, tech=gas] <= 100 (upper bound)``."""
        lines = [
            f'{_named_at(name, {d: member[d] for d in table.columns[:-2]})} {member["sense"]} {_number(member["rhs"])}'
            for name, table in self.constraints.items()
            for member in table.iter_rows(named=True)
        ]
        lines += [
            f'{_named_at(name, {d: member[d] for d in table.columns[:-2]})} '
            f'{_BOUND_SENSE[member["bound"]]} {_number(member["value"])} ({member["bound"]} bound)'
            for name, table in self.bounds.items()
            for member in table.iter_rows(named=True)
        ]
        return '\n'.join(lines)

    #: The lines, not the field-by-field dataclass dump.
    __repr__ = __str__


#: How each side of a variable's bound reads as a comparison.
_BOUND_SENSE = {'lower': '>=', 'upper': '<='}


@dataclass(frozen=True)
class Diagnostics:
    """What the build looks like that the answer does not show: per entry, what it left out and how its numbers spread.

    Advisory, all of it: no answer depends on any field. What the build and
    its solves took is [`Model.metrics`][specsolve._api.Model.metrics], lap
    by lap [`Model.timings`][specsolve._api.Model.timings].
    """

    #: ``(constraint, rows_not_built)`` — every declared row that did not reach
    #: the solver: one emptied of all its terms, and one a propagated absence
    #: deleted. Empty where every declared row was built. A recurrence's first
    #: coordinate counts, so a ``shift`` against the edge of its dimension reports
    #: here, as the boundary rather than a fault.
    omissions: pl.DataFrame

    #: ``(parameter, coordinates, rows, missing)`` — one row per parameter whose
    #: source is short of the coordinates its dimensions reach, in entry order.
    #: Empty where every one is complete. A row is a report, not a fault: a
    #: missing row is how data leaves a coordinate absent. A parameter over no
    #: dimensions is never here.
    sparse_parameters: pl.DataFrame

    #: ``(constraint, smallest, largest)`` — the coefficient magnitudes each
    #: constraint put in the matrix, one row per constraint that kept a term,
    #: in build order. ``largest / smallest`` over the table is the
    #: conditioning to compare against the solver's.
    coefficient_range: pl.DataFrame

    #: ``(variable, smallest, largest)`` — the bound magnitudes each variable
    #: put on its columns, one row per variable that declared a finite one.
    #: Zero and infinity are excluded. A model can be clean on
    #: [`coefficient_range`][] and still have bounds the solver asks to have
    #: scaled. A large ``largest`` is usually a big number standing in for
    #: "uncapped", and wants no upper bound at all rather than a rounder one.
    bound_range: pl.DataFrame

    #: ``(constraint, smallest, largest)`` — the same for each constraint's
    #: right-hand sides, over the rows that survived.
    rhs_range: pl.DataFrame

    #: The same pair for the objective's coefficients, or ``None`` where the
    #: spec declares no objective and where every term of one cancelled.
    objective_range: tuple[float, float] | None


def _named(tables: Mapping[str, pl.LazyFrame], name: str, kind: str) -> pl.LazyFrame:
    try:
        return tables[name]
    except KeyError:
        raise KeyError(unknown_name_message(kind, name, tables)) from None


@dataclass(frozen=True)
class Expressions:
    """How an answer values an expression: a reader per name the spec declares, and the reader of one it does not.

    Nothing is computed until a reader is called.
    """

    #: One deferred reader per declared named expression.
    declared: Mapping[str, Callable[[], pl.DataFrame]] = field(default_factory=dict)
    #: Values an expression the file never named. ``None`` where there is no
    #: spec as written to compile one against: an answer read back off disk, or
    #: a build off an already-compiled ``Program``.
    undeclared: Callable[[str | Mapping[str, object]], pl.DataFrame] | None = None

    def value(self, expression: str | Mapping[str, object]) -> pl.DataFrame:
        """*expression* valued: by the declared reader that holds it, else as an undeclared one.

        A declared name is served by its own reader first, so it answers off an
        archive that retains no model.

        Raises:
            SpecsolveError: *expression* is not a declared name, and there is
                nothing to compile it against.
        """
        if isinstance(expression, str) and expression in self.declared:
            return self.declared[expression]()
        if self.undeclared is None:
            raise SpecsolveError(no_model_behind_this_answer_message())
        return self.undeclared(expression)


@dataclass
class Result:
    """What a solve returned — the outcome, and access to any values.

    Returned whatever the solve concluded: test [`has_primal`][] before
    reading values, or catch [`NoSolutionError`][specsolve.errors.NoSolutionError].
    A result owns its values, so it outlives an update, another solve or
    ``model.close()``. It keeps the index tables of the build it answered
    alive until [`close`][], which is optional.
    """

    #: The answer itself: its record, its metrics, and under ``primal``,
    #: ``dual`` and each of the [`OUTPUT_KINDS`][specsolve._answer.outputs.OUTPUT_KINDS]
    #: the solve asked for, one lazy ``(dims…, value)`` table per entry in
    #: index order. The kinds its tables are keyed by are what it carries.
    #: [`close`][] leaves it no table.
    _answer: Answer
    #: What [`evaluate`][] reads through. ``None`` after [`close`][], which is what
    #: "closed" means.
    _expressions: Expressions | None = field(default_factory=Expressions)
    #: One ``(dims…, value)`` table per constraint, laid out exactly as the
    #: duals, carrying the certificate an infeasible solve left.
    #: Empty on every solve that was not infeasible.
    _dual_rays: Mapping[str, pl.LazyFrame] | None = None
    #: Why there is no certificate — the status, or the solver setting that
    #: would have produced one. ``None`` whenever [`_dual_rays`][] holds it.
    _no_dual_ray: str | None = None
    #: The spec this answered, or ``None`` for a solve run off a compiled program.
    _spec: Spec | None = None
    #: The data this answered, where an archive holds it. ``None`` where none does.
    _sources: Mapping[str, Source] | None = None
    #: How [`decomposition`][] rebuilds the method from its row; the method's
    #: own module hands it over, since this one may not import it.
    _method_from: Callable[[BendersRecord], Benders] | None = None

    @property
    def status(self) -> str:
        """Coarse outcome: ``ok`` / ``warning`` / ``error`` / ``aborted`` / ``unknown``."""
        return self._answer.status.status

    @property
    def termination_condition(self) -> str:
        """What the solver said — ``optimal``, ``infeasible``, ``time_limit`` and so on."""
        return self._answer.record.termination_condition

    @property
    def is_ok(self) -> bool:
        """The linopy rollup: not an error, an abort or a refusal."""
        return self._answer.status.is_ok

    @property
    def has_primal(self) -> bool:
        """Whether there are values to read — what the accessors gate on.

        Narrower than [`is_ok`][]: a run stopped at a time limit before any
        incumbent is ``ok`` with nothing to read.
        """
        return self._answer.status.is_readable

    @property
    def objective(self) -> float:
        """The objective value, or ``nan`` when there is no solution."""
        return self._answer.objective

    @property
    def spec(self) -> Spec | None:
        """The spec this answered, as written; ``None`` where the solve ran off a compiled program.

        Two answers whose specs compare equal answered the same document,
        perhaps over other data.
        """
        return self._spec

    @property
    def sources(self) -> Mapping[str, Source] | None:
        """The data this answered, keyed as the file declares it, as its archive holds it; ``None`` where no archive holds this answer.

        An answer solved with ``archive=`` into a directory holds the path to
        each ``sources/<key>.parquet`` and no table in memory; into a ``.zip``,
        which has no file to point at, the tables the archive was written
        from. [`read_archive`][specsolve._archive.read_archive] gives each
        source as the table [`tidy`][specsolve._api.tidy] returns, and
        [`scan_archive`][specsolve._archive.scan_archive] the path to its
        member. ``sps.solve(result.spec, result.sources)`` asks the question
        again.
        """
        return self._sources

    @property
    def solved_at(self) -> datetime | None:
        """When the solver returned, in UTC — ``None`` where the solve carried no clock."""
        return self._answer.record.solved_at

    @property
    def metrics(self) -> Metrics | None:
        """What reaching this answer took — its solve's share of the model's clocks — or ``None`` for one built by hand.

        The share runs from where the model's previous answer was handed back,
        so the first answer of a model carries its load and its build, and a
        later one the update, handoff and solve that led to it.
        ``solves`` is ``1``. An answer solved with ``archive=`` also carries
        the archive, as the archive records it. Read back as it was written.
        """
        return self._answer.metrics

    @property
    def provenance(self) -> Provenance:
        """The solver, its options and the package versions that produced this answer.

        Read back as it was written, so an answer read from an archive names
        the environment that solved it rather than the one reading it.
        """
        return self._answer.record.provenance

    @property
    def decomposition(self) -> Benders | None:
        """The decomposition this answer was solved with, as it was passed; ``None`` for a solve of the whole model.

        Rebuilt from [`decomposition_record`][] at each read, so a setting an
        older specsolve wrote that this one does not take fails here alone,
        and every table still reads. It holds the algorithm's settings and
        runs as it stands; the master's solver and options are in
        [`decomposition_record`][] for reading, as [`provenance`][] holds the
        call's. To run the master on them again:
        ``dataclasses.replace(result.decomposition, solver_name_master=..., solver_options_master={...})``.

        Raises:
            SpecsolveError: The archive names a decomposition method this
                specsolve does not read.
        """
        if (method := self._answer.unread_decomposition) is not None:
            raise SpecsolveError(
                f'this answer was decomposed by {method!r}, which this specsolve does not read. Upgrade specsolve '
                f'to read it; every table of the answer reads as it stands.'
            )
        row = self._answer.decomposition
        if row is None:
            return None
        assert self._method_from is not None, (
            'every answer that carries the row is made by the decomposition or read_archive, which hand the reader over'
        )
        return self._method_from(row)

    @property
    def decomposition_record(self) -> BendersRecord | None:
        """How a decomposed solve was run and where it ended, as the row its archive writes; ``None`` for a solve of the whole model.

        Its ``lower``, ``upper``, ``gap``, ``converged`` and ``steps`` are the
        outcome, and ``solver_master`` and ``solver_options_master`` the
        master's solver, redacted as [`provenance`][] is. What the loop did at
        each step is not kept.
        """
        return self._answer.decomposition

    @property
    def record(self) -> Record:
        """How this solve terminated, as the one row an archive writes for it, which adds the run.

        A sweep keeps the same row per slice in [`records`][specsolve._sweep.sweep.Sweep.records].
        ``objective`` is ``None`` rather than ``nan`` where there are no
        values.
        """
        return self._answer.record

    def _taking(self, metrics: Metrics) -> Result:
        """This result with *metrics* as what reaching it took."""
        return replace(self, _answer=replace(self._answer, metrics=metrics))

    def _unclosed(self, what: str) -> Tables:
        """Every table held, by kind, or why nothing here can be read: this result was closed."""
        if self._expressions is None:
            raise SpecsolveError(
                f'cannot read {what}: this result was closed, and closing releases its values and its '
                f'hold on the coordinates they lay out over. Tables already read stay valid — they are '
                f'their own data — so read what you need before close(), or drop the `with` and close '
                f'when you are done.'
            )
        return self._answer.tables

    def _readable(self, kind: str, what: str) -> Mapping[str, pl.LazyFrame]:
        """The tables of *kind*, one this answer carries, or why they cannot be read — closed first, then the status."""
        tables = self._unclosed(what)[kind]
        if not self.has_primal:
            wording = f' ({self._answer.wording})' if self._answer.wording else ''
            raise NoSolutionError(
                f'cannot read {what}: the solve terminated {self.termination_condition!r}'
                f'{wording}, so there are no values to read. Test '
                f'`has_primal` first. This raises rather than returning, because the solver '
                f'hands back a full-length vector of zeros either way and it is '
                f'indistinguishable from an answer.'
            )
        return tables

    def primal(self, name: str) -> pl.DataFrame:
        """The tidy solution of variable *name* — ``(dims…, value)``.

        Rows come back in index order, row-major over the variable's coordinate
        product, so two reads and two runs agree.

        Raises:
            NoSolutionError: The solve left no values to read.
            SpecsolveError: This result was closed.
            KeyError: No variable is called *name*.
        """
        return self._read('primal', name)

    def dual(self, name: str) -> pl.DataFrame:
        """Shadow prices of constraint *name* — ``(dims…, value)``, [`primal`][]'s shape and order.

        Each is the rate at which the optimal objective rises as the row's
        right side rises: of ``lhs <= rhs``, the rate in ``d`` of
        ``lhs <= rhs + d``. That is mathspec's ``dual(c)`` for every
        comparator, sense and sink, so which side a term is written on decides
        the sign.

        Duals exist only where a solver ran here, not for a model written to a
        file and solved elsewhere.

        Raises:
            NoSolutionError: The solve left no values at all.
            SpecsolveError: This result was closed, or it left primals but no
                duals — an integer variable makes them undefined, and so does
                an ``sos:`` set that ``Spec.expand()`` wrote out as binaries.
                ``gurobi`` and ``xpress`` branch on a set itself and keep
                them.
            KeyError: No constraint is called *name*.
        """
        return self._read('dual', name)

    def reduced_cost(self, name: str) -> pl.DataFrame:
        """Reduced costs of variable *name* — ``(dims…, value)``, [`primal`][]'s shape and order.

        Each is the rate at which the optimal objective rises as the
        variable's binding bound rises, in the sign convention of [`dual`][]
        for every sense and sink: of ``x >= l``, the rate in ``d`` of
        ``x >= l + d``. A variable strictly between its bounds has zero.

        It is computed from the duals as the objective's gradient less each
        row's gradient times that row's dual, so it exists wherever
        [`dual`][] does and nowhere else. Carried only where the solve was
        asked for it with ``outputs={'reduced_cost'}``.

        Raises:
            NoSolutionError: The solve left no values at all.
            SpecsolveError: This result was closed; the solve was not asked
                for reduced costs; or it left primals but no duals, as
                [`dual`][] raises.
            KeyError: No variable is called *name*.
        """
        return self._read('reduced_cost', name)

    def dual_ray(self, name: str) -> pl.DataFrame:
        """Constraint *name*'s share of the certificate that this model has no solution — ``(dims…, value)``.

        The only reader that answers on an infeasible solve, where
        [`primal`][], [`dual`][] and [`activity`][] all raise. Weight every row
        by its value here and add them, and the combined row demands more than
        the columns can deliver inside their bounds: the proof that nothing
        satisfies all of them at once, and what a Benders feasibility cut is
        built from.

        [`dual`][]'s shape and order, and the row's own sign on every sink.
        Where every column is held only by a lower bound of zero, the proof is
        ``Σ weight * right-hand side > 0``.

        ``highs`` always produces a certificate; ``gurobi`` needs
        ``{'InfUnbdInfo': 1}`` and ``xpress`` needs ``{'presolve': 0}`` in
        *solver_options*, set before the solve. A ray is live only: an
        archive holds none.

        Raises:
            SpecsolveError: This result was closed; it was read out of an
                archive; the solve was not infeasible; or the sink produced no
                ray, in which case the message names the solver option that
                would have.
            KeyError: No constraint is called *name*.
        """
        self._unclosed(f"the dual ray of '{name}'")
        if self._no_dual_ray is not None:
            raise SpecsolveError(self._no_dual_ray)
        assert self._dual_rays is not None, 'a ray is released with the primals, which _unclosed just checked'
        return _named(self._dual_rays, name, 'constraint').pipe(collected)

    def activity(self, name: str) -> pl.DataFrame:
        """The left-hand side of constraint *name* at the solution — ``(dims…, value)``, [`dual`][]'s shape and order.

        The solver's own number, not a recomputation, and readable whenever
        there is a solution, a mixed-integer one included. Carried only where
        the solve was asked for it with ``outputs={'activity'}``.

        Raises:
            NoSolutionError: The solve left no values to read.
            SpecsolveError: This result was closed, or the solve was not asked
                for its activity.
            KeyError: No constraint is called *name*.
        """
        return self._read('activity', name)

    def slack(self, name: str) -> pl.DataFrame:
        """How far constraint *name* is from binding at the solution — ``(dims…, value)``, [`dual`][]'s shape and order.

        Non-negative wherever the row holds, whichever side a term is written
        on: ``rhs - lhs`` for ``<=``, ``lhs - rhs`` for ``>=``, and
        ``-|rhs - lhs|`` for ``==``, which holds only at zero. A binding row
        reads zero, and a violated one, such as at an incumbent within the
        solver's tolerance, reads below zero by how much. Computed from
        [`activity`][], so readable wherever it is, and carried only where
        the solve was asked for it with ``outputs={'slack'}``.

        Raises:
            NoSolutionError: The solve left no values to read.
            SpecsolveError: This result was closed, or the solve was not asked
                for its slack.
            KeyError: No constraint is called *name*.
        """
        return self._read('slack', name)

    def variable_basis(self, name: str) -> pl.DataFrame:
        """The basis status of each column of variable *name* where the solve ended — ``(dims…, value)``, [`primal`][]'s shape and order.

        ``value`` is one of ``basic``, ``at_lower``, ``at_upper``, ``fixed``
        (nonbasic at bounds that are equal) and ``superbasic`` (nonbasic
        between its bounds), in that order as an ``Enum``, the same words for
        every sink. Carried only where the solve was asked for it with
        ``outputs={'basis'}``, and only an LP that ended on a basis has one.

        Raises:
            NoSolutionError: The solve left no values to read.
            SpecsolveError: This result was closed, the solve was not asked for
                its basis, or it ended on none.
            KeyError: No variable is called *name*.
        """
        return self._read('variable_basis', name)

    def constraint_basis(self, name: str) -> pl.DataFrame:
        """The basis status of each row of constraint *name* where the solve ended — ``(dims…, value)``, [`dual`][]'s shape and order.

        In [`variable_basis`][]'s words, with the right-hand side as the
        row's bound: a binding ``<=`` row is ``at_upper``, a binding ``>=``
        row ``at_lower``, a binding ``==`` row ``fixed``, and a row that is
        not binding ``basic``. Carried only where the solve was asked for it
        with ``outputs={'basis'}``, and only an LP that ended on a basis has
        one.

        Raises:
            NoSolutionError: The solve left no values to read.
            SpecsolveError: This result was closed, the solve was not asked for
                its basis, or it ended on none.
            KeyError: No constraint is called *name*.
        """
        return self._read('constraint_basis', name)

    @property
    def _no_duals(self) -> str | None:
        """Why there are no duals, when a solve that left values still has none."""
        return whole_kind_reason(self._answer.reasons, 'dual')

    def _start(self) -> dict[str, Mapping[str, pl.LazyFrame]]:
        """What this answer gives a solve to start from, keyed as [`Start`][specsolve.types.Start] is: its primal, and its basis where it carries one.

        Raises:
            NoSolutionError: The solve left no values to read.
            SpecsolveError: This result was closed.
        """
        given = {'primal': self._readable('primal', 'the values to start from')}
        for kind in BASES:
            if tables := self._unclosed('the basis to start from').get(kind):
                given[kind] = tables
        return given

    def _read(self, kind: str, name: str) -> pl.DataFrame:
        """*name*'s table of *kind*: what the reader of every kind but an expression returns, or why this answer has none of *name*."""
        tables = self._carried(kind, name)
        if (absent := named_reasons(self._answer.reasons, kind).get(name)) is not None:
            raise SpecsolveError(absent)
        return _named(tables, name, ENTRIES[kind]).pipe(collected)

    def _carried(self, kind: str, name: str | None = None) -> Mapping[str, pl.LazyFrame]:
        """The tables of *kind*, any of the [`KINDS`][specsolve._answer.outputs.KINDS] but ``expression``, or why they cannot be read.

        Closed first, then not asked for, then the status, then, for a kind
        that exists only where the duals do, the duals' reason, and for a basis,
        [`NO_BASIS`][specsolve._answer.outputs.NO_BASIS] where the
        solve ended on none. *name* is the one table a refusal is about, where
        there is one.
        """
        what = f'the {kind.replace("_", " ")}' + (f" of '{name}'" if name is not None else '')
        if kind not in self._unclosed(what):
            raise SpecsolveError(not_requested_message(kind, name or 'anything'))
        tables = self._readable(kind, what)
        if (absent := whole_kind_reason(self._answer.reasons, kind)) is not None:
            raise SpecsolveError(absent)
        if kind in BASES and not tables:
            raise SpecsolveError(NO_BASIS)
        return tables

    def evaluate(self, expression: str | Mapping[str, object]) -> pl.DataFrame:
        """The value of *expression* at this solution — ``(dims…, value)``, [`primal`][]'s shape and order.

        *expression* is what one ``expressions:`` entry takes: a name the file
        declares, an expression string, or the mapping carrying ``cases:``
        with ``dims:`` and ``otherwise:``. The value is aggregated to the
        expression's own dimensions, in the order it declares them.

        Anything but a declared name compiles the spec as written, which costs
        what ``check`` costs. An archive holds only the expressions declared
        under ``expressions:``.

        Raises:
            NoSolutionError: The solve left no values to read.
            SpecsolveError: This result was closed; an undeclared expression
                on a model built from a compiled ``Program``, which has
                nothing to compile it against; an archive whose
                sources build another model than the one this answered; or a
                divisor with no value.
            LanguageError: A construct outside the language, or a name the
                spec does not declare — a new parameter is a build, not a
                read.
        """
        self._readable('primal', 'an expression')
        return self._held_expressions().value(expression)

    def _held_expressions(self) -> Expressions:
        """The expression readers of a result that is not closed, which every caller has checked."""
        assert self._expressions is not None, 'close() releases the expression readers together with the tables'
        return self._expressions

    def _table(self, name: str, kind: str) -> pl.DataFrame:
        """*name* through the reader *kind* names — the dispatch every bridge shares."""
        kind = checked_kind(kind)
        return self.evaluate(name) if kind == 'expression' else self._read(kind, name)

    def _names(self, kind: str) -> tuple[str, ...]:
        """Every name of *kind* this result can read — what a bridge takes by default.

        Raises:
            NoSolutionError: The solve left no values to read.
            SpecsolveError: This result was closed, *kind* is ``dual`` or
                ``reduced_cost`` and the duals are undefined, or *kind* is an
                output the solve was not asked for.
        """
        if checked_kind(kind) != 'expression':
            return tuple(self._carried(kind))
        self._readable('primal', 'the expressions')
        return tuple(self._held_expressions().declared)

    def to_pandas(self, name: str, kind: str = 'primal') -> pd.DataFrame:
        """One name's values as a tidy `pandas.DataFrame`.

        *name* is read through the reader *kind* names: ``primal``, ``dual``,
        ``expression``, or the reader of an
        [`Output`][specsolve.types.Output] the solve was asked for. Needs pandas, which specsolve does not install; the xarray
        bridges need xarray too.
        """
        return tidy_to_pandas(self._table(name, kind))

    def to_dataarray(self, name: str, kind: str = 'primal') -> xr.DataArray:
        """One name's values as a labelled `xarray.DataArray`, [`to_pandas`][]'s arguments.

        Dense over the name's dimensions: an absent coordinate comes back NaN.
        """
        return tidy_to_dataarray(self.to_pandas(name, kind), name)

    def to_dataset(self, *names: str, kind: str = 'primal') -> xr.Dataset:
        """The named values of one *kind* as one `xarray.Dataset`; every name of that kind where none is given.

        Each arrives dense over its own dimensions, all at once — on a large model
        name the few you need.
        """
        return tidy_to_dataset(names or self._names(kind), lambda name: self.to_dataarray(name, kind))

    def _save(self, out: Path, write: TableWriter) -> Path:
        """Every kind this solve answered with, one file per name, into an archive's *out*, each table written with *write*.

        The layout is [`specsolve._answer.layout`][]'s; a solve that left no
        values writes the record and the spec alone. The metrics are the
        archive's to write, once every other member is.
        """
        carried = self._unclosed('the solution')
        write_format(
            out,
            outputs_of(kind for kind in carried if kind in OUTPUT_KINDS),
            decomposed=self._answer.decomposition is not None,
        )
        write_spec(out, self._spec)
        whole = self._whole() if self.has_primal else replace(self._answer, tables={}, reasons={})
        write_answer(out, replace(whole, metrics=None), write)
        write_reasons(out, whole.reasons, write)
        return out

    def _whole(self) -> Answer:
        """This answer with every declared expression in it, evaluated now.

        What [`_save`][] writes and a sweep keeps of a slice. An expression
        this data cannot evaluate has no table under ``expression`` and a
        reason instead.

        Raises:
            SpecsolveError: This result was closed.
        """
        held = self._unclosed('the solution')
        expressions: dict[str, pl.LazyFrame] = {}
        absent: dict[str, str] = {}
        for name, reader in self._held_expressions().declared.items():
            try:
                expressions[name] = reader().lazy()
            except SpecsolveError as why:
                absent[name] = str(why)
        reasons = {**self._answer.reasons, **({'expression': absent} if absent else {})}
        return replace(self._answer, tables={**held, 'expression': expressions}, reasons=reasons)

    def close(self) -> None:
        """Release this result's tables, and its hold on the build's index tables, early. Optional.

        Tables already read stay valid. The model and the solver are the
        [`Model`][specsolve._api.Model]'s to close.
        """
        self._answer = replace(self._answer, tables={})
        self._expressions = self._dual_rays = None

    def __enter__(self) -> Result:
        return self

    def __exit__(self, *exc: object) -> Literal[False]:
        self.close()
        return False


def _absent(reason: str) -> Callable[[], pl.DataFrame]:
    """A named expression's reader that raises *reason* at the read."""

    def read() -> pl.DataFrame:
        raise SpecsolveError(reason)

    return read


def read_result(out: Path, *, eager: bool) -> Result:
    """The result an archive holds under *out*, its tables read into memory now where *eager*, else scanned.

    Scanned, *out* has to outlive the result. A declared expression is read
    off its saved table, or refused with the reason the solve left. A dual ray
    is refused: an archive holds none.
    """
    answer = read_answer(out, eager=eager)
    expressions: dict[str, Callable[[], pl.DataFrame]] = {
        name: (lambda table=table: table.pipe(collected)) for name, table in answer.tables['expression'].items()
    }
    expressions.update({name: _absent(why) for name, why in named_reasons(answer.reasons, 'expression').items()})
    tables = {kind: named for kind, named in answer.tables.items() if kind != 'expression'}
    return Result(
        replace(answer, tables=tables), Expressions(expressions), _no_dual_ray=_NO_ARCHIVED_RAY, _spec=read_spec(out)
    )


#: Why an answer read out of an archive has no dual ray.
_NO_ARCHIVED_RAY = (
    'a dual ray certifies that a model has no solution, and only the solver that found it infeasible holds one: '
    'an archive holds none. Solve the archived spec and sources again, sps.solve(result.spec, result.sources), '
    'and read dual_ray() off that answer.'
)
