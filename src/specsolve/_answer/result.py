"""What a caller reads back: a solve's [`Result`][], a built row, an infeasible subsystem, a build's [`Diagnostics`][]."""

from __future__ import annotations

import importlib.util
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Literal

import polars as pl

from specsolve._answer import (
    ENTRIES,
    NO_BASIS,
    OUTPUT_KINDS,
    Answer,
    checked_kind,
    kinds_of,
    named_reasons,
    not_requested_message,
    whole_kind_reason,
)
from specsolve._answer.layout import read_answer, write_answer, write_format, write_reasons
from specsolve._answer.records import settings_of
from specsolve._collect import IN_MEMORY_REACH, collected, in_memory
from specsolve._messages import coordinate_text, unknown_name_message
from specsolve._names import InternalColumn, PublicColumn
from specsolve.errors import NoSolutionError, SpecsolveError

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence
    from datetime import datetime
    from pathlib import Path

    import pandas as pd
    import xarray as xr
    from mathspec.spec import Spec

    from specsolve._answer.layout import TableWriter
    from specsolve._answer.records import Metrics, Provenance, Record, SolverSettings
    from specsolve._inputs import Source


_NEEDS_THE_EXTRA = (
    '{module} is not installed, and specsolve does not install it, so this build cannot bridge out to it: '
    'pip install {module}. A result needs nothing added to be read as it stands — primal() and dual() return '
    'polars tables, and archive= writes one file per entry.'
)


def tidy_to_pandas(table: pl.DataFrame) -> pd.DataFrame:
    """A tidy polars table as pandas, column by column, without pyarrow.

    A label of a ``str`` dimension is a Python string, and a label of a
    dimension with members one tuple of its members, its fields in order.
    """
    try:
        import pandas as pd
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError(_NEEDS_THE_EXTRA.format(module='pandas')) from exc

    encoded = [name for name, kind in table.schema.items() if kind in (pl.Categorical, pl.Enum)]
    if encoded:
        table = table.with_columns(pl.col(name).cast(pl.String) for name in encoded)
    return pd.DataFrame(
        {
            name: pd.Series(list(table[name].struct.unnest().iter_rows()), dtype=object)
            if isinstance(kind, pl.Struct)
            else table[name].to_numpy()
            for name, kind in table.schema.items()
        }
    )


def tidy_to_dataarray(table: pd.DataFrame, name: str) -> xr.DataArray:
    """A tidy table as an ``xarray.DataArray``, labelled by its non-``value`` columns; 0-dimensional where it has none."""
    if importlib.util.find_spec('xarray') is None:
        raise ModuleNotFoundError(_NEEDS_THE_EXTRA.format(module='xarray'))

    dims = [column for column in table.columns if column != PublicColumn.VALUE]
    if not dims:
        return table[PublicColumn.VALUE].to_xarray().rename(name)
    return table.set_index(dims).to_xarray()[PublicColumn.VALUE].rename(name)


def tidy_to_dataset(names: Sequence[str], one: Callable[[str], xr.DataArray]) -> xr.Dataset:
    """*names* as one dataset, each array built by *one*."""
    first, *rest = names
    dataset = one(first).to_dataset(name=first)
    for name in rest:
        dataset[name] = one(name)
    return dataset


def _number(value: float, *, sign: bool = False) -> str:
    """*value* as the shortest string that reads back as itself, without a trailing ``.0``."""
    text = repr(float(value)).removesuffix('.0')
    return f'+{text}' if sign and not text.startswith('-') else text


def _named_at(name: str, coordinate: str) -> str:
    """``balance[snapshot=1, g=gas]``, or ``total`` alone for an entry over no dimensions."""
    return f'{name}[{coordinate}]' if coordinate else name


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
        constant: What the row's terms are compared against.
    """

    name: str
    coordinate: Mapping[str, object]
    terms: pl.DataFrame
    sense: str
    constant: float

    #: How many terms a line spells out before it summarises instead.
    display_terms = 12

    def __str__(self) -> str:
        """``balance[snapshot=1]: +1 p[…] +50 p[…] >= 60``, a wide row summarised per variable: ``p: 300 (|coef| 1…50)``."""
        if not self.terms.height:
            body = '(no terms)'
        elif self.terms.height <= self.display_terms:
            body = ' '.join(
                f'{_number(coefficient, sign=True)} {_named_at(variable, coordinate)}'
                for variable, coordinate, coefficient in self.terms.iter_rows()
            )
        else:
            import polars as pl

            grouped = self.terms.group_by(PublicColumn.VARIABLE, maintain_order=True).agg(
                pl.len().alias(InternalColumn.ROW_COUNT),
                pl.col(PublicColumn.COEFFICIENT).abs().min().alias(InternalColumn.LOW),
                pl.col(PublicColumn.COEFFICIENT).abs().max().alias(InternalColumn.HIGH),
            )
            per_variable = ', '.join(
                f'{variable}: {terms} (|coef| {_number(low)}{"" if low == high else f"…{_number(high)}"})'
                for variable, terms, low, high in grouped.iter_rows()
            )
            body = f'{self.terms.height} terms — {per_variable}'
        return f'{_named_at(self.name, coordinate_text(self.coordinate))}: {body} {self.sense} {_number(self.constant)}'

    #: The line, not the field-by-field dataclass dump.
    __repr__ = __str__


@dataclass(frozen=True)
class InfeasibleSubsystem:
    """The rows and bounds that cannot hold together — what [`infeasible_subsystem`][specsolve._api.Model.infeasible_subsystem] returns.

    Irreducible: drop any one member and the rest can hold. A model can have
    several, and each solver may find a different one. Printed, it is one line
    per member: constraints, then lower bounds, then upper bounds.

    Every table is ``(dims…, value)``, as every other table an answer comes
    back as, so a dimension of any name but ``value`` sits beside it.

    Attributes:
        constraints: ``(dims…, value)`` per constraint with a row in it, in
            entry order, its rows in index order. ``value`` is the row's
            constant.
        senses: The comparison of each constraint in [`constraints`][],
            ``<=``, ``>=`` or ``==``: one per constraint, since every row of
            a constraint compares the same way.
        lower: ``(dims…, value)`` per variable with a lower bound in it, in
            entry order, its rows in index order. ``value`` is the bound.
        upper: ``(dims…, value)`` per variable with an upper bound in it, as
            [`lower`][].
    """

    constraints: Mapping[str, pl.DataFrame]
    senses: Mapping[str, str]
    lower: Mapping[str, pl.DataFrame]
    upper: Mapping[str, pl.DataFrame]

    def __str__(self) -> str:
        """``balance[snapshot=1] == 200``, then ``p[snapshot=1, tech=gas] <= 100 (upper bound)``."""
        lines = [
            f'{_named_at(name, coordinate_text(_coordinate(member)))} {self.senses[name]} '
            f'{_number(member[PublicColumn.VALUE])}'
            for name, table in self.constraints.items()
            for member in table.iter_rows(named=True)
        ]
        lines += [
            f'{_named_at(name, coordinate_text(_coordinate(member)))} {sense} {_number(member[PublicColumn.VALUE])} '
            f'({side} bound)'
            for side, sense, bounds in (('lower', '>=', self.lower), ('upper', '<=', self.upper))
            for name, table in bounds.items()
            for member in table.iter_rows(named=True)
        ]
        return '\n'.join(lines)

    #: The lines, not the field-by-field dataclass dump.
    __repr__ = __str__


def _coordinate(member: Mapping[str, object]) -> dict[str, object]:
    """A member row's dimensions: every column but ``value``."""
    return {d: label for d, label in member.items() if d != PublicColumn.VALUE}


@dataclass(frozen=True)
class Diagnostics:
    """What the build looks like that the answer does not show: per entry, what it left out and how its numbers spread.

    Advisory, all of it: no answer depends on any field. What the build and
    its solves took is [`Model.metrics`][specsolve._api.Model.metrics], lap
    by lap [`Model.timings`][specsolve._api.Model.timings].
    """

    #: ``(constraint, rows_not_built)`` — every declared row that did not reach
    #: the solver because a propagated absence deleted it. A row left with no
    #: variable is built, so it is not here. Empty where every declared row was built. A recurrence's first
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
    #: constants, over the rows that survived.
    constant_range: pl.DataFrame

    #: The same pair for the objective's coefficients, or ``None`` where the
    #: spec declares no objective and where every term of one cancelled.
    objective_range: tuple[float, float] | None


def _named(tables: Mapping[str, pl.LazyFrame], name: str, kind: str) -> pl.LazyFrame:
    try:
        return tables[name]
    except KeyError:
        raise SpecsolveError(unknown_name_message(kind, name, tables)) from None


@dataclass(frozen=True)
class Expressions:
    """How an answer values an expression: a deferred reader per declared name, why one has none, and the reader of any other."""

    declared: Mapping[str, Callable[[], pl.DataFrame]] = field(default_factory=dict)
    #: ``None`` where there is no spec as written to compile one against.
    undeclared: Callable[[str | Mapping[str, object]], pl.DataFrame] | None = None
    #: Why each declared name with no reader has none: the data it was archived from could not value it.
    absent: Mapping[str, str] = field(default_factory=dict)

    def value(self, expression: str | Mapping[str, object]) -> pl.DataFrame:
        """*expression* valued, a declared name by its own reader first, so it answers off an archive with no model."""
        if isinstance(expression, str) and expression in self.absent:
            raise SpecsolveError(self.absent[expression])
        if isinstance(expression, str) and expression in self.declared:
            return self.declared[expression]()
        if self.undeclared is None:
            raise SpecsolveError(
                'this answer has no model behind it, so a quantity the file never named cannot be read from '
                'it: an answer read back off disk carries the values without the model to splice the '
                'expression into. Re-ask with sps.solve(result.spec, result.sources), which reads any '
                'expression; a name the spec declares is readable either way.'
            )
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

    #: The kinds its tables are keyed by are what it carries.
    _answer: Answer
    #: ``None`` after [`close`][], which is what "closed" means.
    _expressions: Expressions | None = field(default_factory=Expressions)
    _dual_rays: Mapping[str, pl.LazyFrame] | None = None
    #: Why there is no certificate, ``None`` whenever ``_dual_rays`` holds it.
    _no_dual_ray: str | None = None
    _spec: Spec | None = None
    _sources: Mapping[str, Source] | None = None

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
        reached = self._answer.record.objective
        return float('nan') if reached is None else reached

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
    def solver_settings(self) -> SolverSettings:
        """The solver and options this answer was solved with, as the keywords every solving call takes.

        ``sps.solve(result.spec, result.sources, **result.solver_settings)``
        asks the question again on the same solver and options. Read off
        [`provenance`][], so an answer read from an archive gives what that
        archive recorded. An option it kept no value of holds
        ``'<not recorded>'``, which every solving call refuses by name: pass
        the value again, as ``{**settings['solver_options'], name: value}``.

        Raises:
            SpecsolveError: No solve wrote this answer, so it records no solver.
        """
        return settings_of(self.provenance, 'this answer')

    @property
    def record(self) -> Record:
        """How this solve terminated, as the one row an archive writes for it, which adds the run.

        A sweep keeps the same row per slice in [`records`][specsolve._sweep.sweep.Sweep.records].
        ``objective`` is ``None`` rather than ``nan`` where there are no
        values.
        """
        return self._answer.record

    def _unclosed(self, what: str) -> Expressions:
        """The expression readers, or why nothing here can be read: this result was closed."""
        if self._expressions is None:
            raise SpecsolveError(
                f'cannot read {what}: this result was closed, and closing releases its values and its '
                f'hold on the coordinates they stand at. Tables already read stay valid — they are '
                f'their own data — so read what you need before close(), or drop the `with` and close '
                f'when you are done.'
            )
        return self._expressions

    def _readable(self, kind: str, what: str) -> Mapping[str, pl.LazyFrame]:
        """The tables of *kind*, one this answer carries, or why they cannot be read: closed first, then the status."""
        self._unclosed(what)
        if not self.has_primal:
            wording = f' ({self._answer.solver_wording})' if self._answer.solver_wording else ''
            raise NoSolutionError(
                f'cannot read {what}: the solve terminated {self.termination_condition!r}'
                f'{wording}, so there are no values to read. Test '
                f'`has_primal` first. This raises rather than returning, because the solver '
                f'hands back a full-length vector of zeros either way and it is '
                f'indistinguishable from an answer.'
            )
        return self._answer.tables[kind]

    def primal(self, name: str) -> pl.DataFrame:
        """The tidy solution of variable *name* — ``(dims…, value)``.

        Rows come back in index order, row-major over the variable's coordinate
        product, so two reads and two runs agree.

        Raises:
            NoSolutionError: The solve left no values to read.
            SpecsolveError: This result was closed.
            SpecsolveError: No variable is called *name*.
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
                duals — an integer variable or an ``sos:`` set makes them
                undefined, whichever solver branched on it.
            SpecsolveError: No constraint is called *name*.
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
            SpecsolveError: No variable is called *name*.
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
        Where every column is bounded only below, by zero, the proof is
        ``Σ weight * constant > 0``.

        ``highs`` always produces a certificate; ``gurobi`` needs
        ``{'InfUnbdInfo': 1}`` and ``xpress`` needs ``{'presolve': 0}`` in
        *solver_options*, set before the solve. A ray is live only: an
        archive holds none.

        Raises:
            SpecsolveError: This result was closed; it was read out of an
                archive; the solve was not infeasible; or the sink produced no
                ray, in which case the message names the solver option that
                would have.
            SpecsolveError: No constraint is called *name*.
        """
        self._unclosed(f"the dual ray of '{name}'")
        if self._no_dual_ray is not None:
            raise SpecsolveError(self._no_dual_ray)
        assert self._dual_rays is not None, 'a ray is released with the primals, which _unclosed just checked'
        return _named(self._dual_rays, name, 'constraint').pipe(collected)

    def activity(self, name: str) -> pl.DataFrame:
        """The value of constraint *name*'s terms at the solution — ``(dims…, value)``, [`dual`][]'s shape and order.

        The solver's own number, not a recomputation, and readable whenever
        there is a solution, a mixed-integer one included. Carried only where
        the solve was asked for it with ``outputs={'activity'}``.

        Raises:
            NoSolutionError: The solve left no values to read.
            SpecsolveError: This result was closed, or the solve was not asked
                for its activity.
            SpecsolveError: No constraint is called *name*.
        """
        return self._read('activity', name)

    def slack(self, name: str) -> pl.DataFrame:
        """How far constraint *name* is from binding at the solution — ``(dims…, value)``, [`dual`][]'s shape and order.

        Non-negative wherever the row holds, whichever side a term is written
        on: ``constant - activity`` for ``<=``, ``activity - constant`` for ``>=``, and
        ``-|constant - activity|`` for ``==``, which holds only at zero. A binding row
        reads zero, and a violated one, such as at an incumbent within the
        solver's tolerance, reads below zero by how much. Computed from
        [`activity`][], so readable wherever it is, and carried only where
        the solve was asked for it with ``outputs={'slack'}``.

        Raises:
            NoSolutionError: The solve left no values to read.
            SpecsolveError: This result was closed, or the solve was not asked
                for its slack.
            SpecsolveError: No constraint is called *name*.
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
            SpecsolveError: No variable is called *name*.
        """
        return self._read('variable_basis', name)

    def constraint_basis(self, name: str) -> pl.DataFrame:
        """The basis status of each row of constraint *name* where the solve ended — ``(dims…, value)``, [`dual`][]'s shape and order.

        In [`variable_basis`][]'s words, with the constant as the
        row's bound: a binding ``<=`` row is ``at_upper``, a binding ``>=``
        row ``at_lower``, a binding ``==`` row ``fixed``, and a row that is
        not binding ``basic``. Carried only where the solve was asked for it
        with ``outputs={'basis'}``, and only an LP that ended on a basis has
        one.

        Raises:
            NoSolutionError: The solve left no values to read.
            SpecsolveError: This result was closed, the solve was not asked for
                its basis, or it ended on none.
            SpecsolveError: No constraint is called *name*.
        """
        return self._read('constraint_basis', name)

    def _start(self) -> dict[str, Mapping[str, pl.LazyFrame]]:
        """What this answer starts a solve from, keyed as [`Start`][specsolve.types.Start] is: its primal, and its basis."""
        primal = self._readable('primal', 'the values to start from')
        return {
            'primal': primal,
            **{kind: tables for kind in kinds_of({'basis'}) if (tables := self._answer.tables.get(kind))},
        }

    def _read(self, kind: str, name: str) -> pl.DataFrame:
        """*name*'s table of *kind*, any kind but an expression, collected in memory where the model is small."""
        table, metrics = _named(self._carried(kind, name), name, ENTRIES[kind]), self._answer.metrics
        with in_memory(metrics is not None and max(metrics.columns, metrics.rows) <= IN_MEMORY_REACH):
            return table.pipe(collected)

    def _carried(self, kind: str, name: str | None = None) -> Mapping[str, pl.LazyFrame]:
        """The tables of *kind*, any but ``expression``, or why they cannot be read; *name* is what a refusal is about.

        Closed first, then not asked for, then the status, then the whole kind's
        reason, then no basis.
        """
        what = f'the {kind.replace("_", " ")}' + (f" of '{name}'" if name is not None else '')
        self._unclosed(what)
        if kind not in self._answer.tables:
            raise SpecsolveError(not_requested_message(kind, name or 'anything'))
        tables = self._readable(kind, what)
        if (absent := whole_kind_reason(self._answer.reasons, kind)) is not None:
            raise SpecsolveError(absent)
        if kind in kinds_of({'basis'}) and not tables:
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
        return self._unclosed('an expression').value(expression)

    def to_pandas(self, name: str, kind: str = 'primal') -> pd.DataFrame:
        """One name's values as a tidy `pandas.DataFrame`.

        *name* is read through the reader *kind* names: ``primal``, ``dual``,
        ``expression``, or the reader of an
        [`Output`][specsolve.types.Output] the solve was asked for. Needs pandas, which specsolve does not install; the xarray
        bridges need xarray too.
        """
        table = self.evaluate(name) if checked_kind(kind) == 'expression' else self._read(kind, name)
        return tidy_to_pandas(table)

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
        if not names and checked_kind(kind) == 'expression':
            self._readable('primal', 'the expressions')
            expressions = self._unclosed('the expressions')
            names = (*expressions.declared, *expressions.absent)
        elif not names:
            names = tuple(self._carried(kind))
        return tidy_to_dataset(names, lambda name: self.to_dataarray(name, kind))

    def _save(self, out: Path, write: TableWriter) -> Path:
        """This answer into an archive's *out*; a solve that left no values writes the record alone; the archive holds the spec.

        The metrics are the archive's to write, once every other member is.
        """
        self._unclosed('the solution')
        write_format(out, frozenset(OUTPUT_KINDS[kind].output for kind in self._answer.tables if kind in OUTPUT_KINDS))
        whole = self._whole()
        write_answer(out, replace(whole, metrics=None), write)
        write_reasons(out, whole.reasons, write)
        return out

    def _whole(self) -> Answer:
        """This answer with every declared expression evaluated now, or the reason this data cannot evaluate it; its record alone where the solve left no values."""
        readers = self._unclosed('the solution')
        if not self.has_primal:
            return replace(self._answer, tables={}, reasons={})
        expressions: dict[str, pl.LazyFrame] = {}
        absent = dict(readers.absent)
        for name, reader in readers.declared.items():
            try:
                expressions[name] = reader().lazy()
            except SpecsolveError as why:
                absent[name] = str(why)
        reasons = {**self._answer.reasons, **({'expression': absent} if absent else {})}
        return replace(self._answer, tables={**self._answer.tables, 'expression': expressions}, reasons=reasons)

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


def read_result(out: Path, *, eager: bool) -> Result:
    """The result an archive holds under *out*, read into memory now where *eager*, else scanned, so *out* must outlive it."""
    answer = read_answer(out, eager=eager)
    expressions: dict[str, Callable[[], pl.DataFrame]] = {
        name: (lambda table=table: table.pipe(collected)) for name, table in answer.tables['expression'].items()
    }
    tables = {kind: named for kind, named in answer.tables.items() if kind != 'expression'}
    no_dual_ray = (
        'a dual ray certifies that a model has no solution, and only the solver that found it infeasible holds one: '
        'an archive holds none. Solve the archived spec and sources again, sps.solve(result.spec, result.sources), '
        'and read dual_ray() off that answer.'
    )
    return Result(
        replace(answer, tables=tables),
        Expressions(expressions, absent=named_reasons(answer.reasons, 'expression')),
        _no_dual_ray=no_dual_ray,
    )
