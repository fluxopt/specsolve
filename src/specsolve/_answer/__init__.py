"""One solve's answer as plain data: how it ended, what it took, its tables by kind, and why a table is not there.

A [`Result`][specsolve._answer.result.Result] reads one, a sweep keeps one per slice,
and an archive's ``answer/`` holds one
([`write_answer`][specsolve._answer.layout.write_answer]). Every answer holds a
``primal``, a ``dual`` and an ``expression`` table per name, and an
[`Output`][] asked for with ``outputs=`` adds its [`OUTPUT_KINDS`][]. The
tables are keyed by the [`KINDS`][] and then by name, and so are the reasons.

How a solve ended is on two axes, copied spelling for spelling from
``linopy.constants``, and `tests/internals/answer/test_solve_status.py` asserts
the tables still match: ``termination_condition`` is what the solver said,
``status`` what it means for the caller. ``ok`` does not mean optimal: a run
stopped at a time limit with an incumbent is ``ok``.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from types import MappingProxyType
from typing import TYPE_CHECKING, Literal, TypeGuard, get_args

from specsolve._collect import collected
from specsolve.errors import SpecsolveError

if TYPE_CHECKING:
    from collections.abc import Collection, Mapping

    import polars as pl

    from specsolve._answer.records import Metrics, Record
    from specsolve._sources import Label

#: What an answer carries only where the solve asked for it with ``outputs=``,
#: beside the primal, the duals and the declared expressions it always
#: carries. ``activity`` is the value of each constraint row's terms at the solution,
#: ``reduced_cost`` each variable's reduced cost, ``slack`` each
#: constraint's distance to binding, and ``basis`` the basis status the solve
#: ended on, of each variable and each constraint.
Output = Literal['activity', 'reduced_cost', 'slack', 'basis']

#: Every [`Output`][], in the order a message lists them.
OUTPUTS: tuple[Output, ...] = get_args(Output)

#: What each kind of table an answer can hold holds one table per, as a message
#: names it. Each kind is named after the reader it comes back through.
ENTRIES: Mapping[str, str] = MappingProxyType(
    {
        'primal': 'variable',
        'dual': 'constraint',
        'expression': 'named expression',
        'activity': 'constraint',
        'reduced_cost': 'variable',
        'slack': 'constraint',
        'variable_basis': 'variable',
        'constraint_basis': 'constraint',
    }
)

#: Every kind of table an answer can hold: the three every solve answers with,
#: then the [`OUTPUT_KINDS`][].
KINDS = tuple(ENTRIES)

#: The kinds after the first three, each with the output that asks for it:
#: ``basis`` carries two, and every other output one, of its own name.
OUTPUT_KINDS: Mapping[str, Output] = MappingProxyType(
    {
        'activity': 'activity',
        'reduced_cost': 'reduced_cost',
        'slack': 'slack',
        'variable_basis': 'basis',
        'constraint_basis': 'basis',
    }
)

#: The kinds that exist exactly where the duals do. Where a solve left none,
#: each carries the duals' reason.
PRICED = frozenset({'dual', 'reduced_cost'})

#: The kinds ``basis`` carries, which exist only where the solve ended on a
#: basis. Where it did not, each carries [`NO_BASIS`][].
BASES = frozenset(kind for kind, output in OUTPUT_KINDS.items() if output == 'basis')

NO_BASIS = (
    'the solve ended on no basis, so there is no basis status to read. Only an LP solved by simplex, or by '
    'an interior-point method followed by crossover, ends on one: a mixed-integer model, a model with a '
    'quadratic constraint, and an interior-point run with crossover off do not. Solve with crossover on — '
    "HiGHS's 'run_crossover', Gurobi's 'Crossover', Xpress's 'crossover' — or with a simplex method."
)

#: ``{kind: {name: table}}``: one ``(dims…, value)`` table per name, under each
#: of the [`KINDS`][] an answer carries. A kind it carries and has nothing of
#: maps to nothing.
type Tables = Mapping[str, Mapping[str, pl.LazyFrame]]

#: ``{kind: {name: reason}}``: why a table is not there. [`WHOLE`][] names the
#: reason no table of the kind is.
type Reasons = Mapping[str, Mapping[str, str]]

#: The name a reason is kept under where it is the whole kind's, as the duals' is.
WHOLE = ''

#: Which termination conditions roll up to which coarse status.
STATUS_TO_TERMINATION_CONDITIONS: dict[str, frozenset[str]] = {
    'ok': frozenset({'optimal', 'time_limit', 'iteration_limit', 'terminated_by_limit', 'suboptimal', 'imprecise'}),
    'warning': frozenset({'infeasible', 'infeasible_or_unbounded', 'unbounded', 'other'}),
    'error': frozenset({'internal_solver_error', 'error'}),
    'aborted': frozenset({'user_interrupt', 'resource_interrupt', 'licensing_problems'}),
    'unknown': frozenset({'unknown'}),
}


def status_of(termination_condition: str) -> str:
    """The coarse status a termination condition rolls up to."""
    return next((s for s, held in STATUS_TO_TERMINATION_CONDITIONS.items() if termination_condition in held), 'unknown')


def is_output(name: str) -> TypeGuard[Output]:
    """Whether *name* is one of the [`OUTPUTS`][]."""
    return name in OUTPUTS


def kinds_of(outputs: Collection[Output]) -> tuple[str, ...]:
    """Each of the [`OUTPUT_KINDS`][] *outputs* carry."""
    return tuple(kind for kind, output in OUTPUT_KINDS.items() if output in outputs)


def checked_kind(kind: str) -> str:
    """*kind*, returned once it is checked to be one of [`KINDS`][].

    Raises:
        SpecsolveError: A *kind* that names no reader.
    """
    if kind not in KINDS:
        raise SpecsolveError(f'kind is one of {", ".join(KINDS)}, not {kind!r}')
    return kind


def not_requested_message(kind: str, name: str) -> str:
    """Why an answer refuses *kind*, one of the [`OUTPUT_KINDS`][], of *name*: the solve did not ask for it."""
    return (
        f"cannot read the {kind.replace('_', ' ')} of '{name}': the solve was not asked for it, so this "
        f'answer does not carry it. An answer carries the primal, the duals and the declared expressions, '
        f"and anything else only on request. Solve again with outputs={{'{OUTPUT_KINDS[kind]}'}}."
    )


def whole_kind_reason(reasons: Reasons, kind: str) -> str | None:
    """Why *reasons* say no table of *kind* is there: the duals' reason for a kind that exists only where they do."""
    return reasons.get('dual' if kind in PRICED else kind, {}).get(WHOLE)


def named_reasons(reasons: Reasons, kind: str) -> dict[str, str]:
    """Why each name of *kind* that *reasons* name is not there, by name."""
    return {name: why for name, why in reasons.get(kind, {}).items() if name != WHOLE}


def merged_reasons(reasons: Reasons, later: Reasons) -> dict[str, dict[str, str]]:
    """*reasons* with each of *later* it does not hold: the first reason given for a kind and a name is kept."""
    merged = {kind: dict(named) for kind, named in reasons.items()}
    for kind, named in later.items():
        for name, why in named.items():
            merged.setdefault(kind, {}).setdefault(name, why)
    return merged


@dataclass(frozen=True)
class SolveStatus:
    """The outcome of a solve, on both axes plus the solver's own wording."""

    termination_condition: str
    #: Exactly what the solver called it, for a message a user can search for.
    solver_wording: str = ''
    #: Whether the solver reports an actual primal, which the termination
    #: condition does not say.
    has_primal: bool = True

    @property
    def status(self) -> str:
        """The coarse status, one of ``STATUS_TO_TERMINATION_CONDITIONS``."""
        return status_of(self.termination_condition)

    @property
    def is_ok(self) -> bool:
        """The linopy rollup: no error, abort or refusal — not whether values exist ([`is_readable`][])."""
        return self.status == 'ok'

    @property
    def is_readable(self) -> bool:
        """Whether there are primal values to read.

        A MIP stopped at a time limit before finding any incumbent is ``ok``,
        and its zero-filled ``col_value`` would be read as an answer.
        """
        return self.is_ok and self.has_primal


@dataclass(frozen=True)
class Answer:
    """What one solve answered: its record, its metrics, its tables and its reasons."""

    record: Record
    #: What reaching this answer took, or ``None`` for one no solve produced.
    metrics: Metrics | None = None
    tables: Tables = field(default_factory=dict)
    reasons: Reasons = field(default_factory=dict)
    #: What the solver called the outcome, which the record does not hold.
    wording: str = ''

    @property
    def status(self) -> SolveStatus:
        """How the solve ended, with the solver's own wording where it is known."""
        return SolveStatus(self.record.termination_condition, self.wording, self.record.has_primal)

    @property
    def objective(self) -> float:
        """The objective value, or ``nan`` where the solve reached none."""
        return float('nan') if self.record.objective is None else self.record.objective

    def sliced(self, key_name: str, key: Label) -> Answer:
        """This answer with its record and metrics rows naming the sweep slice they are."""
        text = str(key)
        return replace(
            self,
            record=self.record._replace(slice_axis=key_name, slice=text),
            metrics=None if self.metrics is None else self.metrics._replace(slice_axis=key_name, slice=text),
        )

    def in_memory(self) -> Answer:
        """This answer with every table read now, so it holds no build and can outlive the model that answered."""
        tables = {
            kind: {name: table.pipe(collected).lazy() for name, table in named.items()}
            for kind, named in self.tables.items()
        }
        return replace(self, tables=tables)
