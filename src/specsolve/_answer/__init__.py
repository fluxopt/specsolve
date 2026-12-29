"""One solve's answer as plain data, which a result reads, a sweep keeps per slice and an archive holds.

How a solve ended is on two axes, copied spelling for spelling from
``linopy.constants``, and `tests/internals/answer/test_solve_status.py` asserts
the tables still match. ``ok`` does not mean optimal: a run stopped at a time
limit with an incumbent is ``ok``.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass, field, replace
from types import MappingProxyType
from typing import TYPE_CHECKING, Literal, get_args

import polars as pl

from specsolve._collect import collected, in_memory
from specsolve.errors import SpecsolveError

if TYPE_CHECKING:
    from collections.abc import Collection, Mapping

    from specsolve._answer.records import Metrics, Record
    from specsolve._inputs import Label

#: What an answer carries only where the solve asked for it with ``outputs=``,
#: beside the primal, the duals and the declared expressions it always
#: carries: ``activity`` is the value of each constraint row's terms at the
#: solution, ``reduced_cost`` each variable's reduced cost, ``slack`` each
#: constraint's distance to binding, and ``basis`` the basis status of each
#: variable and constraint.
Output = Literal['activity', 'reduced_cost', 'slack', 'basis']

OUTPUTS: tuple[Output, ...] = get_args(Output)


@dataclass(frozen=True)
class OutputKind:
    """A kind of table an [`Output`][] carries."""

    #: The output that asks for it.
    output: Output
    #: What it holds one table per.
    per: Literal['variable', 'constraint']


#: Each kind of table the outputs carry, named after its reader: ``basis``
#: carries two, every other output one, of its own name.
OUTPUT_KINDS: Mapping[str, OutputKind] = MappingProxyType(
    {
        'activity': OutputKind('activity', 'constraint'),
        'reduced_cost': OutputKind('reduced_cost', 'variable'),
        'slack': OutputKind('slack', 'constraint'),
        'variable_basis': OutputKind('basis', 'variable'),
        'constraint_basis': OutputKind('basis', 'constraint'),
    }
)

#: Each kind of table an answer can hold, named after its reader, and what it holds one table per.
ENTRIES: Mapping[str, str] = MappingProxyType(
    {
        'primal': 'variable',
        'dual': 'constraint',
        'expression': 'named expression',
        **{kind: carried.per for kind, carried in OUTPUT_KINDS.items()},
    }
)

NO_BASIS = (
    'the solve ended on no basis, so there is no basis status to read. Only an LP solved by simplex, or by '
    'an interior-point method followed by crossover, ends on one: a mixed-integer model, a model with a '
    'quadratic constraint, and an interior-point run with crossover off do not. Solve with crossover on — '
    "HiGHS's 'run_crossover', Gurobi's 'Crossover', Xpress's 'crossover' — or with a simplex method."
)

#: ``{kind: {name: reason}}``: why a table is not there.
type Reasons = Mapping[str, Mapping[str, str]]

#: The name a reason is kept under where it is the whole kind's.
WHOLE = ''

STATUS_TO_TERMINATION_CONDITIONS: dict[str, frozenset[str]] = {
    'ok': frozenset({'optimal', 'time_limit', 'iteration_limit', 'terminated_by_limit', 'suboptimal', 'imprecise'}),
    'warning': frozenset({'infeasible', 'infeasible_or_unbounded', 'unbounded', 'other'}),
    'error': frozenset({'internal_solver_error', 'error'}),
    'aborted': frozenset({'user_interrupt', 'resource_interrupt', 'licensing_problems'}),
    'unknown': frozenset({'unknown'}),
}


def kinds_of(outputs: Collection[Output]) -> tuple[str, ...]:
    """Each of the [`OUTPUT_KINDS`][] *outputs* carry."""
    return tuple(kind for kind, carried in OUTPUT_KINDS.items() if carried.output in outputs)


def checked_kind(kind: str) -> str:
    """*kind*, once it is checked to be one of the [`ENTRIES`][]."""
    if kind not in ENTRIES:
        raise SpecsolveError(f'kind is one of {", ".join(ENTRIES)}, not {kind!r}')
    return kind


def not_requested_message(kind: str, name: str) -> str:
    """Why an answer refuses *kind* of *name*: the solve did not ask for it."""
    return (
        f"cannot read the {kind.replace('_', ' ')} of '{name}': the solve was not asked for it, so this "
        f'answer does not carry it. An answer carries the primal, the duals and the declared expressions, '
        f"and anything else only on request. Solve again with outputs={{'{OUTPUT_KINDS[kind].output}'}}."
    )


def whole_kind_reason(reasons: Reasons, kind: str) -> str | None:
    """Why no table of *kind* is there; the reduced costs carry the duals', as they exist exactly where the duals do."""
    return reasons.get('dual' if kind == 'reduced_cost' else kind, {}).get(WHOLE)


def named_reasons(reasons: Reasons, kind: str) -> dict[str, str]:
    """Why each name of *kind* is not there."""
    return {name: why for name, why in reasons.get(kind, {}).items() if name != WHOLE}


def merged_reasons(reasons: Reasons, later: Reasons) -> dict[str, dict[str, str]]:
    """*reasons* with each of *later* it does not hold: the first reason given is kept."""
    merged = {kind: dict(named) for kind, named in reasons.items()}
    for kind, named in later.items():
        for name, why in named.items():
            merged.setdefault(kind, {}).setdefault(name, why)
    return merged


@dataclass(frozen=True)
class SolveStatus:
    """The outcome of a solve, on both axes, with the solver's own wording for a message a user can search for."""

    termination_condition: str
    solver_wording: str = ''
    #: Whether the solver reports an actual primal, which the termination
    #: condition does not say. Whether it can be read is [`is_readable`][],
    #: which a record's and a result's ``has_primal`` hold.
    has_primal: bool = True

    @property
    def status(self) -> str:
        """The coarse status the termination condition rolls up to."""
        for status, conditions in STATUS_TO_TERMINATION_CONDITIONS.items():
            if self.termination_condition in conditions:
                return status
        return 'unknown'

    @property
    def is_ok(self) -> bool:
        """The linopy rollup: no error, abort or refusal — not whether values exist ([`is_readable`][])."""
        return self.status == 'ok'

    @property
    def is_readable(self) -> bool:
        """Whether there are primal values: a MIP stopped before any incumbent is ``ok``, and its zeros read as an answer."""
        return self.is_ok and self.has_primal


@dataclass(frozen=True)
class Answer:
    """What one solve answered: its record, its metrics, its tables and its reasons."""

    record: Record
    #: ``None`` for an answer no solve produced.
    metrics: Metrics | None = None
    #: ``{kind: {name: table}}``; a kind carried with nothing in it maps to nothing.
    tables: Mapping[str, Mapping[str, pl.LazyFrame]] = field(default_factory=dict)
    reasons: Reasons = field(default_factory=dict)
    #: What the solver called the outcome, which the record does not hold.
    solver_wording: str = ''

    @property
    def status(self) -> SolveStatus:
        """How the solve ended, with the solver's own wording where it is known."""
        return SolveStatus(self.record.termination_condition, self.solver_wording, self.record.has_primal)

    def as_slice(self, key: Label, keys: pl.Series) -> Answer:
        """This answer as the sweep slice *key*: its record and metrics rows name it, and each table leads with it, typed as *keys*."""
        text, column = str(key), pl.lit(key, dtype=keys.dtype).alias(keys.name)
        return replace(
            self,
            record=self.record._replace(slice_axis=keys.name, slice=text),
            metrics=None if self.metrics is None else self.metrics._replace(slice_axis=keys.name, slice=text),
            tables={
                kind: {name: table.select(column, pl.all()) for name, table in named.items()}
                for kind, named in self.tables.items()
            },
        )

    @property
    def most_rows(self) -> int:
        """The most rows a table of a variable or a constraint can have, without bound where no solve counted them."""
        return sys.maxsize if self.metrics is None else max(self.metrics.columns, self.metrics.rows)

    def in_memory(self) -> Answer:
        """This answer with every table read now, so it can outlive the model that answered."""
        with in_memory(self.most_rows):
            tables = {
                kind: {name: table.pipe(collected).lazy() for name, table in named.items()}
                for kind, named in self.tables.items()
            }
        return replace(self, tables=tables)
