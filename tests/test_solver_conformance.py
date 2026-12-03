"""Every installed solver ends a shared catalogue of models as each case states, and answers as HiGHS does.

Each case runs on every installed solver. The case states how its solve may
terminate and whether it leaves values, and every solver is held to that,
HiGHS included. Every other field is compared with HiGHS's, the reference
because it always ships:

- exactly, which record columns are null and which kinds the reasons refuse;
- within a tolerance, the record's numbers, the primal values and the
  activity, where the case has one optimum;
- duals and reduced costs only where the case has unique ones;
- a dual ray by the certificate it has to be, since rays are not unique.

A termination condition a model allows more than one of is stated on the case.
A difference that is a bug is in ``DIVERGENCES`` with the answer the solver
gives and the issue that tracks it. Any other answer fails, and so does an
entry that no longer differs, so the table only shrinks.
What only one solver does, its licence, its wording and its options, stays in
that solver's own file.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, NamedTuple

import polars as pl
import pytest

import specsolve as sps
from specsolve._answer.records import Record
from specsolve.errors import SpecsolveError
from tests.conftest import CASES, KNAPSACK
from tests.fixtures import expanded
from tests.test_dual_ray import ASKED, CAP, NEED, SHORT, SOURCES
from tests.test_sos import DATA as SOS_DATA
from tests.test_sos import spec as sos_spec

if TYPE_CHECKING:
    from collections.abc import Collection, Mapping

    from mathspec import Spec

REFERENCE = 'highs'

#: Record columns that say who solved and when, which differ by design.
PER_SOLVE = frozenset(
    {
        'solved_at',
        'specsolve_run',
        'slice_axis',
        'slice',
        'solver',
        'solver_version',
        'solver_options',
        'specsolve_version',
        'mathspec_version',
    }
)

#: Record columns the case states, so no solver is compared with HiGHS on them;
#: ``status`` is ``status_of`` the termination condition.
STATED = frozenset({'status', 'termination_condition', 'has_primal'})

#: Record columns a limit decides: a search stopped early has proved a bound or
#: has not, by where its solver was, so a case that ends at a limit compares
#: neither with HiGHS.
LIMIT_DECIDES = frozenset({'dual_bound', 'optimality_gap'})

TOLERANCE = {'rel': 1e-6, 'abs': 1e-6}


@dataclass(frozen=True)
class Case:
    """One model every solver answers, and which parts of its answer are unique.

    Attributes:
        name: The test id.
        spec: The model each solver under test is handed.
        sources: Its data.
        options: Solver options by solver name, where a limit or a ray needs them.
        termination: The termination conditions the model allows. A solver may
            give any of them.
        has_primal: Whether the solve leaves values.
        determined: One optimum, so the record's numbers, the primal values and
            the activity are compared.
        unique_duals: Duals and reduced costs are unique, so they are compared.
        rhs: Each constraint's right-hand side by row, on an infeasible case
            whose columns are held only by a lower bound of zero; its ray is
            checked as the certificate ``Σ weight · rhs > 0``.
        reference: The spec HiGHS answers in place of ``spec``, where HiGHS
            lacks a construct ``spec`` uses.
    """

    name: str
    spec: Mapping[str, Any]
    sources: Mapping[str, Any]
    options: Mapping[str, Mapping[str, Any]] = field(default_factory=dict)
    termination: Collection[str] = ('optimal',)
    has_primal: bool = True
    determined: bool = True
    unique_duals: bool = False
    rhs: Mapping[str, list[float]] | None = None
    reference: Spec | None = None

    def __str__(self) -> str:
        return self.name


def _infeasible_mip() -> dict[str, Any]:
    """The knapsack of ``CASES['MIP']`` asked to weigh more than its capacity allows."""
    mip = CASES['MIP'][0]
    floor = {'dims': ['one'], 'expression': 'sum(x * w, over=i) >= cap + 1'}
    return mip | {'constraints': {**mip['constraints'], 'floor': floor}}


#: What an unbounded model may end as: a presolve that meets the unbounded ray
#: before it has a feasible point cannot tell the two apart, and Gurobi's stops there.
UNBOUNDED_OR_UNDECIDED = ('unbounded', 'infeasible_or_unbounded')

#: ``p`` has no upper bound and the objective rewards it.
UNBOUNDED = {
    'dimensions': {'t': {'dtype': 'int', 'ordered': True}},
    'parameters': {'load': {'dims': ['t']}},
    'variables': {'p': {'dims': ['t'], 'bounds': {'lower': 0}}},
    'constraints': {'meet': {'dims': ['t'], 'expression': 'p >= load'}},
    'objective': {'sense': 'maximize', 'expression': 'sum(p, over=t)'},
}

ITEMS = [f'item{i}' for i in range(40)]

#: Forty items whose relaxation is fractional, so a search stopped early has
#: proved nothing.
HARD_KNAPSACK = {
    'item': pl.DataFrame({'item': ITEMS}),
    'worth': pl.DataFrame({'item': ITEMS, 'value': [float(37 * i % 101 + 50) for i in range(len(ITEMS))]}),
    'weight': pl.DataFrame({'item': ITEMS, 'value': [float(53 * i % 97 + 40) for i in range(len(ITEMS))]}),
    'capacity': pl.DataFrame({'value': [1000.5]}),
}

#: Stop at the first incumbent.
FIRST_INCUMBENT = {
    'highs': {'mip_max_improving_sols': 1},
    'gurobi': {'SolutionLimit': 1},
    'xpress': {'maxmipsol': 1},
}

#: Stop after the root, with nothing that could find an incumbent there.
#: The sets of ``test_sos.py``, beside one row that does not bind.
SOS2 = sos_spec(2) | {'constraints': {'total': {'dims': [], 'expression': 'sum(take) <= 100'}}}

#: Bounds and an objective, and not one row: Xpress raises on reading the slacks or the duals of
#: such a problem rather than returning empty vectors.
NO_ROWS = {
    'dimensions': {'t': {'dtype': 'int', 'ordered': True}},
    'variables': {'p': {'dims': ['t'], 'bounds': {'lower': 0, 'upper': 10}}},
    'objective': {'sense': 'maximize', 'expression': 'sum(p, over=t)'},
}

INTEGER_NO_ROWS = NO_ROWS | {'variables': {'p': {**NO_ROWS['variables']['p'], 'domain': 'integer'}}}

ROOT_ONLY = {
    'highs': {'mip_max_nodes': 0, 'presolve': 'off', 'mip_heuristic_effort': 0.0},
    'gurobi': {'NodeLimit': 0, 'Presolve': 0, 'Heuristics': 0, 'Cuts': 0},
    'xpress': {'maxnode': 0, 'presolve': 0, 'heuremphasis': 0, 'cutstrategy': 0},
}

CATALOGUE = [
    Case('lp', *CASES['LP'], unique_duals=True),
    Case('maximisation_and_constant', *CASES['MAX'], unique_duals=True),
    Case('mip', *CASES['MIP']),
    Case('sos2', SOS2, SOS_DATA, reference=expanded(SOS2)),
    Case('sos2_no_rows', sos_spec(2), SOS_DATA, reference=expanded(sos_spec(2))),
    Case('no_rows', NO_ROWS, {'t': [0, 1]}, unique_duals=True),
    Case('integer_no_rows', INTEGER_NO_ROWS, {'t': [0, 1]}),
    Case('quadratic_objective', *CASES['QP'], unique_duals=True),
    Case(
        'infeasible_lp',
        SHORT,
        SOURCES,
        options=ASKED,
        termination=('infeasible',),
        has_primal=False,
        rhs={'demand': NEED, 'limit': CAP},
    ),
    Case('infeasible_mip', _infeasible_mip(), CASES['MIP'][1], termination=('infeasible',), has_primal=False),
    Case(
        'unbounded',
        UNBOUNDED,
        {'t': [0], 'load': pl.DataFrame({'t': [0], 'value': [1.0]})},
        termination=UNBOUNDED_OR_UNDECIDED,
        has_primal=False,
    ),
    Case(
        'limit_after_a_solution',
        KNAPSACK,
        HARD_KNAPSACK,
        options=FIRST_INCUMBENT,
        termination=('terminated_by_limit',),
        determined=False,
    ),
    Case(
        'limit_before_a_solution',
        KNAPSACK,
        HARD_KNAPSACK,
        options=ROOT_ONLY,
        termination=('terminated_by_limit',),
        has_primal=False,
        determined=False,
    ),
]


class Divergence(NamedTuple):
    """One field a solver answers wrongly, which the suite holds it to until the bug is fixed.

    Attributes:
        answer: What the solver gives in that field. Any other answer fails.
        issue: The issue that tracks the bug.
        why: Where the answer comes from.
    """

    answer: Any
    issue: int
    why: str


#: Every bug the suite knows of, by ``(solver, case, field)``.
DIVERGENCES: Mapping[tuple[str, str, str], Divergence] = {
    ('xpress', 'limit_before_a_solution', 'termination'): Divergence(
        'unknown',
        2279,
        'the sink reads solstatus, which is NOTFOUND, and not stopstatus, which names the limit',
    ),
}

OUTPUTS = ('activity', 'reduced_cost')


def _solved(spec: Spec | Mapping[str, Any], case: Case, solver_name: str) -> sps.types.Result:
    options = case.options.get(solver_name)
    return sps.solve(spec, dict(case.sources), solver_name, solver_options=options, outputs=OUTPUTS)


class Difference(NamedTuple):
    """One field of an answer that is not what it has to be.

    Attributes:
        got: What the solver under test answered, which a ``DIVERGENCES`` entry pins.
        wanted: What it was held to, as the failure prints it.
    """

    got: Any
    wanted: str

    def __str__(self) -> str:
        return f'{self.got!r}, {self.wanted}'


def _stated_differences(case: Case, got: sps.types.Result) -> dict[str, Difference]:
    """Where *got* ends otherwise than *case* states, which holds for HiGHS as for any solver."""
    found = {}
    if got.termination_condition not in case.termination:
        found['termination'] = Difference(got.termination_condition, f'the case allows {sorted(case.termination)}')
    if got.has_primal != case.has_primal:
        found['has_primal'] = Difference(got.has_primal, f'the case states {case.has_primal}')
    return found


def _record_differences(case: Case, got: Record, expected: Record) -> dict[str, Difference]:
    """Each record column that differs from HiGHS's, by name, leaving out what the case states."""
    found = {}
    for name in Record._fields:
        if name in PER_SOLVE or name in STATED:
            continue
        if name in LIMIT_DECIDES and 'terminated_by_limit' in case.termination:
            continue
        mine, theirs = getattr(got, name), getattr(expected, name)
        if (mine is None) != (theirs is None):
            found[name] = Difference(mine, f'HiGHS {theirs!r}')
        elif isinstance(mine, float):
            if case.determined and mine != pytest.approx(theirs, **TOLERANCE):
                found[name] = Difference(mine, f'HiGHS {theirs!r}')
        elif mine != theirs:
            found[name] = Difference(mine, f'HiGHS {theirs!r}')
    return found


def _table_difference(got: pl.DataFrame, expected: pl.DataFrame) -> Difference | None:
    """How *got* departs from *expected*: other coordinates, or values outside the tolerance."""
    if got.columns != expected.columns or not got.drop('value').equals(expected.drop('value')):
        return Difference(got.drop('value').rows(), f'HiGHS has coordinates {expected.drop("value").rows()}')
    if got['value'].to_list() != pytest.approx(expected['value'].to_list(), **TOLERANCE):
        return Difference(got['value'].to_list(), f'HiGHS {expected["value"].to_list()}')
    return None


def _value_differences(case: Case, got: sps.types.Result, expected: sps.types.Result) -> dict[str, Difference]:
    """Each table that differs, as ``kind:name``, over the kinds this case has unique values for."""
    kinds = []
    if case.determined and got.has_primal and expected.has_primal:
        kinds += [('primal', 'variables'), ('activity', 'constraints')]
    if case.unique_duals and got.has_primal and expected.has_primal:
        kinds += [('dual', 'constraints'), ('reduced_cost', 'variables')]
    found = {}
    for kind, entries in kinds:
        read = getattr(got, kind)
        for name in case.spec.get(entries, {}):
            if (why := _table_difference(read(name), getattr(expected, kind)(name))) is not None:
                found[f'{kind}:{name}'] = why
    return found


def _ray_difference(case: Case, got: sps.types.Result) -> Difference | None:
    """Why *got*'s ray is not a certificate of infeasibility, or ``None`` where it is one."""
    assert case.rhs is not None, 'a ray is checked only on a case that names its right-hand sides'
    try:
        weighted = sum(
            weight * rhs
            for name, sides in case.rhs.items()
            for weight, rhs in zip(got.dual_ray(name)['value'].to_list(), sides, strict=True)
        )
    except SpecsolveError as refused:
        return Difference(None, f'a ray, which is refused: {refused}')
    return None if weighted > 0 else Difference(weighted, 'Σ weight · rhs has to be positive')


def _differences_from_highs(case: Case, got: sps.types.Result, expected: sps.types.Result) -> dict[str, Difference]:
    """Every field of *got* the case does not state that departs from *expected*, HiGHS's answer to the same case."""
    found = _record_differences(case, got.record, expected.record)
    reasons, reference_reasons = _refused(got), _refused(expected)
    if reasons != reference_reasons:
        found['reasons'] = Difference(sorted(reasons), f'HiGHS {sorted(reference_reasons)}')
    found |= _value_differences(case, got, expected)
    return found


def _differences(case: Case, solver_name: str) -> dict[str, Difference]:
    """Every field of *solver_name*'s answer to *case* that is not what it has to be.

    HiGHS is held to what the case states and to the ray, and is not compared with itself.
    """
    with _solved(_spec_for(case, solver_name), case, solver_name) as got:
        found = _stated_differences(case, got)
        if case.rhs is not None and (why := _ray_difference(case, got)) is not None:
            found['dual_ray'] = why
        if solver_name != REFERENCE:
            with _solved(_spec_for(case, REFERENCE), case, REFERENCE) as expected:
                found |= _differences_from_highs(case, got, expected)
    return found


def _spec_for(case: Case, solver_name: str) -> Spec | Mapping[str, Any]:
    """The spec *solver_name* answers: ``case.reference`` for HiGHS where the case has one."""
    return case.reference if solver_name == REFERENCE and case.reference is not None else case.spec


def _refused(result: sps.types.Result) -> set[tuple[str, str]]:
    """Which kinds, and which names of them, the answer's reasons say are not there."""
    return {(kind, name) for kind, names in result._answer.reasons.items() for name in names}


def _taken_by(case: Case, solver_name: str) -> None:
    """Skip where *solver_name*'s capabilities refuse *case*, with the refusal as the reason."""
    with sps.build(_spec_for(case, solver_name), dict(case.sources)) as model:
        try:
            model.check_sink(solver_name)
        except SpecsolveError as refused:
            pytest.skip(str(refused))


def _unaccepted(found: Mapping[str, Difference], declared: Mapping[str, Divergence]) -> dict[str, str]:
    """Each difference in *found* that *declared* does not accept, with the answer it accepts where it names one."""
    unaccepted = {}
    for name, difference in found.items():
        if name not in declared:
            unaccepted[name] = str(difference)
        elif difference.got != declared[name].answer:
            unaccepted[name] = (
                f'{difference}; DIVERGENCES accepts only {declared[name].answer!r} (#{declared[name].issue})'
            )
    return unaccepted


@pytest.mark.parametrize('case', CATALOGUE, ids=str)
def test_every_solver_ends_as_the_case_states_and_answers_as_highs_does(case: Case, solver_name: str) -> None:
    _taken_by(case, solver_name)
    found = _differences(case, solver_name)

    declared = {key[2]: entry for key, entry in DIVERGENCES.items() if key[:2] == (solver_name, case.name)}
    unaccepted = _unaccepted(found, declared)
    assert not unaccepted, f'{solver_name} answers {case} wrongly, and DIVERGENCES does not accept it: {unaccepted}'
    agreed = sorted(set(declared) - set(found))
    assert not agreed, f'{solver_name} now answers {case} rightly on {agreed}: delete those DIVERGENCES entries'


def test_every_divergence_names_a_case_in_the_catalogue() -> None:
    names = {case.name for case in CATALOGUE}
    stray = sorted(key for key in DIVERGENCES if key[1] not in names)
    assert not stray, f'these DIVERGENCES entries name no case, so nothing checks them: {stray}'


def test_a_divergence_accepts_only_the_answer_it_names() -> None:
    declared = {'termination': Divergence('unknown', 2279, 'a bug')}
    named = _unaccepted({'termination': Difference('unknown', 'the case allows it')}, declared)
    assert not named, 'the answer an entry names is accepted'
    another = _unaccepted({'termination': Difference('other', 'the case allows it')}, declared)
    assert list(another) == ['termination'], 'a declared field that gives another wrong answer is not accepted'
    undeclared = _unaccepted({'has_primal': Difference(True, 'the case states False')}, declared)
    assert list(undeclared) == ['has_primal'], 'an entry accepts its own field and no other'
