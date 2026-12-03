"""Every installed solver answers a shared catalogue of models as HiGHS does.

HiGHS is the reference because it always ships. Each case runs on every
installed solver, and every field of the answer is compared with HiGHS's:

- exactly, how the solve terminated, whether it left values, which record
  columns are null, and which kinds the reasons refuse;
- within a tolerance, the record's numbers, the primal values and the
  activity, where the case has one optimum;
- duals and reduced costs only where the case has unique ones;
- a dual ray by the certificate it has to be, since rays are not unique.

A difference fails unless ``DIVERGENCES`` names it, and an entry there that no
longer differs fails too, so the table only shrinks as the solvers agree.
What only one solver does, its licence, its wording and its options, stays in
that solver's own file.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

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
    from collections.abc import Mapping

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

TOLERANCE = {'rel': 1e-6, 'abs': 1e-6}


@dataclass(frozen=True)
class Case:
    """One model every solver answers, and which parts of its answer are unique.

    Attributes:
        name: The test id.
        spec: The model each solver under test is handed.
        sources: Its data.
        options: Solver options by solver name, where a limit or a ray needs them.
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
    Case('no_rows', NO_ROWS, {'t': [0, 1]}, unique_duals=True),
    Case('integer_no_rows', INTEGER_NO_ROWS, {'t': [0, 1]}),
    Case('quadratic_objective', *CASES['QP'], unique_duals=True),
    Case('infeasible_lp', SHORT, SOURCES, options=ASKED, rhs={'demand': NEED, 'limit': CAP}),
    Case('infeasible_mip', _infeasible_mip(), CASES['MIP'][1]),
    Case('unbounded', UNBOUNDED, {'t': [0], 'load': pl.DataFrame({'t': [0], 'value': [1.0]})}),
    Case('limit_after_a_solution', KNAPSACK, HARD_KNAPSACK, options=FIRST_INCUMBENT, determined=False),
    Case('limit_before_a_solution', KNAPSACK, HARD_KNAPSACK, options=ROOT_ONLY, determined=False),
]

#: Every difference from HiGHS the suite accepts, by ``(solver, case, field)``.
DIVERGENCES: Mapping[tuple[str, str, str], str] = {
    ('gurobi', 'integer_no_rows', 'reasons'): (
        'a bug: Gurobi hands back an empty dual vector for a mixed-integer model with no rows, '
        'and the result reads it as prices'
    ),
    ('gurobi', 'unbounded', 'termination'): (
        "Gurobi's presolve stops at INF_OR_UNBD without telling the two apart; DualReductions=0 would"
    ),
    ('gurobi', 'limit_after_a_solution', 'dual_bound'): (
        "Gurobi stops at a heuristic's incumbent before it solves the root relaxation, so it has proved no bound"
    ),
    ('gurobi', 'limit_after_a_solution', 'optimality_gap'): 'no bound, so no gap',
    ('gurobi', 'limit_before_a_solution', 'dual_bound'): (
        'Gurobi solves the root relaxation before it counts a node, and HiGHS stops before it has'
    ),
    ('xpress', 'limit_after_a_solution', 'optimality_gap'): (
        "Xpress's first incumbent is the empty knapsack, and a relative gap to an objective of zero is undefined"
    ),
    ('xpress', 'limit_before_a_solution', 'termination'): (
        'Xpress reports a limit stop with no solution as NOTFOUND, which linopy maps to unknown'
    ),
}

OUTPUTS = ('activity', 'reduced_cost')


def _solved(spec: Spec | Mapping[str, Any], case: Case, solver_name: str) -> sps.types.Result:
    options = case.options.get(solver_name)
    return sps.solve(spec, dict(case.sources), solver_name, solver_options=options, outputs=OUTPUTS)


def _record_differences(case: Case, got: Record, expected: Record) -> dict[str, str]:
    """Each record column that differs, by name; ``termination`` covers both status columns."""
    found = {}
    if (got.status, got.termination_condition) != (expected.status, expected.termination_condition):
        found['termination'] = (
            f'{got.status}/{got.termination_condition}, HiGHS {expected.status}/{expected.termination_condition}'
        )
    for name in Record._fields:
        if name in PER_SOLVE or name in {'status', 'termination_condition'}:
            continue
        mine, theirs = getattr(got, name), getattr(expected, name)
        if (mine is None) != (theirs is None):
            found[name] = f'{mine!r}, HiGHS {theirs!r}'
        elif isinstance(mine, float):
            if case.determined and mine != pytest.approx(theirs, **TOLERANCE):
                found[name] = f'{mine!r}, HiGHS {theirs!r}'
        elif mine != theirs:
            found[name] = f'{mine!r}, HiGHS {theirs!r}'
    return found


def _table_difference(got: pl.DataFrame, expected: pl.DataFrame) -> str | None:
    """How *got* departs from *expected*: other coordinates, or values outside the tolerance."""
    if got.columns != expected.columns or not got.drop('value').equals(expected.drop('value')):
        return f'coordinates {got.drop("value").rows()}, HiGHS {expected.drop("value").rows()}'
    if got['value'].to_list() != pytest.approx(expected['value'].to_list(), **TOLERANCE):
        return f'{got["value"].to_list()}, HiGHS {expected["value"].to_list()}'
    return None


def _value_differences(case: Case, got: sps.types.Result, expected: sps.types.Result) -> dict[str, str]:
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


def _ray_difference(case: Case, got: sps.types.Result) -> str | None:
    """Why *got*'s ray is not a certificate of infeasibility, or ``None`` where it is one."""
    assert case.rhs is not None, 'a ray is checked only on a case that names its right-hand sides'
    try:
        weighted = sum(
            weight * rhs
            for name, sides in case.rhs.items()
            for weight, rhs in zip(got.dual_ray(name)['value'].to_list(), sides, strict=True)
        )
    except SpecsolveError as refused:
        return f'no ray: {refused}'
    return None if weighted > 0 else f'Σ weight · rhs = {weighted}, not positive'


def _differences(case: Case, got: sps.types.Result, expected: sps.types.Result) -> dict[str, str]:
    """Every field of *got* that departs from *expected*, HiGHS's answer to the same case."""
    found = _record_differences(case, got.record, expected.record)
    reasons, reference_reasons = _refused(got), _refused(expected)
    if reasons != reference_reasons:
        found['reasons'] = f'{sorted(reasons)}, HiGHS {sorted(reference_reasons)}'
    found |= _value_differences(case, got, expected)
    if case.rhs is not None and (why := _ray_difference(case, got)) is not None:
        found['dual_ray'] = why
    return found


def _refused(result: sps.types.Result) -> set[tuple[str, str]]:
    """Which kinds, and which names of them, the answer's reasons say are not there."""
    return {(kind, name) for kind, names in result._answer.reasons.items() for name in names}


def _taken_by(case: Case, solver_name: str) -> None:
    """Skip where *solver_name*'s capabilities refuse *case*, with the refusal as the reason."""
    with sps.build(case.spec, dict(case.sources)) as model:
        try:
            model.check_sink(solver_name)
        except SpecsolveError as refused:
            pytest.skip(str(refused))


@pytest.mark.parametrize('case', CATALOGUE, ids=str)
def test_every_solver_answers_as_highs_does(case: Case, solver_name: str) -> None:
    _taken_by(case, solver_name)
    with (
        _solved(case.reference or case.spec, case, REFERENCE) as expected,
        _solved(case.spec, case, solver_name) as got,
    ):
        found = _differences(case, got, expected)

    declared = {key[2]: why for key, why in DIVERGENCES.items() if key[:2] == (solver_name, case.name)}
    undeclared = {name: why for name, why in found.items() if name not in declared}
    assert not undeclared, f'{solver_name} answers {case} unlike HiGHS, and DIVERGENCES does not say so: {undeclared}'
    agreed = sorted(set(declared) - set(found))
    assert not agreed, f'{solver_name} now answers {case} as HiGHS does on {agreed}: delete those DIVERGENCES entries'


def test_every_divergence_names_a_case_in_the_catalogue() -> None:
    names = {case.name for case in CATALOGUE}
    stray = sorted(key for key in DIVERGENCES if key[1] not in names)
    assert not stray, f'these DIVERGENCES entries name no case, so nothing checks them: {stray}'
