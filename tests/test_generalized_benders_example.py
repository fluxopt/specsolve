"""The generalized Benders example, checked against the whole model built from the same sources, over seeded instances.

`examples/generalized_benders/run.py` decomposes a model with a convex quadratic
constraint. The whole model checks every bound the loop reported, the capacity
it settled on and every cut it added, as `docs/about/decomposition.md` lists.
Regenerate the committed output with ``--update-golden``.
"""

from __future__ import annotations

import importlib.util
import sys
from typing import TYPE_CHECKING, Any

import pytest

from tests.helpers import EXAMPLES_DIR, assert_golden, run_example

if TYPE_CHECKING:
    from types import ModuleType

pytest.importorskip('gurobipy', reason='the subproblem has a quadratic constraint, which only the gurobi sink takes')

EXAMPLE = EXAMPLES_DIR / 'generalized_benders' / 'run.py'
GOLDEN = EXAMPLE.with_name('run.out')
RTOL = 1e-6
CASES = [(seed, 'highs') for seed in range(5)] + [(seed, 'gurobi') for seed in range(2)]


def _loaded() -> ModuleType:
    spec = importlib.util.spec_from_file_location('generalized_benders_oracle', EXAMPLE)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    try:
        spec.loader.exec_module(module)
    finally:
        del sys.modules[spec.name]
    return module


EXAMPLE_MODULE = _loaded()


@pytest.fixture(scope='module', params=CASES, ids=lambda case: f'seed-{case[0]}-{case[1]}')
def case(request: pytest.FixtureRequest) -> dict[str, Any]:
    """One seeded instance, its whole model's optimum, and its decomposition with the master on one solver."""
    seed, master_solver = request.param
    sources = EXAMPLE_MODULE.instance(seed)
    truth, built = EXAMPLE_MODULE.whole(sources)
    return {
        'sources': sources,
        'truth': truth,
        'built': built,
        'run': EXAMPLE_MODULE.decompose(sources, master_solver),
    }


class TestContract:
    class TestTheWholeModelIsTheOracle:
        def test_final_objective(self, case: dict[str, Any]) -> None:
            assert case['run'].steps[-1].upper == pytest.approx(case['truth'], rel=RTOL), (
                'the decomposed optimum is the whole model optimum, to the relative tolerance every solve closes to'
            )

        def test_bounds_bracket_the_oracle(self, case: dict[str, Any]) -> None:
            truth, steps = case['truth'], case['run'].steps
            slack = RTOL * abs(truth)
            outside = [
                (number, step.lower, step.upper)
                for number, step in enumerate(steps)
                if not step.lower - slack <= truth <= step.upper + slack
            ]
            assert len(steps) > 1, 'the instance is drawn so that the first cut does not already close the gap'
            assert not outside, (
                f'every lower bound is at most the whole model optimum and every upper bound at least it: {outside}'
            )

        def test_the_loop_stops_where_the_bounds_meet(self, case: dict[str, Any]) -> None:
            steps = case['run'].steps
            open_gaps = [step.upper - step.lower > 1e-6 * abs(step.upper) for step in steps]
            assert open_gaps == [True] * (len(steps) - 1) + [False], (
                'the gap stays open at every step but the last, and the loop stops at the first step that closes it'
            )

        def test_the_decision_not_just_the_number(self, case: dict[str, Any]) -> None:
            """The whole model with its capacity fixed at the decomposed one reaches the optimum, even where the optimum is not unique."""
            at_decision = EXAMPLE_MODULE.pinned(case['sources'], case['run'].capacity)
            assert at_decision == pytest.approx(case['truth'], rel=RTOL), (
                'the whole model at the decomposed capacity costs what it costs at its own optimum'
            )

        def test_cut_validity(self, case: dict[str, Any]) -> None:
            """No cut lies above the operating cost, at the whole model's capacity and at every capacity the loop tried."""
            run, sources, built = case['run'], case['sources'], case['built']
            points = [('the whole model capacity', built, EXAMPLE_MODULE.operating_cost(sources, built))]
            points += [(f'step {n}', step.capacity, step.operating) for n, step in enumerate(run.steps)]
            above = [
                (where, EXAMPLE_MODULE.highest_cut(run, capacity), operating)
                for where, capacity, operating in points
                if EXAMPLE_MODULE.highest_cut(run, capacity) > operating + RTOL * abs(operating)
            ]
            assert not above, f'no cut lies above the true operating cost where it is evaluated: {above}'

    class TestTheExampleOutput:
        def test_the_example_matches_its_committed_output(self, pytestconfig: pytest.Config) -> None:
            output = run_example(EXAMPLE, 'generalized_benders_example')
            assert_golden(output, GOLDEN, pytestconfig, drifted='the example no longer prints what the how-to shows:')
