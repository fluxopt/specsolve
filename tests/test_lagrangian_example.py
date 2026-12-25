"""The Lagrangian example, checked against the whole model on every seeded instance and with every solver.

`examples/lagrangian/run.py` prices the shared gas row into each region's
integer program. specsolve solves the undecomposed integer model from the same
sources, and its optimum is the oracle each check below reads. The gap the loop
leaves is reported by the example, not asserted here. Regenerate the committed
output with ``--update-golden``.
"""

from __future__ import annotations

import importlib.util
import inspect
import itertools
import math
from typing import TYPE_CHECKING, Any, NamedTuple

import polars as pl
import pytest

import specsolve as sps
from tests.helpers import EXAMPLES_DIR, assert_golden, run_example

if TYPE_CHECKING:
    from types import ModuleType

EXAMPLE = EXAMPLES_DIR / 'lagrangian' / 'run.py'
GOLDEN = EXAMPLE.with_name('run.out')
TOLERANCE = 1e-7
CASES = [pytest.param(('highs', seed), id=f'highs-seed-{seed}') for seed in range(2)] + [
    pytest.param(('gurobi', 0), id='gurobi-seed-0')
]


class Outcome(NamedTuple):
    solver_name: str
    sources: dict[str, pl.DataFrame]
    truth: float
    run: Any


@pytest.fixture(scope='module')
def example() -> ModuleType:
    spec = importlib.util.spec_from_file_location('lagrangian_example', EXAMPLE)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope='module', params=CASES)
def outcome(request: pytest.FixtureRequest, example: ModuleType) -> Outcome:
    """One seeded instance, solved whole and decomposed by one solver."""
    solver_name, seed = request.param
    if solver_name == 'gurobi':
        pytest.importorskip('gurobipy', reason='the gurobi sink needs the [gurobi] extra')
    sources = example.instance(seed)
    truth = example.solve_whole(sources, solver_name)
    return Outcome(solver_name, sources, truth, example.decompose(sources, solver_name))


class TestContract:
    class TestTheLagrangianExample:
        def test_the_linking_rows_are_the_row_the_regions_price(self, example: ModuleType) -> None:
            linking = sps.check(example.MONOLITH).separability['region'].linking_rows
            assert linking == (example.RELAXED,), (
                'separability must name exactly the row each region prices, and no other'
            )

        def test_the_loop_solves_the_lagrangian_dual(self, example: ModuleType, outcome: Outcome) -> None:
            last = outcome.run.steps[-1]
            limit = inspect.signature(example.decompose).parameters['steps'].default
            assert len(outcome.run.steps) < limit, (
                'the loop stops when no price can raise its bound, not at its step limit'
            )
            assert last.lower == pytest.approx(last.ceiling, rel=1e-6), (
                'the best bound reaches the highest the cuts allow'
            )
            assert math.isfinite(last.upper), 'some pricing commits a plan the whole model can dispatch'

        def test_the_bounds_bracket_the_monolith_at_every_step(self, example: ModuleType, outcome: Outcome) -> None:
            assert len(outcome.run.steps) > 1, 'a loop that stops at its first step has nothing to bracket'
            assert example.crossing(outcome.run, outcome.truth) <= TOLERANCE * outcome.truth, (
                'a Lagrangian bound rose above the integer optimum, or a recovered plan cost less than it'
            )

        def test_each_bound_is_the_best_so_far(self, outcome: Outcome) -> None:
            steps = outcome.run.steps
            assert all(after.lower >= before.lower for before, after in itertools.pairwise(steps)), (
                'a lower bound fell below one the loop had already reached'
            )
            assert all(after.upper <= before.upper for before, after in itertools.pairwise(steps)), (
                'an upper bound rose above a plan the loop had already recovered'
            )

        def test_every_cut_holds_above_the_bound_at_a_fresh_price(self, example: ModuleType, outcome: Outcome) -> None:
            """Regions built afresh and priced at the last price bound the optimum; every cut lies at or above that bound."""
            price = outcome.run.steps[-1].price
            bound = example.bound_at(outcome.sources, price, outcome.solver_name)
            assert bound <= outcome.truth * (1 + TOLERANCE), 'the fresh bound rose above the integer optimum'
            assert example.worst_cut(outcome.run, bound, price) <= TOLERANCE * outcome.truth, (
                'a cut fell below the Lagrangian bound at the last price, beyond solver tolerance'
            )

        def test_the_recovered_commitment_costs_the_reported_upper_bound(
            self, example: ModuleType, outcome: Outcome
        ) -> None:
            """The commitment the loop kept, fixed in the whole model with the dispatch free, costs what the loop reports."""
            cost = example.fixed(outcome.sources, {'on': outcome.run.plan['on']}, outcome.solver_name)
            assert cost == pytest.approx(outcome.run.steps[-1].upper, rel=TOLERANCE), (
                'the loop reports an upper bound its commitment does not reach'
            )

        def test_a_fixed_commitment_binds_the_whole_model(self, example: ModuleType, outcome: Outcome) -> None:
            """Every plant fixed off leaves no output to meet any load, so the whole model has no plan."""
            grid = outcome.sources['cap'].join(outcome.sources['snapshot'], how='cross')
            off = grid.select('region', 'tech', 'snapshot', value=pl.lit(0.0))
            assert example.fixed(outcome.sources, {'on': off}, outcome.solver_name) is None, (
                'a commitment fixed in the whole model is ignored, so the recovery dispatches the whole integer model'
            )

        def test_the_recovered_plan_is_feasible_in_the_monolith(self, example: ModuleType, outcome: Outcome) -> None:
            cost = example.fixed(outcome.sources, outcome.run.plan, outcome.solver_name)
            assert cost is not None, (
                'the recovered commitment and dispatch, fixed together, break a row of the whole model'
            )
            assert cost == pytest.approx(outcome.run.steps[-1].upper, rel=TOLERANCE), (
                'the recovered plan costs what the loop reports'
            )

        def test_the_example_matches_its_committed_output(self, pytestconfig: pytest.Config) -> None:
            output = run_example(EXAMPLE, 'lagrangian_example_output')
            assert_golden(output, GOLDEN, pytestconfig, drifted='the example no longer prints what its page shows:')
