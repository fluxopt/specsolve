"""The Lagrangian example, checked against the whole model on every seeded instance and with every solver.

`examples/lagrangian/run.py` prices the shared gas row into each region's
objective. specsolve solves the undecomposed model from the same sources, and
that answer is the oracle each check below reads. Regenerate the committed
output with ``--update-golden``.
"""

from __future__ import annotations

import importlib.util
import inspect
from typing import TYPE_CHECKING, Any, NamedTuple

import pytest

import specsolve as sps
from tests.conftest import EXAMPLES_DIR, assert_golden, run_example

if TYPE_CHECKING:
    from types import ModuleType

    import polars as pl

EXAMPLE = EXAMPLES_DIR / 'lagrangian' / 'run.py'
GOLDEN = EXAMPLE.with_name('run.out')
TOLERANCE = 1e-7
CASES = [pytest.param(('highs', seed), id=f'highs-seed-{seed}') for seed in range(5)] + [
    pytest.param(('gurobi', seed), id=f'gurobi-seed-{seed}') for seed in range(2)
]


class Outcome(NamedTuple):
    solver_name: str
    sources: dict[str, pl.DataFrame]
    truth: float
    shadow: pl.DataFrame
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
    truth, shadow = example.solve_whole(sources, solver_name)
    return Outcome(solver_name, sources, truth, shadow, example.decompose(sources, solver_name))


class TestTheLagrangianExample:
    def test_the_linking_rows_are_the_row_the_regions_price(self, example: ModuleType) -> None:
        linking = sps.check(example.MONOLITH).separability['region'].linking_rows
        assert linking == (example.RELAXED,), 'separability must name exactly the row each region prices, and no other'

    def test_the_decomposition_reaches_the_monolith(self, example: ModuleType, outcome: Outcome) -> None:
        last = outcome.run.steps[-1]
        limit = inspect.signature(example.decompose).parameters['steps'].default
        assert len(outcome.run.steps) < limit, 'the loop stops when its bounds meet, not at its step limit'
        assert last.lower == pytest.approx(outcome.truth, rel=TOLERANCE), (
            'the Lagrangian bound of an LP closes on its optimum'
        )
        assert last.upper == pytest.approx(outcome.truth, rel=TOLERANCE), 'the cuts close on the optimum from above'

    def test_the_bounds_bracket_the_monolith_at_every_step(self, example: ModuleType, outcome: Outcome) -> None:
        assert len(outcome.run.steps) > 1, 'a loop that stops at its first step has nothing to bracket'
        assert example.crossing(outcome.run, outcome.truth) <= TOLERANCE * outcome.truth, (
            'a bound crossed the optimum at some step, beyond solver tolerance'
        )

    def test_the_monolith_price_closes_the_bound(self, example: ModuleType, outcome: Outcome) -> None:
        bound = example.bound_at(outcome.sources, outcome.shadow, outcome.solver_name)
        assert bound == pytest.approx(outcome.truth, rel=TOLERANCE), (
            'at the whole model shadow price the regions bound the optimum exactly'
        )

    def test_every_cut_holds_at_the_monolith_optimum(self, example: ModuleType, outcome: Outcome) -> None:
        """At the whole model's shadow price the bound is the optimum, so no cut may fall below it there."""
        assert example.worst_cut(outcome.run, outcome.truth, outcome.shadow) <= TOLERANCE * outcome.truth, (
            'a cut cuts off the optimal price, beyond solver tolerance'
        )

    def test_the_decision_is_optimal_in_the_monolith(self, example: ModuleType, outcome: Outcome) -> None:
        """The gas each region burns, fixed in the whole model with the rest free, costs the optimum."""
        cost = example.fixed(outcome.sources, outcome.run.plan, ['gas'], outcome.solver_name)
        assert cost == pytest.approx(outcome.truth, rel=TOLERANCE), (
            'the gas the weighted plan burns is an optimal split'
        )

    def test_the_assembled_answer_is_feasible_in_the_monolith(self, example: ModuleType, outcome: Outcome) -> None:
        cost = example.fixed(outcome.sources, outcome.run.plan, example.TECHS, outcome.solver_name)
        assert cost is not None, "the regions' weighted plans, fixed together, break a row of the whole model"
        assert cost == pytest.approx(outcome.truth, rel=TOLERANCE), 'the weighted plan costs the optimum'

    def test_the_example_matches_its_committed_output(self, pytestconfig: pytest.Config) -> None:
        output = run_example(EXAMPLE, 'lagrangian_example_output')
        assert_golden(output, GOLDEN, pytestconfig, drifted='the example no longer prints what its page shows:')
