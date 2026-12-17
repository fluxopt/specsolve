"""The column generation example must keep reaching the master over every pattern, or it is not evidence.

`examples/column_generation/run.py` grows a cutting-stock master a pattern at a
time; the oracle is the same spec over every pattern that fits on a roll, which
specsolve solves whole from the same sources. The checks are the five of
`docs/about/decomposition.md`, over seeded instances and on each solver that
serves both the LP and the knapsack. Regenerate the committed output with
``--update-golden``.
"""

from __future__ import annotations

import functools
import importlib.util
import subprocess
import sys
from typing import TYPE_CHECKING, Any

import polars as pl
import pytest

from tests.conftest import EXAMPLES_DIR, assert_golden, run_example

if TYPE_CHECKING:
    from types import ModuleType

EXAMPLE = EXAMPLES_DIR / 'column_generation' / 'run.py'
GOLDEN = EXAMPLE.with_name('run.out')
RELATIVE = 1e-6

SEEDS = [pytest.param(seed, id=f'seed-{seed}') for seed in range(20)]
SOLVER_NAMES = [pytest.param('highs', id='highs'), pytest.param('gurobi', id='gurobi')]


def _loaded() -> ModuleType:
    spec = importlib.util.spec_from_file_location('column_generation_oracle', EXAMPLE)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    try:
        spec.loader.exec_module(module)
    finally:
        del sys.modules[spec.name]
    return module


example = _loaded()


@functools.cache
def decomposed(seed: int, solver_name: str) -> tuple[Any, Any, float]:
    """The instance of *seed*, the loop's run over it and the full master's LP, each solved by *solver_name*."""
    case = example.instance(seed)
    with example.full_master(case, solver_name) as whole:
        return case, example.generate(case, solver_name), whole.objective


def oracle(seed: int, solver_name: str) -> tuple[Any, Any, float]:
    """``decomposed``, called from the test body so that a loop which raises fails the check rather than erroring."""
    if solver_name == 'gurobi':
        pytest.importorskip('gurobipy', reason='gurobi is not installed here')
    return decomposed(seed, solver_name)


@pytest.mark.parametrize('solver_name', SOLVER_NAMES)
@pytest.mark.parametrize('seed', SEEDS)
class TestTheWholeModelIsTheOracle:
    def test_the_objective_matches(self, seed: int, solver_name: str) -> None:
        _, run, truth = oracle(seed, solver_name)
        final = run.steps[-1].restricted
        assert abs(final - truth) <= RELATIVE * abs(truth), (
            f'the last restricted master ({final}) must reach the master over every pattern ({truth}) within 1e-6'
        )

    def test_the_bounds_bracket_it(self, seed: int, solver_name: str) -> None:
        """Every restricted master is a restriction of the full one, and Farley's bound sits below it."""
        _, run, truth = oracle(seed, solver_name)
        for step, (restricted, bound, *_) in enumerate(run.steps):
            assert restricted >= truth * (1 - RELATIVE), f'step {step}: a restricted master cannot beat the full one'
            assert bound <= truth * (1 + RELATIVE), f'step {step}: the lower bound must not pass the full master'

    def test_the_decision_is_optimal_in_it(self, seed: int, solver_name: str) -> None:
        """The rolls the loop chose, pinned in the master over every pattern, cost the optimum."""
        case, run, truth = oracle(seed, solver_name)
        with example.pinned(case, run.rolls, solver_name) as pinned:
            assert pinned.has_primal and abs(pinned.objective - truth) <= RELATIVE * abs(truth), (
                f'the rolls the loop chose must cost the optimum {truth} in the full master'
            )

    def test_every_column_is_valid(self, seed: int, solver_name: str) -> None:
        """A column's form of a valid cut: each pattern fits on a roll, and at the last duals none is left to price."""
        case, run, truth = oracle(seed, solver_name)
        every = example.every_pattern(case)
        assert all(pattern in every for pattern in run.patterns), 'the loop may only hold a pattern that fits on a roll'
        reduced = example.reduced_costs(case, run.duals)
        assert reduced.height == len(every), 'every pattern must be priced'
        assert reduced['value'].min() >= -RELATIVE, (
            'at the last duals no pattern of the full master may have a negative reduced cost'
        )
        demand = example.master_sources(case)['demand']
        priced = demand.join(run.duals, on='item', suffix='_dual').select(pl.col('value') * pl.col('value_dual')).sum()
        assert abs(priced.item() - truth) <= RELATIVE * abs(truth), (
            'the last duals must price the demand at the optimum'
        )

    def test_the_answer_meets_every_row(self, seed: int, solver_name: str) -> None:
        """The rolls the loop chose meet every row of the full master, and the pin that says so holds them exactly."""
        case, run, _ = oracle(seed, solver_name)
        with example.pinned(case, run.rolls, solver_name) as pinned:
            assert pinned.has_primal, 'the rolls the loop chose must cover every demand'
        with example.pinned(case, run.rolls.with_columns(pl.col('value') / 2), solver_name) as short:
            assert not short.has_primal, 'half the rolls the loop chose must leave some demand uncovered'


class TestTheColumnGenerationExample:
    def test_a_whole_model_too_large_to_build_is_counted_not_built(self) -> None:
        """Above the cap the ladder's whole-model row names its pattern count, and only the loop runs.

        The ladder runs in a process of its own, as a measurement does: HiGHS
        keeps the thread count of its first solve in a process, so a
        single-threaded solve after the suite's others ends ``unknown``.
        """
        ladder = 'import run; print(run.ladder((5,), 1, "highs", buildable=58))'
        table = subprocess.run(
            [sys.executable, '-c', ladder], cwd=EXAMPLE.parent, capture_output=True, text=True, check=True
        ).stdout
        rows = [line.split(' | ')[1:3] for line in table.splitlines() if line.startswith('| 5 |')]
        assert rows == [
            ['whole model', 'not built: 59 patterns'],
            ['column generation', f'5 {example.TIMES} 10'],
        ], 'above the cap the whole model is one row naming its 59 patterns, and the loop still runs'

    @pytest.mark.parametrize('seed', SEEDS)
    def test_the_patterns_are_counted_as_listed(self, seed: int) -> None:
        """The timing ladder counts the patterns to decide whether the whole model is built."""
        case = example.instance(seed, size=20)
        assert example.pattern_count(case) == len(example.every_pattern(case)), 'the count must match the enumeration'

    def test_the_example_matches_its_committed_output(self, pytestconfig: pytest.Config) -> None:
        output = run_example(EXAMPLE, 'column_generation_example')
        assert_golden(output, GOLDEN, pytestconfig, drifted='the example no longer prints what the docs show:')
