"""The column generation example must keep reaching the master over every pattern, or it is not evidence.

`examples/column_generation/run.py` grows a cutting-stock master a pattern at a
time; the oracle is the same spec over every pattern that fits on a roll, which
specsolve solves whole from the same sources. Regenerate the committed output
with ``--update-golden``.
"""

from __future__ import annotations

import importlib.util
import sys
from typing import TYPE_CHECKING

import polars as pl
import pytest

from tests.conftest import EXAMPLES_DIR, assert_golden, run_example

if TYPE_CHECKING:
    from types import ModuleType

EXAMPLE = EXAMPLES_DIR / 'column_generation' / 'run.py'
GOLDEN = EXAMPLE.with_name('run.out')
RELATIVE = 1e-6


@pytest.fixture(scope='module')
def example() -> ModuleType:
    spec = importlib.util.spec_from_file_location('column_generation_oracle', EXAMPLE)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    try:
        spec.loader.exec_module(module)
    finally:
        del sys.modules[spec.name]
    return module


@pytest.fixture(scope='module')
def run(example: ModuleType):
    return example.generate()


@pytest.fixture(scope='module')
def truth(example: ModuleType) -> float:
    return example.full_master()


@pytest.fixture(scope='module')
def output() -> str:
    return run_example(EXAMPLE, 'column_generation_example')


class TestTheUndecomposedMasterIsTheOracle:
    def test_the_final_objective(self, run, truth: float) -> None:
        final = run.steps[-1].restricted
        assert abs(final - truth) <= RELATIVE * abs(truth), (
            f'the last restricted master ({final}) must reach the master over every pattern ({truth}) within 1e-6'
        )

    def test_the_bounds_bracket_it_at_every_step(self, run, truth: float) -> None:
        """Every restricted master is a restriction of the full one, and Farley's bound sits below it."""
        assert len(run.steps) > 1, 'the instance must make the loop add at least one pattern'
        for step, (restricted, bound, *_) in enumerate(run.steps):
            assert restricted >= truth * (1 - RELATIVE), f'step {step}: a restricted master cannot beat the full one'
            assert bound <= truth * (1 + RELATIVE), f'step {step}: the lower bound must not pass the full master'

    def test_the_decision_is_optimal_and_feasible_in_it(self, example: ModuleType, run, truth: float) -> None:
        """The rolls the loop chose, pinned in the master over every pattern, cover the demand at the optimum."""
        with example.pinned(run.rolls) as pinned:
            assert pinned.has_primal, 'the rolls the loop chose must cover every demand'
            assert abs(pinned.objective - truth) <= RELATIVE * abs(truth), (
                f'the rolls the loop chose cost {pinned.objective}, not the optimum {truth}'
            )
        with example.pinned(run.rolls.with_columns(pl.col('value') / 2)) as short:
            assert not short.has_primal, (
                'a pin must hold the rolls exactly, so half of them must leave demand uncovered'
            )

    def test_every_column_is_a_pattern_and_none_is_left_to_price(self, example: ModuleType, run, truth: float) -> None:
        """The column analogue of a valid cut: what pricing adds fits on a roll, and the last duals price every pattern."""
        every = example.every_pattern()
        added = run.patterns[len(example.starting_patterns()) :]
        assert all(pattern in every for pattern in added), 'pricing may only add a pattern that fits on a roll'

        reduced = (
            example.columns(every)['count']
            .join(run.duals, on='item', suffix='_dual')
            .group_by('pattern')
            .agg((1 - (pl.col('value') * pl.col('value_dual')).sum()).alias('reduced_cost'))
        )
        assert reduced.height == len(every), 'every pattern must be priced'
        assert reduced['reduced_cost'].min() >= -RELATIVE, (
            'at the last duals no pattern of the full master may have a negative reduced cost'
        )
        demand = pl.DataFrame({'item': list(example.DEMAND), 'value': [float(v) for v in example.DEMAND.values()]})
        priced = demand.join(run.duals, on='item', suffix='_dual').select(pl.col('value') * pl.col('value_dual')).sum()
        assert abs(priced.item() - truth) <= RELATIVE * abs(truth), (
            'the last duals must price the demand at the optimum'
        )


class TestTheColumnGenerationExample:
    def test_the_example_matches_its_committed_output(self, output: str, pytestconfig: pytest.Config) -> None:
        assert_golden(output, GOLDEN, pytestconfig, drifted='the example no longer prints what the README shows:')
