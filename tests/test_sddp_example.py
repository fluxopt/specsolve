"""The SDDP example must keep reaching the extensive form, or it is not evidence.

`examples/sddp/run.py` expresses SDDP with each stage's cuts as data. specsolve
builds the undecomposed problem from the same sources, so the extensive form
on `tree.yaml` is the oracle for the bounds, the first-stage decision, every
cut and the policy's whole schedule
(docs/about/decomposition.md#the-whole-model-is-the-oracle). Seed 0 is the
four-stage instance the page and ``run.out`` show; the other seeds are three
stages, which keeps the file near ten seconds. Regenerate the committed output
with ``--update-golden``.
"""

from __future__ import annotations

import contextlib
import functools
import importlib.util
import io
import sys
from typing import TYPE_CHECKING, Any

import polars as pl
import pytest

import specsolve as sps
from tests.conftest import EXAMPLES_DIR, assert_golden

if TYPE_CHECKING:
    from collections.abc import Callable
    from types import ModuleType

EXAMPLE = EXAMPLES_DIR / 'sddp' / 'run.py'
GOLDEN = EXAMPLE.with_name('run.out')
TOLERANCE = 1e-6
SEEDS = [pytest.param(seed, id=f'seed-{seed}') for seed in range(6)]
SOLVERS = [
    pytest.param('highs', id='highs'),
    pytest.param(
        'gurobi',
        id='gurobi',
        marks=pytest.mark.skipif(
            importlib.util.find_spec('gurobipy') is None, reason='the gurobi sink needs the [gurobi] extra'
        ),
    ),
]


@pytest.fixture(scope='module')
def example() -> ModuleType:
    spec = importlib.util.spec_from_file_location('sddp_example', EXAMPLE)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules['sddp_example'] = module
    try:
        spec.loader.exec_module(module)
    finally:
        del sys.modules['sddp_example']
    return module


@pytest.fixture(scope='module')
def solved(example: ModuleType) -> Callable[[int, str], tuple[Any, Any, float, pl.DataFrame, str]]:
    """The instance, the run, the extensive form's optimum and levels, and what the run printed, per seed and solver."""

    @functools.cache
    def run(seed: int, solver_name: str) -> tuple[Any, Any, float, pl.DataFrame, str]:
        case = example.instance(seed, stages=4 if seed == 0 else 3)
        printed = io.StringIO()
        with contextlib.redirect_stdout(printed):
            decomposed = example.sddp(case, solver_name)
            example.report(case, decomposed)
        with sps.solve(example.TREE, example.tree(case, 0, case.level_initial), solver_name=solver_name) as whole:
            return case, decomposed, whole.objective, whole.primal('level_end'), printed.getvalue()

    return run


def close(a: float, b: float) -> bool:
    return abs(a - b) <= TOLERANCE * max(1.0, abs(b))


@pytest.mark.parametrize('solver_name', SOLVERS)
@pytest.mark.parametrize('seed', SEEDS)
class TestTheSddpExample:
    def test_the_bounds_meet_the_extensive_form(self, solved, seed: int, solver_name: str) -> None:
        """The final objective: both bounds meet the oracle, and the loop stops at the first step they do."""
        _, run, truth, _, _ = solved(seed, solver_name)
        lower, upper = run.bounds[-1]
        assert close(lower, truth), f'the lower bound {lower} does not meet the extensive form {truth}'
        assert close(upper, truth), f'the policy costs {upper}, not the extensive form {truth}'
        assert len(run.bounds) > 1, 'one step would leave the cuts nothing to do'
        assert all(not close(low, up) for low, up in run.bounds[:-1]), 'the loop ran past the step its bounds met'

    def test_the_bounds_bracket_the_oracle_at_every_step(self, solved, seed: int, solver_name: str) -> None:
        """A lower bound above the oracle, or an upper bound below it, at any step, is a wrong cut or a wrong price."""
        _, run, truth, _, _ = solved(seed, solver_name)
        for step, (lower, upper) in enumerate(run.bounds):
            assert lower <= truth + TOLERANCE * truth, f'step {step}: lower bound {lower} above the optimum {truth}'
            assert upper >= truth - TOLERANCE * truth, f'step {step}: upper bound {upper} below the optimum {truth}'

    def test_the_first_stage_decision_is_optimal(
        self, example: ModuleType, solved, seed: int, solver_name: str
    ) -> None:
        """The first stage's level, handed to the extensive form of the stages after it, reaches the optimum.

        The first stage reaches the rest only through the level it leaves, so
        this holds where the optimal dispatch is not unique.
        """
        case, run, truth, _, _ = solved(seed, solver_name)
        first = (example.FIRST,)
        level, spent = run.policy.levels[first], run.policy.spent[first]
        reached = spent + example.true_cost(case, 0, [level], solver_name)[0]
        assert close(reached, truth), f'leaving the first stage at {level} costs {reached}, not the optimum {truth}'

    def test_every_cut_is_below_the_true_cost_to_go(
        self, example: ModuleType, solved, seed: int, solver_name: str
    ) -> None:
        """Each cut, at the oracle's own levels and at every level a cut was taken, under-estimates the stages after it.

        The true cost of the stages after stage ``t`` from a level is the
        extensive form of those stages, started there.
        """
        case, run, truth, optimal, _ = solved(seed, solver_name)
        for stage, cuts in enumerate(run.cuts[:-1]):
            at_stage = pl.col('node').str.count_matches('/') == stage
            levels = sorted({*optimal.filter(at_stage)['value'].to_list(), *cuts['level'].to_list()})
            for level, true in zip(levels, example.true_cost(case, stage, levels, solver_name), strict=True):
                estimate = cuts.select((pl.col('const') + pl.col('slope') * level).max()).item()
                assert estimate <= true + TOLERANCE * truth, (
                    f'a cut on stage {stage} says {estimate} at level {level}, above the true {true}'
                )

    def test_the_assembled_schedule_meets_every_row_of_the_extensive_form(
        self, example: ModuleType, solved, seed: int, solver_name: str
    ) -> None:
        """Every node's dispatch under the policy, pinned in the extensive form, is feasible and costs the upper bound."""
        case, run, _, _, _ = solved(seed, solver_name)
        with example.pinned(case, run.policy, solver_name) as fixed:
            assert fixed.has_primal, 'the schedule the policy assembled breaks a row of the extensive form'
            assert close(fixed.objective, run.policy.upper), (
                f'the pinned schedule costs {fixed.objective}, not the upper bound {run.policy.upper}'
            )


class TestTheCommittedOutput:
    def test_the_example_matches_its_committed_output(self, solved, pytestconfig: pytest.Config) -> None:
        *_, printed = solved(0, 'highs')
        assert_golden(printed, GOLDEN, pytestconfig, drifted='the example no longer prints what the docs show:')
