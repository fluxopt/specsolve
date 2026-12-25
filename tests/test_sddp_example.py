"""The SDDP example must keep reaching the extensive form, or it is not evidence.

`examples/sddp/run.py` expresses SDDP with each stage's cuts as data. specsolve
builds the undecomposed problem from the same sources, so the extensive form
on `tree.yaml` is the oracle for the bounds, the first-stage decision, every
cut and the policy's whole schedule, priced over every path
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
import itertools
import sys
from typing import TYPE_CHECKING, Any, NamedTuple

import polars as pl
import pytest

import specsolve as sps
from tests.helpers import EXAMPLES_DIR, assert_golden

if TYPE_CHECKING:
    from collections.abc import Callable
    from types import ModuleType

EXAMPLE = EXAMPLES_DIR / 'sddp' / 'run.py'
GOLDEN = EXAMPLE.with_name('run.out')
TOLERANCE = 1e-6
SEEDS = [pytest.param(seed, id=f'seed-{seed}') for seed in range(4)]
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


class Solved(NamedTuple):
    """One seed and solver: the instance, the run, the whole model's optimum and levels, the policy over every path."""

    case: Any
    run: Any
    truth: float
    optimal: pl.DataFrame
    walked: Any
    upper: float
    printed: str


@pytest.fixture(scope='module')
def solved(example: ModuleType) -> Callable[[int, str], Solved]:
    @functools.cache
    def run(seed: int, solver_name: str) -> Solved:
        case = example.instance(seed, stages=4 if seed == 0 else 3)
        printed = io.StringIO()
        with contextlib.redirect_stdout(io.StringIO()):
            decomposed = example.sddp(case, solver_name)
        with contextlib.redirect_stdout(printed):
            example.report(case, decomposed)
        walked, upper = example.priced(case, decomposed, solver_name)
        with sps.solve(example.TREE, example.tree(case, 0, case.level_initial), solver_name=solver_name) as whole:
            optimal = whole.primal('level_end')
            return Solved(case, decomposed, whole.objective, optimal, walked, upper, printed.getvalue())

    return run


def close(a: float, b: float) -> bool:
    return abs(a - b) <= TOLERANCE * max(1.0, abs(b))


class TestContract:
    @pytest.mark.parametrize('solver_name', SOLVERS)
    @pytest.mark.parametrize('seed', SEEDS)
    class TestTheSddpExample:
        def test_the_lower_bound_meets_the_extensive_form(self, solved, seed: int, solver_name: str) -> None:
            """The final objective: the lower bound reaches the oracle, and the stall rule ends the loop."""
            got = solved(seed, solver_name)
            assert close(got.run.lower[-1], got.truth), (
                f'the lower bound {got.run.lower[-1]} does not meet the extensive form {got.truth}'
            )
            assert len(got.run.lower) < 200, 'the loop ran to its step cap rather than stopping when the bound stalled'
            falls = [b - a for a, b in itertools.pairwise(got.run.lower) if b < a - TOLERANCE * got.truth]
            assert not falls, 'cuts only accumulate, so the lower bound never falls'

        def test_the_lower_bound_stays_below_the_oracle_at_every_step(
            self, solved, seed: int, solver_name: str
        ) -> None:
            """A lower bound above the oracle at any step is a wrong cut."""
            got = solved(seed, solver_name)
            for step, lower in enumerate(got.run.lower):
                assert lower <= got.truth + TOLERANCE * got.truth, (
                    f'step {step}: lower bound {lower} above the optimum {got.truth}'
                )

        def test_the_policy_over_every_path_costs_the_optimum(self, solved, seed: int, solver_name: str) -> None:
            """The cuts' policy, priced exactly over every path, is an upper bound, and here it meets the oracle."""
            got = solved(seed, solver_name)
            assert close(got.upper, got.truth), f'the policy costs {got.upper}, not the extensive form {got.truth}'

        def test_the_first_stage_decision_is_optimal(
            self, example: ModuleType, solved, seed: int, solver_name: str
        ) -> None:
            """The first stage's level, handed to the extensive form of the stages after it, reaches the optimum.

            The first stage reaches the rest only through the level it leaves, so
            this holds where the optimal dispatch is not unique.
            """
            got = solved(seed, solver_name)
            first = (example.FIRST,)
            level, spent = got.walked.levels[first], got.walked.spent[first]
            reached = spent + example.true_cost(got.case, 0, [level], solver_name)[0]
            assert close(reached, got.truth), f'leaving the first stage at {level} costs {reached}, not {got.truth}'

        def test_every_cut_is_below_the_true_cost_to_go(
            self, example: ModuleType, solved, seed: int, solver_name: str
        ) -> None:
            """Each cut, at the oracle's own levels and at every level a cut was taken, under-estimates the stages after it.

            The true cost of the stages after stage ``t`` from a level is the
            extensive form of those stages, started there.
            """
            got = solved(seed, solver_name)
            for stage in range(len(got.case.load) - 1):
                cuts = example.cut_table(got.run, stage)
                at_stage = pl.col('node').str.count_matches('/') == stage
                levels = sorted({*got.optimal.filter(at_stage)['value'].to_list(), *cuts['level'].to_list()})
                for level, true in zip(levels, example.true_cost(got.case, stage, levels, solver_name), strict=True):
                    estimate = cuts.select((pl.col('const') + pl.col('slope') * level).max()).item()
                    assert estimate <= true + TOLERANCE * got.truth, (
                        f'a cut on stage {stage} says {estimate} at level {level}, above the true {true}'
                    )

        def test_the_assembled_schedule_meets_every_row_of_the_extensive_form(
            self, example: ModuleType, solved, seed: int, solver_name: str
        ) -> None:
            """Every node's dispatch under the policy, pinned in the extensive form, is feasible and costs the upper bound."""
            got = solved(seed, solver_name)
            with example.pinned(got.case, got.walked, solver_name) as fixed:
                assert fixed.has_primal, 'the schedule the policy assembled breaks a row of the extensive form'
                assert close(fixed.objective, got.upper), (
                    f'the pinned schedule costs {fixed.objective}, not {got.upper}'
                )

    class TestTheCommittedOutput:
        def test_the_example_matches_its_committed_output(self, solved, pytestconfig: pytest.Config) -> None:
            assert_golden(
                solved(0, 'highs').printed,
                GOLDEN,
                pytestconfig,
                drifted='the example no longer prints what the docs show:',
            )
