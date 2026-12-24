"""The L-shaped example must keep agreeing with the whole model it decomposes, or it is not evidence (#2409).

Each seed draws an instance of ``examples/lshaped/whole.yaml``, and both
variants must agree with that model solved whole, by the checks
``docs/about/decomposition.md`` lists. Regenerate the committed output with
``--update-golden``.
"""

from __future__ import annotations

import functools
import importlib.util
import sys

import pytest

from tests.helpers import EXAMPLES_DIR, assert_golden, run_example

EXAMPLE = EXAMPLES_DIR / 'lshaped' / 'run.py'
GOLDEN = EXAMPLE.with_name('run.out')
TOLERANCE = 1e-6


def _load():
    spec = importlib.util.spec_from_file_location('lshaped_example', EXAMPLE)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules['lshaped_example'] = module
    try:
        spec.loader.exec_module(module)
    finally:
        del sys.modules['lshaped_example']
    return module


example = _load()

needs_gurobi = pytest.mark.skipif(
    importlib.util.find_spec('gurobipy') is None, reason='the gurobi sink needs the [gurobi] extra'
)
INSTANCES = [pytest.param(seed, 'highs', id=f'seed-{seed}') for seed in range(3)] + [
    pytest.param(seed, 'gurobi', id=f'seed-{seed}-gurobi', marks=needs_gurobi) for seed in range(1)
]
CHECKS = [
    'final objective',
    'bounds bracket the optimum',
    'decision pinned in the whole model',
    'assembled answer pinned in the whole model',
    'cuts at the whole optimum',
]


@functools.cache
def decomposed(seed: int, cuts: str, solver_name: str):
    sources, start = example.instance(seed)
    run = example.decompose(sources, start, cuts, solver_name)
    return run, example.check(run, sources, solver_name)


class TestContract:
    @pytest.mark.parametrize('cuts', ['multi', 'single'])
    @pytest.mark.parametrize(('seed', 'solver_name'), INSTANCES)
    class TestTheWholeModelIsTheOracle:
        @pytest.mark.parametrize('name', CHECKS, ids=lambda name: name.replace(' ', '-'))
        def test_the_check_holds(self, seed: int, solver_name: str, cuts: str, name: str) -> None:
            run, off = decomposed(seed, cuts, solver_name)
            assert set(off) == set(CHECKS), f'the example checks {sorted(off)}, and this test names {sorted(CHECKS)}'
            assert off[name] <= TOLERANCE * max(1.0, abs(run.objective)), (
                f'{name}: off by {off[name]}, more than {TOLERANCE} relative to the objective {run.objective}'
            )

        def test_the_loop_stops_where_the_bounds_meet(self, seed: int, solver_name: str, cuts: str) -> None:
            run, _ = decomposed(seed, cuts, solver_name)
            met = [
                step.upper < float('inf') and step.upper - step.lower <= TOLERANCE * abs(step.upper)
                for step in run.steps
            ]
            assert met[-1], f'the loop stopped after {len(met)} steps with the bounds still apart'
            assert not any(met[:-1]), (
                f'the bounds met at step {met.index(True)} and the loop went on to {len(met)} steps'
            )

        def test_cuts_hold_at_every_later_trial(self, seed: int, solver_name: str, cuts: str) -> None:
            """Each optimality cut is at most the cost at every capacity the loop tried after it, where every future was served."""
            run, _ = decomposed(seed, cuts, solver_name)
            weight = example.weights(example.instance(seed)[0])
            for i, step in enumerate(run.steps):
                for later in run.steps[i + 1 :]:
                    if len(later.costs) < len(weight):
                        continue
                    cost = later.costs | {example.EXPECTED: sum(w * later.costs[s] for s, w in weight.items())}
                    for cut in step.optimality:
                        at = cut.const + sum(v * later.capacity[g] for g, v in cut.slope.items())
                        assert at <= cost[cut.scenario] + TOLERANCE * abs(cost[cut.scenario]), (
                            f'a cut of {cut.scenario} from step {i} promises {at} at {later.capacity}, '
                            f'above the true {cost[cut.scenario]}'
                        )

    class TestALooseMaster:
        def test_every_lower_bound_stays_below_the_optimum(self) -> None:
            """The lower bound is the master's proven bound rather than its objective, so a master at a gap keeps it."""
            sources, start = example.instance(1)
            optimum = example.sps.solve(example.MONOLITH, sources, solver_options=example.EXACT['highs']).objective
            run = example.decompose(sources, start, 'multi', master_gap=0.5)
            for number, step in enumerate(run.steps):
                assert step.lower <= optimum + TOLERANCE * abs(optimum), (
                    f'step {number}: the lower bound {step.lower} is above the optimum {optimum} with the master at a 50% gap'
                )

    class TestTheExample:
        def test_the_example_matches_its_committed_output(self, pytestconfig: pytest.Config) -> None:
            output = run_example(EXAMPLE, 'lshaped_example')
            assert_golden(output, GOLDEN, pytestconfig, drifted='the example no longer prints what the how-to shows:')
