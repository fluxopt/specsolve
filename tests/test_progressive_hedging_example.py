"""Progressive hedging must keep reaching the extensive form it decomposes, or it is not evidence.

`examples/progressive_hedging/run.py` holds the loop and the checks
`docs/about/decomposition.md` lists; each check here is one of them, over
seeded instances. The scenario pieces are integer and quadratic, which only Gurobi takes.
Regenerate the committed output with ``--update-golden``.
"""

from __future__ import annotations

import importlib.util
import sys
from typing import TYPE_CHECKING

import pytest

from tests.helpers import EXAMPLES_DIR, assert_golden, run_example

if TYPE_CHECKING:
    from collections.abc import Iterator
    from types import ModuleType

EXAMPLE = EXAMPLES_DIR / 'progressive_hedging' / 'run.py'
GOLDEN = EXAMPLE.with_name('run.out')

NO_GUROBI = pytest.mark.skipif(
    importlib.util.find_spec('gurobipy') is None, reason='the gurobi sink needs the [gurobi] extra'
)
CASES = [pytest.param(seed, id=f'seed-{seed}', marks=NO_GUROBI) for seed in (0, 1)]


#: What each check measures, and the most it may read. The objective and the decision are relative to the optimum.
LIMITS = {
    'objective': (1e-2, 'the assembled answer costs more than 1% above the optimum'),
    'bounds': (1e-9, 'a lower bound rose above the optimum, or an upper bound fell below it'),
    'decision': (1e-2, 'the whole model pinned at the hedged modules costs more than 1% above its optimum'),
    'upper': (1e-7, 'the assembled answer does not cost what the best decomposed upper bound says'),
    'rows': (1e-6, 'the assembled answer breaks a row of the whole model'),
}


@pytest.fixture(scope='module')
def hedging() -> Iterator[ModuleType]:
    spec = importlib.util.spec_from_file_location('progressive_hedging_example', EXAMPLE)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    yield module
    del sys.modules[spec.name]


class TestContract:
    class TestTheProgressiveHedgingExample:
        @pytest.mark.parametrize('seed', CASES)
        def test_the_whole_model_accepts_the_hedged_answer(self, hedging: ModuleType, seed: int) -> None:
            """Every check of docs/about/decomposition.md that progressive hedging admits; it adds no cut, so cut validity is not one."""
            sources = hedging.instance(seed)
            found = hedging.oracle(sources, hedging.hedge(sources))
            broken = [why for name, (limit, why) in LIMITS.items() if found[name] > limit]
            broken += ['the pinned whole model costs less than its optimum'] * (found['decision'] < -1e-9)
            assert not broken, f'{"; ".join(broken)}: {found}'

        @NO_GUROBI
        def test_a_loop_cut_short_answers_with_the_dispatch_of_its_best_upper_bound(self, hedging: ModuleType) -> None:
            """Seed 0 stopped after three iterations has a last rounding dearer than its best, and answers with the best."""
            sources = hedging.instance(0)
            hedged = hedging.hedge(sources, limit=3)
            upper = hedged.history['upper']
            assert upper[-1] > upper.min(), 'the probe needs a loop whose last rounding is not its best'
            found = hedging.oracle(sources, hedged)
            assert found['upper'] <= 1e-7, f'the assembled answer does not cost what the best upper bound says: {found}'
            assert found['rows'] <= 1e-6, f'the assembled answer breaks a row of the whole model: {found}'

        @NO_GUROBI
        def test_the_example_matches_its_committed_output(self, pytestconfig: pytest.Config) -> None:
            output = run_example(EXAMPLE, 'progressive_hedging_example_main')
            assert_golden(output, GOLDEN, pytestconfig, drifted='the example no longer prints what the docs show:')
