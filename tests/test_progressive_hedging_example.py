"""Progressive hedging must keep reaching the extensive form it decomposes, or it is not evidence.

`examples/progressive_hedging/run.py` holds the loop and the checks
`docs/about/decomposition.md` lists; each check here is one of them, over
seeded instances and both solvers that take a convex quadratic objective.
Regenerate the committed output with ``--update-golden``.
"""

from __future__ import annotations

import importlib.util
import sys
from typing import TYPE_CHECKING

import pytest

from tests.conftest import EXAMPLES_DIR, assert_golden, run_example

if TYPE_CHECKING:
    from collections.abc import Iterator
    from types import ModuleType

EXAMPLE = EXAMPLES_DIR / 'progressive_hedging' / 'run.py'
GOLDEN = EXAMPLE.with_name('run.out')

NO_GUROBI = pytest.mark.skipif(
    importlib.util.find_spec('gurobipy') is None, reason='the gurobi sink needs the [gurobi] extra'
)
CASES = [
    pytest.param(0, 'highs', id='seed-0-highs'),
    pytest.param(1, 'highs', id='seed-1-highs'),
    pytest.param(2, 'highs', id='seed-2-highs'),
    pytest.param(0, 'gurobi', id='seed-0-gurobi', marks=NO_GUROBI),
]


#: What each check measures, and the most it may read. The objective and the decision are relative to the optimum.
LIMITS = {
    'objective': (5e-3, 'the hedged copies cost more than 0.5% away from the optimum'),
    'bounds': (1e-9, 'a lower bound rose above the optimum, or an upper bound fell below it'),
    'decision': (5e-3, 'the extensive form pinned at xbar costs more than 0.5% above its optimum'),
    'upper': (1e-7, "the loop's last upper bound is not what the extensive form pinned at xbar costs"),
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


class TestTheProgressiveHedgingExample:
    @pytest.mark.parametrize(('seed', 'solver'), CASES)
    def test_the_extensive_form_accepts_the_hedged_answer(self, hedging: ModuleType, seed: int, solver: str) -> None:
        """Every check of docs/about/decomposition.md that progressive hedging admits; it adds no cut, so cut validity is not one."""
        sources = hedging.instance(seed)
        found = hedging.oracle(sources, hedging.hedge(sources, solver), solver)
        rows = hedging.TOLERANCE / sources['probability']['value'].min()
        broken = [why for name, (limit, why) in LIMITS.items() if found[name] > limit]
        broken += ['the pinned extensive form costs less than its optimum'] * (found['decision'] < -1e-9)
        broken += [f'the assembled answer breaks a row by more than the {rows:.2e} MW a copy may sit from xbar'] * (
            found['rows'] > rows
        )
        assert not broken, f'{"; ".join(broken)}: {found}'

    def test_the_example_matches_its_committed_output(self, pytestconfig: pytest.Config) -> None:
        output = run_example(EXAMPLE, 'progressive_hedging_example_main')
        assert_golden(output, GOLDEN, pytestconfig, drifted='the example no longer prints what the docs show:')
