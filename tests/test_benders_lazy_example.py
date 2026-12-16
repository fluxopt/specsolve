"""The lazy Benders example reaches the whole model on every seed, checked against it at every incumbent (#2409).

`examples/benders_lazy/run.py` solves an integer master once, adding cuts
through ``lazy=`` at each incumbent. The whole model, solved once from the same
sources, is the oracle for each check
(docs/about/decomposition.md#the-whole-model-is-the-oracle). Regenerate the
committed output with ``--update-golden``.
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

pytest.importorskip('gurobipy', reason='lazy= runs on the gurobi sink, which needs the [gurobi] extra')

EXAMPLE = EXAMPLES_DIR / 'benders_lazy' / 'run.py'
GOLDEN = EXAMPLE.with_name('run.out')
#: Relative, on objectives near 1e4 that Gurobi and HiGHS each prove optimal at a zero gap.
TOLERANCE = 1e-9
SEEDS = range(10)


@pytest.fixture(scope='module')
def example() -> Iterator[ModuleType]:
    spec = importlib.util.spec_from_file_location('benders_lazy_example', EXAMPLE)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    yield module
    del sys.modules[spec.name]


class TestTheLazyBendersExample:
    @pytest.mark.parametrize('seed', [pytest.param(seed, id=f'seed-{seed}') for seed in SEEDS])
    def test_the_lazy_solve_passes_every_check_against_the_whole_model(self, example: ModuleType, seed: int) -> None:
        sources = example.instance(seed)
        found = example.decompose(sources)
        seen = example.checked(sources, found)
        truth = seen.truth

        assert seen.decomposed == pytest.approx(truth, rel=TOLERANCE), 'one search with lazy cuts reaches the optimum'
        assert seen.bounds, 'the search proves a bound before it ends, or the bracket checks nothing'
        assert seen.uppers, 'some incumbent is dispatchable, or the bracket checks nothing'
        assert all(bound <= truth * (1 + TOLERANCE) for bound in seen.bounds), (
            f'a master with some of the cuts relaxes the whole model, so its bound stays below {truth}: {seen.bounds}'
        )
        assert all(upper >= truth * (1 - TOLERANCE) for upper in seen.uppers), (
            f'an incumbent built and operated is a plan of the whole model, so it costs at least {truth}: {seen.uppers}'
        )
        assert seen.decision == pytest.approx(truth, rel=TOLERANCE), (
            'the capacity chosen, built and operated, is optimal'
        )
        assert seen.estimates, 'the search adds an optimality cut, or the cut check checks nothing'
        assert all(estimate <= seen.operating * (1 + TOLERANCE) for estimate in seen.estimates), (
            f'every optimality cut underestimates the operating cost {seen.operating} at the optimum: {seen.estimates}'
        )
        assert seen.slacks, 'the search adds a feasibility cut, or the cut check checks nothing'
        assert all(slack >= -TOLERANCE * truth for slack in seen.slacks), (
            f'no feasibility cut excludes the capacity the whole model operates: {seen.slacks}'
        )
        cut_off = [seen.objective / seen.upper for seen in found.incumbents if seen.kind == 'optimality']
        assert all(ratio < 1 - TOLERANCE for ratio in cut_off), (
            f'an optimality cut is returned only for an incumbent that underestimates its operating cost: {cut_off}'
        )
        for family, table in (('optimality_cut', 'cut_const'), ('feasibility_cut', 'fcut_const')):
            label = table.removesuffix('_const')
            assert found.lazy_rows[family][label].to_list() == found.cuts[table][label].to_list(), (
                f'every {family} returned is added once, in the order returned'
            )

    def test_the_example_matches_its_committed_output(self, pytestconfig: pytest.Config) -> None:
        output = run_example(EXAMPLE, 'benders_lazy_run')
        assert_golden(output, GOLDEN, pytestconfig, drifted='the example no longer prints what the docs show:')
