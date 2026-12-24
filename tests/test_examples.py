"""The runnable examples keep printing what the docs show and keep making their claims, and the benchmark corpus
still loads and builds.

Each example's whole output is committed beside it and compared line for line; regenerate it with
``pixi run pytest tests/test_examples.py --update-golden``. A golden alone keeps passing if every number drifts
together, so each example's claim is also asserted apart from it.
"""

from __future__ import annotations

import functools
from pathlib import Path

import pytest

import specsolve as sps
from tests.helpers import EXAMPLES_DIR, assert_golden, run_example

#: Each example's script; its golden is the same name with ``.out``.
SCRIPTS = {
    'walkthrough': EXAMPLES_DIR / 'walkthrough' / 'walkthrough.py',
    'benders': EXAMPLES_DIR / 'benders' / 'run.py',
    'rolling': EXAMPLES_DIR / 'rolling' / 'run.py',
    'myopic': EXAMPLES_DIR / 'myopic' / 'run.py',
    'stochastic_expansion': EXAMPLES_DIR / 'stochastic_expansion' / 'run.py',
}

BENCH_SPECS = sorted((Path(__file__).resolve().parent.parent / 'bench' / 'models').glob('*/spec.yaml'))

#: Case names are the directory each model sits in, read off the tree so the load gate runs on a bare install.
CASE_NAMES = [p.parent.name for p in BENCH_SPECS]


@functools.cache
def output(name: str) -> str:
    """One run of an example, shared by every test that reads it."""
    return run_example(SCRIPTS[name], f'{name}_example')


@pytest.fixture(name='output', scope='module')
def walkthrough_output() -> str:
    """One run of the walkthrough, as the tests that read its whole output take it."""
    return output('walkthrough')


@pytest.fixture(scope='module')
def bench_cases():
    return pytest.importorskip('bench.cases', reason='needs pandas; the bare install has none')


class TestContract:
    class TestTheExamples:
        @pytest.mark.parametrize('name', SCRIPTS)
        def test_the_example_matches_its_committed_output(self, name: str, pytestconfig: pytest.Config) -> None:
            assert_golden(
                output(name),
                SCRIPTS[name].with_suffix('.out'),
                pytestconfig,
                drifted=f'the {name} example no longer prints what the docs show. If this run is the correct story, '
                'regenerate the golden file:\n    pixi run pytest tests/test_examples.py --update-golden\n',
            )

        @pytest.mark.parametrize(
            ('name', 'printed'),
            [
                pytest.param('walkthrough', 'weighted_sum', id='the walkthrough shows the macro the file wrote'),
                pytest.param('walkthrough', 'row absence', id='a condition removes rows'),
                pytest.param('walkthrough', 'not 24', id='a condition removes rows, not values'),
                pytest.param(
                    'walkthrough', 'degree 3', id='the ceiling still bites, the objective takes 2 and no more'
                ),
                pytest.param('walkthrough', 'caught by check()', id='and with no data attached, so CI can run it'),
                pytest.param('benders', 'difference: 0.0e+00', id='the decomposition reaches the monolith'),
                pytest.param(
                    'myopic',
                    'each period starts from the fleet the last one left',
                    id='the pathway inherits each fleet',
                ),
            ],
        )
        def test_the_example_prints_its_claim(self, name: str, printed: str) -> None:
            assert printed in output(name), f'the {name} example no longer prints {printed!r}:\n{output(name)}'

        def test_the_walkthrough_program_carries_no_macro(self) -> None:
            (core,) = [line for line in output('walkthrough').splitlines() if line.strip().startswith('core AST ')]
            assert 'weighted_sum' not in core, 'the macro is what the file wrote and not what the program carries'

        def test_lookahead_closes_the_myopia_gap_on_storage_that_cycles(self) -> None:
            """A gap that closed on unused storage would be arithmetic, not myopia."""
            lines = [line for line in output('rolling').splitlines() if line.startswith('rolling')]
            gaps = [float(line.rsplit('+', 1)[1].rstrip('% ')) for line in lines]
            peaks = [float(line.split('peak soc')[1].split()[0]) for line in lines]
            assert gaps[0] > 0, 'a window with no lookahead must pay for its myopia'
            assert gaps == sorted(gaps, reverse=True), 'more lookahead must never cost more'
            assert gaps[-1] == 0.0, 'enough lookahead must reach full foresight'
            assert all(peak > 0 for peak in peaks), 'the store must cycle in every schedule'

        def test_walkthrough_claims_hold(self, output: str) -> None:
            """The golden file catches *any* change; this names the ones that matter."""
            for stage in range(1, 8):
                assert f'[{stage}]' in output, f'stage {stage} did not run'

            (core,) = [line for line in output.splitlines() if line.strip().startswith('core AST ')]
            assert 'weighted_sum' in output and 'weighted_sum' not in core, (
                'the macro is what the file wrote and not what the program carries'
            )
            assert 'row absence' in output and 'not 24' in output, 'a condition removes rows, not values'
            assert 'ok (optimal)' in output
            assert 'degree 3' in output, 'the ceiling still bites — the objective takes 2 and no more'
            assert 'caught by check()' in output, 'and with no data attached, so CI can run it'


class TestEdgeCases:
    class TestTheBenchmarkCorpus:
        """The benchmark workflow runs only on request, so this is the gate that opens `bench/models/` (#343)."""

        def test_every_bench_spec_loads(self) -> None:
            """Every language change has to migrate this corpus too; ``check`` needs no data, so this runs bare."""
            assert len(BENCH_SPECS) >= 6, f'expected the bench corpus to be found; got {BENCH_SPECS}'
            for spec in BENCH_SPECS:
                sps.check(spec)

        def test_every_model_backs_a_case_that_builds_on_the_smallest_rung(self, tmp_path: Path) -> None:
            """Loading is not building (#345); the cases import pandas, so this skips on the bare install."""
            cases = pytest.importorskip('bench.cases', reason='needs pandas; the bare install has none').CASES
            static = sorted(name for name, case in cases.items() if case.spec is not None)
            assert static == [p.parent.name for p in BENCH_SPECS], 'no model nothing runs, and no case renamed away'
            for name in static:
                (tmp_path / name).mkdir()
                sources = cases[name].write(cases[name].shape('xs'), tmp_path / name)
                sps.build(cases[name].spec, sources).close()

        def test_every_model_backs_a_case(self, bench_cases):
            """No model nothing runs, and no case whose model was renamed away."""
            static = sorted(name for name, case in bench_cases.CASES.items() if case.spec is not None)
            assert static == CASE_NAMES
            for name, case in bench_cases.CASES.items():
                assert (case.spec is None) != (case.generate_spec is None), (
                    f'{name}: a case carries a committed spec or a generator — never both, never neither'
                )
