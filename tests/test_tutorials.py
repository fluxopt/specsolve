"""The tutorial and how-to pages whose blocks the site runs keep running, and keep claiming true things.

Blocks are exec'd in order in one namespace, as markdown-exec's ``session=`` runs them, and in the directory a
fence's ``workdir=`` names; each test pins the claims one page makes. The models the tutorials grow, one spec per
step, are solved here on the data they share: ``examples/tutorial/data/``, four snapshots, and three days of them
where a rolling horizon needs room for windows.
"""

from __future__ import annotations

import contextlib
import io
import itertools
import re
from typing import Any

import polars as pl
import pytest
import yaml

import specsolve as sps
from tests.conftest import EXAMPLES_DIR

REPO = EXAMPLES_DIR.parent
DOCS = REPO / 'docs'
TUTORIAL = EXAMPLES_DIR / 'tutorial'

#: A block markdown-exec runs, and only those: the fence carries `exec="true"`.
EXECUTED = re.compile(r'^```python(?P<info>[^\n]*\bexec="true"[^\n]*)$\n(?P<code>.*?)^```$', re.DOTALL | re.MULTILINE)

#: Each step's spec, and the columns of ``generators.csv`` it declares as parameters.
STEPS = {
    'dispatch': (EXAMPLES_DIR / 'dispatch.yaml', ['p_max', 'cost']),
    'commitment': (TUTORIAL / 'commitment.yaml', ['p_max', 'cost', 'p_min', 'no_load_cost']),
    'storage': (TUTORIAL / 'storage.yaml', ['p_max', 'cost', 'p_min', 'no_load_cost']),
}


def run(page: str) -> tuple[dict[str, Any], str]:
    """One top-to-bottom run of ``docs/<page>`` from the repository root, as zensical builds it: namespace and print."""
    path = DOCS / page
    blocks = list(EXECUTED.finditer(path.read_text()))
    assert blocks, f'{page} has no executed block, so this test would assert nothing'
    namespace: dict[str, Any] = {'__name__': '__tutorial__'}
    printed = io.StringIO()
    with contextlib.redirect_stdout(printed):
        for block in blocks:
            workdir = re.search(r'\bworkdir="(?P<dir>[^"]*)"', block['info'])
            with contextlib.chdir(REPO / workdir['dir'] if workdir else REPO):
                exec(compile(block['code'], str(path), 'exec'), namespace)
    return namespace, printed.getvalue()


def sources(step: str, load: pl.DataFrame) -> dict[str, Any]:
    """The tutorial data as one spec reads it: a table per parameter, and the labels of each dimension."""
    generators = pl.read_csv(TUTORIAL / 'data' / 'generators.csv')
    tables: dict[str, Any] = {column: generators.select('generator', value=column) for column in STEPS[step][1]}
    tables |= {'generator': generators['generator'], 'load': load}
    return tables | ({'soc_initial': 0.0} if step == 'storage' else {})


class TestTheTutorials:
    def test_the_first_model_solves_and_quotes_the_refusal_it_asks_the_reader_to_cause(self) -> None:
        namespace, _ = run('run.md')
        assert namespace['result'].objective == pytest.approx(10500.0), 'the page says the load is met for 10500'
        spec = yaml.safe_load((EXAMPLES_DIR / 'dispatch.yaml').read_text())
        spec['constraints']['power_balance']['expression'] = 'p == load'
        with pytest.raises(sps.errors.SpecsolveError) as refused:
            sps.check(spec)
        quoted = f'{type(refused.value).__name__}: {refused.value}'
        assert f'```text\n{quoted}\n```' in (DOCS / 'run.md').read_text(), f'docs/run.md no longer quotes {quoted}'

    def test_data_from_files_solves_as_the_first_model_did_and_reads_back(self) -> None:
        namespace, _ = run('tables.md')
        assert namespace['result'].objective == pytest.approx(10500.0), 'the page says the files hold the same data'
        assert namespace['spend']['spend'].to_list() == pytest.approx([7500.0, 3000.0]), (
            'gas then wind, and the page says the two make the objective'
        )
        assert namespace['archived'].objective == pytest.approx(namespace['result'].objective), (
            'the page says read_archive gives the answer without solving again'
        )

    def test_over_time_each_day_adds_the_same_size_and_lookahead_closes_the_gap(self) -> None:
        namespace, _ = run('sweep.md')
        assert namespace['result'].objective == pytest.approx(10850.0), 'the day the windows repeat solves to 10850'
        sizes = {row['days']: (row['columns'], row['rows']) for row in namespace['sizes']}
        assert sizes == {days: (28 * days, 24 * days) for days in (1, 3, 30, 365)}, 'each day adds 28 and 24'
        windows, whole = namespace['windows'], namespace['whole'].objective
        assert windows.metrics['columns'].to_list() == [21] * 4, 'the page says each window has 21 columns'
        ends = windows.primal('soc').filter(pl.col('snapshot') % 3 == 2)['value'].to_list()
        assert ends == pytest.approx([0.0] * 4), 'the page says every window ends with the battery empty'
        gap = namespace['schedule_cost'](windows) / whole - 1
        assert gap == pytest.approx(0.12, abs=0.005), 'the page says the windows cost 12% more'
        costs = [row['cost'] for row in namespace['rows']]
        assert costs[0] > costs[1] > costs[2], f'each hour of lookahead buys something: {costs}'
        assert costs[1] - whole < (costs[0] - whole) / 2, 'the page says one hour closes most of the gap'
        assert costs[2] == pytest.approx(whole, abs=0.1), 'the page says three hours close all of the gap'
        assert [row['columns'] for row in namespace['rows']] == [21, 28, 42], 'lookahead makes every window larger'

    def test_one_model_solved_again_stays_on_the_fast_path_until_a_set_grows(self) -> None:
        namespace, _ = run('change.md')
        numbers = namespace['after_numbers']
        assert (numbers.solver_instances, numbers.solves) == (1, 5), 'five answers came off one loaded model'
        objectives = [row['objective'] for row in namespace['rows']]
        savings = [a - b for a, b in itertools.pairwise(objectives)]
        assert savings == sorted(savings, reverse=True) and savings[-1] > 0, f'more wind saves less: {savings}'
        assert namespace['fresh'].objective == pytest.approx(objectives[-1]), 'an update answers what a build does'
        assert namespace['after_rows'].solver_instances == 2, 'the page says new snapshots cost a reload'
        assert namespace['longer'].objective == pytest.approx(2 * 10500.0), 'the page says two days cost twice one'

    def test_the_lifecycle_pins_relaxes_prices_and_removes(self) -> None:
        """A pin writes bounds, not a row; a domain edit is a rebuild, and a MILP has no prices until it is fixed."""
        namespace, printed = run('howto/fix-relax-remove.md')
        assert namespace['pinning'].solver_instances == 1, 'a pin writes bounds, so the solver keeps the model'
        assert namespace['at_60'] > namespace['unpinned'], 'fixing gas at 60 has to cost something, or it pins nothing'
        assert namespace['milp'].has_primal, 'the integer solve still answers'
        assert 'duals are undefined for a mixed-integer model' in printed, 'and says why it cannot be priced'
        assert namespace['relaxed'].dual('power_balance').height == 6, 'the continuous declaration prices every row'
        assert namespace['priced'].objective == pytest.approx(namespace['mip'].objective), 'the fixed LP is the MIP'
        prices = namespace['priced'].dual('power_balance').sort('snapshot')['value'].to_list()
        assert prices == pytest.approx([10.0, 10.0, 50.0, 10.0]), 'gas sets the price in snapshot 2, and wind elsewhere'
        assert namespace['with_ramp'] > namespace['without_ramp'], 'popping the key has to give the objective back'

    def test_a_cold_scenario_costs_more_and_a_second_table_varies_with_it(self) -> None:
        namespace, _ = run('howto/scenarios.md')
        objectives = dict(namespace['scenarios'].records.select('scenario', 'objective').iter_rows())
        assert objectives == pytest.approx({'cold': 16530.0, 'mild': 10500.0}), 'one solve for each label of scenario'
        wide = namespace['gas'].pivot(on='scenario', index='snapshot', values='value').sort('snapshot')
        assert (wide['cold'] >= wide['mild']).all(), 'gas covers the extra load of the cold scenario'
        both = dict(namespace['both'].records.select('scenario', 'objective').iter_rows())
        assert both['mild'] == pytest.approx(10500.0), 'the mild scenario keeps its cost table'
        assert both['cold'] > 16530.0, 'dearer gas in the cold scenario has to cost more'


class TestTheTutorialModels:
    def test_each_step_changes_the_answer_its_page_shows(self) -> None:
        """Commitment curtails wind to keep gas at its minimum of 50, and the battery lets gas switch off."""
        load = pl.read_csv(TUTORIAL / 'data' / 'load.csv')
        results = {
            step: sps.solve(spec, sources(step, load) | {'snapshot': load['snapshot']})
            for step, (spec, _) in STEPS.items()
        }
        objectives = {step: result.objective for step, result in results.items()}
        assert objectives == pytest.approx({'dispatch': 10500.0, 'commitment': 14000.0, 'storage': 10850.0}), (
            'each step solves to the objective its page quotes'
        )
        wind = results['commitment'].primal('p').filter(pl.col('generator') == 'wind')['value'].to_list()
        assert wind == pytest.approx([60.0, 70.0, 80.0, 40.0]), 'wind is curtailed in snapshots 1 and 3'
        gas = results['storage'].primal('on').filter(pl.col('generator') == 'gas')['value'].to_list()
        assert gas == pytest.approx([0.0, 1.0, 1.0, 0.0]), (
            'gas is off in snapshot 3, where it was on without the battery'
        )

    def test_a_rolling_horizon_pays_for_what_its_windows_cannot_see(self) -> None:
        """Three-hour windows over a four-hour day: lookahead lets a window keep charge for the next one."""
        day = pl.read_csv(TUTORIAL / 'data' / 'load.csv')['value'].to_list()
        span = sources('storage', pl.DataFrame({'snapshot': range(12), 'value': 3 * day})) | {'snapshot': range(12)}
        generators = pl.read_csv(TUTORIAL / 'data' / 'generators.csv')
        full = sps.solve(STEPS['storage'][0], span)
        costs = []
        for lookahead in (0, 1, 3):
            sweep = sps.solve_over(
                STEPS['storage'][0],
                span,
                sps.EachWindow('snapshot', horizon=3, lookahead=lookahead, carry={'soc_initial': 'soc'}),
            )
            assert sweep.primal('soc')['snapshot'].to_list() == list(range(12)), 'the windows cover every hour once'
            output = sweep.primal('p').join(generators, on='generator')
            on = sweep.primal('on').join(generators, on='generator')
            costs.append(float((output['value'] * output['cost']).sum() + (on['value'] * on['no_load_cost']).sum()))
        assert costs[0] > costs[1] > costs[2], f'each hour of lookahead has to buy something: {costs}'
        assert costs[2] == pytest.approx(full.objective), 'three hours of lookahead see as far as full foresight'
