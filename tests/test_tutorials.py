"""The tutorial and how-to pages whose blocks the site runs keep running, and keep claiming true things.

Blocks are exec'd in order in one namespace, as markdown-exec's ``session=`` runs them, and in the directory a
fence's ``workdir=`` names; each test pins the claims one page makes.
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

#: A block markdown-exec runs, and only those: the fence carries `exec="true"`.
EXECUTED = re.compile(r'^```python(?P<info>[^\n]*\bexec="true"[^\n]*)$\n(?P<code>.*?)^```$', re.DOTALL | re.MULTILINE)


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
        assert namespace['relaxed'].dual('power_balance').height == 6, 'a continuous variable prices every row'
        assert namespace['mip'].objective == pytest.approx(14000.0), 'commitment keeps gas at its minimum of 50'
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
