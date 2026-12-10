"""A grouped sum over ``examples/monthly_budget.yaml``, on the table its page prints.

A grouped sum's own labels, an empty group, an orphan and a bare sum are in ``frozen/grouped_sum.yaml`` and
``frozen/group_onto_a_pair.yaml``.
"""

from __future__ import annotations

import datetime as dt
import re
from pathlib import Path

import polars as pl
import pytest

import specsolve as sps
from tests.conftest import EXAMPLES_DIR


class TestGroupingTime:
    def test_a_monthly_budget_binds_and_prices_itself_as_the_page_prints(self):
        """January's cap of 5 binds and prices at gas's 50 against wind's 1, on the one table the page prints."""
        hours = [dt.datetime(2030, 1, 1) + dt.timedelta(days=15 * i) for i in range(6)]
        month_of = pl.DataFrame({'snapshot': hours}).with_columns(month=pl.col('snapshot').dt.strftime('%Y-%m'))
        months = sorted(set(month_of['month']))
        fences = re.findall(
            r'^```text\n(.*?)^```', Path('docs/examples/monthly_budget.md').read_text(), re.MULTILINE | re.DOTALL
        )
        printed = [block for block in fences if block.startswith('shape: (')]
        with pl.Config(restore_defaults=True):
            assert [block.rstrip('\n') for block in printed] == [str(month_of)], 'the page prints the table solved'

        gens = ['wind', 'gas']
        sources = {
            'snapshot': pl.DataFrame({'snapshot': hours}),
            'month_of': month_of,
            'month': pl.DataFrame({'month': months}),
            'generator': pl.DataFrame({'generator': gens}),
            'p_max': pl.DataFrame({'generator': gens, 'value': [10.0, 100.0]}),
            'cost': pl.DataFrame({'generator': gens, 'value': [1.0, 50.0]}),
            'load': pl.DataFrame({'snapshot': hours, 'value': [20.0] * 6}),
            'monthly_cap': pl.DataFrame(
                {
                    'month': [m for m in months for _ in gens],
                    'generator': gens * len(months),
                    'value': [5.0 if (m == months[0] and g == 'wind') else 1e4 for m in months for g in gens],
                }
            ),
        }
        with sps.solve(EXAMPLES_DIR / 'monthly_budget.yaml', sources) as result:
            duals = result.dual('monthly_budget').filter(pl.col('generator') == 'wind').sort('month')
            assert duals['value'].to_list() == pytest.approx([-49.0, 0.0, 0.0]), 'January binds, at 50 - 1'
