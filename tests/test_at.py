"""``at()`` over ``examples/multi_period.yaml``, and a lookup into a dimension with no labels.

A pullback through a reduction, through a partial relation and where it cannot be written are in
``frozen/at.yaml``.
"""

from __future__ import annotations

from pathlib import Path

import polars as pl
import pytest

import specsolve as sps
from tests.conftest import EXAMPLES_DIR, relation
from tests.differential import differential

MULTI_PERIOD = EXAMPLES_DIR / 'multi_period.yaml'

SNAPSHOTS = [0, 1, 2, 3, 4, 5]
PERIOD_OF = [2030, 2030, 2030, 2030, 2050, 2050]
GENERATORS = ['wind', 'gas']


def _sources(capex_2050_wind: float = 8.0):
    return {
        'snapshot': pl.DataFrame({'snapshot': SNAPSHOTS}),
        'period_of': pl.DataFrame({'snapshot': SNAPSHOTS, 'period': PERIOD_OF}),
        'period': pl.DataFrame({'period': [2030, 2050]}),
        'generator': pl.DataFrame({'generator': GENERATORS}),
        'load': pl.DataFrame({'snapshot': SNAPSHOTS, 'value': [10.0, 20.0, 30.0, 20.0, 40.0, 60.0]}),
        'weight': pl.DataFrame({'snapshot': SNAPSHOTS, 'value': [1.0, 1.0, 1.0, 1.0, 4.0, 4.0]}),
        'opex': pl.DataFrame({'generator': GENERATORS, 'value': [0.0, 5.0]}),
        'capex': pl.DataFrame(
            {
                'generator': GENERATORS * 2,
                'period': [2030, 2030, 2050, 2050],
                'value': [10.0, 2.0, capex_2050_wind, 2.0],
            }
        ),
    }


class TestContract:
    class TestTheModelsAPullbackMakesSayable:
        def test_the_multi_period_page_number(self):
            """2030 splits its build, and 2050, every snapshot weighing four hours, builds wind alone, as the page says."""
            sources = {
                'snapshot': pl.DataFrame({'snapshot': SNAPSHOTS}),
                'period_of': pl.DataFrame({'snapshot': SNAPSHOTS, 'period': [2030] * 4 + [2050] * 2}),
                'period': pl.DataFrame({'period': [2030, 2050]}),
                'generator': pl.DataFrame({'generator': GENERATORS}),
                'load': pl.DataFrame({'snapshot': SNAPSHOTS, 'value': [10.0, 20.0, 30.0, 20.0, 40.0, 60.0]}),
                'weight': pl.DataFrame({'snapshot': SNAPSHOTS, 'value': [1.0, 1.0, 1.0, 1.0, 4.0, 4.0]}),
                'opex': pl.DataFrame({'generator': GENERATORS, 'value': [0.0, 5.0]}),
                'capex': pl.DataFrame(
                    {'generator': GENERATORS * 2, 'period': [2030, 2030, 2050, 2050], 'value': [10.0, 2.0, 8.0, 2.0]}
                ),
            }
            with sps.solve(EXAMPLES_DIR / 'multi_period.yaml', sources) as result:
                assert result.objective == pytest.approx(750.0), 'the optimum the page quotes'
                built = result.primal('p_nom').sort('period', 'generator')['value'].to_list()
            assert built == pytest.approx([10.0, 20.0, 0.0, 60.0]), 'gas then wind, 2030 then 2050'
            assert '750.0' in Path('docs/examples/multi_period.md').read_text(), 'the page quotes another optimum'


class TestEdgeCases:
    class TestTheModelsAPullbackMakesSayable:
        def test_a_period_bound_actually_binds(self):
            """Not vacuous: making 2050 capacity dearer moves the answer."""
            with sps.solve(MULTI_PERIOD, _sources()) as unbounded:
                base = unbounded.objective

            with sps.solve(MULTI_PERIOD, _sources(capex_2050_wind=80.0)) as dearer:
                assert dearer.objective > base, 'the per-period capacity bound is not reaching the snapshots'

        def test_a_window_whose_length_is_read_from_data_is_an_incidence_table(self):
            """A minimum up time read per unit from data is an incidence table `at()` reads onto a mirror axis (#60)."""
            up_time = {'slow': 3, 'fast': 1}
            hours = list(range(6))
            spec = {
                'dimensions': {
                    'unit': {'dtype': 'str'},
                    't': {'dtype': 'int', 'ordered': True},
                    'tf': {'dtype': 'int', 'ordered': True},
                },
                'relations': {'same_moment': {'key': 'tf', 'values': 't'}},
                'parameters': {
                    'window': {'dims': ['unit', 't', 'tf'], 'missing': 0},
                    'load': {'dims': ['t']},
                    'cap': {'dims': ['unit']},
                    'run_cost': {'dims': ['unit']},
                    'idle_cost': {'dims': ['unit']},
                },
                'variables': {
                    'p': {'dims': ['unit', 't'], 'bounds': {'lower': 0}},
                    'on': {'dims': ['unit', 't'], 'domain': 'binary'},
                    'started': {'dims': ['unit', 'tf'], 'domain': 'binary'},
                },
                'constraints': {
                    'a_start_turns_it_on': {
                        'dims': ['unit', 'tf'],
                        'expression': (
                            'started >= at(on, by=same_moment[t]) - shift(at(on, by=same_moment[t]), along=tf, offset=1, edge=0)'
                        ),
                    },
                    'stays_up_its_own_time': {
                        'dims': ['unit', 't'],
                        'expression': 'sum(started * window, over=tf) <= on',
                    },
                    'within_capacity': {'dims': ['unit', 't'], 'expression': 'p <= on * cap'},
                    'meet_load': {'dims': ['t'], 'expression': 'sum(p, over=unit) >= load'},
                },
                'objective': {'sense': 'minimize', 'expression': 'sum(p * run_cost) + sum(on * idle_cost)'},
            }
            rows = [(u, t, tf) for u, k in up_time.items() for t in hours for tf in hours if 0 <= t - tf < k]
            sources = {
                'window': pl.DataFrame(
                    {
                        'unit': [r[0] for r in rows],
                        't': [r[1] for r in rows],
                        'tf': [r[2] for r in rows],
                        'value': [1.0] * len(rows),
                    }
                ),
                'load': pl.DataFrame({'t': hours, 'value': [0.0, 10.0, 0.0, 0.0, 0.0, 0.0]}),
                'cap': pl.DataFrame({'unit': list(up_time), 'value': [10.0, 10.0]}),
                'run_cost': pl.DataFrame({'unit': list(up_time), 'value': [1.0, 5.0]}),
                'idle_cost': pl.DataFrame({'unit': list(up_time), 'value': [1.0, 1.0]}),
            }
            sources |= {
                'unit': pl.DataFrame({'unit': list(up_time)}),
                't': pl.DataFrame({'t': hours}),
                'tf': pl.DataFrame({'tf': hours}),
                'same_moment': relation('tf', 't', hours, hours),
            }
            with sps.solve(spec, sources) as result:
                assert result.objective == pytest.approx(13.0), (
                    'the slow unit runs and stays up its own three hours; 11.0 would mean the window read nothing'
                )
                on = result.primal('on').filter(pl.col('value') > 0.5)
                assert on.height == 3, 'exactly the three snapshots its own minimum up time forces'
                assert set(on['unit']) == {'slow'}, 'and it is the slow unit that stays up, not the fast one'

    class TestWhereAPullbackHasNothingToRead:
        def test_a_lookup_into_a_dimension_with_no_labels_reads_nothing_on_both_lanes(self):
            """A dimension with no labels gives the lookup nothing to read, so every row reading it is absent."""
            spec = {
                'dimensions': {'g': {'dtype': 'str'}, 'k': {'dtype': 'str'}},
                'relations': {'on': {'key': 'g', 'values': 'k', 'missing': 'absent'}},
                'parameters': {'cap': {'dims': ['k']}},
                'variables': {'y': {'dims': ['g'], 'bounds': {'lower': 0, 'upper': 5}}},
                'constraints': {'c': {'dims': ['g'], 'expression': 'y <= at(cap, by=on[k])'}},
                'objective': {'sense': 'maximize', 'expression': 'sum(y)'},
            }
            sources = {
                'g': ['a', 'b'],
                'k': pl.DataFrame(schema={'k': pl.String}),
                'on': pl.DataFrame(schema={'g': pl.String, 'k': pl.String}),
                'cap': pl.DataFrame(schema={'k': pl.String, 'value': pl.Float64}),
            }
            with differential(spec, sources) as run:
                assert run.oracle == pytest.approx(10.0), 'no row reads a cap, so each y runs to its bound of 5'
