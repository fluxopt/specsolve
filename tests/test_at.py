"""``at()`` over ``examples/multi_period.yaml``, a window read from an incidence table, and a lookup with no labels.

A pullback through a reduction, through a partial mapping and where it cannot be written are in ``frozen/at.yaml``.
"""

from __future__ import annotations

from pathlib import Path

import polars as pl
import pytest

import specsolve as sps
from tests.conftest import EXAMPLES_DIR, mapping_table

MULTI_PERIOD = EXAMPLES_DIR / 'multi_period.yaml'
PAGE = Path('docs/examples/multi_period.md')

#: 2030 at four snapshots and 2050 at two; a 2050 snapshot weighs four hours.
SNAPSHOTS = [0, 1, 2, 3, 4, 5]
PERIOD_OF = [2030, 2030, 2030, 2030, 2050, 2050]
GENERATORS = ['wind', 'gas']


def _sources(capex_2050_wind: float = 8.0):
    return {
        'snapshot': pl.DataFrame({'snapshot': SNAPSHOTS}),
        'snapshot.period': pl.DataFrame({'snapshot': SNAPSHOTS, 'period': PERIOD_OF}),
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


class TestTheModelsAPullbackMakesSayable:
    def test_the_multi_period_page_number(self):
        """The optimum `docs/examples/multi_period.md` quotes, and the per-period build behind it."""
        with sps.solve(MULTI_PERIOD, _sources()) as result:
            nominal = result.primal('p_nom').sort('period', 'generator')
            assert result.objective == pytest.approx(750.0)

        built = {(row['period'], row['generator']): row['value'] for row in nominal.to_dicts()}
        assert built[(2030, 'wind')] == pytest.approx(20.0), '2030 peaks at 30 and splits the build'
        assert built[(2030, 'gas')] == pytest.approx(10.0), '2030 peaks at 30 and splits the build'
        assert built[(2050, 'wind')] == pytest.approx(60.0), (
            '2050 peaks at 60 with every snapshot weighted four times, so the operating term takes it all to wind'
        )
        assert built[(2050, 'gas')] == pytest.approx(0.0), 'gas is priced out of 2050 entirely'

        assert '750.0' in PAGE.read_text(), 'the page quotes an optimum this test does not hold'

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
            'mappings': {'tf': {'same_moment': {'dim': 't'}}},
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
                        'started >= at(on, by=tf[same_moment]) - shift(at(on, by=tf[same_moment]), along=tf, offset=1, edge=0)'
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
            'tf.same_moment': mapping_table('tf', 'same_moment', hours, hours),
        }
        with sps.solve(spec, sources) as result:
            assert result.objective == pytest.approx(13.0), (
                'the slow unit runs and stays up its own three hours; 11.0 would mean the window read nothing'
            )
            on = result.primal('on').filter(pl.col('value') > 0.5)
            assert on.height == 3, 'exactly the three snapshots its own minimum up time forces'
            assert set(on['unit']) == {'slow'}, 'and it is the slow unit that stays up, not the fast one'


class TestWhereAPullbackHasNothingToRead:
    """A row a pullback cannot read goes with it."""

    def test_a_lookup_into_a_dimension_with_no_labels_reads_nothing_on_both_lanes(self):
        """A dimension with no labels gives the lookup nothing to read, so every row reading it is absent."""
        from tests.differential import differential

        spec = {
            'dimensions': {'g': {'dtype': 'str'}, 'k': {'dtype': 'str'}},
            'mappings': {'g': {'k': {'dim': 'k', 'missing': 'absent'}}},
            'parameters': {'cap': {'dims': ['k']}},
            'variables': {'y': {'dims': ['g'], 'bounds': {'lower': 0, 'upper': 5}}},
            'constraints': {'c': {'dims': ['g'], 'expression': 'y <= at(cap, by=g[k])'}},
            'objective': {'sense': 'maximize', 'expression': 'sum(y)'},
        }
        sources = {
            'g': ['a', 'b'],
            'k': pl.DataFrame({'k': []}, schema={'k': pl.String}),
            'g.k': pl.DataFrame({'g': [], 'k': []}, schema={'g': pl.String, 'k': pl.String}),
            'cap': pl.DataFrame({'k': [], 'value': []}, schema={'k': pl.String, 'value': pl.Float64}),
        }
        with differential(spec, sources) as run:
            assert run.oracle == pytest.approx(10.0), 'no row reads a cap, so each y runs to its bound of 5'
